"""
Temporal smoothing for facial skeleton data.

Applies various smoothing techniques to reduce jitter and noise in tracked
facial data while preserving intentional movements and expressions.
"""

from collections import deque
from typing import Deque, List, Optional
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from facesync.skeleton.facial_skeleton import FacialSkeleton


class SkeletonSmoother:
    """
    Temporal smoothing for facial skeleton sequences.

    Provides multiple smoothing methods:
    - Exponential moving average (EMA) for real-time processing
    - Gaussian smoothing for post-processing
    - Savitzky-Golay filter for preserving sharp movements

    Attributes:
        smoothing_strength: Overall smoothing factor (0.0 = none, 1.0 = max)
        jitter_threshold: Minimum movement threshold to pass through
        buffer_size: Number of frames to consider for smoothing
    """

    def __init__(
        self,
        smoothing_strength: float = 0.5,
        jitter_threshold: float = 0.01,
        buffer_size: int = 5,
    ):
        """
        Initialize the skeleton smoother.

        Args:
            smoothing_strength: Smoothing factor from 0.0 (none) to 1.0 (maximum)
            jitter_threshold: Movements below this threshold are suppressed
            buffer_size: Number of recent frames to use for smoothing
        """
        self.smoothing_strength = smoothing_strength
        self.jitter_threshold = jitter_threshold
        self.buffer_size = buffer_size

        # EMA alpha (higher = less smoothing)
        self._ema_alpha = 1.0 - (smoothing_strength * 0.8)

        # Buffer for real-time smoothing
        self._buffer: Deque[FacialSkeleton] = deque(maxlen=buffer_size)
        self._previous_skeleton: Optional[FacialSkeleton] = None

    def smooth_realtime(self, skeleton: FacialSkeleton) -> FacialSkeleton:
        """
        Apply real-time smoothing to a single skeleton frame.

        Uses exponential moving average for low-latency smoothing suitable
        for live preview.

        Args:
            skeleton: Current frame's skeleton data

        Returns:
            Smoothed skeleton data
        """
        if self._previous_skeleton is None:
            self._previous_skeleton = skeleton.copy()
            return skeleton

        smoothed = self._apply_ema(skeleton, self._previous_skeleton)
        smoothed = self._apply_jitter_suppression(smoothed, self._previous_skeleton)

        self._previous_skeleton = smoothed.copy()
        return smoothed

    def smooth_batch(
        self,
        skeletons: List[FacialSkeleton],
        method: str = "gaussian",
    ) -> List[FacialSkeleton]:
        """
        Apply batch smoothing to a sequence of skeletons.

        For post-processing where we have access to future frames.

        Args:
            skeletons: List of skeleton frames
            method: Smoothing method - "gaussian", "savgol", or "ema"

        Returns:
            List of smoothed skeleton frames
        """
        if len(skeletons) < 3:
            return skeletons

        if method == "gaussian":
            return self._smooth_gaussian(skeletons)
        elif method == "savgol":
            return self._smooth_savgol(skeletons)
        elif method == "ema":
            return self._smooth_ema_batch(skeletons)
        else:
            raise ValueError(f"Unknown smoothing method: {method}")

    def _apply_ema(
        self,
        current: FacialSkeleton,
        previous: FacialSkeleton,
    ) -> FacialSkeleton:
        """Apply exponential moving average smoothing."""
        alpha = self._ema_alpha

        smoothed = current.copy()

        # Smooth landmarks
        smoothed.landmarks_normalized = (
            alpha * current.landmarks_normalized +
            (1 - alpha) * previous.landmarks_normalized
        )
        smoothed.landmarks_pixel = (
            alpha * current.landmarks_pixel +
            (1 - alpha) * previous.landmarks_pixel
        )

        # Smooth scalar values
        smoothed.left_eye_openness = alpha * current.left_eye_openness + (1 - alpha) * previous.left_eye_openness
        smoothed.right_eye_openness = alpha * current.right_eye_openness + (1 - alpha) * previous.right_eye_openness

        smoothed.left_eyebrow_raise = alpha * current.left_eyebrow_raise + (1 - alpha) * previous.left_eyebrow_raise
        smoothed.right_eyebrow_raise = alpha * current.right_eyebrow_raise + (1 - alpha) * previous.right_eyebrow_raise
        smoothed.eyebrow_squeeze = alpha * current.eyebrow_squeeze + (1 - alpha) * previous.eyebrow_squeeze

        smoothed.mouth_open = alpha * current.mouth_open + (1 - alpha) * previous.mouth_open
        smoothed.mouth_wide = alpha * current.mouth_wide + (1 - alpha) * previous.mouth_wide
        smoothed.mouth_pucker = alpha * current.mouth_pucker + (1 - alpha) * previous.mouth_pucker
        smoothed.jaw_open = alpha * current.jaw_open + (1 - alpha) * previous.jaw_open

        smoothed.left_cheek_puff = alpha * current.left_cheek_puff + (1 - alpha) * previous.left_cheek_puff
        smoothed.right_cheek_puff = alpha * current.right_cheek_puff + (1 - alpha) * previous.right_cheek_puff
        smoothed.nose_wrinkle = alpha * current.nose_wrinkle + (1 - alpha) * previous.nose_wrinkle
        smoothed.left_squint = alpha * current.left_squint + (1 - alpha) * previous.left_squint
        smoothed.right_squint = alpha * current.right_squint + (1 - alpha) * previous.right_squint

        # Smooth tuples
        smoothed.left_eye_gaze = tuple(
            alpha * c + (1 - alpha) * p
            for c, p in zip(current.left_eye_gaze, previous.left_eye_gaze)
        )
        smoothed.right_eye_gaze = tuple(
            alpha * c + (1 - alpha) * p
            for c, p in zip(current.right_eye_gaze, previous.right_eye_gaze)
        )
        smoothed.head_rotation = tuple(
            alpha * c + (1 - alpha) * p
            for c, p in zip(current.head_rotation, previous.head_rotation)
        )
        smoothed.head_position = tuple(
            alpha * c + (1 - alpha) * p
            for c, p in zip(current.head_position, previous.head_position)
        )

        # Smooth lip sync weights
        all_visemes = set(current.lip_sync_weights.keys()) | set(previous.lip_sync_weights.keys())
        smoothed.lip_sync_weights = {}
        for viseme in all_visemes:
            curr_weight = current.lip_sync_weights.get(viseme, 0.0)
            prev_weight = previous.lip_sync_weights.get(viseme, 0.0)
            smoothed.lip_sync_weights[viseme] = alpha * curr_weight + (1 - alpha) * prev_weight

        return smoothed

    def _apply_jitter_suppression(
        self,
        current: FacialSkeleton,
        previous: FacialSkeleton,
    ) -> FacialSkeleton:
        """Suppress small movements below the jitter threshold."""
        threshold = self.jitter_threshold

        smoothed = current.copy()

        # Check if landmark movement is below threshold
        landmark_delta = np.abs(
            current.landmarks_normalized - previous.landmarks_normalized
        )

        # Suppress jittery landmarks
        mask = landmark_delta < threshold
        smoothed.landmarks_normalized = np.where(
            mask,
            previous.landmarks_normalized,
            current.landmarks_normalized,
        )

        # Suppress jittery scalars
        def suppress_scalar(curr: float, prev: float) -> float:
            if abs(curr - prev) < threshold:
                return prev
            return curr

        smoothed.left_eye_openness = suppress_scalar(
            current.left_eye_openness, previous.left_eye_openness
        )
        smoothed.right_eye_openness = suppress_scalar(
            current.right_eye_openness, previous.right_eye_openness
        )
        smoothed.mouth_open = suppress_scalar(
            current.mouth_open, previous.mouth_open
        )
        smoothed.mouth_wide = suppress_scalar(
            current.mouth_wide, previous.mouth_wide
        )

        return smoothed

    def _smooth_gaussian(
        self,
        skeletons: List[FacialSkeleton],
    ) -> List[FacialSkeleton]:
        """Apply Gaussian smoothing to skeleton sequence."""
        n_frames = len(skeletons)
        sigma = self.smoothing_strength * 2.0

        # Extract all scalar values into arrays for batch smoothing
        result = [s.copy() for s in skeletons]

        # Smooth landmarks
        landmarks_array = np.array([s.landmarks_normalized for s in skeletons])
        for i in range(landmarks_array.shape[1]):  # For each landmark
            for j in range(landmarks_array.shape[2]):  # For each coordinate
                landmarks_array[:, i, j] = gaussian_filter1d(
                    landmarks_array[:, i, j], sigma=sigma
                )

        # Smooth scalar attributes
        scalar_attrs = [
            "left_eye_openness", "right_eye_openness",
            "left_eyebrow_raise", "right_eyebrow_raise", "eyebrow_squeeze",
            "mouth_open", "mouth_wide", "mouth_pucker", "jaw_open",
            "left_cheek_puff", "right_cheek_puff", "nose_wrinkle",
            "left_squint", "right_squint",
        ]

        for attr in scalar_attrs:
            values = np.array([getattr(s, attr) for s in skeletons])
            smoothed_values = gaussian_filter1d(values, sigma=sigma)
            for i, val in enumerate(smoothed_values):
                setattr(result[i], attr, float(val))

        # Apply smoothed landmarks
        for i in range(n_frames):
            result[i].landmarks_normalized = landmarks_array[i]

        # Smooth head rotation and position
        for coord_idx in range(3):
            rotation_values = np.array([s.head_rotation[coord_idx] for s in skeletons])
            position_values = np.array([s.head_position[coord_idx] for s in skeletons])

            smoothed_rotation = gaussian_filter1d(rotation_values, sigma=sigma)
            smoothed_position = gaussian_filter1d(position_values, sigma=sigma)

            for i in range(n_frames):
                rot_list = list(result[i].head_rotation)
                pos_list = list(result[i].head_position)
                rot_list[coord_idx] = float(smoothed_rotation[i])
                pos_list[coord_idx] = float(smoothed_position[i])
                result[i].head_rotation = tuple(rot_list)
                result[i].head_position = tuple(pos_list)

        return result

    def _smooth_savgol(
        self,
        skeletons: List[FacialSkeleton],
    ) -> List[FacialSkeleton]:
        """
        Apply Savitzky-Golay filter for smoothing while preserving sharp movements.

        This is better than Gaussian for preserving quick expressions like blinks.
        """
        n_frames = len(skeletons)

        # Window size must be odd and <= n_frames
        window = min(int(self.smoothing_strength * 10) * 2 + 1, n_frames)
        if window < 3:
            window = 3
        if window % 2 == 0:
            window -= 1
        if window > n_frames:
            window = n_frames if n_frames % 2 == 1 else n_frames - 1

        poly_order = min(2, window - 1)

        result = [s.copy() for s in skeletons]

        # Smooth landmarks
        landmarks_array = np.array([s.landmarks_normalized for s in skeletons])
        for i in range(landmarks_array.shape[1]):
            for j in range(landmarks_array.shape[2]):
                landmarks_array[:, i, j] = savgol_filter(
                    landmarks_array[:, i, j],
                    window_length=window,
                    polyorder=poly_order,
                )

        # Smooth scalar attributes
        scalar_attrs = [
            "left_eye_openness", "right_eye_openness",
            "left_eyebrow_raise", "right_eyebrow_raise", "eyebrow_squeeze",
            "mouth_open", "mouth_wide", "mouth_pucker", "jaw_open",
            "left_cheek_puff", "right_cheek_puff", "nose_wrinkle",
            "left_squint", "right_squint",
        ]

        for attr in scalar_attrs:
            values = np.array([getattr(s, attr) for s in skeletons])
            smoothed_values = savgol_filter(values, window_length=window, polyorder=poly_order)
            for i, val in enumerate(smoothed_values):
                setattr(result[i], attr, float(np.clip(val, 0.0, 1.0)))

        for i in range(n_frames):
            result[i].landmarks_normalized = landmarks_array[i]

        return result

    def _smooth_ema_batch(
        self,
        skeletons: List[FacialSkeleton],
    ) -> List[FacialSkeleton]:
        """Apply EMA smoothing to batch (bi-directional for better quality)."""
        # Forward pass
        forward = []
        prev = None
        for skeleton in skeletons:
            if prev is None:
                forward.append(skeleton.copy())
            else:
                forward.append(self._apply_ema(skeleton, prev))
            prev = forward[-1]

        # Backward pass
        backward = []
        prev = None
        for skeleton in reversed(skeletons):
            if prev is None:
                backward.append(skeleton.copy())
            else:
                backward.append(self._apply_ema(skeleton, prev))
            prev = backward[-1]
        backward.reverse()

        # Average forward and backward
        result = []
        for fwd, bwd in zip(forward, backward):
            result.append(fwd.interpolate(bwd, 0.5))

        return result

    def reset(self):
        """Reset smoother state for new video processing."""
        self._buffer.clear()
        self._previous_skeleton = None
