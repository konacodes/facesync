"""
Eyebrow tracking for raise, furrow, and asymmetric movements.

Tracks eyebrow positions relative to eyes and forehead to detect
various expressions.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple
import numpy as np

from facesync.skeleton.facial_skeleton import LandmarkIndices


@dataclass
class EyebrowState:
    """
    Complete state for both eyebrows.

    Attributes:
        left_raise: Left eyebrow raise amount (-1 to 1)
        right_raise: Right eyebrow raise amount (-1 to 1)
        squeeze: Inner eyebrow squeeze/furrow (0 to 1)
        left_arch: Left eyebrow arch curvature
        right_arch: Right eyebrow arch curvature
    """
    left_raise: float = 0.0
    right_raise: float = 0.0
    squeeze: float = 0.0
    left_arch: float = 0.0
    right_arch: float = 0.0

    @property
    def average_raise(self) -> float:
        """Average raise of both eyebrows."""
        return (self.left_raise + self.right_raise) / 2

    @property
    def asymmetry(self) -> float:
        """Asymmetry between eyebrows (0 = symmetric)."""
        return abs(self.left_raise - self.right_raise)


class EyebrowTracker:
    """
    Track eyebrow movements for expression detection.

    Detects:
    - Eyebrow raise (surprise, questioning)
    - Eyebrow furrow (anger, concentration)
    - Asymmetric movements (skepticism, confusion)
    - Eyebrow arch changes
    """

    # MediaPipe landmark indices
    LEFT_BROW_INDICES = LandmarkIndices.LEFT_EYEBROW
    RIGHT_BROW_INDICES = LandmarkIndices.RIGHT_EYEBROW

    # Key points for tracking
    LEFT_BROW_INNER = 107   # Inner corner
    LEFT_BROW_MID = 105     # Middle/apex
    LEFT_BROW_OUTER = 46    # Outer corner

    RIGHT_BROW_INNER = 336
    RIGHT_BROW_MID = 334
    RIGHT_BROW_OUTER = 276

    # Reference points
    LEFT_EYE_TOP = 159
    RIGHT_EYE_TOP = 386
    FOREHEAD = 10
    NOSE_BRIDGE = 6

    def __init__(
        self,
        temporal_buffer_size: int = 5,
        sensitivity: float = 1.0,
    ):
        """
        Initialize eyebrow tracker.

        Args:
            temporal_buffer_size: Frames to buffer for smoothing
            sensitivity: Sensitivity multiplier for detection
        """
        self.temporal_buffer_size = temporal_buffer_size
        self.sensitivity = sensitivity

        # Temporal buffers
        self._left_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)
        self._right_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)
        self._squeeze_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)

        # Calibration
        self._neutral_left_height: float = 0.0
        self._neutral_right_height: float = 0.0
        self._neutral_inner_distance: float = 0.0
        self._calibrated = False

        # Current state
        self._state = EyebrowState()

    def process(self, landmarks: np.ndarray) -> EyebrowState:
        """
        Process landmarks and extract eyebrow tracking data.

        Args:
            landmarks: MediaPipe face mesh landmarks

        Returns:
            EyebrowState with current eyebrow positions
        """
        # Calculate eyebrow heights relative to eyes
        left_height = self._calculate_brow_height(landmarks, "left")
        right_height = self._calculate_brow_height(landmarks, "right")

        # Calculate inner squeeze
        squeeze = self._calculate_squeeze(landmarks)

        # Add to buffers
        self._left_buffer.append(left_height)
        self._right_buffer.append(right_height)
        self._squeeze_buffer.append(squeeze)

        # Smooth values
        smooth_left = np.mean(self._left_buffer)
        smooth_right = np.mean(self._right_buffer)
        smooth_squeeze = np.mean(self._squeeze_buffer)

        # Convert to raise values
        if self._calibrated:
            left_raise = (smooth_left - self._neutral_left_height) * self.sensitivity * 20
            right_raise = (smooth_right - self._neutral_right_height) * self.sensitivity * 20
            squeeze_val = (self._neutral_inner_distance - smooth_squeeze) * self.sensitivity * 30
        else:
            # Use typical values
            left_raise = (smooth_left - 0.06) * self.sensitivity * 20
            right_raise = (smooth_right - 0.06) * self.sensitivity * 20
            squeeze_val = (0.08 - smooth_squeeze) * self.sensitivity * 30

        # Clip to valid range
        left_raise = np.clip(left_raise, -1.0, 1.0)
        right_raise = np.clip(right_raise, -1.0, 1.0)
        squeeze_val = np.clip(squeeze_val, 0.0, 1.0)

        # Calculate arch
        left_arch = self._calculate_arch(landmarks, "left")
        right_arch = self._calculate_arch(landmarks, "right")

        self._state = EyebrowState(
            left_raise=float(left_raise),
            right_raise=float(right_raise),
            squeeze=float(squeeze_val),
            left_arch=float(left_arch),
            right_arch=float(right_arch),
        )

        return self._state

    def _calculate_brow_height(
        self,
        landmarks: np.ndarray,
        side: str,
    ) -> float:
        """
        Calculate eyebrow height relative to eye.

        Args:
            landmarks: Face mesh landmarks
            side: "left" or "right"

        Returns:
            Normalized height value
        """
        if side == "left":
            brow_mid = landmarks[self.LEFT_BROW_MID, 1]
            eye_top = landmarks[self.LEFT_EYE_TOP, 1]
        else:
            brow_mid = landmarks[self.RIGHT_BROW_MID, 1]
            eye_top = landmarks[self.RIGHT_EYE_TOP, 1]

        # Height is distance from eye to brow (brow is above, so smaller y)
        height = eye_top - brow_mid

        # Normalize by face height
        forehead = landmarks[self.FOREHEAD, 1]
        chin = landmarks[152, 1]
        face_height = chin - forehead

        if face_height < 1e-6:
            return 0.0

        return height / face_height

    def _calculate_squeeze(self, landmarks: np.ndarray) -> float:
        """
        Calculate inner eyebrow squeeze (furrow).

        Measured as distance between inner eyebrow corners.
        """
        left_inner = landmarks[self.LEFT_BROW_INNER, :2]
        right_inner = landmarks[self.RIGHT_BROW_INNER, :2]

        distance = np.linalg.norm(right_inner - left_inner)

        # Normalize by face width
        face_width = np.linalg.norm(
            landmarks[234, :2] - landmarks[454, :2]
        )

        if face_width < 1e-6:
            return 0.0

        return distance / face_width

    def _calculate_arch(
        self,
        landmarks: np.ndarray,
        side: str,
    ) -> float:
        """
        Calculate eyebrow arch curvature.

        Arch is measured as how much the middle rises above
        the line between inner and outer corners.
        """
        if side == "left":
            inner = landmarks[self.LEFT_BROW_INNER, :2]
            mid = landmarks[self.LEFT_BROW_MID, :2]
            outer = landmarks[self.LEFT_BROW_OUTER, :2]
        else:
            inner = landmarks[self.RIGHT_BROW_INNER, :2]
            mid = landmarks[self.RIGHT_BROW_MID, :2]
            outer = landmarks[self.RIGHT_BROW_OUTER, :2]

        # Calculate expected mid point on line between inner and outer
        expected_mid = (inner + outer) / 2

        # Arch is how much actual mid is above expected
        # (Remember: smaller y = higher in image)
        arch = expected_mid[1] - mid[1]

        # Normalize
        brow_width = np.linalg.norm(outer - inner)
        if brow_width < 1e-6:
            return 0.0

        return arch / brow_width

    def calibrate(self, landmarks: np.ndarray):
        """
        Calibrate tracker with neutral expression.

        Args:
            landmarks: Neutral expression landmarks
        """
        self._neutral_left_height = self._calculate_brow_height(landmarks, "left")
        self._neutral_right_height = self._calculate_brow_height(landmarks, "right")
        self._neutral_inner_distance = self._calculate_squeeze(landmarks)
        self._calibrated = True

    def reset(self):
        """Reset tracker state."""
        self._left_buffer.clear()
        self._right_buffer.clear()
        self._squeeze_buffer.clear()

    @property
    def state(self) -> EyebrowState:
        """Get current eyebrow state."""
        return self._state

    def get_expression_hints(self) -> dict:
        """
        Get expression hints based on eyebrow state.

        Returns:
            Dictionary with expression probabilities
        """
        hints = {
            "surprise": 0.0,
            "anger": 0.0,
            "concern": 0.0,
            "skeptical": 0.0,
        }

        avg_raise = self._state.average_raise

        # Surprise: both eyebrows raised
        if avg_raise > 0.3:
            hints["surprise"] = min(avg_raise, 1.0)

        # Anger: brows furrowed (down) and squeezed
        if avg_raise < -0.2 and self._state.squeeze > 0.3:
            hints["anger"] = min((-avg_raise + self._state.squeeze) / 2, 1.0)

        # Concern: inner brows up
        if avg_raise > 0.1 and self._state.squeeze > 0.2:
            hints["concern"] = min((avg_raise + self._state.squeeze) / 2, 1.0)

        # Skeptical: asymmetric raise
        if self._state.asymmetry > 0.3:
            hints["skeptical"] = min(self._state.asymmetry, 1.0)

        return hints
