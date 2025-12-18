"""
Eye tracking with blink detection, gaze estimation, and wink detection.

Uses MediaPipe face mesh landmarks to track eye state with temporal
awareness for smooth and accurate tracking.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple
import numpy as np

from facesync.skeleton.facial_skeleton import LandmarkIndices


@dataclass
class EyeState:
    """
    Complete eye state for a single eye.

    Attributes:
        openness: Eye opening amount (0.0 = closed, 1.0 = fully open)
        gaze: (x, y) gaze direction vector (-1 to 1 range)
        ear: Eye Aspect Ratio for blink detection
        is_blinking: True if currently in a blink
        blink_progress: Progress through blink (0 = start, 1 = end)
    """
    openness: float = 1.0
    gaze: Tuple[float, float] = (0.0, 0.0)
    ear: float = 0.25
    is_blinking: bool = False
    blink_progress: float = 0.0


@dataclass
class BlinkEvent:
    """
    A detected blink event.

    Attributes:
        eye: "left", "right", or "both"
        start_frame: Frame number where blink started
        end_frame: Frame number where blink ended (or current frame if ongoing)
        peak_frame: Frame with minimum EAR
        is_wink: True if this was a deliberate wink (asymmetric)
    """
    eye: str
    start_frame: int
    end_frame: int = -1
    peak_frame: int = -1
    is_wink: bool = False

    @property
    def is_complete(self) -> bool:
        """Check if blink is complete."""
        return self.end_frame >= 0

    @property
    def duration_frames(self) -> int:
        """Blink duration in frames."""
        if self.end_frame < 0:
            return 0
        return self.end_frame - self.start_frame


class EyeTracker:
    """
    Track eye state with temporal awareness for smooth blink/wink detection.

    Uses Eye Aspect Ratio (EAR) for blink detection with temporal
    filtering to distinguish intentional winks from natural blinks.

    Attributes:
        blink_threshold: EAR threshold below which eye is considered closed
        wink_asymmetry_threshold: EAR difference threshold for wink detection
        temporal_buffer_size: Number of frames for temporal smoothing
    """

    # MediaPipe landmark indices for eyes
    LEFT_EYE_INDICES = LandmarkIndices.LEFT_EYE
    RIGHT_EYE_INDICES = LandmarkIndices.RIGHT_EYE
    LEFT_IRIS_INDICES = LandmarkIndices.LEFT_IRIS
    RIGHT_IRIS_INDICES = LandmarkIndices.RIGHT_IRIS

    # Extended eye indices for more accurate tracking
    LEFT_EYE_UPPER = [246, 161, 160, 159, 158, 157, 173]
    LEFT_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
    RIGHT_EYE_UPPER = [466, 388, 387, 386, 385, 384, 398]
    RIGHT_EYE_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263]

    def __init__(
        self,
        blink_threshold: float = 0.21,
        wink_asymmetry_threshold: float = 0.15,
        temporal_buffer_size: int = 5,
    ):
        """
        Initialize eye tracker.

        Args:
            blink_threshold: EAR value below which eye is considered closed
            wink_asymmetry_threshold: EAR difference to detect intentional wink
            temporal_buffer_size: Frames to buffer for temporal analysis
        """
        self.blink_threshold = blink_threshold
        self.wink_asymmetry_threshold = wink_asymmetry_threshold
        self.temporal_buffer_size = temporal_buffer_size

        # Temporal buffers
        self._left_ear_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)
        self._right_ear_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)

        # State tracking
        self._left_state = EyeState()
        self._right_state = EyeState()
        self._current_blink: Optional[BlinkEvent] = None
        self._blink_history: list = []

        # Calibration
        self._neutral_left_ear: float = 0.25
        self._neutral_right_ear: float = 0.25
        self._calibrated = False

    def process(
        self,
        landmarks: np.ndarray,
        frame_number: int = 0,
    ) -> Tuple[EyeState, EyeState, str, bool, Optional[str]]:
        """
        Process landmarks and extract eye tracking data.

        Args:
            landmarks: MediaPipe face mesh landmarks (468+ points)
            frame_number: Current frame number for temporal tracking

        Returns:
            Tuple of:
            - left_eye_state: EyeState for left eye
            - right_eye_state: EyeState for right eye
            - blink_state: "open", "closing", "closed", or "opening"
            - is_winking: True if asymmetric wink detected
            - wink_eye: "left" or "right" if winking, None otherwise
        """
        # Calculate EAR for both eyes
        left_ear = self.calculate_ear(landmarks, "left")
        right_ear = self.calculate_ear(landmarks, "right")

        # Add to temporal buffers
        self._left_ear_buffer.append(left_ear)
        self._right_ear_buffer.append(right_ear)

        # Calculate smoothed EAR
        smooth_left_ear = np.mean(self._left_ear_buffer)
        smooth_right_ear = np.mean(self._right_ear_buffer)

        # Detect wink
        is_winking, wink_eye = self.detect_wink(smooth_left_ear, smooth_right_ear)

        # Calculate openness (normalized by neutral)
        if self._calibrated:
            left_openness = smooth_left_ear / self._neutral_left_ear
            right_openness = smooth_right_ear / self._neutral_right_ear
        else:
            # Use typical neutral EAR
            left_openness = smooth_left_ear / 0.25
            right_openness = smooth_right_ear / 0.25

        left_openness = np.clip(left_openness, 0.0, 1.0)
        right_openness = np.clip(right_openness, 0.0, 1.0)

        # Estimate gaze direction
        left_gaze = self.estimate_gaze(landmarks, "left")
        right_gaze = self.estimate_gaze(landmarks, "right")

        # Determine blink state
        blink_state = self._determine_blink_state(
            smooth_left_ear, smooth_right_ear, frame_number
        )

        # Update states
        self._left_state = EyeState(
            openness=left_openness,
            gaze=left_gaze,
            ear=smooth_left_ear,
            is_blinking=(blink_state in ["closing", "closed"]) and not is_winking,
            blink_progress=0.0,
        )

        self._right_state = EyeState(
            openness=right_openness,
            gaze=right_gaze,
            ear=smooth_right_ear,
            is_blinking=(blink_state in ["closing", "closed"]) and not is_winking,
            blink_progress=0.0,
        )

        return (
            self._left_state,
            self._right_state,
            blink_state,
            is_winking,
            wink_eye,
        )

    def calculate_ear(
        self,
        landmarks: np.ndarray,
        eye: str,
    ) -> float:
        """
        Calculate Eye Aspect Ratio (EAR).

        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

        Where p1-p6 are the 6 eye landmarks in order:
        p1: outer corner, p2-p3: upper lid, p4: inner corner, p5-p6: lower lid

        Args:
            landmarks: Face mesh landmarks
            eye: "left" or "right"

        Returns:
            Eye Aspect Ratio (typically 0.2-0.3 for open eyes)
        """
        if eye == "left":
            indices = self.LEFT_EYE_INDICES
        else:
            indices = self.RIGHT_EYE_INDICES

        # Get the 6 key eye points
        eye_points = landmarks[indices, :2]

        # Vertical distances (upper to lower lid)
        v1 = np.linalg.norm(eye_points[1] - eye_points[5])
        v2 = np.linalg.norm(eye_points[2] - eye_points[4])

        # Horizontal distance (outer to inner corner)
        h = np.linalg.norm(eye_points[0] - eye_points[3])

        if h < 1e-6:
            return 0.0

        ear = (v1 + v2) / (2.0 * h)
        return float(ear)

    def detect_wink(
        self,
        left_ear: float,
        right_ear: float,
    ) -> Tuple[bool, Optional[str]]:
        """
        Detect intentional wink vs natural blink.

        A wink is detected when one eye is significantly more closed
        than the other, beyond natural asymmetry.

        Args:
            left_ear: Left eye EAR
            right_ear: Right eye EAR

        Returns:
            Tuple of (is_winking, winking_eye)
        """
        asymmetry = abs(left_ear - right_ear)

        # Check if asymmetry exceeds threshold
        if asymmetry > self.wink_asymmetry_threshold:
            # One eye must be below blink threshold
            if left_ear < self.blink_threshold and right_ear >= self.blink_threshold * 0.8:
                return True, "left"
            elif right_ear < self.blink_threshold and left_ear >= self.blink_threshold * 0.8:
                return True, "right"

        return False, None

    def estimate_gaze(
        self,
        landmarks: np.ndarray,
        eye: str,
    ) -> Tuple[float, float]:
        """
        Estimate gaze direction from iris position.

        Uses iris center position relative to eye bounds to
        estimate where the eye is looking.

        Args:
            landmarks: Face mesh landmarks (must include iris landmarks 468+)
            eye: "left" or "right"

        Returns:
            (gaze_x, gaze_y) where -1 to 1 indicates direction
        """
        # Check if iris landmarks are available
        if landmarks.shape[0] < 478:
            return (0.0, 0.0)

        if eye == "left":
            iris_indices = self.LEFT_IRIS_INDICES
            eye_indices = self.LEFT_EYE_INDICES
        else:
            iris_indices = self.RIGHT_IRIS_INDICES
            eye_indices = self.RIGHT_EYE_INDICES

        iris_points = landmarks[iris_indices, :2]
        eye_points = landmarks[eye_indices, :2]

        # Get centers
        iris_center = np.mean(iris_points, axis=0)
        eye_center = np.mean(eye_points, axis=0)

        # Get eye dimensions
        eye_width = np.linalg.norm(eye_points[0] - eye_points[3])
        eye_height = (
            np.linalg.norm(eye_points[1] - eye_points[5]) +
            np.linalg.norm(eye_points[2] - eye_points[4])
        ) / 2

        if eye_width < 1e-6 or eye_height < 1e-6:
            return (0.0, 0.0)

        # Calculate normalized gaze direction
        gaze_x = (iris_center[0] - eye_center[0]) / (eye_width / 2)
        gaze_y = (iris_center[1] - eye_center[1]) / (eye_height / 2)

        # Clip to valid range
        gaze_x = float(np.clip(gaze_x, -1, 1))
        gaze_y = float(np.clip(gaze_y, -1, 1))

        return (gaze_x, gaze_y)

    def _determine_blink_state(
        self,
        left_ear: float,
        right_ear: float,
        frame_number: int,
    ) -> str:
        """
        Determine current blink state using temporal analysis.

        States:
        - "open": Eyes are open
        - "closing": Eyes are closing (EAR decreasing)
        - "closed": Eyes are closed
        - "opening": Eyes are opening (EAR increasing)
        """
        avg_ear = (left_ear + right_ear) / 2

        if len(self._left_ear_buffer) < 2:
            return "open" if avg_ear > self.blink_threshold else "closed"

        # Get trend
        prev_avg = (self._left_ear_buffer[-2] + self._right_ear_buffer[-2]) / 2
        ear_change = avg_ear - prev_avg

        if avg_ear > self.blink_threshold * 1.2:
            # Clearly open
            if self._current_blink is not None and not self._current_blink.is_complete:
                self._current_blink.end_frame = frame_number
                self._blink_history.append(self._current_blink)
                self._current_blink = None
            return "open"
        elif avg_ear < self.blink_threshold:
            # Eyes closed
            if self._current_blink is None:
                self._current_blink = BlinkEvent(
                    eye="both",
                    start_frame=frame_number,
                )
            return "closed"
        elif ear_change < -0.02:
            # EAR decreasing
            if self._current_blink is None:
                self._current_blink = BlinkEvent(
                    eye="both",
                    start_frame=frame_number,
                )
            return "closing"
        elif ear_change > 0.02:
            # EAR increasing
            return "opening"
        else:
            # Stable - use threshold
            return "open" if avg_ear > self.blink_threshold else "closed"

    def calibrate(self, landmarks: np.ndarray):
        """
        Calibrate tracker with neutral expression landmarks.

        Should be called with eyes fully open in neutral position.

        Args:
            landmarks: Neutral expression landmarks
        """
        self._neutral_left_ear = self.calculate_ear(landmarks, "left")
        self._neutral_right_ear = self.calculate_ear(landmarks, "right")
        self._calibrated = True

    def reset(self):
        """Reset tracker state."""
        self._left_ear_buffer.clear()
        self._right_ear_buffer.clear()
        self._current_blink = None
        self._blink_history.clear()

    @property
    def left_state(self) -> EyeState:
        """Get current left eye state."""
        return self._left_state

    @property
    def right_state(self) -> EyeState:
        """Get current right eye state."""
        return self._right_state

    @property
    def blink_count(self) -> int:
        """Get number of completed blinks."""
        return len(self._blink_history)
