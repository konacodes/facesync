"""
Facial muscle tracking for cheeks, jaw, nose, and squint movements.

Tracks subtle facial muscle movements for expressive animation.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict
import numpy as np

from facesync.skeleton.facial_skeleton import LandmarkIndices


@dataclass
class MuscleState:
    """
    Complete facial muscle state.

    Attributes:
        left_cheek_puff: Left cheek inflation (0 to 1)
        right_cheek_puff: Right cheek inflation (0 to 1)
        nose_wrinkle: Nose wrinkle/sneer intensity (0 to 1)
        left_squint: Left eye squint (0 to 1)
        right_squint: Right eye squint (0 to 1)
        jaw_clench: Jaw clenching intensity (0 to 1)
        dimple_left: Left dimple depth (0 to 1)
        dimple_right: Right dimple depth (0 to 1)
    """
    left_cheek_puff: float = 0.0
    right_cheek_puff: float = 0.0
    nose_wrinkle: float = 0.0
    left_squint: float = 0.0
    right_squint: float = 0.0
    jaw_clench: float = 0.0
    dimple_left: float = 0.0
    dimple_right: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "left_cheek_puff": self.left_cheek_puff,
            "right_cheek_puff": self.right_cheek_puff,
            "nose_wrinkle": self.nose_wrinkle,
            "left_squint": self.left_squint,
            "right_squint": self.right_squint,
            "jaw_clench": self.jaw_clench,
            "dimple_left": self.dimple_left,
            "dimple_right": self.dimple_right,
        }


class MuscleTracker:
    """
    Track facial muscle movements for detailed animation.

    Detects:
    - Cheek puff (inflated cheeks)
    - Nose wrinkle/sneer
    - Eye squint
    - Jaw tension
    - Dimples (from smiling)
    """

    # Landmark indices for muscle tracking
    LEFT_CHEEK = LandmarkIndices.LEFT_CHEEK
    RIGHT_CHEEK = LandmarkIndices.RIGHT_CHEEK

    # Nose landmarks
    NOSE_TIP = 4
    NOSE_LEFT = 129
    NOSE_RIGHT = 358
    NOSE_WRINKLE_LEFT = 49
    NOSE_WRINKLE_RIGHT = 279

    # Squint landmarks (lower eyelid)
    LEFT_LOWER_LID = [145, 153, 154]
    RIGHT_LOWER_LID = [374, 380, 381]

    # Cheek bone landmarks
    LEFT_CHEEKBONE = [123, 147, 187]
    RIGHT_CHEEKBONE = [352, 376, 411]

    # Jaw/chin
    JAW_LEFT = 172
    JAW_RIGHT = 397
    CHIN = 152

    def __init__(
        self,
        temporal_buffer_size: int = 5,
        sensitivity: float = 1.0,
    ):
        """
        Initialize muscle tracker.

        Args:
            temporal_buffer_size: Frames to buffer for smoothing
            sensitivity: Detection sensitivity multiplier
        """
        self.temporal_buffer_size = temporal_buffer_size
        self.sensitivity = sensitivity

        # Temporal buffers
        self._cheek_buffer: Deque[Dict[str, float]] = deque(maxlen=temporal_buffer_size)

        # Calibration
        self._neutral_cheek_distance: float = 0.0
        self._neutral_nose_position: float = 0.0
        self._calibrated = False

        # Current state
        self._state = MuscleState()

    def process(self, landmarks: np.ndarray) -> MuscleState:
        """
        Process landmarks and extract muscle tracking data.

        Args:
            landmarks: MediaPipe face mesh landmarks

        Returns:
            MuscleState with current muscle positions
        """
        # Calculate all muscle values
        cheek_puff = self._calculate_cheek_puff(landmarks)
        nose_wrinkle = self._calculate_nose_wrinkle(landmarks)
        squint = self._calculate_squint(landmarks)
        jaw_clench = self._calculate_jaw_clench(landmarks)
        dimples = self._calculate_dimples(landmarks)

        # Add to buffer for smoothing
        self._cheek_buffer.append({
            "left_cheek_puff": cheek_puff["left"],
            "right_cheek_puff": cheek_puff["right"],
            "nose_wrinkle": nose_wrinkle,
            "left_squint": squint["left"],
            "right_squint": squint["right"],
            "jaw_clench": jaw_clench,
            "dimple_left": dimples["left"],
            "dimple_right": dimples["right"],
        })

        # Average values
        avg_values = self._average_buffer()

        self._state = MuscleState(
            left_cheek_puff=avg_values["left_cheek_puff"],
            right_cheek_puff=avg_values["right_cheek_puff"],
            nose_wrinkle=avg_values["nose_wrinkle"],
            left_squint=avg_values["left_squint"],
            right_squint=avg_values["right_squint"],
            jaw_clench=avg_values["jaw_clench"],
            dimple_left=avg_values["dimple_left"],
            dimple_right=avg_values["dimple_right"],
        )

        return self._state

    def _calculate_cheek_puff(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Calculate cheek puff from cheek landmark positions.

        Cheek puff is detected when cheek landmarks move outward
        relative to the nose.
        """
        nose = landmarks[self.NOSE_TIP, :2]

        # Get cheek center positions
        left_cheek = np.mean(landmarks[self.LEFT_CHEEK, :2], axis=0)
        right_cheek = np.mean(landmarks[self.RIGHT_CHEEK, :2], axis=0)

        # Distance from nose to cheeks
        left_dist = np.linalg.norm(left_cheek - nose)
        right_dist = np.linalg.norm(right_cheek - nose)

        # Normalize by face width
        face_width = np.linalg.norm(landmarks[234, :2] - landmarks[454, :2])

        if face_width < 1e-6:
            return {"left": 0.0, "right": 0.0}

        left_normalized = left_dist / face_width
        right_normalized = right_dist / face_width

        # Compare to neutral (typically around 0.25-0.3)
        if self._calibrated:
            neutral = self._neutral_cheek_distance
        else:
            neutral = 0.27

        # Puff increases distance
        left_puff = (left_normalized - neutral) * self.sensitivity * 10
        right_puff = (right_normalized - neutral) * self.sensitivity * 10

        return {
            "left": float(np.clip(left_puff, 0, 1)),
            "right": float(np.clip(right_puff, 0, 1)),
        }

    def _calculate_nose_wrinkle(self, landmarks: np.ndarray) -> float:
        """
        Calculate nose wrinkle/sneer intensity.

        Detected when the sides of the nose rise up (landmark y decreases).
        """
        nose_tip = landmarks[self.NOSE_TIP]

        # Get nose wrinkle area (sides of nose near nostrils)
        left_nostril = landmarks[self.NOSE_LEFT, 1]
        right_nostril = landmarks[self.NOSE_RIGHT, 1]

        # Average nostril position
        nostril_avg_y = (left_nostril + right_nostril) / 2

        # Wrinkle raises nostrils relative to tip
        # (Remember: smaller y = higher in image)
        wrinkle = nose_tip[1] - nostril_avg_y

        # Normalize by face height
        face_height = landmarks[152, 1] - landmarks[10, 1]

        if face_height < 1e-6:
            return 0.0

        wrinkle_normalized = wrinkle / face_height * self.sensitivity * 20

        return float(np.clip(wrinkle_normalized, 0, 1))

    def _calculate_squint(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Calculate eye squint intensity.

        Squint is when lower eyelid rises and upper lid lowers
        while eye remains partially open.
        """
        # Left eye squint - lower lid rises
        left_lower = np.mean(landmarks[self.LEFT_LOWER_LID, 1])
        left_upper = landmarks[159, 1]  # Upper lid center

        # Right eye squint
        right_lower = np.mean(landmarks[self.RIGHT_LOWER_LID, 1])
        right_upper = landmarks[386, 1]

        # Eye opening
        left_opening = left_lower - left_upper
        right_opening = right_lower - right_upper

        # Face height for normalization
        face_height = landmarks[152, 1] - landmarks[10, 1]

        if face_height < 1e-6:
            return {"left": 0.0, "right": 0.0}

        # Typical eye opening is about 0.02-0.03 of face height
        typical_opening = face_height * 0.025

        # Squint reduces opening
        left_squint = 1 - (left_opening / typical_opening)
        right_squint = 1 - (right_opening / typical_opening)

        # Clip - we want to detect partial squint, not full closure (blink)
        left_squint = np.clip(left_squint * self.sensitivity, 0, 0.8)
        right_squint = np.clip(right_squint * self.sensitivity, 0, 0.8)

        return {
            "left": float(left_squint),
            "right": float(right_squint),
        }

    def _calculate_jaw_clench(self, landmarks: np.ndarray) -> float:
        """
        Calculate jaw clenching/tension.

        Detected by jaw width increase and chin position.
        """
        # Jaw width
        left_jaw = landmarks[self.JAW_LEFT, :2]
        right_jaw = landmarks[self.JAW_RIGHT, :2]
        jaw_width = np.linalg.norm(right_jaw - left_jaw)

        # Face width for normalization
        face_width = np.linalg.norm(landmarks[234, :2] - landmarks[454, :2])

        if face_width < 1e-6:
            return 0.0

        # Clenching widens jaw slightly and raises chin
        jaw_ratio = jaw_width / face_width

        # Typical ratio is around 0.6-0.7
        clench = (jaw_ratio - 0.65) * self.sensitivity * 10

        return float(np.clip(clench, 0, 1))

    def _calculate_dimples(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Calculate dimple intensity from smile.

        Dimples appear when mouth corners pull back and up.
        """
        # Mouth corners
        left_corner = landmarks[61, :2]
        right_corner = landmarks[291, :2]

        # Cheekbone reference
        left_cheekbone = np.mean(landmarks[self.LEFT_CHEEKBONE, :2], axis=0)
        right_cheekbone = np.mean(landmarks[self.RIGHT_CHEEKBONE, :2], axis=0)

        # Distance from corner to cheekbone
        # Dimple forms when corner moves up and back toward cheekbone
        left_dist = np.linalg.norm(left_corner - left_cheekbone)
        right_dist = np.linalg.norm(right_corner - right_cheekbone)

        # Face width for normalization
        face_width = np.linalg.norm(landmarks[234, :2] - landmarks[454, :2])

        if face_width < 1e-6:
            return {"left": 0.0, "right": 0.0}

        # Closer distance = more dimple
        # Typical distance is around 0.1-0.15 of face width
        typical_dist = face_width * 0.12

        left_dimple = (typical_dist - left_dist) / typical_dist * self.sensitivity
        right_dimple = (typical_dist - right_dist) / typical_dist * self.sensitivity

        return {
            "left": float(np.clip(left_dimple, 0, 1)),
            "right": float(np.clip(right_dimple, 0, 1)),
        }

    def _average_buffer(self) -> Dict[str, float]:
        """Average all values in buffer."""
        if not self._cheek_buffer:
            return {k: 0.0 for k in [
                "left_cheek_puff", "right_cheek_puff", "nose_wrinkle",
                "left_squint", "right_squint", "jaw_clench",
                "dimple_left", "dimple_right"
            ]}

        result = {}
        for key in self._cheek_buffer[0].keys():
            values = [d[key] for d in self._cheek_buffer]
            result[key] = float(np.mean(values))

        return result

    def calibrate(self, landmarks: np.ndarray):
        """Calibrate with neutral expression."""
        nose = landmarks[self.NOSE_TIP, :2]
        left_cheek = np.mean(landmarks[self.LEFT_CHEEK, :2], axis=0)
        face_width = np.linalg.norm(landmarks[234, :2] - landmarks[454, :2])

        if face_width > 0:
            self._neutral_cheek_distance = np.linalg.norm(left_cheek - nose) / face_width

        self._neutral_nose_position = landmarks[self.NOSE_TIP, 1]
        self._calibrated = True

    def reset(self):
        """Reset tracker state."""
        self._cheek_buffer.clear()

    @property
    def state(self) -> MuscleState:
        """Get current muscle state."""
        return self._state
