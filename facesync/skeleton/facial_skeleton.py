"""
Unified facial skeleton data structure.

This module defines the FacialSkeleton dataclass that represents all tracked
facial data for a single frame, including landmarks, expressions, eye tracking,
lip sync, and head pose.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import json


@dataclass
class FacialSkeleton:
    """
    Complete facial tracking data for a single frame.

    This is the unified data structure that flows through the entire pipeline,
    from extraction to rendering.

    Attributes:
        frame_number: Zero-indexed frame number in the video
        timestamp_ms: Timestamp in milliseconds from video start
        landmarks_normalized: MediaPipe 468-point mesh, normalized 0-1, shape (468, 3)
        landmarks_pixel: Landmark positions in pixel coordinates, shape (468, 2)

    Eye tracking attributes:
        left_eye_openness: 0.0 (closed) to 1.0 (fully open)
        right_eye_openness: 0.0 (closed) to 1.0 (fully open)
        left_eye_gaze: (x, y) direction vector for left eye gaze
        right_eye_gaze: (x, y) direction vector for right eye gaze
        blink_state: Current blink phase ("open", "closing", "closed", "opening")
        is_winking: True if asymmetric intentional wink detected
        wink_eye: "left" or "right" if winking, None otherwise

    Eyebrow tracking attributes:
        left_eyebrow_raise: -1.0 (furrowed) to 1.0 (raised)
        right_eyebrow_raise: -1.0 (furrowed) to 1.0 (raised)
        eyebrow_squeeze: 0.0 to 1.0 (inner corners together)

    Mouth/Lip tracking attributes:
        mouth_open: Vertical mouth opening 0.0 to 1.0
        mouth_wide: Horizontal mouth width (smile width)
        mouth_pucker: Lip pucker/roundness 0.0 to 1.0
        jaw_open: Jaw opening amount 0.0 to 1.0
        current_viseme: Current phoneme shape ("AA", "EE", "OH", etc.)
        lip_sync_weights: Blendshape weights for viseme blending

    Muscle movement attributes:
        left_cheek_puff: Left cheek inflation 0.0 to 1.0
        right_cheek_puff: Right cheek inflation 0.0 to 1.0
        nose_wrinkle: Nose wrinkle intensity 0.0 to 1.0
        left_squint: Left eye squint 0.0 to 1.0
        right_squint: Right eye squint 0.0 to 1.0

    Head pose attributes:
        head_rotation: (pitch, yaw, roll) in degrees
        head_position: (x, y, z) translation

    Confidence scores:
        detection_confidence: Face detection confidence 0.0 to 1.0
        landmark_confidence: Landmark tracking confidence 0.0 to 1.0
    """

    # Frame identification
    frame_number: int
    timestamp_ms: float

    # Raw landmarks
    landmarks_normalized: np.ndarray = field(default_factory=lambda: np.zeros((468, 3)))
    landmarks_pixel: np.ndarray = field(default_factory=lambda: np.zeros((468, 2)))

    # Eye tracking
    left_eye_openness: float = 1.0
    right_eye_openness: float = 1.0
    left_eye_gaze: Tuple[float, float] = (0.0, 0.0)
    right_eye_gaze: Tuple[float, float] = (0.0, 0.0)
    blink_state: str = "open"
    is_winking: bool = False
    wink_eye: Optional[str] = None

    # Eyebrow tracking
    left_eyebrow_raise: float = 0.0
    right_eyebrow_raise: float = 0.0
    eyebrow_squeeze: float = 0.0

    # Mouth/Lip tracking
    mouth_open: float = 0.0
    mouth_wide: float = 0.0
    mouth_pucker: float = 0.0
    jaw_open: float = 0.0
    current_viseme: str = "REST"
    lip_sync_weights: Dict[str, float] = field(default_factory=lambda: {"REST": 1.0})

    # Muscle movements
    left_cheek_puff: float = 0.0
    right_cheek_puff: float = 0.0
    nose_wrinkle: float = 0.0
    left_squint: float = 0.0
    right_squint: float = 0.0

    # Head pose
    head_rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # pitch, yaw, roll
    head_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # x, y, z

    # Confidence scores
    detection_confidence: float = 0.0
    landmark_confidence: float = 0.0

    def to_dict(self) -> Dict:
        """Convert skeleton to dictionary for JSON serialization."""
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": self.timestamp_ms,
            "landmarks_normalized": self.landmarks_normalized.tolist(),
            "landmarks_pixel": self.landmarks_pixel.tolist(),
            "left_eye_openness": self.left_eye_openness,
            "right_eye_openness": self.right_eye_openness,
            "left_eye_gaze": list(self.left_eye_gaze),
            "right_eye_gaze": list(self.right_eye_gaze),
            "blink_state": self.blink_state,
            "is_winking": self.is_winking,
            "wink_eye": self.wink_eye,
            "left_eyebrow_raise": self.left_eyebrow_raise,
            "right_eyebrow_raise": self.right_eyebrow_raise,
            "eyebrow_squeeze": self.eyebrow_squeeze,
            "mouth_open": self.mouth_open,
            "mouth_wide": self.mouth_wide,
            "mouth_pucker": self.mouth_pucker,
            "jaw_open": self.jaw_open,
            "current_viseme": self.current_viseme,
            "lip_sync_weights": self.lip_sync_weights,
            "left_cheek_puff": self.left_cheek_puff,
            "right_cheek_puff": self.right_cheek_puff,
            "nose_wrinkle": self.nose_wrinkle,
            "left_squint": self.left_squint,
            "right_squint": self.right_squint,
            "head_rotation": list(self.head_rotation),
            "head_position": list(self.head_position),
            "detection_confidence": self.detection_confidence,
            "landmark_confidence": self.landmark_confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "FacialSkeleton":
        """Create skeleton from dictionary (JSON deserialization)."""
        return cls(
            frame_number=data["frame_number"],
            timestamp_ms=data["timestamp_ms"],
            landmarks_normalized=np.array(data["landmarks_normalized"]),
            landmarks_pixel=np.array(data["landmarks_pixel"]),
            left_eye_openness=data.get("left_eye_openness", 1.0),
            right_eye_openness=data.get("right_eye_openness", 1.0),
            left_eye_gaze=tuple(data.get("left_eye_gaze", (0.0, 0.0))),
            right_eye_gaze=tuple(data.get("right_eye_gaze", (0.0, 0.0))),
            blink_state=data.get("blink_state", "open"),
            is_winking=data.get("is_winking", False),
            wink_eye=data.get("wink_eye"),
            left_eyebrow_raise=data.get("left_eyebrow_raise", 0.0),
            right_eyebrow_raise=data.get("right_eyebrow_raise", 0.0),
            eyebrow_squeeze=data.get("eyebrow_squeeze", 0.0),
            mouth_open=data.get("mouth_open", 0.0),
            mouth_wide=data.get("mouth_wide", 0.0),
            mouth_pucker=data.get("mouth_pucker", 0.0),
            jaw_open=data.get("jaw_open", 0.0),
            current_viseme=data.get("current_viseme", "REST"),
            lip_sync_weights=data.get("lip_sync_weights", {"REST": 1.0}),
            left_cheek_puff=data.get("left_cheek_puff", 0.0),
            right_cheek_puff=data.get("right_cheek_puff", 0.0),
            nose_wrinkle=data.get("nose_wrinkle", 0.0),
            left_squint=data.get("left_squint", 0.0),
            right_squint=data.get("right_squint", 0.0),
            head_rotation=tuple(data.get("head_rotation", (0.0, 0.0, 0.0))),
            head_position=tuple(data.get("head_position", (0.0, 0.0, 0.0))),
            detection_confidence=data.get("detection_confidence", 0.0),
            landmark_confidence=data.get("landmark_confidence", 0.0),
        )

    def interpolate(self, other: "FacialSkeleton", t: float) -> "FacialSkeleton":
        """
        Linear interpolation between this skeleton and another.

        Args:
            other: Target skeleton to interpolate towards
            t: Interpolation factor, 0.0 = self, 1.0 = other

        Returns:
            New FacialSkeleton with interpolated values
        """
        def lerp(a, b, t):
            return a + (b - a) * t

        def lerp_tuple(a, b, t):
            return tuple(lerp(av, bv, t) for av, bv in zip(a, b))

        # Interpolate landmark arrays
        landmarks_norm = lerp(self.landmarks_normalized, other.landmarks_normalized, t)
        landmarks_px = lerp(self.landmarks_pixel, other.landmarks_pixel, t)

        # Interpolate lip sync weights
        all_visemes = set(self.lip_sync_weights.keys()) | set(other.lip_sync_weights.keys())
        interpolated_weights = {}
        for viseme in all_visemes:
            w1 = self.lip_sync_weights.get(viseme, 0.0)
            w2 = other.lip_sync_weights.get(viseme, 0.0)
            interpolated_weights[viseme] = lerp(w1, w2, t)

        # Determine categorical values based on which is closer
        blink_state = self.blink_state if t < 0.5 else other.blink_state
        is_winking = self.is_winking if t < 0.5 else other.is_winking
        wink_eye = self.wink_eye if t < 0.5 else other.wink_eye
        current_viseme = self.current_viseme if t < 0.5 else other.current_viseme

        return FacialSkeleton(
            frame_number=int(lerp(self.frame_number, other.frame_number, t)),
            timestamp_ms=lerp(self.timestamp_ms, other.timestamp_ms, t),
            landmarks_normalized=landmarks_norm,
            landmarks_pixel=landmarks_px,
            left_eye_openness=lerp(self.left_eye_openness, other.left_eye_openness, t),
            right_eye_openness=lerp(self.right_eye_openness, other.right_eye_openness, t),
            left_eye_gaze=lerp_tuple(self.left_eye_gaze, other.left_eye_gaze, t),
            right_eye_gaze=lerp_tuple(self.right_eye_gaze, other.right_eye_gaze, t),
            blink_state=blink_state,
            is_winking=is_winking,
            wink_eye=wink_eye,
            left_eyebrow_raise=lerp(self.left_eyebrow_raise, other.left_eyebrow_raise, t),
            right_eyebrow_raise=lerp(self.right_eyebrow_raise, other.right_eyebrow_raise, t),
            eyebrow_squeeze=lerp(self.eyebrow_squeeze, other.eyebrow_squeeze, t),
            mouth_open=lerp(self.mouth_open, other.mouth_open, t),
            mouth_wide=lerp(self.mouth_wide, other.mouth_wide, t),
            mouth_pucker=lerp(self.mouth_pucker, other.mouth_pucker, t),
            jaw_open=lerp(self.jaw_open, other.jaw_open, t),
            current_viseme=current_viseme,
            lip_sync_weights=interpolated_weights,
            left_cheek_puff=lerp(self.left_cheek_puff, other.left_cheek_puff, t),
            right_cheek_puff=lerp(self.right_cheek_puff, other.right_cheek_puff, t),
            nose_wrinkle=lerp(self.nose_wrinkle, other.nose_wrinkle, t),
            left_squint=lerp(self.left_squint, other.left_squint, t),
            right_squint=lerp(self.right_squint, other.right_squint, t),
            head_rotation=lerp_tuple(self.head_rotation, other.head_rotation, t),
            head_position=lerp_tuple(self.head_position, other.head_position, t),
            detection_confidence=lerp(self.detection_confidence, other.detection_confidence, t),
            landmark_confidence=lerp(self.landmark_confidence, other.landmark_confidence, t),
        )

    def copy(self) -> "FacialSkeleton":
        """Create a deep copy of this skeleton."""
        return FacialSkeleton(
            frame_number=self.frame_number,
            timestamp_ms=self.timestamp_ms,
            landmarks_normalized=self.landmarks_normalized.copy(),
            landmarks_pixel=self.landmarks_pixel.copy(),
            left_eye_openness=self.left_eye_openness,
            right_eye_openness=self.right_eye_openness,
            left_eye_gaze=self.left_eye_gaze,
            right_eye_gaze=self.right_eye_gaze,
            blink_state=self.blink_state,
            is_winking=self.is_winking,
            wink_eye=self.wink_eye,
            left_eyebrow_raise=self.left_eyebrow_raise,
            right_eyebrow_raise=self.right_eyebrow_raise,
            eyebrow_squeeze=self.eyebrow_squeeze,
            mouth_open=self.mouth_open,
            mouth_wide=self.mouth_wide,
            mouth_pucker=self.mouth_pucker,
            jaw_open=self.jaw_open,
            current_viseme=self.current_viseme,
            lip_sync_weights=self.lip_sync_weights.copy(),
            left_cheek_puff=self.left_cheek_puff,
            right_cheek_puff=self.right_cheek_puff,
            nose_wrinkle=self.nose_wrinkle,
            left_squint=self.left_squint,
            right_squint=self.right_squint,
            head_rotation=self.head_rotation,
            head_position=self.head_position,
            detection_confidence=self.detection_confidence,
            landmark_confidence=self.landmark_confidence,
        )

    @property
    def is_valid(self) -> bool:
        """Check if this skeleton has valid detection data."""
        return self.detection_confidence > 0.5 and self.landmark_confidence > 0.5

    def get_landmark(self, index: int, normalized: bool = True) -> np.ndarray:
        """
        Get a specific landmark by index.

        Args:
            index: MediaPipe landmark index (0-467)
            normalized: If True, return normalized coordinates, else pixel

        Returns:
            Landmark coordinates as numpy array
        """
        if normalized:
            return self.landmarks_normalized[index]
        return self.landmarks_pixel[index]

    def get_landmarks(self, indices: List[int], normalized: bool = True) -> np.ndarray:
        """
        Get multiple landmarks by indices.

        Args:
            indices: List of MediaPipe landmark indices
            normalized: If True, return normalized coordinates, else pixel

        Returns:
            Array of landmark coordinates, shape (len(indices), 2 or 3)
        """
        if normalized:
            return self.landmarks_normalized[indices]
        return self.landmarks_pixel[indices]


# MediaPipe face mesh landmark indices for common features
class LandmarkIndices:
    """Constants for MediaPipe face mesh landmark indices."""

    # Lips - outer contour
    LIPS_OUTER_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    LIPS_OUTER_LOWER = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

    # Lips - inner contour
    LIPS_INNER_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
    LIPS_INNER_LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]

    # Left eye
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_EYE_UPPER = [246, 161, 160, 159, 158, 157, 173]
    LEFT_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
    LEFT_IRIS = [468, 469, 470, 471, 472]

    # Right eye
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_UPPER = [466, 388, 387, 386, 385, 384, 398]
    RIGHT_EYE_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263]
    RIGHT_IRIS = [473, 474, 475, 476, 477]

    # Eyebrows
    LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

    # Face contour
    FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

    # Nose
    NOSE_TIP = 4
    NOSE_BRIDGE = [6, 197, 195, 5]
    NOSE_BOTTOM = [2, 326, 97]

    # Chin
    CHIN = 152

    # Cheeks
    LEFT_CHEEK = [117, 118, 119, 100, 126, 142, 203]
    RIGHT_CHEEK = [346, 347, 348, 329, 355, 371, 423]

    # Forehead center
    FOREHEAD = 10
