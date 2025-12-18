"""
Lip tracking and viseme extraction for accurate lip sync.

Extracts lip shapes and maps to Preston Blair viseme set for
animation-quality lip synchronization.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional
import numpy as np

from facesync.skeleton.facial_skeleton import LandmarkIndices


@dataclass
class LipState:
    """
    Complete lip/mouth state.

    Attributes:
        mouth_open: Vertical mouth opening (0 to 1)
        mouth_wide: Horizontal mouth width (0 to 1)
        mouth_pucker: Lip pucker/roundness (0 to 1)
        upper_lip_raise: Upper lip raise amount
        lower_lip_drop: Lower lip drop amount
        jaw_open: Jaw opening amount (0 to 1)
        corner_left_raise: Left corner raise (smile)
        corner_right_raise: Right corner raise (smile)
        current_viseme: Current dominant viseme
        viseme_weights: Blended viseme weights
    """
    mouth_open: float = 0.0
    mouth_wide: float = 0.0
    mouth_pucker: float = 0.0
    upper_lip_raise: float = 0.0
    lower_lip_drop: float = 0.0
    jaw_open: float = 0.0
    corner_left_raise: float = 0.0
    corner_right_raise: float = 0.0
    current_viseme: str = "REST"
    viseme_weights: Dict[str, float] = None

    def __post_init__(self):
        if self.viseme_weights is None:
            self.viseme_weights = {"REST": 1.0}


class LipTracker:
    """
    Extract lip shapes and map to visemes for accurate lip sync.

    Viseme set (Preston Blair phoneme groups):
    - REST: Neutral closed mouth
    - AA: "father", "hot" - open mouth
    - EE: "see", "beat" - wide smile
    - IH: "sit", "bit" - slight smile
    - OH: "go", "boat" - rounded open
    - OO: "boot", "food" - small rounded
    - UH: "but", "cup" - relaxed open
    - AE: "cat", "bat" - wide open
    - MM: "mom", "map" - closed lips pressed
    - FF: "five", "fish" - bottom lip under teeth
    - TH: "think", "this" - tongue between teeth
    - LL: "love", "lily" - tongue up
    - CH: "church", "chin" - pursed forward
    """

    # MediaPipe lip landmark indices
    UPPER_LIP_OUTER = LandmarkIndices.LIPS_OUTER_UPPER
    LOWER_LIP_OUTER = LandmarkIndices.LIPS_OUTER_LOWER
    UPPER_LIP_INNER = LandmarkIndices.LIPS_INNER_UPPER
    LOWER_LIP_INNER = LandmarkIndices.LIPS_INNER_LOWER

    # Key lip points
    UPPER_LIP_CENTER = 0    # Top center of upper lip
    LOWER_LIP_CENTER = 17   # Bottom center of lower lip
    UPPER_LIP_BOTTOM = 13   # Bottom edge of upper lip (inside mouth)
    LOWER_LIP_TOP = 14      # Top edge of lower lip (inside mouth)
    LEFT_CORNER = 61        # Left mouth corner
    RIGHT_CORNER = 291      # Right mouth corner

    # Viseme definitions with feature thresholds
    VISEME_PROFILES = {
        "REST": {"open": (0, 0.05), "wide": (0.3, 0.5), "pucker": (0, 0.2)},
        "AA": {"open": (0.15, 1.0), "wide": (0.35, 0.6), "pucker": (0, 0.3)},
        "EE": {"open": (0.02, 0.15), "wide": (0.5, 1.0), "pucker": (0, 0.2)},
        "OH": {"open": (0.1, 0.4), "wide": (0.2, 0.4), "pucker": (0.1, 0.5)},
        "OO": {"open": (0.05, 0.2), "wide": (0, 0.3), "pucker": (0.4, 1.0)},
        "MM": {"open": (0, 0.02), "wide": (0, 0.35), "pucker": (0, 0.3)},
        "FF": {"open": (0.02, 0.1), "wide": (0.3, 0.5), "pucker": (0, 0.2)},
        "TH": {"open": (0.03, 0.12), "wide": (0.3, 0.5), "pucker": (0, 0.2)},
        "CH": {"open": (0.05, 0.15), "wide": (0.1, 0.35), "pucker": (0.3, 0.7)},
    }

    def __init__(
        self,
        temporal_buffer_size: int = 3,
        viseme_smoothing: float = 0.3,
    ):
        """
        Initialize lip tracker.

        Args:
            temporal_buffer_size: Frames to buffer for smoothing
            viseme_smoothing: Smoothing factor for viseme transitions
        """
        self.temporal_buffer_size = temporal_buffer_size
        self.viseme_smoothing = viseme_smoothing

        # Temporal buffers
        self._feature_buffer: Deque[Dict[str, float]] = deque(maxlen=temporal_buffer_size)
        self._viseme_buffer: Deque[str] = deque(maxlen=temporal_buffer_size)

        # Calibration
        self._neutral_mouth_width: float = 0.0
        self._neutral_lip_distance: float = 0.0
        self._calibrated = False

        # Current state
        self._state = LipState()
        self._previous_weights: Dict[str, float] = {"REST": 1.0}

    def process(
        self,
        landmarks: np.ndarray,
        audio_phoneme: Optional[str] = None,
    ) -> LipState:
        """
        Process landmarks and extract lip tracking data.

        Args:
            landmarks: MediaPipe face mesh landmarks
            audio_phoneme: Optional phoneme from audio for disambiguation

        Returns:
            LipState with current lip/mouth state
        """
        # Extract lip features
        features = self.extract_lip_features(landmarks)

        # Add to buffer
        self._feature_buffer.append(features)

        # Average features for stability
        avg_features = self._average_features()

        # Classify viseme
        current_viseme = self.classify_viseme(avg_features, audio_phoneme)
        self._viseme_buffer.append(current_viseme)

        # Generate smooth viseme weights
        viseme_weights = self.generate_viseme_weights(avg_features)

        # Smooth weights with previous frame
        smoothed_weights = self._smooth_weights(viseme_weights)
        self._previous_weights = smoothed_weights

        # Calculate corner raises
        face_center_y = (landmarks[0, 1] + landmarks[17, 1]) / 2
        left_corner_y = landmarks[self.LEFT_CORNER, 1]
        right_corner_y = landmarks[self.RIGHT_CORNER, 1]

        # Corners up = smile (smaller y value)
        face_height = landmarks[152, 1] - landmarks[10, 1]
        corner_left_raise = (face_center_y - left_corner_y) / face_height * 5
        corner_right_raise = (face_center_y - right_corner_y) / face_height * 5

        self._state = LipState(
            mouth_open=avg_features["mouth_open"],
            mouth_wide=avg_features["mouth_wide"],
            mouth_pucker=avg_features["mouth_pucker"],
            upper_lip_raise=avg_features.get("upper_lip_raise", 0.0),
            lower_lip_drop=avg_features.get("lower_lip_drop", 0.0),
            jaw_open=avg_features.get("jaw_open", avg_features["mouth_open"]),
            corner_left_raise=float(np.clip(corner_left_raise, -1, 1)),
            corner_right_raise=float(np.clip(corner_right_raise, -1, 1)),
            current_viseme=current_viseme,
            viseme_weights=smoothed_weights,
        )

        return self._state

    def extract_lip_features(self, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Extract normalized lip shape features.

        Args:
            landmarks: Face mesh landmarks

        Returns:
            Dictionary of lip features
        """
        # Key points
        upper_lip_top = landmarks[self.UPPER_LIP_CENTER]
        upper_lip_bottom = landmarks[self.UPPER_LIP_BOTTOM]
        lower_lip_top = landmarks[self.LOWER_LIP_TOP]
        lower_lip_bottom = landmarks[self.LOWER_LIP_CENTER]
        left_corner = landmarks[self.LEFT_CORNER]
        right_corner = landmarks[self.RIGHT_CORNER]

        # Mouth openness (inner lip distance)
        mouth_height = lower_lip_top[1] - upper_lip_bottom[1]

        # Mouth width
        mouth_width = np.linalg.norm(right_corner[:2] - left_corner[:2])

        # Normalize by face width for scale invariance
        face_width = np.linalg.norm(landmarks[234, :2] - landmarks[454, :2])

        if face_width < 1e-6:
            face_width = 0.5

        normalized_open = max(0, mouth_height / face_width)
        normalized_wide = mouth_width / face_width

        # Pucker - ratio of inner lip width to outer
        inner_left = landmarks[78]
        inner_right = landmarks[308]
        inner_width = np.linalg.norm(inner_right[:2] - inner_left[:2])

        # Pucker increases when inner width is much smaller than outer
        # and lips are pushed forward
        if mouth_width > 1e-6:
            width_ratio = inner_width / mouth_width
            # Lower ratio = more pucker
            pucker = 1.0 - np.clip(width_ratio / 0.8, 0, 1)
        else:
            pucker = 0.0

        # Upper lip raise (how much upper lip pulls up, like disgust)
        nose_base = landmarks[2, 1]
        upper_lip_raise = (nose_base - upper_lip_top[1]) / face_width

        # Lower lip drop
        chin = landmarks[152, 1]
        lower_lip_drop = (lower_lip_bottom[1] - chin) / face_width

        # Jaw open (chin position relative to nose)
        jaw_open = (landmarks[152, 1] - landmarks[4, 1]) / face_width

        return {
            "mouth_open": float(np.clip(normalized_open * 5, 0, 1)),
            "mouth_wide": float(np.clip(normalized_wide * 1.5, 0, 1)),
            "mouth_pucker": float(np.clip(pucker, 0, 1)),
            "upper_lip_raise": float(np.clip(upper_lip_raise * 10, 0, 1)),
            "lower_lip_drop": float(np.clip(lower_lip_drop * 10, 0, 1)),
            "jaw_open": float(np.clip(jaw_open * 2, 0, 1)),
        }

    def _average_features(self) -> Dict[str, float]:
        """Average features in buffer."""
        if not self._feature_buffer:
            return {
                "mouth_open": 0.0,
                "mouth_wide": 0.5,
                "mouth_pucker": 0.0,
                "upper_lip_raise": 0.0,
                "lower_lip_drop": 0.0,
                "jaw_open": 0.0,
            }

        result = {}
        for key in self._feature_buffer[0].keys():
            values = [f[key] for f in self._feature_buffer]
            result[key] = float(np.mean(values))

        return result

    def classify_viseme(
        self,
        features: Dict[str, float],
        audio_phoneme: Optional[str] = None,
    ) -> str:
        """
        Classify current mouth shape into viseme.

        Args:
            features: Lip features dictionary
            audio_phoneme: Optional audio phoneme hint

        Returns:
            Viseme name
        """
        # If audio phoneme is provided, use it to inform classification
        if audio_phoneme:
            viseme_from_audio = self._phoneme_to_viseme(audio_phoneme)
            if viseme_from_audio:
                return viseme_from_audio

        # Feature-based classification
        open_val = features["mouth_open"]
        wide_val = features["mouth_wide"]
        pucker_val = features["mouth_pucker"]

        # Quick classifications
        if open_val < 0.02:
            if wide_val < 0.35:
                return "MM"
            return "REST"

        if pucker_val > 0.5:
            if open_val > 0.1:
                return "OH"
            return "OO"

        if open_val > 0.2:
            if wide_val > 0.4:
                return "AA"
            return "OH"

        if wide_val > 0.5:
            return "EE"

        if open_val > 0.05:
            if pucker_val > 0.3:
                return "CH"
            return "TH"

        return "REST"

    def _phoneme_to_viseme(self, phoneme: str) -> Optional[str]:
        """Convert phoneme to viseme."""
        mapping = {
            "AA": "AA", "AE": "AA", "AH": "AA", "AO": "OH",
            "AW": "OH", "AY": "AA", "EH": "EE", "ER": "OH",
            "EY": "EE", "IH": "EE", "IY": "EE", "OW": "OH",
            "OY": "OH", "UH": "OO", "UW": "OO",
            "B": "MM", "M": "MM", "P": "MM",
            "F": "FF", "V": "FF",
            "TH": "TH", "DH": "TH", "D": "TH", "T": "TH",
            "N": "TH", "L": "TH",
            "CH": "CH", "JH": "CH", "SH": "CH", "ZH": "CH",
            "S": "EE", "Z": "EE", "K": "EE", "G": "EE",
            "W": "OO", "R": "OH",
        }
        return mapping.get(phoneme.upper())

    def generate_viseme_weights(
        self,
        features: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Generate blendshape weights for smooth viseme blending.

        Args:
            features: Lip features dictionary

        Returns:
            Dictionary of viseme weights (sum to 1)
        """
        weights = {}

        for viseme, profile in self.VISEME_PROFILES.items():
            # Calculate how well features match this viseme
            score = 1.0

            # Check open range
            open_min, open_max = profile["open"]
            open_val = features["mouth_open"]
            if open_val < open_min:
                score *= max(0, 1 - (open_min - open_val) * 5)
            elif open_val > open_max:
                score *= max(0, 1 - (open_val - open_max) * 5)

            # Check wide range
            wide_min, wide_max = profile["wide"]
            wide_val = features["mouth_wide"]
            if wide_val < wide_min:
                score *= max(0, 1 - (wide_min - wide_val) * 3)
            elif wide_val > wide_max:
                score *= max(0, 1 - (wide_val - wide_max) * 3)

            # Check pucker range
            pucker_min, pucker_max = profile["pucker"]
            pucker_val = features["mouth_pucker"]
            if pucker_val < pucker_min:
                score *= max(0, 1 - (pucker_min - pucker_val) * 3)
            elif pucker_val > pucker_max:
                score *= max(0, 1 - (pucker_val - pucker_max) * 3)

            weights[viseme] = score

        # Normalize to sum to 1
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        else:
            weights = {"REST": 1.0}

        return weights

    def _smooth_weights(
        self,
        current_weights: Dict[str, float],
    ) -> Dict[str, float]:
        """Apply temporal smoothing to viseme weights."""
        alpha = 1.0 - self.viseme_smoothing

        result = {}
        all_visemes = set(current_weights.keys()) | set(self._previous_weights.keys())

        for viseme in all_visemes:
            curr = current_weights.get(viseme, 0.0)
            prev = self._previous_weights.get(viseme, 0.0)
            result[viseme] = alpha * curr + (1 - alpha) * prev

        # Normalize
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result

    def calibrate(self, landmarks: np.ndarray):
        """Calibrate with neutral expression."""
        left_corner = landmarks[self.LEFT_CORNER]
        right_corner = landmarks[self.RIGHT_CORNER]
        self._neutral_mouth_width = np.linalg.norm(right_corner[:2] - left_corner[:2])

        upper = landmarks[self.UPPER_LIP_BOTTOM, 1]
        lower = landmarks[self.LOWER_LIP_TOP, 1]
        self._neutral_lip_distance = lower - upper

        self._calibrated = True

    def reset(self):
        """Reset tracker state."""
        self._feature_buffer.clear()
        self._viseme_buffer.clear()
        self._previous_weights = {"REST": 1.0}

    @property
    def state(self) -> LipState:
        """Get current lip state."""
        return self._state
