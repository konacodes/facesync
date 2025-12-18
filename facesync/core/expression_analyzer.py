"""
Expression analysis and blendshape classification.

Analyzes facial landmarks to detect expressions and classify
into blendshape values for animation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class ExpressionResult:
    """
    Result of expression analysis.

    Contains normalized blendshape values for various expressions.
    All values range from 0.0 (none) to 1.0 (maximum).
    """
    # Core expressions
    smile: float = 0.0
    frown: float = 0.0
    surprise: float = 0.0
    anger: float = 0.0
    sadness: float = 0.0
    disgust: float = 0.0

    # Detailed AU-like values
    brow_inner_up: float = 0.0
    brow_down_left: float = 0.0
    brow_down_right: float = 0.0
    brow_outer_up_left: float = 0.0
    brow_outer_up_right: float = 0.0

    eye_blink_left: float = 0.0
    eye_blink_right: float = 0.0
    eye_squint_left: float = 0.0
    eye_squint_right: float = 0.0
    eye_wide_left: float = 0.0
    eye_wide_right: float = 0.0

    cheek_puff: float = 0.0
    cheek_squint_left: float = 0.0
    cheek_squint_right: float = 0.0

    nose_sneer_left: float = 0.0
    nose_sneer_right: float = 0.0

    jaw_open: float = 0.0
    jaw_forward: float = 0.0
    jaw_left: float = 0.0
    jaw_right: float = 0.0

    mouth_close: float = 0.0
    mouth_funnel: float = 0.0
    mouth_pucker: float = 0.0
    mouth_left: float = 0.0
    mouth_right: float = 0.0
    mouth_smile_left: float = 0.0
    mouth_smile_right: float = 0.0
    mouth_frown_left: float = 0.0
    mouth_frown_right: float = 0.0
    mouth_dimple_left: float = 0.0
    mouth_dimple_right: float = 0.0
    mouth_stretch_left: float = 0.0
    mouth_stretch_right: float = 0.0
    mouth_roll_lower: float = 0.0
    mouth_roll_upper: float = 0.0
    mouth_shrug_lower: float = 0.0
    mouth_shrug_upper: float = 0.0
    mouth_press_left: float = 0.0
    mouth_press_right: float = 0.0
    mouth_lower_down_left: float = 0.0
    mouth_lower_down_right: float = 0.0
    mouth_upper_up_left: float = 0.0
    mouth_upper_up_right: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            k: v for k, v in self.__dict__.items()
            if isinstance(v, (int, float))
        }

    def as_array(self) -> np.ndarray:
        """Convert to numpy array of values."""
        return np.array(list(self.to_dict().values()), dtype=np.float32)


class ExpressionAnalyzer:
    """
    Analyze facial landmarks to extract expression blendshapes.

    Uses geometric analysis of MediaPipe landmarks to calculate
    various facial expression values.
    """

    # Reference distances for normalization (will be calibrated per face)
    _ref_face_height: float = 0.0
    _ref_eye_distance: float = 0.0
    _ref_mouth_width: float = 0.0

    def __init__(self):
        """Initialize expression analyzer."""
        self._calibrated = False
        self._neutral_landmarks: Optional[np.ndarray] = None

    def calibrate(self, landmarks: np.ndarray):
        """
        Calibrate analyzer with neutral expression landmarks.

        Args:
            landmarks: Normalized landmarks for neutral expression
        """
        self._neutral_landmarks = landmarks.copy()

        # Calculate reference distances
        # Eye distance
        left_eye = np.mean(landmarks[[33, 133], :2], axis=0)
        right_eye = np.mean(landmarks[[362, 263], :2], axis=0)
        self._ref_eye_distance = np.linalg.norm(right_eye - left_eye)

        # Face height (forehead to chin)
        forehead = landmarks[10, :2]
        chin = landmarks[152, :2]
        self._ref_face_height = np.linalg.norm(chin - forehead)

        # Mouth width
        left_corner = landmarks[61, :2]
        right_corner = landmarks[291, :2]
        self._ref_mouth_width = np.linalg.norm(right_corner - left_corner)

        self._calibrated = True

    def analyze(self, landmarks: np.ndarray) -> ExpressionResult:
        """
        Analyze landmarks to extract expression blendshapes.

        Args:
            landmarks: Normalized landmarks (468+ points)

        Returns:
            ExpressionResult with all blendshape values
        """
        result = ExpressionResult()

        # Use calibrated values or estimate from current frame
        if not self._calibrated:
            self._estimate_references(landmarks)

        # Analyze each expression region
        self._analyze_brows(landmarks, result)
        self._analyze_eyes(landmarks, result)
        self._analyze_nose(landmarks, result)
        self._analyze_mouth(landmarks, result)
        self._analyze_jaw(landmarks, result)
        self._analyze_cheeks(landmarks, result)

        # Calculate composite expressions
        self._calculate_expressions(result)

        return result

    def _estimate_references(self, landmarks: np.ndarray):
        """Estimate reference distances from current frame."""
        left_eye = np.mean(landmarks[[33, 133], :2], axis=0)
        right_eye = np.mean(landmarks[[362, 263], :2], axis=0)
        self._ref_eye_distance = np.linalg.norm(right_eye - left_eye)

        forehead = landmarks[10, :2]
        chin = landmarks[152, :2]
        self._ref_face_height = np.linalg.norm(chin - forehead)

        left_corner = landmarks[61, :2]
        right_corner = landmarks[291, :2]
        self._ref_mouth_width = np.linalg.norm(right_corner - left_corner)

    def _analyze_brows(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze eyebrow positions."""
        # Left eyebrow
        left_brow_inner = landmarks[107, 1]  # Inner corner
        left_brow_outer = landmarks[46, 1]   # Outer corner
        left_brow_mid = landmarks[105, 1]    # Middle

        # Right eyebrow (mirrored indices)
        right_brow_inner = landmarks[336, 1]
        right_brow_outer = landmarks[276, 1]
        right_brow_mid = landmarks[334, 1]

        # Reference: eye positions
        left_eye_y = landmarks[159, 1]
        right_eye_y = landmarks[386, 1]

        # Brow raise/lower relative to eyes
        # Normalize by face height
        scale = self._ref_face_height if self._ref_face_height > 0 else 0.2

        # Inner brow up (both together = surprise/concern)
        inner_raise = ((left_eye_y - left_brow_inner) + (right_eye_y - right_brow_inner)) / 2
        result.brow_inner_up = np.clip(inner_raise / scale * 10, 0, 1)

        # Outer brow up (asymmetric can be skepticism)
        left_outer_raise = left_eye_y - left_brow_outer
        right_outer_raise = right_eye_y - right_brow_outer

        result.brow_outer_up_left = np.clip(left_outer_raise / scale * 10, 0, 1)
        result.brow_outer_up_right = np.clip(right_outer_raise / scale * 10, 0, 1)

        # Brow down/furrow
        result.brow_down_left = np.clip(-left_outer_raise / scale * 10, 0, 1)
        result.brow_down_right = np.clip(-right_outer_raise / scale * 10, 0, 1)

    def _analyze_eyes(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze eye openness and squint."""
        # Left eye
        left_upper = landmarks[159, 1]  # Upper lid
        left_lower = landmarks[145, 1]  # Lower lid
        left_outer = landmarks[33, 0]   # Outer corner x
        left_inner = landmarks[133, 0]  # Inner corner x

        # Right eye
        right_upper = landmarks[386, 1]
        right_lower = landmarks[374, 1]
        right_outer = landmarks[263, 0]
        right_inner = landmarks[362, 0]

        # Eye openness
        left_height = left_lower - left_upper
        right_height = right_lower - right_upper
        left_width = abs(left_inner - left_outer)
        right_width = abs(right_outer - right_inner)

        # Eye Aspect Ratio
        left_ear = left_height / max(left_width, 0.01)
        right_ear = right_height / max(right_width, 0.01)

        # Blink (EAR drops when blinking)
        # Normal EAR is around 0.25-0.3
        result.eye_blink_left = np.clip(1 - left_ear / 0.25, 0, 1)
        result.eye_blink_right = np.clip(1 - right_ear / 0.25, 0, 1)

        # Wide eyes (EAR increases)
        result.eye_wide_left = np.clip((left_ear - 0.3) / 0.15, 0, 1)
        result.eye_wide_right = np.clip((right_ear - 0.3) / 0.15, 0, 1)

        # Squint (lower lid rises, upper lid lowers, but eye still partially open)
        # Detected by reduced width ratio
        result.eye_squint_left = np.clip((0.25 - left_ear) / 0.15, 0, 1) * (1 - result.eye_blink_left)
        result.eye_squint_right = np.clip((0.25 - right_ear) / 0.15, 0, 1) * (1 - result.eye_blink_right)

    def _analyze_nose(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze nose movements (sneer)."""
        # Nose wrinkle/sneer - sides of nose rise
        nose_left = landmarks[129, 1]   # Left nostril area
        nose_right = landmarks[358, 1]  # Right nostril area
        nose_tip = landmarks[4, 1]      # Nose tip

        # Sneer moves nostrils up relative to tip
        left_sneer = nose_tip - nose_left
        right_sneer = nose_tip - nose_right

        scale = self._ref_face_height if self._ref_face_height > 0 else 0.2

        result.nose_sneer_left = np.clip(left_sneer / scale * 20, 0, 1)
        result.nose_sneer_right = np.clip(right_sneer / scale * 20, 0, 1)

    def _analyze_mouth(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze mouth shape and movements."""
        # Key mouth landmarks
        upper_lip_top = landmarks[0, 1]      # Top of upper lip
        upper_lip_bottom = landmarks[13, 1]  # Bottom of upper lip (inside)
        lower_lip_top = landmarks[14, 1]     # Top of lower lip (inside)
        lower_lip_bottom = landmarks[17, 1]  # Bottom of lower lip

        left_corner = landmarks[61]   # x, y
        right_corner = landmarks[291]
        upper_lip_center = landmarks[0]
        lower_lip_center = landmarks[17]

        # Mouth openness
        mouth_height = lower_lip_top - upper_lip_bottom
        mouth_inner_height = lower_lip_top - upper_lip_bottom
        mouth_width = np.linalg.norm(right_corner[:2] - left_corner[:2])

        scale = self._ref_mouth_width if self._ref_mouth_width > 0 else 0.1

        # Jaw open (mouth height)
        result.jaw_open = np.clip(mouth_height / scale * 3, 0, 1)

        # Mouth close (lips pressed together, negative space)
        lip_distance = lower_lip_top - upper_lip_bottom
        result.mouth_close = np.clip(1 - lip_distance / scale * 10, 0, 1)

        # Smile detection (corners up relative to center)
        center_y = (upper_lip_center[1] + lower_lip_center[1]) / 2
        left_corner_raise = center_y - left_corner[1]
        right_corner_raise = center_y - right_corner[1]

        result.mouth_smile_left = np.clip(left_corner_raise / scale * 10, 0, 1)
        result.mouth_smile_right = np.clip(right_corner_raise / scale * 10, 0, 1)

        # Frown (corners down)
        result.mouth_frown_left = np.clip(-left_corner_raise / scale * 10, 0, 1)
        result.mouth_frown_right = np.clip(-right_corner_raise / scale * 10, 0, 1)

        # Pucker (lips pushed forward, width decreases)
        # Detect by narrow mouth width compared to reference
        width_ratio = mouth_width / scale
        result.mouth_pucker = np.clip(1 - width_ratio / 1.0, 0, 1)

        # Funnel (open O shape)
        aspect_ratio = mouth_height / max(mouth_width, 0.01)
        result.mouth_funnel = np.clip(aspect_ratio - 0.3, 0, 1) * result.jaw_open

        # Mouth left/right (asymmetric position)
        mouth_center_x = (left_corner[0] + right_corner[0]) / 2
        nose_x = landmarks[4, 0]
        mouth_offset = mouth_center_x - nose_x

        result.mouth_left = np.clip(-mouth_offset / scale * 10, 0, 1)
        result.mouth_right = np.clip(mouth_offset / scale * 10, 0, 1)

    def _analyze_jaw(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze jaw position."""
        chin = landmarks[152]
        nose = landmarks[4]

        # Jaw forward (chin moves forward relative to nose in z)
        if len(chin) > 2 and len(nose) > 2:
            z_diff = nose[2] - chin[2]
            result.jaw_forward = np.clip(z_diff * 5, 0, 1)

        # Jaw left/right already captured in mouth analysis

    def _analyze_cheeks(self, landmarks: np.ndarray, result: ExpressionResult):
        """Analyze cheek movements."""
        # Cheek puff detection
        # When cheeks puff, landmarks on cheek surface move outward
        left_cheek = landmarks[117]  # Left cheek center
        right_cheek = landmarks[346]  # Right cheek center
        nose = landmarks[4]

        # Distance from nose to cheeks
        left_dist = np.linalg.norm(left_cheek[:2] - nose[:2])
        right_dist = np.linalg.norm(right_cheek[:2] - nose[:2])

        # Puff increases distance
        ref_dist = self._ref_eye_distance if self._ref_eye_distance > 0 else 0.2
        result.cheek_puff = np.clip(
            ((left_dist + right_dist) / 2 - ref_dist * 0.8) / ref_dist, 0, 1
        )

        # Cheek squint (from smiling hard)
        result.cheek_squint_left = result.mouth_smile_left * 0.7
        result.cheek_squint_right = result.mouth_smile_right * 0.7

    def _calculate_expressions(self, result: ExpressionResult):
        """Calculate high-level expressions from detailed blendshapes."""
        # Smile: mouth corners up, cheeks up
        result.smile = (
            result.mouth_smile_left + result.mouth_smile_right +
            result.cheek_squint_left + result.cheek_squint_right
        ) / 4

        # Frown: mouth corners down, brows down
        result.frown = (
            result.mouth_frown_left + result.mouth_frown_right +
            result.brow_down_left + result.brow_down_right
        ) / 4

        # Surprise: eyes wide, brows up, mouth open
        result.surprise = (
            result.eye_wide_left + result.eye_wide_right +
            result.brow_inner_up * 2 + result.jaw_open
        ) / 5

        # Anger: brows down and together, eyes narrowed
        result.anger = (
            result.brow_down_left + result.brow_down_right +
            result.eye_squint_left + result.eye_squint_right
        ) / 4

        # Sadness: inner brows up, mouth corners down
        result.sadness = (
            result.brow_inner_up +
            result.mouth_frown_left + result.mouth_frown_right
        ) / 3

        # Disgust: nose sneer, upper lip raise
        result.disgust = (
            result.nose_sneer_left + result.nose_sneer_right +
            result.mouth_shrug_upper
        ) / 3

        # Clamp all values
        for attr in ["smile", "frown", "surprise", "anger", "sadness", "disgust"]:
            setattr(result, attr, np.clip(getattr(result, attr), 0, 1))
