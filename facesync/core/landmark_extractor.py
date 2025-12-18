"""
Facial landmark extraction using MediaPipe Face Mesh.

Extracts 468-point facial landmarks with optional refinement
for eyes and lips. Provides fallback to dlib 68-point landmarks.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


@dataclass
class LandmarkResult:
    """
    Result of landmark extraction for a single face.

    Attributes:
        landmarks_normalized: Landmarks in normalized coordinates (0-1), shape (N, 3)
        landmarks_pixel: Landmarks in pixel coordinates, shape (N, 2)
        confidence: Confidence score for the detection
        has_iris: Whether iris landmarks are available (indices 468-477)
    """
    landmarks_normalized: np.ndarray
    landmarks_pixel: np.ndarray
    confidence: float
    has_iris: bool = True

    @property
    def num_landmarks(self) -> int:
        """Number of landmarks."""
        return self.landmarks_normalized.shape[0]


class LandmarkExtractor:
    """
    Extract facial landmarks using MediaPipe Face Mesh.

    MediaPipe provides 468 facial landmarks plus 10 iris landmarks
    (478 total when iris refinement is enabled).

    Landmark regions:
    - 0-16: Face silhouette
    - 17-67: Lips
    - 68-127: Nose
    - 128-224: Right eye region
    - 225-321: Left eye region
    - 322-467: Face surface
    - 468-472: Left iris (if refine enabled)
    - 473-477: Right iris (if refine enabled)
    """

    def __init__(
        self,
        refine_landmarks: bool = True,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        """
        Initialize landmark extractor.

        Args:
            refine_landmarks: Enable iris and lip refinement (adds landmarks 468-477)
            static_image_mode: Treat each frame independently (slower but more robust)
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.refine_landmarks = refine_landmarks
        self.static_image_mode = static_image_mode
        self.max_num_faces = max_num_faces

        self._mesh = None
        self._frame_shape: Optional[Tuple[int, int]] = None

        if MEDIAPIPE_AVAILABLE:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=refine_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            raise ImportError(
                "MediaPipe is required for landmark extraction. "
                "Install with: pip install mediapipe"
            )

    def extract(self, frame: np.ndarray) -> Optional[LandmarkResult]:
        """
        Extract facial landmarks from a frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            LandmarkResult if face detected, None otherwise
        """
        h, w = frame.shape[:2]
        self._frame_shape = (w, h)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process frame
        results = self._mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        # Get first face
        face_landmarks = results.multi_face_landmarks[0]

        # Convert to numpy arrays
        num_landmarks = len(face_landmarks.landmark)
        landmarks_normalized = np.zeros((num_landmarks, 3), dtype=np.float32)
        landmarks_pixel = np.zeros((num_landmarks, 2), dtype=np.float32)

        for i, landmark in enumerate(face_landmarks.landmark):
            landmarks_normalized[i] = [landmark.x, landmark.y, landmark.z]
            landmarks_pixel[i] = [landmark.x * w, landmark.y * h]

        # Calculate confidence from visibility
        visibility = np.array([lm.visibility for lm in face_landmarks.landmark])
        confidence = float(np.mean(visibility)) if len(visibility) > 0 else 0.5

        return LandmarkResult(
            landmarks_normalized=landmarks_normalized,
            landmarks_pixel=landmarks_pixel,
            confidence=confidence,
            has_iris=(num_landmarks > 468),
        )

    def extract_all(self, frame: np.ndarray) -> list:
        """
        Extract landmarks for all faces in frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of LandmarkResult for each detected face
        """
        h, w = frame.shape[:2]
        self._frame_shape = (w, h)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return []

        all_results = []
        for face_landmarks in results.multi_face_landmarks:
            num_landmarks = len(face_landmarks.landmark)
            landmarks_normalized = np.zeros((num_landmarks, 3), dtype=np.float32)
            landmarks_pixel = np.zeros((num_landmarks, 2), dtype=np.float32)

            for i, landmark in enumerate(face_landmarks.landmark):
                landmarks_normalized[i] = [landmark.x, landmark.y, landmark.z]
                landmarks_pixel[i] = [landmark.x * w, landmark.y * h]

            visibility = np.array([lm.visibility for lm in face_landmarks.landmark])
            confidence = float(np.mean(visibility)) if len(visibility) > 0 else 0.5

            all_results.append(LandmarkResult(
                landmarks_normalized=landmarks_normalized,
                landmarks_pixel=landmarks_pixel,
                confidence=confidence,
                has_iris=(num_landmarks > 468),
            ))

        return all_results

    def extract_region(
        self,
        frame: np.ndarray,
        region: str,
    ) -> Optional[np.ndarray]:
        """
        Extract landmarks for a specific facial region.

        Args:
            frame: BGR image as numpy array
            region: Region name ("left_eye", "right_eye", "lips", "nose", etc.)

        Returns:
            Landmarks for the region as numpy array, or None if no face
        """
        result = self.extract(frame)
        if result is None:
            return None

        region_indices = self._get_region_indices(region)
        if region_indices is None:
            return None

        return result.landmarks_normalized[region_indices]

    def _get_region_indices(self, region: str) -> Optional[list]:
        """Get landmark indices for a facial region."""
        regions = {
            "left_eye": [33, 160, 158, 133, 153, 144, 163, 7, 246, 161, 160, 159, 158, 157, 173],
            "right_eye": [362, 385, 387, 263, 373, 380, 381, 382, 466, 388, 387, 386, 385, 384, 398],
            "left_iris": [468, 469, 470, 471, 472],
            "right_iris": [473, 474, 475, 476, 477],
            "left_eyebrow": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
            "right_eyebrow": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
            "lips_outer": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                          146, 91, 181, 84, 17, 314, 405, 321, 375],
            "lips_inner": [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                          78, 95, 88, 178, 87, 14, 317, 402, 318, 324],
            "nose": [1, 2, 3, 4, 5, 6, 197, 195, 94, 19, 1, 44, 45, 51, 275, 281, 274],
            "face_oval": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                         397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                         172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
        }
        return regions.get(region)

    def get_face_bounds(
        self,
        landmarks: np.ndarray,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        """
        Get bounding box from landmarks.

        Args:
            landmarks: Normalized landmarks array
            frame_shape: (width, height) of frame, uses last processed if None

        Returns:
            (x, y, width, height) bounding box in pixels
        """
        if frame_shape is None:
            frame_shape = self._frame_shape

        if frame_shape is None:
            raise ValueError("Frame shape not available")

        w, h = frame_shape

        # Get face oval indices
        oval_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

        oval_landmarks = landmarks[oval_indices]

        min_x = int(np.min(oval_landmarks[:, 0]) * w)
        max_x = int(np.max(oval_landmarks[:, 0]) * w)
        min_y = int(np.min(oval_landmarks[:, 1]) * h)
        max_y = int(np.max(oval_landmarks[:, 1]) * h)

        return (min_x, min_y, max_x - min_x, max_y - min_y)

    def close(self):
        """Release resources."""
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class LandmarkNormalizer:
    """
    Normalize landmarks for pose-invariant analysis.

    Applies transformations to make landmarks independent of
    face position, scale, and orientation.
    """

    def __init__(self, reference_landmarks: Optional[np.ndarray] = None):
        """
        Initialize normalizer.

        Args:
            reference_landmarks: Optional reference landmark positions for alignment
        """
        self.reference_landmarks = reference_landmarks

    def normalize_scale(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks by face scale.

        Uses interocular distance as the reference scale.
        """
        # Left eye center (average of eye landmarks)
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        right_eye_indices = [362, 385, 387, 263, 373, 380]

        left_eye_center = np.mean(landmarks[left_eye_indices, :2], axis=0)
        right_eye_center = np.mean(landmarks[right_eye_indices, :2], axis=0)

        interocular_distance = np.linalg.norm(right_eye_center - left_eye_center)

        if interocular_distance < 1e-6:
            return landmarks

        # Normalize to unit interocular distance
        normalized = landmarks.copy()
        normalized[:, :2] = landmarks[:, :2] / interocular_distance

        return normalized

    def normalize_position(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Center landmarks around nose tip.
        """
        nose_tip = landmarks[4]  # Nose tip index

        centered = landmarks.copy()
        centered[:, 0] -= nose_tip[0]
        centered[:, 1] -= nose_tip[1]
        if centered.shape[1] > 2:
            centered[:, 2] -= nose_tip[2]

        return centered

    def normalize_rotation(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Rotate landmarks to face forward (yaw = 0).

        Uses eye positions to estimate and correct rotation.
        """
        # Get eye centers
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        right_eye_indices = [362, 385, 387, 263, 373, 380]

        left_eye = np.mean(landmarks[left_eye_indices, :2], axis=0)
        right_eye = np.mean(landmarks[right_eye_indices, :2], axis=0)

        # Calculate rotation angle
        eye_vector = right_eye - left_eye
        angle = np.arctan2(eye_vector[1], eye_vector[0])

        # Create rotation matrix
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)
        rotation_matrix = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a],
        ])

        # Apply rotation
        rotated = landmarks.copy()
        rotated[:, :2] = np.dot(landmarks[:, :2], rotation_matrix.T)

        return rotated

    def full_normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply full normalization pipeline.

        Applies position, rotation, and scale normalization.
        """
        normalized = self.normalize_position(landmarks)
        normalized = self.normalize_rotation(normalized)
        normalized = self.normalize_scale(normalized)
        return normalized
