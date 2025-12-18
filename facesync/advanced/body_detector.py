"""
Full body detection and face ROI extraction.

Handles detection of full body in video and extraction of
face region for processing, with tracking for recompositing.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


@dataclass
class FaceROI:
    """
    Face region of interest within a frame.

    Attributes:
        x: Left edge of ROI
        y: Top edge of ROI
        width: ROI width
        height: ROI height
        original_frame_size: Size of source frame (width, height)
        confidence: Detection confidence
        landmarks: Optional facial landmarks within ROI
    """
    x: int
    y: int
    width: int
    height: int
    original_frame_size: Tuple[int, int]
    confidence: float = 1.0
    landmarks: Optional[np.ndarray] = None

    @property
    def center(self) -> Tuple[int, int]:
        """Center point of ROI."""
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def area(self) -> int:
        """Area of ROI."""
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio (width / height)."""
        if self.height == 0:
            return 0.0
        return self.width / self.height

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Bounding box as (x, y, width, height)."""
        return (self.x, self.y, self.width, self.height)

    @property
    def bbox_xyxy(self) -> Tuple[int, int, int, int]:
        """Bounding box as (x1, y1, x2, y2)."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def scale_factor(self, target_size: Tuple[int, int]) -> float:
        """
        Calculate scale factor to resize ROI to target size.

        Args:
            target_size: (width, height) target dimensions

        Returns:
            Scale factor
        """
        target_w, target_h = target_size
        scale_w = target_w / self.width
        scale_h = target_h / self.height
        return min(scale_w, scale_h)

    def expand(self, factor: float) -> "FaceROI":
        """
        Create expanded ROI.

        Args:
            factor: Expansion factor (1.5 = 50% larger)

        Returns:
            New expanded FaceROI
        """
        new_width = int(self.width * factor)
        new_height = int(self.height * factor)
        new_x = self.x - (new_width - self.width) // 2
        new_y = self.y - (new_height - self.height) // 2

        return FaceROI(
            x=new_x,
            y=new_y,
            width=new_width,
            height=new_height,
            original_frame_size=self.original_frame_size,
            confidence=self.confidence,
            landmarks=self.landmarks,
        )

    def clamp(self) -> "FaceROI":
        """
        Clamp ROI to frame bounds.

        Returns:
            New clamped FaceROI
        """
        frame_w, frame_h = self.original_frame_size

        x1 = max(0, self.x)
        y1 = max(0, self.y)
        x2 = min(frame_w, self.x + self.width)
        y2 = min(frame_h, self.y + self.height)

        return FaceROI(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            original_frame_size=self.original_frame_size,
            confidence=self.confidence,
            landmarks=self.landmarks,
        )


class BodyDetector:
    """
    Detect full body and extract face region for processing.

    Uses MediaPipe Pose for body detection and Face Detection
    for precise face localization.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        """
        Initialize body detector.

        Args:
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError(
                "MediaPipe is required for body detection. "
                "Install with: pip install mediapipe"
            )

        self._pose = mp.solutions.pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._face_detection = mp.solutions.face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=1,  # Full range model
        )

    def detect_face_roi(
        self,
        frame: np.ndarray,
        padding_ratio: float = 0.3,
        use_pose: bool = True,
    ) -> Optional[FaceROI]:
        """
        Detect face and return ROI with padding.

        Args:
            frame: BGR video frame
            padding_ratio: Padding around face as ratio of face size
            use_pose: Use pose detection to help locate face

        Returns:
            FaceROI or None if no face detected
        """
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Try face detection first
        face_results = self._face_detection.process(rgb_frame)

        if face_results.detections:
            detection = face_results.detections[0]
            bbox = detection.location_data.relative_bounding_box

            # Convert to pixel coordinates
            face_x = int(bbox.xmin * w)
            face_y = int(bbox.ymin * h)
            face_w = int(bbox.width * w)
            face_h = int(bbox.height * h)

            # Add padding
            pad_x = int(face_w * padding_ratio)
            pad_y = int(face_h * padding_ratio)

            roi = FaceROI(
                x=face_x - pad_x,
                y=face_y - pad_y,
                width=face_w + 2 * pad_x,
                height=face_h + 2 * pad_y,
                original_frame_size=(w, h),
                confidence=detection.score[0],
            )

            return roi.clamp()

        # Fallback to pose detection
        if use_pose:
            pose_results = self._pose.process(rgb_frame)

            if pose_results.pose_landmarks:
                return self._face_roi_from_pose(
                    pose_results.pose_landmarks,
                    (w, h),
                    padding_ratio,
                )

        return None

    def _face_roi_from_pose(
        self,
        pose_landmarks,
        frame_size: Tuple[int, int],
        padding_ratio: float,
    ) -> Optional[FaceROI]:
        """Estimate face ROI from pose landmarks."""
        w, h = frame_size

        # Use nose, eyes, and ears to estimate face region
        # MediaPipe Pose indices: 0=nose, 1=left_eye_inner, 2=left_eye,
        # 3=left_eye_outer, 4=right_eye_inner, 5=right_eye, 6=right_eye_outer,
        # 7=left_ear, 8=right_ear
        face_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8]

        face_points = []
        for idx in face_indices:
            lm = pose_landmarks.landmark[idx]
            if lm.visibility > 0.5:
                face_points.append((lm.x * w, lm.y * h))

        if len(face_points) < 3:
            return None

        face_points = np.array(face_points)

        min_x = int(np.min(face_points[:, 0]))
        max_x = int(np.max(face_points[:, 0]))
        min_y = int(np.min(face_points[:, 1]))
        max_y = int(np.max(face_points[:, 1]))

        face_w = max_x - min_x
        face_h = max_y - min_y

        # Estimate full face size (pose only gives upper portion)
        face_h = int(face_h * 2)  # Approximate full face

        # Add padding
        pad_x = int(face_w * padding_ratio)
        pad_y = int(face_h * padding_ratio)

        roi = FaceROI(
            x=min_x - pad_x,
            y=min_y - pad_y,
            width=face_w + 2 * pad_x,
            height=face_h + 2 * pad_y,
            original_frame_size=(w, h),
            confidence=0.7,  # Lower confidence for pose-based estimate
        )

        return roi.clamp()

    def detect_body_bounds(
        self,
        frame: np.ndarray,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect full body bounding box.

        Args:
            frame: BGR video frame

        Returns:
            (x, y, width, height) or None
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        results = self._pose.process(rgb_frame)

        if not results.pose_landmarks:
            return None

        # Get all visible landmarks
        visible_points = []
        for lm in results.pose_landmarks.landmark:
            if lm.visibility > 0.3:
                visible_points.append((lm.x * w, lm.y * h))

        if not visible_points:
            return None

        points = np.array(visible_points)

        min_x = int(np.min(points[:, 0]))
        max_x = int(np.max(points[:, 0]))
        min_y = int(np.min(points[:, 1]))
        max_y = int(np.max(points[:, 1]))

        return (min_x, min_y, max_x - min_x, max_y - min_y)

    def is_full_body_visible(
        self,
        frame: np.ndarray,
        min_landmarks: int = 20,
    ) -> bool:
        """
        Check if full body is visible in frame.

        Args:
            frame: BGR video frame
            min_landmarks: Minimum visible landmarks for "full body"

        Returns:
            True if full body is visible
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb_frame)

        if not results.pose_landmarks:
            return False

        visible_count = sum(
            1 for lm in results.pose_landmarks.landmark
            if lm.visibility > 0.5
        )

        return visible_count >= min_landmarks

    def close(self):
        """Release resources."""
        self._pose.close()
        self._face_detection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
