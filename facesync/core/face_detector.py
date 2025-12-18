"""
Face detection and ROI extraction.

Uses MediaPipe Face Detection for robust face detection with
fallback to OpenCV Haar cascades.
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
class FaceDetection:
    """
    Detected face bounding box and confidence.

    Attributes:
        x: Left edge of bounding box (pixels)
        y: Top edge of bounding box (pixels)
        width: Width of bounding box (pixels)
        height: Height of bounding box (pixels)
        confidence: Detection confidence (0.0 to 1.0)
        landmarks: Optional key facial landmarks (eyes, nose, etc.)
    """
    x: int
    y: int
    width: int
    height: int
    confidence: float
    landmarks: Optional[dict] = None

    @property
    def center(self) -> Tuple[int, int]:
        """Center point of the bounding box."""
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def area(self) -> int:
        """Area of the bounding box in pixels."""
        return self.width * self.height

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Bounding box as (x, y, width, height)."""
        return (self.x, self.y, self.width, self.height)

    @property
    def bbox_xyxy(self) -> Tuple[int, int, int, int]:
        """Bounding box as (x1, y1, x2, y2)."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def expand(self, factor: float) -> "FaceDetection":
        """
        Create expanded bounding box.

        Args:
            factor: Expansion factor (1.5 = 50% larger)

        Returns:
            New FaceDetection with expanded bounds
        """
        new_width = int(self.width * factor)
        new_height = int(self.height * factor)
        new_x = self.x - (new_width - self.width) // 2
        new_y = self.y - (new_height - self.height) // 2

        return FaceDetection(
            x=new_x,
            y=new_y,
            width=new_width,
            height=new_height,
            confidence=self.confidence,
            landmarks=self.landmarks,
        )

    def clamp(self, frame_width: int, frame_height: int) -> "FaceDetection":
        """
        Clamp bounding box to frame bounds.

        Args:
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels

        Returns:
            New FaceDetection clamped to frame bounds
        """
        x1 = max(0, self.x)
        y1 = max(0, self.y)
        x2 = min(frame_width, self.x + self.width)
        y2 = min(frame_height, self.y + self.height)

        return FaceDetection(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            confidence=self.confidence,
            landmarks=self.landmarks,
        )


class FaceDetector:
    """
    Face detector using MediaPipe with OpenCV fallback.

    Detects faces in video frames and returns bounding boxes
    and key landmarks for further processing.

    Attributes:
        min_confidence: Minimum detection confidence threshold
        max_faces: Maximum number of faces to detect
    """

    def __init__(
        self,
        min_confidence: float = 0.7,
        max_faces: int = 1,
        model_selection: int = 0,
    ):
        """
        Initialize face detector.

        Args:
            min_confidence: Minimum detection confidence (0.0 to 1.0)
            max_faces: Maximum number of faces to detect
            model_selection: MediaPipe model (0 = short range, 1 = full range)
        """
        self.min_confidence = min_confidence
        self.max_faces = max_faces
        self.model_selection = model_selection

        self._mp_detector = None
        self._cv_detector = None

        if MEDIAPIPE_AVAILABLE:
            self._mp_detector = mp.solutions.face_detection.FaceDetection(
                min_detection_confidence=min_confidence,
                model_selection=model_selection,
            )
        else:
            # Fallback to OpenCV Haar cascade
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._cv_detector = cv2.CascadeClassifier(cascade_path)

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces in a frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of FaceDetection objects, sorted by confidence (highest first)
        """
        if self._mp_detector is not None:
            return self._detect_mediapipe(frame)
        else:
            return self._detect_opencv(frame)

    def detect_largest(self, frame: np.ndarray) -> Optional[FaceDetection]:
        """
        Detect the largest face in a frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            FaceDetection for largest face, or None if no face detected
        """
        detections = self.detect(frame)
        if not detections:
            return None

        return max(detections, key=lambda d: d.area)

    def _detect_mediapipe(self, frame: np.ndarray) -> List[FaceDetection]:
        """Detect faces using MediaPipe."""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mp_detector.process(rgb_frame)

        detections = []
        if results.detections:
            h, w = frame.shape[:2]

            for detection in results.detections[:self.max_faces]:
                bbox = detection.location_data.relative_bounding_box

                # Convert relative to pixel coordinates
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                # Extract key landmarks
                landmarks = {}
                if detection.location_data.relative_keypoints:
                    keypoint_names = [
                        "right_eye", "left_eye", "nose_tip",
                        "mouth_center", "right_ear_tragion", "left_ear_tragion",
                    ]
                    for i, kp in enumerate(detection.location_data.relative_keypoints):
                        if i < len(keypoint_names):
                            landmarks[keypoint_names[i]] = (
                                int(kp.x * w),
                                int(kp.y * h),
                            )

                detections.append(FaceDetection(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    confidence=detection.score[0],
                    landmarks=landmarks,
                ))

        # Sort by confidence
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _detect_opencv(self, frame: np.ndarray) -> List[FaceDetection]:
        """Detect faces using OpenCV Haar cascade (fallback)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self._cv_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        detections = []
        for (x, y, w, h) in faces[:self.max_faces]:
            detections.append(FaceDetection(
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                confidence=0.8,  # Haar doesn't provide confidence
                landmarks=None,
            ))

        # Sort by area (largest first for OpenCV)
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    def close(self):
        """Release detector resources."""
        if self._mp_detector is not None:
            self._mp_detector.close()
            self._mp_detector = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class FaceTracker:
    """
    Track face across frames with temporal consistency.

    Maintains face identity across frames even when detection
    momentarily fails.
    """

    def __init__(
        self,
        detector: Optional[FaceDetector] = None,
        max_missing_frames: int = 5,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize face tracker.

        Args:
            detector: FaceDetector to use, creates new one if None
            max_missing_frames: Frames to track without detection before losing
            iou_threshold: Minimum IoU to consider same face
        """
        self.detector = detector or FaceDetector()
        self.max_missing_frames = max_missing_frames
        self.iou_threshold = iou_threshold

        self._last_detection: Optional[FaceDetection] = None
        self._missing_count = 0

    def track(self, frame: np.ndarray) -> Optional[FaceDetection]:
        """
        Track face in frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            FaceDetection if tracked, None otherwise
        """
        detections = self.detector.detect(frame)

        if not detections:
            self._missing_count += 1
            if self._missing_count > self.max_missing_frames:
                self._last_detection = None
                return None
            return self._last_detection

        if self._last_detection is None:
            # First detection
            self._last_detection = detections[0]
            self._missing_count = 0
            return self._last_detection

        # Find best matching detection
        best_match = None
        best_iou = 0

        for det in detections:
            iou = self._calculate_iou(self._last_detection, det)
            if iou > best_iou:
                best_iou = iou
                best_match = det

        if best_match is not None and best_iou >= self.iou_threshold:
            self._last_detection = best_match
            self._missing_count = 0
        else:
            # Detection doesn't match, might be different face
            self._missing_count += 1
            if self._missing_count > self.max_missing_frames:
                # Accept new face
                self._last_detection = detections[0]
                self._missing_count = 0

        return self._last_detection

    def _calculate_iou(
        self,
        det1: FaceDetection,
        det2: FaceDetection,
    ) -> float:
        """Calculate Intersection over Union between two detections."""
        x1 = max(det1.x, det2.x)
        y1 = max(det1.y, det2.y)
        x2 = min(det1.x + det1.width, det2.x + det2.width)
        y2 = min(det1.y + det1.height, det2.y + det2.height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = det1.area + det2.area - intersection

        return intersection / union if union > 0 else 0.0

    def reset(self):
        """Reset tracker state."""
        self._last_detection = None
        self._missing_count = 0
