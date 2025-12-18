"""
Smart face cropping with padding for animation.

Handles extraction of face region from frames with appropriate
padding for animation effects.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from facesync.advanced.body_detector import FaceROI, BodyDetector


@dataclass
class CropSettings:
    """
    Settings for face cropping.

    Attributes:
        padding_ratio: Padding around face as ratio
        target_size: Target output size (width, height)
        maintain_aspect: Maintain aspect ratio
        center_on_nose: Center crop on nose tip
        smooth_motion: Smooth crop motion over time
    """
    padding_ratio: float = 0.3
    target_size: Optional[Tuple[int, int]] = None
    maintain_aspect: bool = True
    center_on_nose: bool = True
    smooth_motion: float = 0.3


class FaceCropper:
    """
    Smart face ROI extraction with padding.

    Handles face detection and cropping with temporal smoothing
    to avoid jittery crops.
    """

    def __init__(
        self,
        settings: Optional[CropSettings] = None,
    ):
        """
        Initialize face cropper.

        Args:
            settings: Crop settings
        """
        self.settings = settings or CropSettings()
        self._detector = BodyDetector()

        # Temporal smoothing state
        self._previous_roi: Optional[FaceROI] = None
        self._smooth_alpha = 1.0 - self.settings.smooth_motion

    def crop(
        self,
        frame: np.ndarray,
        roi: Optional[FaceROI] = None,
    ) -> Tuple[np.ndarray, Optional[FaceROI]]:
        """
        Crop face region from frame.

        Args:
            frame: BGR video frame
            roi: Optional pre-computed ROI

        Returns:
            Tuple of (cropped_frame, used_roi)
        """
        # Detect face if ROI not provided
        if roi is None:
            roi = self._detector.detect_face_roi(
                frame,
                padding_ratio=self.settings.padding_ratio,
            )

        if roi is None:
            # No face detected - return original frame
            return frame, None

        # Apply temporal smoothing
        if self._previous_roi is not None:
            roi = self._smooth_roi(roi)

        self._previous_roi = roi

        # Extract region
        roi = roi.clamp()
        x, y, w, h = roi.bbox

        cropped = frame[y:y+h, x:x+w].copy()

        # Resize if target size specified
        if self.settings.target_size:
            cropped = self._resize_to_target(cropped)

        return cropped, roi

    def _smooth_roi(self, current: FaceROI) -> FaceROI:
        """Apply temporal smoothing to ROI."""
        prev = self._previous_roi
        alpha = self._smooth_alpha

        # Smooth position and size
        x = int(alpha * current.x + (1 - alpha) * prev.x)
        y = int(alpha * current.y + (1 - alpha) * prev.y)
        w = int(alpha * current.width + (1 - alpha) * prev.width)
        h = int(alpha * current.height + (1 - alpha) * prev.height)

        return FaceROI(
            x=x,
            y=y,
            width=w,
            height=h,
            original_frame_size=current.original_frame_size,
            confidence=current.confidence,
        )

    def _resize_to_target(self, image: np.ndarray) -> np.ndarray:
        """Resize image to target size."""
        target_w, target_h = self.settings.target_size
        h, w = image.shape[:2]

        if self.settings.maintain_aspect:
            # Calculate scale to fit
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(image, (new_w, new_h))

            # Create canvas and center
            canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=np.uint8)
            x_offset = (target_w - new_w) // 2
            y_offset = (target_h - new_h) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

            return canvas
        else:
            return cv2.resize(image, (target_w, target_h))

    def crop_with_landmarks(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
    ) -> Tuple[np.ndarray, FaceROI, np.ndarray]:
        """
        Crop face and transform landmarks to crop space.

        Args:
            frame: BGR video frame
            landmarks: Face landmarks in pixel coordinates

        Returns:
            Tuple of (cropped_frame, roi, transformed_landmarks)
        """
        # Calculate ROI from landmarks
        roi = self._roi_from_landmarks(frame, landmarks)

        # Crop
        cropped, used_roi = self.crop(frame, roi)

        if used_roi is None:
            return cropped, roi, landmarks

        # Transform landmarks to crop space
        transformed = landmarks.copy()
        transformed[:, 0] = (landmarks[:, 0] - used_roi.x)
        transformed[:, 1] = (landmarks[:, 1] - used_roi.y)

        # Scale if resized
        if self.settings.target_size and cropped is not None:
            scale_x = self.settings.target_size[0] / used_roi.width
            scale_y = self.settings.target_size[1] / used_roi.height
            transformed[:, 0] *= scale_x
            transformed[:, 1] *= scale_y

        return cropped, used_roi, transformed

    def _roi_from_landmarks(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
    ) -> FaceROI:
        """Calculate ROI from landmarks."""
        h, w = frame.shape[:2]

        # Get bounds
        min_x = int(np.min(landmarks[:, 0]))
        max_x = int(np.max(landmarks[:, 0]))
        min_y = int(np.min(landmarks[:, 1]))
        max_y = int(np.max(landmarks[:, 1]))

        face_w = max_x - min_x
        face_h = max_y - min_y

        # Add padding
        pad = self.settings.padding_ratio
        pad_x = int(face_w * pad)
        pad_y = int(face_h * pad)

        return FaceROI(
            x=min_x - pad_x,
            y=min_y - pad_y,
            width=face_w + 2 * pad_x,
            height=face_h + 2 * pad_y,
            original_frame_size=(w, h),
            confidence=1.0,
            landmarks=landmarks,
        )

    def reset(self):
        """Reset temporal smoothing state."""
        self._previous_roi = None

    def close(self):
        """Release resources."""
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class AdaptiveCropper:
    """
    Adaptive face cropper that adjusts to face movement.

    Dynamically adjusts crop region based on head movement
    while maintaining stability.
    """

    def __init__(
        self,
        base_padding: float = 0.3,
        movement_threshold: float = 0.1,
        expansion_factor: float = 1.5,
    ):
        """
        Initialize adaptive cropper.

        Args:
            base_padding: Base padding ratio
            movement_threshold: Head movement threshold for expansion
            expansion_factor: How much to expand when moving
        """
        self.base_padding = base_padding
        self.movement_threshold = movement_threshold
        self.expansion_factor = expansion_factor

        self._cropper = FaceCropper(CropSettings(
            padding_ratio=base_padding,
            smooth_motion=0.5,
        ))

        self._previous_center: Optional[Tuple[int, int]] = None

    def crop_adaptive(
        self,
        frame: np.ndarray,
        head_rotation: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[np.ndarray, Optional[FaceROI]]:
        """
        Adaptively crop face based on movement.

        Args:
            frame: BGR video frame
            head_rotation: (pitch, yaw, roll) if available

        Returns:
            Tuple of (cropped_frame, roi)
        """
        # Detect base ROI
        roi = self._cropper._detector.detect_face_roi(
            frame,
            padding_ratio=self.base_padding,
        )

        if roi is None:
            return frame, None

        # Calculate movement
        current_center = roi.center

        if self._previous_center is not None:
            movement = np.sqrt(
                (current_center[0] - self._previous_center[0]) ** 2 +
                (current_center[1] - self._previous_center[1]) ** 2
            )

            # Normalize by frame size
            movement_ratio = movement / max(roi.original_frame_size)

            # Expand if moving fast
            if movement_ratio > self.movement_threshold:
                expansion = 1 + (movement_ratio * self.expansion_factor)
                roi = roi.expand(expansion).clamp()

        self._previous_center = current_center

        # Also expand based on head rotation
        if head_rotation:
            _, yaw, _ = head_rotation
            rotation_expansion = 1 + abs(yaw) / 90 * 0.3
            roi = roi.expand(rotation_expansion).clamp()

        return self._cropper.crop(frame, roi)

    def reset(self):
        """Reset state."""
        self._previous_center = None
        self._cropper.reset()
