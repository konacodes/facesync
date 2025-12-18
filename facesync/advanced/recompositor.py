"""
Recomposite rendered face back onto original body footage.

Handles scaling, positioning, and edge blending for seamless
compositing of rendered character faces.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from facesync.advanced.body_detector import FaceROI
from facesync.advanced.scale_tracker import ScaleInfo


@dataclass
class CompositeSettings:
    """
    Settings for face recompositing.

    Attributes:
        feather_pixels: Pixels to feather at edges
        use_feathering: Enable edge feathering
        color_match: Enable color matching to background
        blend_mode: Compositing blend mode
    """
    feather_pixels: int = 10
    use_feathering: bool = True
    color_match: bool = False
    blend_mode: str = "normal"


class Recompositor:
    """
    Composite rendered face back onto original body footage.

    Handles scaling, positioning, and edge blending for
    seamless integration.
    """

    def __init__(
        self,
        settings: Optional[CompositeSettings] = None,
    ):
        """
        Initialize recompositor.

        Args:
            settings: Composite settings
        """
        self.settings = settings or CompositeSettings()

    def composite(
        self,
        original_frame: np.ndarray,
        rendered_face: np.ndarray,
        roi: FaceROI,
        scale_info: Optional[ScaleInfo] = None,
    ) -> np.ndarray:
        """
        Place rendered face back into original frame.

        Args:
            original_frame: Original video frame (BGR)
            rendered_face: Rendered character face (BGRA)
            roi: Face ROI in original frame
            scale_info: Optional scale tracking info

        Returns:
            Composited frame
        """
        output = original_frame.copy()

        # Resize rendered face to match ROI
        face_resized = cv2.resize(
            rendered_face,
            (roi.width, roi.height),
            interpolation=cv2.INTER_LANCZOS4,
        )

        # Apply rotation if scale info provided
        if scale_info and abs(scale_info.rotation) > 0.5:
            face_resized = self._apply_rotation(
                face_resized,
                scale_info.rotation,
            )

        # Create mask
        if self.settings.use_feathering:
            mask = self._create_feathered_mask(roi.width, roi.height)
        else:
            mask = np.ones((roi.height, roi.width), dtype=np.float32)

        # Handle RGBA rendered face
        if face_resized.shape[2] == 4:
            alpha = face_resized[:, :, 3:4].astype(float) / 255
            face_rgb = face_resized[:, :, :3]
            mask = mask[:, :, np.newaxis] * alpha
        else:
            face_rgb = face_resized
            mask = mask[:, :, np.newaxis]

        # Color matching
        if self.settings.color_match:
            face_rgb = self._color_match(
                face_rgb,
                output,
                roi,
            )

        # Composite
        y1, y2 = roi.y, roi.y + roi.height
        x1, x2 = roi.x, roi.x + roi.width

        # Clamp to frame bounds
        y1_clamped = max(0, y1)
        y2_clamped = min(output.shape[0], y2)
        x1_clamped = max(0, x1)
        x2_clamped = min(output.shape[1], x2)

        # Calculate offsets in face image
        face_y1 = y1_clamped - y1
        face_y2 = face_y1 + (y2_clamped - y1_clamped)
        face_x1 = x1_clamped - x1
        face_x2 = face_x1 + (x2_clamped - x1_clamped)

        # Extract regions
        original_region = output[y1_clamped:y2_clamped, x1_clamped:x2_clamped].astype(np.float32)
        face_region = face_rgb[face_y1:face_y2, face_x1:face_x2].astype(np.float32)
        mask_region = mask[face_y1:face_y2, face_x1:face_x2]

        # Blend
        if self.settings.blend_mode == "normal":
            blended = original_region * (1 - mask_region) + face_region * mask_region
        elif self.settings.blend_mode == "multiply":
            blended = original_region * (1 - mask_region) + (original_region * face_region / 255) * mask_region
        elif self.settings.blend_mode == "overlay":
            # Overlay blend
            low = 2 * original_region * face_region / 255
            high = 255 - 2 * (255 - original_region) * (255 - face_region) / 255
            overlay = np.where(original_region > 127.5, high, low)
            blended = original_region * (1 - mask_region) + overlay * mask_region
        else:
            blended = original_region * (1 - mask_region) + face_region * mask_region

        output[y1_clamped:y2_clamped, x1_clamped:x2_clamped] = blended.astype(np.uint8)

        return output

    def _create_feathered_mask(
        self,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Create a mask with feathered edges."""
        mask = np.ones((height, width), dtype=np.float32)
        feather = self.settings.feather_pixels

        if feather <= 0:
            return mask

        # Create gradient for edges
        for i in range(feather):
            alpha = i / feather
            # Top edge
            if i < height:
                mask[i, :] = min(mask[i, :].min(), alpha)
            # Bottom edge
            if height - i - 1 >= 0:
                mask[-(i + 1), :] = min(mask[-(i + 1), :].min(), alpha)
            # Left edge
            if i < width:
                mask[:, i] = np.minimum(mask[:, i], alpha)
            # Right edge
            if width - i - 1 >= 0:
                mask[:, -(i + 1)] = np.minimum(mask[:, -(i + 1)], alpha)

        # Apply Gaussian smoothing for better transition
        mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), feather / 2)

        return mask

    def _apply_rotation(
        self,
        image: np.ndarray,
        angle: float,
    ) -> np.ndarray:
        """Apply rotation to image."""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )

        return rotated

    def _color_match(
        self,
        face: np.ndarray,
        background: np.ndarray,
        roi: FaceROI,
    ) -> np.ndarray:
        """Match face colors to background."""
        # Get background region around face
        margin = 20
        y1 = max(0, roi.y - margin)
        y2 = min(background.shape[0], roi.y + roi.height + margin)
        x1 = max(0, roi.x - margin)
        x2 = min(background.shape[1], roi.x + roi.width + margin)

        bg_region = background[y1:y2, x1:x2]

        # Calculate mean color of background edge
        bg_mean = np.mean(bg_region, axis=(0, 1))
        face_mean = np.mean(face, axis=(0, 1))

        # Apply color correction
        correction = bg_mean - face_mean
        corrected = face.astype(np.float32) + correction * 0.3

        return np.clip(corrected, 0, 255).astype(np.uint8)

    def composite_with_tracking(
        self,
        original_frame: np.ndarray,
        rendered_face: np.ndarray,
        scale_info: ScaleInfo,
    ) -> np.ndarray:
        """
        Composite using scale tracking information.

        Args:
            original_frame: Original video frame
            rendered_face: Rendered character face
            scale_info: Scale tracking information

        Returns:
            Composited frame
        """
        return self.composite(
            original_frame,
            rendered_face,
            scale_info.roi,
            scale_info,
        )


class SeamlessCompositor:
    """
    Advanced seamless compositing with edge blending.

    Uses Poisson blending for seamless integration.
    """

    def __init__(self):
        """Initialize seamless compositor."""
        pass

    def composite_seamless(
        self,
        original_frame: np.ndarray,
        rendered_face: np.ndarray,
        roi: FaceROI,
    ) -> np.ndarray:
        """
        Composite using seamless cloning.

        Args:
            original_frame: Original video frame
            rendered_face: Rendered face
            roi: Face ROI

        Returns:
            Seamlessly composited frame
        """
        output = original_frame.copy()

        # Resize face to match ROI
        face_resized = cv2.resize(
            rendered_face,
            (roi.width, roi.height),
        )

        # Convert BGRA to BGR if needed
        if face_resized.shape[2] == 4:
            face_bgr = face_resized[:, :, :3]
            alpha = face_resized[:, :, 3]
        else:
            face_bgr = face_resized
            alpha = np.ones((roi.height, roi.width), dtype=np.uint8) * 255

        # Create mask from alpha
        mask = alpha

        # Calculate center point for seamless clone
        center = (
            roi.x + roi.width // 2,
            roi.y + roi.height // 2,
        )

        # Clamp center to frame bounds
        center = (
            max(roi.width // 2, min(original_frame.shape[1] - roi.width // 2, center[0])),
            max(roi.height // 2, min(original_frame.shape[0] - roi.height // 2, center[1])),
        )

        try:
            output = cv2.seamlessClone(
                face_bgr,
                output,
                mask,
                center,
                cv2.NORMAL_CLONE,
            )
        except cv2.error:
            # Fall back to regular compositing if seamless clone fails
            basic_compositor = Recompositor()
            output = basic_compositor.composite(
                original_frame,
                rendered_face,
                roi,
            )

        return output
