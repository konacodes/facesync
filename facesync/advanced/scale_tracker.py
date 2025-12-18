"""
Track face size and position for recompositing.

Maintains tracking information needed to composite rendered
face back onto original body footage.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np

from facesync.advanced.body_detector import FaceROI


@dataclass
class ScaleInfo:
    """
    Scale and position information for a frame.

    Attributes:
        frame_number: Frame index
        roi: Face ROI in original frame
        scale_factor: Scale relative to reference
        offset: (x, y) offset from reference position
        rotation: Rotation angle (degrees)
    """
    frame_number: int
    roi: FaceROI
    scale_factor: float = 1.0
    offset: Tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0


class ScaleTracker:
    """
    Track face size for recompositing rendered face back to body.

    Maintains a history of face positions and scales for smooth
    recompositing.
    """

    def __init__(
        self,
        reference_size: Optional[Tuple[int, int]] = None,
        temporal_smoothing: float = 0.3,
        history_size: int = 30,
    ):
        """
        Initialize scale tracker.

        Args:
            reference_size: Reference face size for scale normalization
            temporal_smoothing: Smoothing factor (0-1)
            history_size: Number of frames to keep in history
        """
        self.reference_size = reference_size
        self.temporal_smoothing = temporal_smoothing
        self.history_size = history_size

        self._history: Deque[ScaleInfo] = deque(maxlen=history_size)
        self._reference_roi: Optional[FaceROI] = None
        self._smooth_scale: float = 1.0
        self._smooth_offset: Tuple[float, float] = (0.0, 0.0)

    def update(
        self,
        frame_number: int,
        roi: FaceROI,
        head_rotation: Optional[Tuple[float, float, float]] = None,
    ) -> ScaleInfo:
        """
        Update tracker with new frame data.

        Args:
            frame_number: Current frame number
            roi: Face ROI in current frame
            head_rotation: Optional (pitch, yaw, roll)

        Returns:
            ScaleInfo for this frame
        """
        # Set reference on first frame
        if self._reference_roi is None:
            self._reference_roi = roi
            if self.reference_size is None:
                self.reference_size = (roi.width, roi.height)

        # Calculate scale relative to reference
        scale_factor = self._calculate_scale(roi)

        # Calculate offset from reference position
        offset = self._calculate_offset(roi)

        # Apply temporal smoothing
        alpha = 1.0 - self.temporal_smoothing
        self._smooth_scale = alpha * scale_factor + (1 - alpha) * self._smooth_scale
        self._smooth_offset = (
            alpha * offset[0] + (1 - alpha) * self._smooth_offset[0],
            alpha * offset[1] + (1 - alpha) * self._smooth_offset[1],
        )

        # Calculate rotation from head pose
        rotation = 0.0
        if head_rotation:
            _, _, roll = head_rotation
            rotation = roll

        info = ScaleInfo(
            frame_number=frame_number,
            roi=roi,
            scale_factor=self._smooth_scale,
            offset=self._smooth_offset,
            rotation=rotation,
        )

        self._history.append(info)
        return info

    def _calculate_scale(self, roi: FaceROI) -> float:
        """Calculate scale factor relative to reference."""
        if self._reference_roi is None:
            return 1.0

        ref_area = self._reference_roi.width * self._reference_roi.height
        current_area = roi.width * roi.height

        if ref_area == 0:
            return 1.0

        # Use square root for linear scale
        return np.sqrt(current_area / ref_area)

    def _calculate_offset(self, roi: FaceROI) -> Tuple[float, float]:
        """Calculate offset from reference position."""
        if self._reference_roi is None:
            return (0.0, 0.0)

        ref_center = self._reference_roi.center
        current_center = roi.center

        return (
            current_center[0] - ref_center[0],
            current_center[1] - ref_center[1],
        )

    def get_scale_info(self, frame_number: int) -> Optional[ScaleInfo]:
        """
        Get scale info for a specific frame.

        Args:
            frame_number: Frame to look up

        Returns:
            ScaleInfo or None if not tracked
        """
        for info in self._history:
            if info.frame_number == frame_number:
                return info
        return None

    def interpolate(
        self,
        frame_number: int,
    ) -> Optional[ScaleInfo]:
        """
        Interpolate scale info for frames not directly tracked.

        Args:
            frame_number: Target frame number

        Returns:
            Interpolated ScaleInfo or None
        """
        if not self._history:
            return None

        # Find surrounding frames
        before = None
        after = None

        for info in self._history:
            if info.frame_number <= frame_number:
                before = info
            if info.frame_number >= frame_number and after is None:
                after = info
                break

        if before is None and after is None:
            return None

        if before is None:
            return after
        if after is None:
            return before

        if before.frame_number == after.frame_number:
            return before

        # Interpolate
        t = (frame_number - before.frame_number) / (after.frame_number - before.frame_number)

        scale = before.scale_factor + t * (after.scale_factor - before.scale_factor)
        offset = (
            before.offset[0] + t * (after.offset[0] - before.offset[0]),
            before.offset[1] + t * (after.offset[1] - before.offset[1]),
        )
        rotation = before.rotation + t * (after.rotation - before.rotation)

        # Interpolate ROI
        x = int(before.roi.x + t * (after.roi.x - before.roi.x))
        y = int(before.roi.y + t * (after.roi.y - before.roi.y))
        w = int(before.roi.width + t * (after.roi.width - before.roi.width))
        h = int(before.roi.height + t * (after.roi.height - before.roi.height))

        roi = FaceROI(
            x=x, y=y, width=w, height=h,
            original_frame_size=before.roi.original_frame_size,
            confidence=(before.roi.confidence + after.roi.confidence) / 2,
        )

        return ScaleInfo(
            frame_number=frame_number,
            roi=roi,
            scale_factor=scale,
            offset=offset,
            rotation=rotation,
        )

    def get_average_scale(self) -> float:
        """Get average scale factor from history."""
        if not self._history:
            return 1.0
        return np.mean([info.scale_factor for info in self._history])

    def get_scale_range(self) -> Tuple[float, float]:
        """Get min and max scale from history."""
        if not self._history:
            return (1.0, 1.0)
        scales = [info.scale_factor for info in self._history]
        return (min(scales), max(scales))

    def set_reference(self, roi: FaceROI):
        """Manually set reference ROI."""
        self._reference_roi = roi
        self.reference_size = (roi.width, roi.height)

    def reset(self):
        """Reset tracker state."""
        self._history.clear()
        self._reference_roi = None
        self._smooth_scale = 1.0
        self._smooth_offset = (0.0, 0.0)

    @property
    def history(self) -> List[ScaleInfo]:
        """Get tracking history."""
        return list(self._history)
