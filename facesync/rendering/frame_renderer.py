"""
Frame rendering for individual animation frames.

Handles rendering of deformed character rigs to final output frames.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.mapping.rig_loader import CharacterRig
from facesync.mapping.multi_view_handler import MultiViewHandler


@dataclass
class RenderSettings:
    """
    Settings for frame rendering.

    Attributes:
        output_size: Output frame size (width, height)
        background_color: Background color (B, G, R, A)
        use_antialiasing: Enable antialiasing
        quality: Render quality (0-100)
        preserve_alpha: Keep alpha channel in output
    """
    output_size: Optional[Tuple[int, int]] = None
    background_color: Tuple[int, int, int, int] = (255, 255, 255, 255)
    use_antialiasing: bool = True
    quality: int = 95
    preserve_alpha: bool = False


class FrameRenderer:
    """
    Render individual frames of character animation.

    Takes facial skeleton data and character rig, produces
    rendered output frames.
    """

    def __init__(
        self,
        rig: CharacterRig,
        settings: Optional[RenderSettings] = None,
    ):
        """
        Initialize frame renderer.

        Args:
            rig: Character rig to render
            settings: Render settings
        """
        self.rig = rig
        self.settings = settings or RenderSettings()

        self._multi_view = MultiViewHandler(rig)
        self._frame_count = 0

    def render(
        self,
        skeleton: FacialSkeleton,
        view: Optional[str] = None,
    ) -> np.ndarray:
        """
        Render a single frame.

        Args:
            skeleton: Facial skeleton data for this frame
            view: Force specific view, or None for auto-selection

        Returns:
            Rendered frame as numpy array (BGRA or BGR)
        """
        # Render through multi-view handler
        if view:
            frame = self._multi_view.render(skeleton, force_view=view)
        else:
            frame = self._multi_view.render(skeleton)

        # Apply post-processing
        frame = self._post_process(frame)

        self._frame_count += 1
        return frame

    def render_batch(
        self,
        skeletons: list,
        view: Optional[str] = None,
    ) -> list:
        """
        Render multiple frames.

        Args:
            skeletons: List of facial skeletons
            view: Force specific view

        Returns:
            List of rendered frames
        """
        return [self.render(s, view) for s in skeletons]

    def _post_process(self, frame: np.ndarray) -> np.ndarray:
        """Apply post-processing to rendered frame."""
        # Resize if needed
        if self.settings.output_size:
            target_w, target_h = self.settings.output_size
            if frame.shape[:2][::-1] != (target_w, target_h):
                interpolation = (
                    cv2.INTER_LANCZOS4 if self.settings.use_antialiasing
                    else cv2.INTER_LINEAR
                )
                frame = cv2.resize(
                    frame,
                    (target_w, target_h),
                    interpolation=interpolation,
                )

        # Apply background color for transparent areas
        if frame.shape[2] == 4 and not self.settings.preserve_alpha:
            # Create background
            background = np.full(
                frame.shape[:2] + (4,),
                self.settings.background_color,
                dtype=np.uint8,
            )

            # Alpha composite
            alpha = frame[:, :, 3:4].astype(float) / 255
            frame = (
                frame[:, :, :3].astype(float) * alpha +
                background[:, :, :3].astype(float) * (1 - alpha)
            ).astype(np.uint8)

        return frame

    def set_output_size(self, width: int, height: int):
        """Set output frame size."""
        self.settings.output_size = (width, height)

    def set_background_color(self, color: Tuple[int, int, int, int]):
        """Set background color (B, G, R, A)."""
        self.settings.background_color = color

    @property
    def multi_view_handler(self) -> MultiViewHandler:
        """Get the multi-view handler."""
        return self._multi_view

    @property
    def rendered_frames(self) -> int:
        """Get number of frames rendered."""
        return self._frame_count

    def reset(self):
        """Reset frame counter."""
        self._frame_count = 0


class PreviewRenderer:
    """
    Fast preview renderer for real-time display.

    Optimized for speed over quality for live preview.
    """

    def __init__(
        self,
        rig: CharacterRig,
        preview_size: Tuple[int, int] = (640, 480),
    ):
        """
        Initialize preview renderer.

        Args:
            rig: Character rig
            preview_size: Preview window size
        """
        self.rig = rig
        self.preview_size = preview_size

        settings = RenderSettings(
            output_size=preview_size,
            use_antialiasing=False,
            quality=70,
        )
        self._renderer = FrameRenderer(rig, settings)

    def render(self, skeleton: FacialSkeleton) -> np.ndarray:
        """Render preview frame."""
        return self._renderer.render(skeleton)

    def show(
        self,
        skeleton: FacialSkeleton,
        window_name: str = "FaceSync Preview",
    ):
        """
        Render and display preview.

        Args:
            skeleton: Facial skeleton data
            window_name: OpenCV window name
        """
        frame = self.render(skeleton)

        # Convert BGRA to BGR for display
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        cv2.imshow(window_name, frame)


class DebugRenderer:
    """
    Debug renderer that overlays skeleton and tracking data.
    """

    def __init__(
        self,
        rig: CharacterRig,
        show_landmarks: bool = True,
        show_control_points: bool = True,
        show_info: bool = True,
    ):
        """
        Initialize debug renderer.

        Args:
            rig: Character rig
            show_landmarks: Draw facial landmarks
            show_control_points: Draw rig control points
            show_info: Show tracking info text
        """
        self.rig = rig
        self.show_landmarks = show_landmarks
        self.show_control_points = show_control_points
        self.show_info = show_info

        self._renderer = FrameRenderer(rig)

    def render(
        self,
        skeleton: FacialSkeleton,
        input_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Render with debug overlays.

        Args:
            skeleton: Facial skeleton data
            input_frame: Optional input video frame

        Returns:
            Rendered frame with debug overlays
        """
        frame = self._renderer.render(skeleton)

        # Ensure BGR for drawing
        if frame.shape[2] == 4:
            debug_frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            debug_frame = frame.copy()

        h, w = debug_frame.shape[:2]

        if self.show_control_points:
            self._draw_control_points(debug_frame, skeleton, w, h)

        if self.show_info:
            self._draw_info(debug_frame, skeleton)

        # If input frame provided, show side by side
        if input_frame is not None:
            return self._create_side_by_side(input_frame, debug_frame, skeleton)

        return debug_frame

    def _draw_control_points(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        width: int,
        height: int,
    ):
        """Draw control points on frame."""
        view = self._renderer.multi_view_handler._deformation_engine.rig.default_view
        if view is None:
            return

        for name, cp in view.control_points.items():
            x = int(cp.position[0] * width)
            y = int(cp.position[1] * height)

            # Draw control point
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            cv2.circle(frame, (x, y), 7, (0, 200, 0), 1)

    def _draw_info(self, frame: np.ndarray, skeleton: FacialSkeleton):
        """Draw tracking info on frame."""
        h, w = frame.shape[:2]

        info_lines = [
            f"Frame: {skeleton.frame_number}",
            f"Eyes: L={skeleton.left_eye_openness:.2f} R={skeleton.right_eye_openness:.2f}",
            f"Mouth: {skeleton.mouth_open:.2f}",
            f"Viseme: {skeleton.current_viseme}",
            f"Head: P={skeleton.head_rotation[0]:.1f} Y={skeleton.head_rotation[1]:.1f}",
        ]

        y_offset = 20
        for line in info_lines:
            cv2.putText(
                frame, line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1,
            )
            y_offset += 20

    def _create_side_by_side(
        self,
        input_frame: np.ndarray,
        output_frame: np.ndarray,
        skeleton: FacialSkeleton,
    ) -> np.ndarray:
        """Create side-by-side comparison view."""
        # Ensure same height
        h1, w1 = input_frame.shape[:2]
        h2, w2 = output_frame.shape[:2]

        target_h = max(h1, h2)

        if h1 != target_h:
            scale = target_h / h1
            input_frame = cv2.resize(input_frame, (int(w1 * scale), target_h))

        if h2 != target_h:
            scale = target_h / h2
            output_frame = cv2.resize(output_frame, (int(w2 * scale), target_h))

        # Ensure same number of channels
        if len(input_frame.shape) == 2:
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_GRAY2BGR)
        if input_frame.shape[2] == 4:
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGRA2BGR)
        if output_frame.shape[2] == 4:
            output_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGRA2BGR)

        # Draw landmarks on input frame
        if self.show_landmarks:
            for i, landmark in enumerate(skeleton.landmarks_pixel[:468]):
                x, y = int(landmark[0]), int(landmark[1])
                # Scale to input frame size
                x = int(x * input_frame.shape[1] / skeleton.landmarks_pixel.max())
                y = int(y * input_frame.shape[0] / skeleton.landmarks_pixel.max())
                cv2.circle(input_frame, (x, y), 1, (0, 255, 0), -1)

        # Concatenate horizontally
        return np.hstack([input_frame, output_frame])
