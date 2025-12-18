"""
Debug visualization utilities.

Provides visualization tools for debugging facial tracking,
skeleton data, and animation results.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton, LandmarkIndices


class Visualizer:
    """
    Visualization utilities for debugging and preview.

    Provides methods for drawing landmarks, expressions,
    tracking data, and comparison views.
    """

    # Colors for different facial regions (BGR)
    COLORS = {
        "face_oval": (0, 255, 255),    # Yellow
        "left_eye": (255, 0, 0),       # Blue
        "right_eye": (255, 0, 0),      # Blue
        "left_eyebrow": (0, 165, 255), # Orange
        "right_eyebrow": (0, 165, 255),
        "nose": (0, 255, 0),           # Green
        "lips_outer": (0, 0, 255),     # Red
        "lips_inner": (128, 0, 255),   # Pink
        "left_iris": (255, 255, 0),    # Cyan
        "right_iris": (255, 255, 0),
        "default": (255, 255, 255),    # White
    }

    def __init__(
        self,
        draw_indices: bool = False,
        point_size: int = 2,
        line_thickness: int = 1,
    ):
        """
        Initialize visualizer.

        Args:
            draw_indices: Draw landmark index numbers
            point_size: Radius of landmark points
            line_thickness: Thickness of connection lines
        """
        self.draw_indices = draw_indices
        self.point_size = point_size
        self.line_thickness = line_thickness

    def draw_landmarks(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        color: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Draw facial landmarks on frame.

        Args:
            frame: BGR image
            skeleton: Facial skeleton with landmarks
            color: Optional override color

        Returns:
            Frame with landmarks drawn
        """
        output = frame.copy()

        # Draw landmarks by region for better visualization
        regions = {
            "face_oval": LandmarkIndices.FACE_OVAL,
            "left_eye": LandmarkIndices.LEFT_EYE,
            "right_eye": LandmarkIndices.RIGHT_EYE,
            "left_eyebrow": LandmarkIndices.LEFT_EYEBROW,
            "right_eyebrow": LandmarkIndices.RIGHT_EYEBROW,
            "lips_outer": LandmarkIndices.LIPS_OUTER_UPPER + LandmarkIndices.LIPS_OUTER_LOWER,
        }

        for region_name, indices in regions.items():
            region_color = color or self.COLORS.get(region_name, self.COLORS["default"])
            self._draw_region(output, skeleton, indices, region_color)

        # Draw iris if available
        if skeleton.landmarks_normalized.shape[0] > 468:
            self._draw_region(
                output, skeleton,
                LandmarkIndices.LEFT_IRIS,
                self.COLORS["left_iris"],
            )
            self._draw_region(
                output, skeleton,
                LandmarkIndices.RIGHT_IRIS,
                self.COLORS["right_iris"],
            )

        return output

    def _draw_region(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        indices: List[int],
        color: Tuple[int, int, int],
    ):
        """Draw a specific landmark region."""
        for idx in indices:
            if idx < len(skeleton.landmarks_pixel):
                x, y = int(skeleton.landmarks_pixel[idx, 0]), int(skeleton.landmarks_pixel[idx, 1])
                cv2.circle(frame, (x, y), self.point_size, color, -1)

                if self.draw_indices:
                    cv2.putText(
                        frame, str(idx),
                        (x + 3, y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.2, color, 1,
                    )

    def draw_connections(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
    ) -> np.ndarray:
        """
        Draw connections between landmarks.

        Args:
            frame: BGR image
            skeleton: Facial skeleton

        Returns:
            Frame with connections drawn
        """
        output = frame.copy()

        # Define connection pairs for different regions
        connections = {
            "face_oval": list(zip(LandmarkIndices.FACE_OVAL, LandmarkIndices.FACE_OVAL[1:] + [LandmarkIndices.FACE_OVAL[0]])),
            "left_eye": list(zip(LandmarkIndices.LEFT_EYE, LandmarkIndices.LEFT_EYE[1:] + [LandmarkIndices.LEFT_EYE[0]])),
            "right_eye": list(zip(LandmarkIndices.RIGHT_EYE, LandmarkIndices.RIGHT_EYE[1:] + [LandmarkIndices.RIGHT_EYE[0]])),
        }

        for region_name, pairs in connections.items():
            color = self.COLORS.get(region_name, self.COLORS["default"])
            for i1, i2 in pairs:
                if i1 < len(skeleton.landmarks_pixel) and i2 < len(skeleton.landmarks_pixel):
                    p1 = (int(skeleton.landmarks_pixel[i1, 0]), int(skeleton.landmarks_pixel[i1, 1]))
                    p2 = (int(skeleton.landmarks_pixel[i2, 0]), int(skeleton.landmarks_pixel[i2, 1]))
                    cv2.line(output, p1, p2, color, self.line_thickness)

        return output

    def draw_tracking_info(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        position: Tuple[int, int] = (10, 30),
    ) -> np.ndarray:
        """
        Draw tracking information overlay.

        Args:
            frame: BGR image
            skeleton: Facial skeleton
            position: Top-left position for text

        Returns:
            Frame with info overlay
        """
        output = frame.copy()
        x, y = position
        line_height = 20

        info_lines = [
            f"Frame: {skeleton.frame_number}",
            f"Confidence: {skeleton.detection_confidence:.2f}",
            "",
            f"Eyes: L={skeleton.left_eye_openness:.2f} R={skeleton.right_eye_openness:.2f}",
            f"Blink: {skeleton.blink_state}",
            f"Winking: {skeleton.is_winking} ({skeleton.wink_eye or '-'})",
            "",
            f"Mouth: open={skeleton.mouth_open:.2f} wide={skeleton.mouth_wide:.2f}",
            f"Viseme: {skeleton.current_viseme}",
            "",
            f"Brows: L={skeleton.left_eyebrow_raise:.2f} R={skeleton.right_eyebrow_raise:.2f}",
            f"Squeeze: {skeleton.eyebrow_squeeze:.2f}",
            "",
            f"Head: P={skeleton.head_rotation[0]:.1f} Y={skeleton.head_rotation[1]:.1f} R={skeleton.head_rotation[2]:.1f}",
        ]

        for i, line in enumerate(info_lines):
            cv2.putText(
                output, line,
                (x, y + i * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1,
            )

        return output

    def draw_expression_bars(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        position: Tuple[int, int] = (10, 300),
    ) -> np.ndarray:
        """
        Draw expression values as bar charts.

        Args:
            frame: BGR image
            skeleton: Facial skeleton
            position: Top-left position

        Returns:
            Frame with expression bars
        """
        output = frame.copy()
        x, y = position
        bar_width = 100
        bar_height = 15
        spacing = 20

        expressions = [
            ("L Eye", skeleton.left_eye_openness),
            ("R Eye", skeleton.right_eye_openness),
            ("Mouth", skeleton.mouth_open),
            ("Smile", skeleton.mouth_wide),
            ("L Brow", (skeleton.left_eyebrow_raise + 1) / 2),
            ("R Brow", (skeleton.right_eyebrow_raise + 1) / 2),
        ]

        for i, (name, value) in enumerate(expressions):
            bar_y = y + i * spacing

            # Label
            cv2.putText(
                output, name,
                (x, bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1,
            )

            # Background bar
            cv2.rectangle(
                output,
                (x + 50, bar_y),
                (x + 50 + bar_width, bar_y + bar_height),
                (50, 50, 50), -1,
            )

            # Value bar
            fill_width = int(bar_width * min(1.0, max(0.0, value)))
            cv2.rectangle(
                output,
                (x + 50, bar_y),
                (x + 50 + fill_width, bar_y + bar_height),
                (0, 255, 0), -1,
            )

        return output

    def draw_viseme_weights(
        self,
        frame: np.ndarray,
        skeleton: FacialSkeleton,
        position: Tuple[int, int] = (10, 450),
    ) -> np.ndarray:
        """
        Draw viseme weight distribution.

        Args:
            frame: BGR image
            skeleton: Facial skeleton
            position: Top-left position

        Returns:
            Frame with viseme visualization
        """
        output = frame.copy()
        x, y = position
        bar_width = 60
        bar_height = 12
        spacing = 16

        for i, (viseme, weight) in enumerate(skeleton.lip_sync_weights.items()):
            bar_y = y + i * spacing

            # Label
            cv2.putText(
                output, viseme,
                (x, bar_y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (255, 255, 255), 1,
            )

            # Bar
            fill_width = int(bar_width * weight)
            cv2.rectangle(
                output,
                (x + 30, bar_y),
                (x + 30 + fill_width, bar_y + bar_height),
                (0, 255, 255), -1,
            )

        return output

    def create_comparison_view(
        self,
        input_frame: np.ndarray,
        output_frame: np.ndarray,
        skeleton: Optional[FacialSkeleton] = None,
    ) -> np.ndarray:
        """
        Create side-by-side comparison view.

        Args:
            input_frame: Original video frame
            output_frame: Rendered output frame
            skeleton: Optional skeleton for overlay

        Returns:
            Combined comparison view
        """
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

        # Ensure 3 channels
        if len(input_frame.shape) == 2:
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_GRAY2BGR)
        if input_frame.shape[2] == 4:
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGRA2BGR)
        if output_frame.shape[2] == 4:
            output_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGRA2BGR)

        # Draw landmarks on input if skeleton provided
        if skeleton:
            input_frame = self.draw_landmarks(input_frame, skeleton)

        # Concatenate
        return np.hstack([input_frame, output_frame])


class SkeletonVisualizer:
    """
    Visualize skeleton data as standalone diagram.
    """

    def __init__(
        self,
        canvas_size: Tuple[int, int] = (400, 500),
    ):
        """
        Initialize skeleton visualizer.

        Args:
            canvas_size: (width, height) of output canvas
        """
        self.canvas_size = canvas_size

    def render(
        self,
        skeleton: FacialSkeleton,
        background_color: Tuple[int, int, int] = (30, 30, 30),
    ) -> np.ndarray:
        """
        Render skeleton as standalone visualization.

        Args:
            skeleton: Facial skeleton to visualize
            background_color: Background color (BGR)

        Returns:
            Visualization image
        """
        w, h = self.canvas_size
        canvas = np.full((h, w, 3), background_color, dtype=np.uint8)

        # Scale landmarks to canvas
        landmarks = skeleton.landmarks_normalized[:, :2].copy()

        # Center and scale
        min_vals = landmarks.min(axis=0)
        max_vals = landmarks.max(axis=0)
        range_vals = max_vals - min_vals

        if range_vals.max() > 0:
            landmarks = (landmarks - min_vals) / range_vals.max()
            landmarks = landmarks * 0.8 + 0.1  # Add margin

        landmarks[:, 0] *= w
        landmarks[:, 1] *= h

        # Draw all landmarks
        for x, y in landmarks:
            cv2.circle(canvas, (int(x), int(y)), 2, (0, 255, 0), -1)

        # Add info text
        info = [
            f"Frame: {skeleton.frame_number}",
            f"Eyes: {skeleton.blink_state}",
            f"Viseme: {skeleton.current_viseme}",
        ]

        for i, text in enumerate(info):
            cv2.putText(
                canvas, text,
                (10, 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1,
            )

        return canvas
