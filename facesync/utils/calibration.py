"""
Character rig calibration tools.

Provides interactive and automatic calibration for mapping
facial landmarks to character rig control points.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import json
import numpy as np

from facesync.mapping.rig_loader import CharacterRig, ControlPoint, RigLoader, RigView
from facesync.skeleton.facial_skeleton import FacialSkeleton, LandmarkIndices


@dataclass
class CalibrationPoint:
    """
    A calibration point for rig setup.

    Attributes:
        name: Point name
        rig_position: Position in rig image (normalized 0-1)
        landmark_indices: Associated MediaPipe landmark indices
        weight: Influence weight
    """
    name: str
    rig_position: Tuple[float, float]
    landmark_indices: List[int]
    weight: float = 1.0


class RigCalibrator:
    """
    Interactive rig calibration tool.

    Allows placing control points on character images and
    associating them with facial landmarks.
    """

    # Default landmark associations
    DEFAULT_ASSOCIATIONS = {
        "left_eye": LandmarkIndices.LEFT_IRIS,
        "right_eye": LandmarkIndices.RIGHT_IRIS,
        "left_eyebrow": LandmarkIndices.LEFT_EYEBROW[:5],
        "right_eyebrow": LandmarkIndices.RIGHT_EYEBROW[:5],
        "nose_tip": [4],
        "left_mouth_corner": [61],
        "right_mouth_corner": [291],
        "upper_lip": [13],
        "lower_lip": [14],
        "chin": [152],
        "left_cheek": LandmarkIndices.LEFT_CHEEK[:3],
        "right_cheek": LandmarkIndices.RIGHT_CHEEK[:3],
    }

    def __init__(self, image_path: Union[str, Path]):
        """
        Initialize calibrator with character image.

        Args:
            image_path: Path to character image
        """
        self.image_path = Path(image_path)
        self.image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Ensure BGRA
        if len(self.image.shape) == 2:
            self.image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGRA)
        elif self.image.shape[2] == 3:
            self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2BGRA)

        self._points: Dict[str, CalibrationPoint] = {}
        self._selected_point: Optional[str] = None
        self._window_name = "Rig Calibrator"
        self._running = False

    def run(self):
        """Run interactive calibration GUI."""
        self._running = True

        cv2.namedWindow(self._window_name)
        cv2.setMouseCallback(self._window_name, self._mouse_callback)

        print("Rig Calibrator Controls:")
        print("  Click: Place/move selected control point")
        print("  1-9: Select control point type")
        print("  D: Delete selected point")
        print("  S: Save and exit")
        print("  Q: Quit without saving")
        print()
        print("Point types:")
        for i, name in enumerate(list(self.DEFAULT_ASSOCIATIONS.keys())[:9], 1):
            print(f"  {i}: {name}")

        while self._running:
            display = self._draw_interface()
            cv2.imshow(self._window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                self._running = False
            elif key == ord('s'):
                return True
            elif key == ord('d'):
                if self._selected_point and self._selected_point in self._points:
                    del self._points[self._selected_point]
                    self._selected_point = None
            elif ord('1') <= key <= ord('9'):
                idx = key - ord('1')
                point_names = list(self.DEFAULT_ASSOCIATIONS.keys())
                if idx < len(point_names):
                    self._selected_point = point_names[idx]

        cv2.destroyWindow(self._window_name)
        return False

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN and self._selected_point:
            h, w = self.image.shape[:2]
            norm_x = x / w
            norm_y = y / h

            landmarks = self.DEFAULT_ASSOCIATIONS.get(self._selected_point, [])

            self._points[self._selected_point] = CalibrationPoint(
                name=self._selected_point,
                rig_position=(norm_x, norm_y),
                landmark_indices=landmarks,
            )

    def _draw_interface(self) -> np.ndarray:
        """Draw calibration interface."""
        display = self.image[:, :, :3].copy()  # Remove alpha for display
        h, w = display.shape[:2]

        # Draw existing points
        for name, point in self._points.items():
            px = int(point.rig_position[0] * w)
            py = int(point.rig_position[1] * h)

            color = (0, 255, 0) if name == self._selected_point else (255, 255, 0)
            cv2.circle(display, (px, py), 8, color, 2)
            cv2.circle(display, (px, py), 3, color, -1)

            # Label
            cv2.putText(
                display, name,
                (px + 10, py - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, color, 1,
            )

        # Draw info panel
        info_y = 20
        cv2.putText(
            display,
            f"Selected: {self._selected_point or 'None'}",
            (10, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2,
        )

        return display

    def save(self, output_path: Union[str, Path]):
        """
        Save calibration as rig configuration.

        Args:
            output_path: Path for output JSON file
        """
        output_path = Path(output_path)

        control_points = {}
        for name, point in self._points.items():
            control_points[name] = {
                "position": list(point.rig_position),
                "linked_landmarks": point.landmark_indices,
                "influence_radius": 0.05,
                "deformation_type": "translate",
            }

        rig_config = {
            "name": self.image_path.stem,
            "views": {
                "front": {
                    "image": self.image_path.name,
                    "control_points": control_points,
                }
            }
        }

        with open(output_path, "w") as f:
            json.dump(rig_config, f, indent=2)

        print(f"Saved rig configuration to: {output_path}")

    def load(self, config_path: Union[str, Path]):
        """
        Load existing calibration.

        Args:
            config_path: Path to rig configuration JSON
        """
        config_path = Path(config_path)

        with open(config_path, "r") as f:
            config = json.load(f)

        views = config.get("views", {})
        if "front" in views:
            for name, cp_data in views["front"].get("control_points", {}).items():
                self._points[name] = CalibrationPoint(
                    name=name,
                    rig_position=tuple(cp_data["position"]),
                    landmark_indices=cp_data.get("linked_landmarks", []),
                )


class AutoCalibrator:
    """
    Automatic rig calibration using facial features.

    Analyzes character image to suggest control point placements.
    """

    def __init__(self):
        """Initialize auto calibrator."""
        pass

    def calibrate(
        self,
        image: np.ndarray,
    ) -> Dict[str, CalibrationPoint]:
        """
        Automatically calibrate control points from image.

        Uses face detection on the character image to estimate
        control point positions.

        Args:
            image: Character image (BGR or BGRA)

        Returns:
            Dictionary of suggested calibration points
        """
        # Try to detect face in character image
        try:
            import mediapipe as mp

            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                min_detection_confidence=0.3,
            ) as face_mesh:

                # Convert to RGB
                if image.shape[2] == 4:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
                else:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                results = face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    return self._extract_points(
                        results.multi_face_landmarks[0],
                        image.shape[:2],
                    )

        except ImportError:
            pass

        # Return default positions if detection fails
        return self._default_points()

    def _extract_points(
        self,
        landmarks,
        image_size: Tuple[int, int],
    ) -> Dict[str, CalibrationPoint]:
        """Extract calibration points from detected landmarks."""
        h, w = image_size
        points = {}

        # Map detected landmarks to control points
        landmark_mapping = {
            "left_eye": [468, 469, 470, 471, 472],  # Iris
            "right_eye": [473, 474, 475, 476, 477],
            "left_eyebrow": [70, 63, 105, 66, 107],
            "right_eyebrow": [300, 293, 334, 296, 336],
            "nose_tip": [4],
            "left_mouth_corner": [61],
            "right_mouth_corner": [291],
            "upper_lip": [13],
            "lower_lip": [14],
            "chin": [152],
        }

        for name, indices in landmark_mapping.items():
            # Average position of landmark group
            positions = []
            for idx in indices:
                if idx < len(landmarks.landmark):
                    lm = landmarks.landmark[idx]
                    positions.append((lm.x, lm.y))

            if positions:
                avg_x = sum(p[0] for p in positions) / len(positions)
                avg_y = sum(p[1] for p in positions) / len(positions)

                points[name] = CalibrationPoint(
                    name=name,
                    rig_position=(avg_x, avg_y),
                    landmark_indices=indices,
                )

        return points

    def _default_points(self) -> Dict[str, CalibrationPoint]:
        """Return default control point positions."""
        return {
            "left_eye": CalibrationPoint(
                "left_eye", (0.35, 0.35),
                LandmarkIndices.LEFT_IRIS,
            ),
            "right_eye": CalibrationPoint(
                "right_eye", (0.65, 0.35),
                LandmarkIndices.RIGHT_IRIS,
            ),
            "nose_tip": CalibrationPoint(
                "nose_tip", (0.5, 0.55),
                [4],
            ),
            "left_mouth_corner": CalibrationPoint(
                "left_mouth_corner", (0.4, 0.72),
                [61],
            ),
            "right_mouth_corner": CalibrationPoint(
                "right_mouth_corner", (0.6, 0.72),
                [291],
            ),
        }


class LiveCalibrator:
    """
    Calibrate rig using live video feed.

    Matches live facial movements to character rig for
    real-time calibration.
    """

    def __init__(
        self,
        rig: CharacterRig,
        camera_id: int = 0,
    ):
        """
        Initialize live calibrator.

        Args:
            rig: Character rig to calibrate
            camera_id: Camera device ID
        """
        self.rig = rig
        self.camera_id = camera_id
        self._neutral_skeleton: Optional[FacialSkeleton] = None

    def capture_neutral(self) -> bool:
        """
        Capture neutral expression for calibration.

        Returns:
            True if capture succeeded
        """
        from facesync.core.landmark_extractor import LandmarkExtractor

        cap = cv2.VideoCapture(self.camera_id)
        extractor = LandmarkExtractor()

        print("Look at the camera with a neutral expression.")
        print("Press SPACE to capture, Q to cancel.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = extractor.extract(frame)

            if result:
                # Draw landmarks
                for lm in result.landmarks_pixel:
                    cv2.circle(
                        frame,
                        (int(lm[0]), int(lm[1])),
                        1, (0, 255, 0), -1,
                    )

            cv2.imshow("Capture Neutral", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and result:
                # Create skeleton from result
                self._neutral_skeleton = FacialSkeleton(
                    frame_number=0,
                    timestamp_ms=0,
                    landmarks_normalized=result.landmarks_normalized,
                    landmarks_pixel=result.landmarks_pixel,
                    detection_confidence=result.confidence,
                    landmark_confidence=result.confidence,
                )
                print("Neutral expression captured!")
                break
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyWindow("Capture Neutral")
        extractor.close()

        return self._neutral_skeleton is not None

    @property
    def neutral_skeleton(self) -> Optional[FacialSkeleton]:
        """Get captured neutral skeleton."""
        return self._neutral_skeleton
