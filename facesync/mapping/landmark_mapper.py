"""
Map facial skeleton landmarks to rig control points.

Handles the translation of tracked facial data to rig-specific
control point movements.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.mapping.rig_loader import CharacterRig, ControlPoint, RigView


@dataclass
class ControlPointDisplacement:
    """
    Displacement for a single control point.

    Attributes:
        name: Control point name
        dx: X displacement (normalized)
        dy: Y displacement (normalized)
        rotation: Rotation in degrees (for rotate type)
        scale: Scale factor (for scale type)
    """
    name: str
    dx: float = 0.0
    dy: float = 0.0
    rotation: float = 0.0
    scale: float = 1.0


class LandmarkMapper:
    """
    Map facial landmarks to rig control point displacements.

    Translates tracked facial data (landmarks, expressions) into
    control point movements for the character rig.
    """

    def __init__(
        self,
        rig: CharacterRig,
        view: str = "front",
        sensitivity: float = 1.0,
    ):
        """
        Initialize landmark mapper.

        Args:
            rig: Character rig to map to
            view: View name to use
            sensitivity: Movement sensitivity multiplier
        """
        self.rig = rig
        self.view_name = view
        self.sensitivity = sensitivity

        self._view = rig.get_view(view)
        if self._view is None:
            raise ValueError(f"View '{view}' not found in rig")

        # Cache rest positions
        self._rest_positions: Dict[str, Tuple[float, float]] = {}
        for name, cp in self._view.control_points.items():
            self._rest_positions[name] = cp.position

        # Calibration offsets
        self._calibration_offsets: Dict[str, Tuple[float, float]] = {}
        self._calibrated = False

    def map_skeleton(
        self,
        skeleton: FacialSkeleton,
    ) -> Dict[str, ControlPointDisplacement]:
        """
        Map facial skeleton to control point displacements.

        Args:
            skeleton: Facial skeleton data for current frame

        Returns:
            Dictionary of control point displacements
        """
        displacements = {}

        for name, control_point in self._view.control_points.items():
            displacement = self._map_control_point(skeleton, control_point)
            displacements[name] = displacement

        # Apply expression-based modifications
        displacements = self._apply_expression_modifiers(skeleton, displacements)

        return displacements

    def _map_control_point(
        self,
        skeleton: FacialSkeleton,
        control_point: ControlPoint,
    ) -> ControlPointDisplacement:
        """Map a single control point from skeleton data."""
        displacement = ControlPointDisplacement(name=control_point.name)

        if not control_point.linked_landmarks:
            return displacement

        # Get average position of linked landmarks
        valid_indices = [
            i for i in control_point.linked_landmarks
            if i < len(skeleton.landmarks_normalized)
        ]

        if not valid_indices:
            return displacement

        landmark_positions = skeleton.landmarks_normalized[valid_indices, :2]
        avg_position = np.mean(landmark_positions, axis=0)

        # Calculate displacement from rest position
        rest_pos = np.array(control_point.position)

        # Apply calibration offset if available
        if self._calibrated and control_point.name in self._calibration_offsets:
            offset = np.array(self._calibration_offsets[control_point.name])
            avg_position = avg_position - offset

        # Calculate displacement
        raw_displacement = avg_position - rest_pos

        # Apply influence radius and sensitivity
        displacement.dx = float(raw_displacement[0] * self.sensitivity)
        displacement.dy = float(raw_displacement[1] * self.sensitivity)

        # Handle rotation/scale for special control points
        if control_point.deformation_type == "rotate":
            displacement.rotation = self._calculate_rotation(
                skeleton, control_point
            )
        elif control_point.deformation_type == "scale":
            displacement.scale = self._calculate_scale(
                skeleton, control_point
            )

        return displacement

    def _calculate_rotation(
        self,
        skeleton: FacialSkeleton,
        control_point: ControlPoint,
    ) -> float:
        """Calculate rotation for a control point."""
        # Use head rotation for rotation-type controls
        _, yaw, roll = skeleton.head_rotation
        return roll * 0.1  # Scale down head roll to subtle rotation

    def _calculate_scale(
        self,
        skeleton: FacialSkeleton,
        control_point: ControlPoint,
    ) -> float:
        """Calculate scale for a control point."""
        # Could be used for breathing effects or other scaling
        return 1.0

    def _apply_expression_modifiers(
        self,
        skeleton: FacialSkeleton,
        displacements: Dict[str, ControlPointDisplacement],
    ) -> Dict[str, ControlPointDisplacement]:
        """Apply expression-specific modifications to displacements."""
        # Eye openness adjustments
        self._apply_eye_modifiers(skeleton, displacements)

        # Eyebrow raise adjustments
        self._apply_eyebrow_modifiers(skeleton, displacements)

        # Mouth shape adjustments
        self._apply_mouth_modifiers(skeleton, displacements)

        # Cheek adjustments
        self._apply_cheek_modifiers(skeleton, displacements)

        return displacements

    def _apply_eye_modifiers(
        self,
        skeleton: FacialSkeleton,
        displacements: Dict[str, ControlPointDisplacement],
    ):
        """Apply eye openness modifications."""
        # Left eye - move upper lid down when closing
        if "left_upper_eyelid" in displacements:
            openness = skeleton.left_eye_openness
            displacements["left_upper_eyelid"].dy += (1 - openness) * 0.02

        if "left_lower_eyelid" in displacements:
            openness = skeleton.left_eye_openness
            displacements["left_lower_eyelid"].dy -= (1 - openness) * 0.01

        # Right eye
        if "right_upper_eyelid" in displacements:
            openness = skeleton.right_eye_openness
            displacements["right_upper_eyelid"].dy += (1 - openness) * 0.02

        if "right_lower_eyelid" in displacements:
            openness = skeleton.right_eye_openness
            displacements["right_lower_eyelid"].dy -= (1 - openness) * 0.01

        # Apply gaze to eye centers
        if "left_eye_center" in displacements:
            gaze_x, gaze_y = skeleton.left_eye_gaze
            displacements["left_eye_center"].dx += gaze_x * 0.01
            displacements["left_eye_center"].dy += gaze_y * 0.005

        if "right_eye_center" in displacements:
            gaze_x, gaze_y = skeleton.right_eye_gaze
            displacements["right_eye_center"].dx += gaze_x * 0.01
            displacements["right_eye_center"].dy += gaze_y * 0.005

    def _apply_eyebrow_modifiers(
        self,
        skeleton: FacialSkeleton,
        displacements: Dict[str, ControlPointDisplacement],
    ):
        """Apply eyebrow raise/furrow modifications."""
        if "left_eyebrow" in displacements:
            raise_amount = skeleton.left_eyebrow_raise
            displacements["left_eyebrow"].dy -= raise_amount * 0.02

        if "right_eyebrow" in displacements:
            raise_amount = skeleton.right_eyebrow_raise
            displacements["right_eyebrow"].dy -= raise_amount * 0.02

        # Inner eyebrows for squeeze/furrow
        if "left_eyebrow_inner" in displacements:
            displacements["left_eyebrow_inner"].dx += skeleton.eyebrow_squeeze * 0.01

        if "right_eyebrow_inner" in displacements:
            displacements["right_eyebrow_inner"].dx -= skeleton.eyebrow_squeeze * 0.01

    def _apply_mouth_modifiers(
        self,
        skeleton: FacialSkeleton,
        displacements: Dict[str, ControlPointDisplacement],
    ):
        """Apply mouth shape modifications."""
        # Mouth opening
        if "mouth_bottom" in displacements:
            displacements["mouth_bottom"].dy += skeleton.mouth_open * 0.03

        if "jaw" in displacements:
            displacements["jaw"].dy += skeleton.jaw_open * 0.04

        # Mouth width (smile)
        if "mouth_corner_left" in displacements:
            displacements["mouth_corner_left"].dx -= skeleton.mouth_wide * 0.015
            # Corners up for smile (negative y)
            # Could use lip_sync_weights for more nuanced control

        if "mouth_corner_right" in displacements:
            displacements["mouth_corner_right"].dx += skeleton.mouth_wide * 0.015

        # Pucker
        if "mouth_top" in displacements:
            displacements["mouth_top"].dx *= (1 - skeleton.mouth_pucker * 0.3)

    def _apply_cheek_modifiers(
        self,
        skeleton: FacialSkeleton,
        displacements: Dict[str, ControlPointDisplacement],
    ):
        """Apply cheek puff modifications."""
        if "left_cheek" in displacements:
            puff = skeleton.left_cheek_puff
            displacements["left_cheek"].dx -= puff * 0.02
            # Cheek puff also moves out slightly in Y

        if "right_cheek" in displacements:
            puff = skeleton.right_cheek_puff
            displacements["right_cheek"].dx += puff * 0.02

    def calibrate(self, skeleton: FacialSkeleton):
        """
        Calibrate mapper with neutral expression skeleton.

        Sets the neutral position offsets so movements are relative
        to the neutral pose.

        Args:
            skeleton: Skeleton with neutral expression
        """
        for name, control_point in self._view.control_points.items():
            if not control_point.linked_landmarks:
                continue

            valid_indices = [
                i for i in control_point.linked_landmarks
                if i < len(skeleton.landmarks_normalized)
            ]

            if valid_indices:
                landmark_positions = skeleton.landmarks_normalized[valid_indices, :2]
                avg_position = np.mean(landmark_positions, axis=0)
                rest_pos = np.array(control_point.position)

                self._calibration_offsets[name] = tuple(avg_position - rest_pos)

        self._calibrated = True

    def set_view(self, view: str):
        """Change the active view."""
        new_view = self.rig.get_view(view)
        if new_view is None:
            raise ValueError(f"View '{view}' not found in rig")

        self.view_name = view
        self._view = new_view

        # Update rest positions
        self._rest_positions.clear()
        for name, cp in self._view.control_points.items():
            self._rest_positions[name] = cp.position

        # Clear calibration (would need recalibration for new view)
        self._calibration_offsets.clear()
        self._calibrated = False

    def get_displacement_array(
        self,
        displacements: Dict[str, ControlPointDisplacement],
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Convert displacements to numpy arrays for batch processing.

        Returns:
            Tuple of (rest_positions, current_positions, control_point_names)
        """
        names = list(displacements.keys())
        rest_positions = np.array([self._rest_positions[n] for n in names])

        current_positions = np.array([
            [
                self._rest_positions[n][0] + displacements[n].dx,
                self._rest_positions[n][1] + displacements[n].dy,
            ]
            for n in names
        ])

        return rest_positions, current_positions, names

    @property
    def view(self) -> RigView:
        """Get current view."""
        return self._view

    @property
    def is_calibrated(self) -> bool:
        """Check if mapper is calibrated."""
        return self._calibrated
