"""
Multi-view handling for character rigs with multiple angles.

Automatically selects appropriate view based on head rotation
with smooth blending between views.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.mapping.rig_loader import CharacterRig
from facesync.mapping.deformation_engine import DeformationEngine


@dataclass
class ViewSelection:
    """
    Result of view selection.

    Attributes:
        primary_view: Main view to render
        secondary_view: Optional secondary view for blending
        blend_factor: Blend factor (1.0 = all primary, 0.0 = all secondary)
    """
    primary_view: str
    secondary_view: Optional[str] = None
    blend_factor: float = 1.0


class MultiViewHandler:
    """
    Handle character rigs with multiple view angles.

    Automatically selects appropriate view based on head rotation,
    with smooth blending between views during transitions.
    """

    # Standard view angles (yaw, pitch) in degrees
    VIEW_ANGLES = {
        "front": (0, 0),
        "left_quarter": (-45, 0),
        "right_quarter": (45, 0),
        "left_side": (-90, 0),
        "right_side": (90, 0),
        "up": (0, -30),
        "down": (0, 30),
    }

    def __init__(
        self,
        rig: CharacterRig,
        enable_blending: bool = True,
        blend_range: float = 15.0,
    ):
        """
        Initialize multi-view handler.

        Args:
            rig: Character rig with multiple views
            enable_blending: Enable smooth blending between views
            blend_range: Angular range for blending (degrees)
        """
        self.rig = rig
        self.enable_blending = enable_blending
        self.blend_range = blend_range

        # Create deformation engine
        self._deformation_engine = DeformationEngine(rig)

        # Track available views
        self._available_views = rig.available_views

        # Filter view angles to only available views
        self._view_angles = {
            name: angles
            for name, angles in self.VIEW_ANGLES.items()
            if name in self._available_views
        }

        # If no specific views, use front for everything
        if not self._view_angles and "front" in self._available_views:
            self._view_angles["front"] = (0, 0)
        elif not self._view_angles and self._available_views:
            # Use first available view
            self._view_angles[self._available_views[0]] = (0, 0)

        # Current state for smooth transitions
        self._current_view: Optional[str] = None
        self._transition_progress: float = 1.0

    def select_view(
        self,
        head_yaw: float,
        head_pitch: float,
    ) -> ViewSelection:
        """
        Select primary and optional secondary view based on head pose.

        Args:
            head_yaw: Head rotation around Y-axis (degrees)
            head_pitch: Head rotation around X-axis (degrees)

        Returns:
            ViewSelection with primary/secondary views and blend factor
        """
        if not self._view_angles:
            if self._available_views:
                return ViewSelection(primary_view=self._available_views[0])
            raise ValueError("No views available in rig")

        # Find closest view
        best_view = None
        best_distance = float('inf')

        for view_name, (target_yaw, target_pitch) in self._view_angles.items():
            distance = np.sqrt(
                (head_yaw - target_yaw) ** 2 +
                (head_pitch - target_pitch) ** 2
            )
            if distance < best_distance:
                best_distance = distance
                best_view = view_name

        # If no blending or very close to target, use single view
        if not self.enable_blending or best_distance < self.blend_range / 2:
            return ViewSelection(primary_view=best_view)

        # Find second closest for blending
        second_view = None
        second_distance = float('inf')

        for view_name, (target_yaw, target_pitch) in self._view_angles.items():
            if view_name == best_view:
                continue

            distance = np.sqrt(
                (head_yaw - target_yaw) ** 2 +
                (head_pitch - target_pitch) ** 2
            )
            if distance < second_distance:
                second_distance = distance
                second_view = view_name

        if second_view is None:
            return ViewSelection(primary_view=best_view)

        # Calculate blend factor
        total_distance = best_distance + second_distance
        blend_factor = 1 - (best_distance / total_distance)

        # Smooth blend factor
        blend_factor = self._smooth_blend(blend_factor)

        return ViewSelection(
            primary_view=best_view,
            secondary_view=second_view,
            blend_factor=blend_factor,
        )

    def _smooth_blend(self, t: float) -> float:
        """Apply smoothstep to blend factor for natural transitions."""
        # Smoothstep: 3t^2 - 2t^3
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    def render(
        self,
        skeleton: FacialSkeleton,
        force_view: Optional[str] = None,
    ) -> np.ndarray:
        """
        Render character with appropriate view based on head pose.

        Args:
            skeleton: Facial skeleton data
            force_view: Force specific view (bypass auto-selection)

        Returns:
            Rendered BGRA image
        """
        if force_view:
            return self._deformation_engine.apply_skeleton(skeleton, force_view)

        # Get head rotation
        pitch, yaw, roll = skeleton.head_rotation

        # Select views
        selection = self.select_view(yaw, pitch)

        # Render primary view
        primary_frame = self._deformation_engine.apply_skeleton(
            skeleton, selection.primary_view
        )

        # If no blending needed, return primary
        if selection.secondary_view is None or selection.blend_factor >= 0.95:
            return primary_frame

        # Render secondary view
        secondary_frame = self._deformation_engine.apply_skeleton(
            skeleton, selection.secondary_view
        )

        # Blend views
        return self._blend_frames(
            primary_frame,
            secondary_frame,
            selection.blend_factor,
        )

    def _blend_frames(
        self,
        primary: np.ndarray,
        secondary: np.ndarray,
        factor: float,
    ) -> np.ndarray:
        """
        Blend two frames together.

        Args:
            primary: Primary frame
            secondary: Secondary frame
            factor: Blend factor (1.0 = all primary)

        Returns:
            Blended frame
        """
        # Ensure same size
        if primary.shape != secondary.shape:
            secondary = cv2.resize(
                secondary,
                (primary.shape[1], primary.shape[0]),
            )

        # Alpha blend
        blended = cv2.addWeighted(
            primary.astype(np.float32),
            factor,
            secondary.astype(np.float32),
            1 - factor,
            0,
        )

        return blended.astype(np.uint8)

    def render_all_views(
        self,
        skeleton: FacialSkeleton,
    ) -> Dict[str, np.ndarray]:
        """
        Render all available views.

        Useful for debugging or preview panels.

        Args:
            skeleton: Facial skeleton data

        Returns:
            Dictionary of view_name -> rendered image
        """
        results = {}
        for view_name in self._available_views:
            try:
                results[view_name] = self._deformation_engine.apply_skeleton(
                    skeleton, view_name
                )
            except Exception:
                pass
        return results

    def get_view_for_angle(
        self,
        yaw: float,
        pitch: float,
    ) -> str:
        """
        Get the best matching view name for given angle.

        Args:
            yaw: Head yaw angle in degrees
            pitch: Head pitch angle in degrees

        Returns:
            Best matching view name
        """
        selection = self.select_view(yaw, pitch)
        return selection.primary_view

    @property
    def available_views(self) -> List[str]:
        """Get list of available view names."""
        return self._available_views

    @property
    def deformation_engine(self) -> DeformationEngine:
        """Get the deformation engine."""
        return self._deformation_engine


class ViewInterpolator:
    """
    Interpolate between views for smooth transitions.

    Provides more sophisticated view blending than simple alpha blend.
    """

    def __init__(self):
        """Initialize view interpolator."""
        self._cache: Dict[str, np.ndarray] = {}

    def interpolate(
        self,
        view_a: np.ndarray,
        view_b: np.ndarray,
        t: float,
        method: str = "crossfade",
    ) -> np.ndarray:
        """
        Interpolate between two views.

        Args:
            view_a: First view image
            view_b: Second view image
            t: Interpolation factor (0 = view_a, 1 = view_b)
            method: Interpolation method

        Returns:
            Interpolated image
        """
        if method == "crossfade":
            return self._crossfade(view_a, view_b, t)
        elif method == "morph":
            return self._morph(view_a, view_b, t)
        else:
            return self._crossfade(view_a, view_b, t)

    def _crossfade(
        self,
        view_a: np.ndarray,
        view_b: np.ndarray,
        t: float,
    ) -> np.ndarray:
        """Simple crossfade blend."""
        t = np.clip(t, 0, 1)

        # Apply ease-in-out
        t = t * t * (3 - 2 * t)

        return cv2.addWeighted(
            view_a.astype(np.float32),
            1 - t,
            view_b.astype(np.float32),
            t,
            0,
        ).astype(np.uint8)

    def _morph(
        self,
        view_a: np.ndarray,
        view_b: np.ndarray,
        t: float,
    ) -> np.ndarray:
        """
        Morphological blend with feature alignment.

        More sophisticated than crossfade, attempts to align features.
        """
        # For now, fall back to crossfade
        # Full implementation would use optical flow or feature matching
        return self._crossfade(view_a, view_b, t)

    def clear_cache(self):
        """Clear interpolation cache."""
        self._cache.clear()
