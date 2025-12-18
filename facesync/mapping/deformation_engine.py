"""
Image deformation engine for applying facial motion to 2D rigs.

Uses Moving Least Squares (MLS) deformation for smooth puppet-style
warping of character images.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.mapping.rig_loader import CharacterRig, RigView
from facesync.mapping.landmark_mapper import ControlPointDisplacement, LandmarkMapper


class MLSDeformer:
    """
    Moving Least Squares image deformation.

    Provides smooth, natural-looking deformation by moving control
    points and smoothly interpolating the surrounding pixels.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        grid_size: int = 20,
    ):
        """
        Initialize MLS deformer.

        Args:
            alpha: Deformation smoothness (higher = stiffer)
            grid_size: Grid density for deformation mesh
        """
        self.alpha = alpha
        self.grid_size = grid_size

    def deform(
        self,
        image: np.ndarray,
        control_points: np.ndarray,
        target_points: np.ndarray,
    ) -> np.ndarray:
        """
        Deform image using Moving Least Squares.

        Args:
            image: Source image (BGRA)
            control_points: Original control point positions (N, 2)
            target_points: Target control point positions (N, 2)

        Returns:
            Deformed image
        """
        h, w = image.shape[:2]

        # Create deformation grid
        grid_x, grid_y = np.meshgrid(
            np.linspace(0, w - 1, self.grid_size),
            np.linspace(0, h - 1, self.grid_size),
        )
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        # Calculate deformed grid positions
        deformed_grid = self._mls_rigid_deformation(
            grid_points, control_points, target_points
        )

        # Reshape to grid
        deformed_x = deformed_grid[:, 0].reshape(self.grid_size, self.grid_size)
        deformed_y = deformed_grid[:, 1].reshape(self.grid_size, self.grid_size)

        # Create full resolution map
        map_x = cv2.resize(
            deformed_x.astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        map_y = cv2.resize(
            deformed_y.astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Apply remapping
        deformed = cv2.remap(
            image,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )

        return deformed

    def _mls_rigid_deformation(
        self,
        vertices: np.ndarray,
        control_points: np.ndarray,
        target_points: np.ndarray,
    ) -> np.ndarray:
        """
        Apply MLS rigid deformation to vertices.

        Args:
            vertices: Points to deform (M, 2)
            control_points: Original control positions (N, 2)
            target_points: Target control positions (N, 2)

        Returns:
            Deformed vertices (M, 2)
        """
        n_vertices = len(vertices)
        n_controls = len(control_points)

        result = np.zeros_like(vertices)

        for i in range(n_vertices):
            v = vertices[i]

            # Calculate weights
            weights = np.zeros(n_controls)
            for j in range(n_controls):
                dist = np.linalg.norm(v - control_points[j])
                if dist < 1e-8:
                    # Point is at control point - use target directly
                    result[i] = target_points[j]
                    break
                weights[j] = 1.0 / (dist ** (2 * self.alpha))
            else:
                # Normalize weights
                weights /= np.sum(weights)

                # Calculate weighted centroids
                p_star = np.sum(weights[:, np.newaxis] * control_points, axis=0)
                q_star = np.sum(weights[:, np.newaxis] * target_points, axis=0)

                # Calculate deformation
                p_hat = control_points - p_star
                q_hat = target_points - q_star

                # Build matrix for rigid transformation
                mu_s = np.sum(weights * np.sum(p_hat ** 2, axis=1))

                if mu_s < 1e-8:
                    result[i] = v + (q_star - p_star)
                    continue

                # Rotation matrix elements
                sum_r = np.zeros((2, 2))
                for j in range(n_controls):
                    p_j = p_hat[j]
                    q_j = q_hat[j]
                    w_j = weights[j]

                    sum_r[0, 0] += w_j * p_j[0] * q_j[0]
                    sum_r[0, 1] += w_j * p_j[0] * q_j[1]
                    sum_r[1, 0] += w_j * p_j[1] * q_j[0]
                    sum_r[1, 1] += w_j * p_j[1] * q_j[1]

                # Calculate result
                v_hat = v - p_star
                fr = np.array([
                    sum_r[0, 0] * v_hat[0] + sum_r[1, 0] * v_hat[1],
                    sum_r[0, 1] * v_hat[0] + sum_r[1, 1] * v_hat[1],
                ])

                fr_len = np.linalg.norm(fr)
                if fr_len > 1e-8:
                    fr = fr / fr_len * np.linalg.norm(v_hat)

                result[i] = fr + q_star

        return result


class DeformationEngine:
    """
    Apply facial skeleton data to deform 2D character rig.

    Combines landmark mapping with MLS deformation for complete
    character animation pipeline.
    """

    def __init__(
        self,
        rig: CharacterRig,
        deformation_strength: float = 1.0,
        use_sprites: bool = True,
    ):
        """
        Initialize deformation engine.

        Args:
            rig: Character rig to deform
            deformation_strength: Overall deformation strength
            use_sprites: Whether to use sprite sheets for eyes/mouth
        """
        self.rig = rig
        self.deformation_strength = deformation_strength
        self.use_sprites = use_sprites

        self._mls = MLSDeformer(alpha=1.0, grid_size=25)
        self._mappers: Dict[str, LandmarkMapper] = {}

        # Create mappers for each view
        for view_name in rig.available_views:
            self._mappers[view_name] = LandmarkMapper(
                rig, view_name, sensitivity=deformation_strength
            )

    def apply_skeleton(
        self,
        skeleton: FacialSkeleton,
        view: str = "front",
    ) -> np.ndarray:
        """
        Apply facial skeleton to rig and return deformed image.

        Args:
            skeleton: Facial skeleton data
            view: View name to deform

        Returns:
            Deformed BGRA image
        """
        if view not in self._mappers:
            raise ValueError(f"View '{view}' not available")

        mapper = self._mappers[view]
        rig_view = self.rig.get_view(view)

        if rig_view is None or rig_view.image is None:
            raise ValueError(f"View '{view}' has no image")

        # Get control point displacements
        displacements = mapper.map_skeleton(skeleton)

        # Convert to control point arrays
        rest_positions, target_positions, names = mapper.get_displacement_array(
            displacements
        )

        # Scale positions to pixel coordinates
        h, w = rig_view.image.shape[:2]
        rest_px = rest_positions * np.array([w, h])
        target_px = target_positions * np.array([w, h])

        # Apply MLS deformation
        deformed = self._mls.deform(
            rig_view.image.copy(),
            rest_px,
            target_px,
        )

        # Apply feature overlays (eyes, mouth sprites)
        if self.use_sprites:
            deformed = self._apply_feature_overlays(
                deformed, skeleton, rig_view
            )

        return deformed

    def _apply_feature_overlays(
        self,
        image: np.ndarray,
        skeleton: FacialSkeleton,
        view: RigView,
    ) -> np.ndarray:
        """Apply sprite-based features for eyes and mouth."""
        result = image.copy()

        # Apply eye sprites
        if view.eye_sprites:
            result = self._apply_eye_sprites(result, skeleton, view)

        # Apply mouth/viseme sprites
        if view.mouth_sprites:
            result = self._apply_mouth_sprites(result, skeleton, view)

        return result

    def _apply_eye_sprites(
        self,
        image: np.ndarray,
        skeleton: FacialSkeleton,
        view: RigView,
    ) -> np.ndarray:
        """Apply eye sprite based on eye state."""
        if not view.eye_sprites:
            return image

        h, w = image.shape[:2]
        result = image.copy()

        for eye_name, sprite_sheet in view.eye_sprites.items():
            # Determine eye state
            if eye_name == "left":
                openness = skeleton.left_eye_openness
            else:
                openness = skeleton.right_eye_openness

            # Map openness to sprite state
            if openness < 0.2:
                state = "closed"
            elif openness < 0.5:
                state = "half"
            elif skeleton.is_winking and skeleton.wink_eye == eye_name:
                state = "wink"
            else:
                state = "open"

            # Get sprite frame
            frame = sprite_sheet.get_state_frame(state)
            if frame is None:
                continue

            # Calculate position
            pos_x = int(sprite_sheet.position[0] * w - frame.shape[1] // 2)
            pos_y = int(sprite_sheet.position[1] * h - frame.shape[0] // 2)

            # Blend sprite onto image
            result = self._blend_sprite(result, frame, pos_x, pos_y)

        return result

    def _apply_mouth_sprites(
        self,
        image: np.ndarray,
        skeleton: FacialSkeleton,
        view: RigView,
    ) -> np.ndarray:
        """Apply mouth sprite based on current viseme."""
        if not view.mouth_sprites:
            return image

        # Get current viseme
        viseme = skeleton.current_viseme
        if viseme not in view.mouth_sprites:
            viseme = "REST"

        if viseme not in view.mouth_sprites:
            return image

        # Load viseme sprite
        sprite_path = view.mouth_sprites[viseme]
        if self.rig.base_path:
            full_path = self.rig.base_path / sprite_path
            if full_path.exists():
                sprite = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
                if sprite is not None:
                    # Apply sprite at mouth position
                    h, w = image.shape[:2]
                    pos_x = int(0.5 * w - sprite.shape[1] // 2)
                    pos_y = int(0.72 * h - sprite.shape[0] // 2)

                    return self._blend_sprite(image, sprite, pos_x, pos_y)

        return image

    def _blend_sprite(
        self,
        background: np.ndarray,
        sprite: np.ndarray,
        x: int,
        y: int,
    ) -> np.ndarray:
        """Blend a sprite onto the background at given position."""
        result = background.copy()

        # Ensure sprite has alpha channel
        if sprite.shape[2] == 3:
            sprite = cv2.cvtColor(sprite, cv2.COLOR_BGR2BGRA)

        sh, sw = sprite.shape[:2]
        bh, bw = background.shape[:2]

        # Calculate valid region
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bw, x + sw)
        y2 = min(bh, y + sh)

        sx1 = max(0, -x)
        sy1 = max(0, -y)
        sx2 = sx1 + (x2 - x1)
        sy2 = sy1 + (y2 - y1)

        if x1 >= x2 or y1 >= y2:
            return result

        # Extract regions
        sprite_region = sprite[sy1:sy2, sx1:sx2]
        bg_region = result[y1:y2, x1:x2]

        # Alpha blend
        alpha = sprite_region[:, :, 3:4].astype(float) / 255
        blended = bg_region.astype(float) * (1 - alpha) + sprite_region.astype(float) * alpha
        result[y1:y2, x1:x2] = blended.astype(np.uint8)

        return result

    def calibrate(self, skeleton: FacialSkeleton):
        """Calibrate all view mappers with neutral expression."""
        for mapper in self._mappers.values():
            mapper.calibrate(skeleton)

    def set_deformation_strength(self, strength: float):
        """Update deformation strength."""
        self.deformation_strength = strength
        for mapper in self._mappers.values():
            mapper.sensitivity = strength


class PuppetWarper:
    """
    Alternative puppet-style warp using control point mesh.

    Faster than MLS for real-time preview.
    """

    def __init__(self, grid_divisions: int = 8):
        """
        Initialize puppet warper.

        Args:
            grid_divisions: Number of grid divisions for mesh
        """
        self.grid_divisions = grid_divisions

    def warp(
        self,
        image: np.ndarray,
        control_points: np.ndarray,
        target_points: np.ndarray,
        influence_radii: np.ndarray,
    ) -> np.ndarray:
        """
        Warp image using puppet-style deformation.

        Uses radial basis function interpolation for fast warping.

        Args:
            image: Source image
            control_points: Original positions (N, 2)
            target_points: Target positions (N, 2)
            influence_radii: Influence radius for each point

        Returns:
            Warped image
        """
        h, w = image.shape[:2]

        # Create output coordinate grid
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        coords = np.column_stack([x_coords.ravel(), y_coords.ravel()])

        # Calculate displacement for each pixel
        displacements = np.zeros((h * w, 2))

        for i in range(len(control_points)):
            cp = control_points[i]
            tp = target_points[i]
            radius = influence_radii[i] * max(w, h)

            # Distance to this control point
            dist = np.linalg.norm(coords - cp, axis=1)

            # Calculate weight using Gaussian falloff
            weight = np.exp(-(dist ** 2) / (2 * radius ** 2))

            # Displacement from control to target
            delta = tp - cp

            # Add weighted displacement
            displacements += weight[:, np.newaxis] * delta

        # Calculate source coordinates
        src_coords = coords - displacements

        # Reshape to maps
        map_x = src_coords[:, 0].reshape(h, w).astype(np.float32)
        map_y = src_coords[:, 1].reshape(h, w).astype(np.float32)

        # Apply remapping
        warped = cv2.remap(
            image,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )

        return warped
