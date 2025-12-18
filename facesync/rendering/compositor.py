"""
Layer compositing and alpha handling.

Composites multiple layers and handles alpha blending
for complex character rigs.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class Layer:
    """
    A compositing layer.

    Attributes:
        name: Layer identifier
        image: BGRA image data
        position: (x, y) position offset
        opacity: Layer opacity (0-1)
        z_index: Stacking order
        blend_mode: Blending mode
        visible: Whether layer is visible
    """
    name: str
    image: np.ndarray
    position: Tuple[int, int] = (0, 0)
    opacity: float = 1.0
    z_index: int = 0
    blend_mode: str = "normal"
    visible: bool = True


class Compositor:
    """
    Composite multiple layers into a single output image.

    Supports:
    - Alpha blending
    - Multiple blend modes
    - Layer ordering
    - Opacity control
    """

    BLEND_MODES = ["normal", "multiply", "screen", "overlay", "add"]

    def __init__(self, canvas_size: Tuple[int, int]):
        """
        Initialize compositor.

        Args:
            canvas_size: (width, height) of output canvas
        """
        self.canvas_size = canvas_size
        self._layers: Dict[str, Layer] = {}

    def add_layer(
        self,
        name: str,
        image: np.ndarray,
        position: Tuple[int, int] = (0, 0),
        opacity: float = 1.0,
        z_index: int = 0,
        blend_mode: str = "normal",
    ):
        """
        Add a layer to the compositor.

        Args:
            name: Unique layer name
            image: BGRA image data
            position: Position offset from top-left
            opacity: Layer opacity (0-1)
            z_index: Stacking order (higher = on top)
            blend_mode: Blending mode
        """
        # Ensure BGRA format
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)

        self._layers[name] = Layer(
            name=name,
            image=image,
            position=position,
            opacity=opacity,
            z_index=z_index,
            blend_mode=blend_mode,
        )

    def update_layer(
        self,
        name: str,
        image: Optional[np.ndarray] = None,
        position: Optional[Tuple[int, int]] = None,
        opacity: Optional[float] = None,
        z_index: Optional[int] = None,
        blend_mode: Optional[str] = None,
        visible: Optional[bool] = None,
    ):
        """
        Update an existing layer.

        Args:
            name: Layer name to update
            Other args: Properties to update (None = keep current)
        """
        if name not in self._layers:
            return

        layer = self._layers[name]

        if image is not None:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
            elif image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            layer.image = image

        if position is not None:
            layer.position = position
        if opacity is not None:
            layer.opacity = opacity
        if z_index is not None:
            layer.z_index = z_index
        if blend_mode is not None:
            layer.blend_mode = blend_mode
        if visible is not None:
            layer.visible = visible

    def remove_layer(self, name: str):
        """Remove a layer."""
        self._layers.pop(name, None)

    def composite(
        self,
        background_color: Tuple[int, int, int, int] = (0, 0, 0, 255),
    ) -> np.ndarray:
        """
        Composite all layers into output image.

        Args:
            background_color: Background color (B, G, R, A)

        Returns:
            Composited BGRA image
        """
        w, h = self.canvas_size

        # Create background
        result = np.full((h, w, 4), background_color, dtype=np.uint8)

        # Sort layers by z-index
        sorted_layers = sorted(
            self._layers.values(),
            key=lambda l: l.z_index,
        )

        # Composite each visible layer
        for layer in sorted_layers:
            if not layer.visible or layer.opacity <= 0:
                continue

            result = self._blend_layer(result, layer)

        return result

    def _blend_layer(
        self,
        base: np.ndarray,
        layer: Layer,
    ) -> np.ndarray:
        """Blend a single layer onto the base image."""
        result = base.copy()
        layer_img = layer.image.copy()

        # Apply layer opacity
        if layer.opacity < 1.0:
            layer_img[:, :, 3] = (
                layer_img[:, :, 3].astype(float) * layer.opacity
            ).astype(np.uint8)

        # Calculate placement region
        x, y = layer.position
        lh, lw = layer_img.shape[:2]
        bh, bw = base.shape[:2]

        # Clip to canvas bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bw, x + lw)
        y2 = min(bh, y + lh)

        lx1 = max(0, -x)
        ly1 = max(0, -y)
        lx2 = lx1 + (x2 - x1)
        ly2 = ly1 + (y2 - y1)

        if x1 >= x2 or y1 >= y2:
            return result

        # Extract regions
        base_region = result[y1:y2, x1:x2].astype(float)
        layer_region = layer_img[ly1:ly2, lx1:lx2].astype(float)

        # Apply blend mode
        blended = self._apply_blend_mode(
            base_region,
            layer_region,
            layer.blend_mode,
        )

        result[y1:y2, x1:x2] = blended.astype(np.uint8)
        return result

    def _apply_blend_mode(
        self,
        base: np.ndarray,
        layer: np.ndarray,
        mode: str,
    ) -> np.ndarray:
        """Apply blend mode to combine base and layer."""
        # Extract alpha
        base_alpha = base[:, :, 3:4] / 255
        layer_alpha = layer[:, :, 3:4] / 255

        base_rgb = base[:, :, :3]
        layer_rgb = layer[:, :, :3]

        if mode == "normal":
            blended_rgb = base_rgb * (1 - layer_alpha) + layer_rgb * layer_alpha

        elif mode == "multiply":
            mixed = base_rgb * layer_rgb / 255
            blended_rgb = base_rgb * (1 - layer_alpha) + mixed * layer_alpha

        elif mode == "screen":
            mixed = 255 - ((255 - base_rgb) * (255 - layer_rgb) / 255)
            blended_rgb = base_rgb * (1 - layer_alpha) + mixed * layer_alpha

        elif mode == "overlay":
            # Overlay: multiply darks, screen lights
            low = 2 * base_rgb * layer_rgb / 255
            high = 255 - 2 * (255 - base_rgb) * (255 - layer_rgb) / 255
            mask = base_rgb > 127.5
            mixed = np.where(mask, high, low)
            blended_rgb = base_rgb * (1 - layer_alpha) + mixed * layer_alpha

        elif mode == "add":
            mixed = np.clip(base_rgb + layer_rgb, 0, 255)
            blended_rgb = base_rgb * (1 - layer_alpha) + mixed * layer_alpha

        else:
            blended_rgb = base_rgb * (1 - layer_alpha) + layer_rgb * layer_alpha

        # Combine alpha
        blended_alpha = base_alpha + layer_alpha * (1 - base_alpha)

        # Combine result
        result = np.zeros_like(base)
        result[:, :, :3] = blended_rgb
        result[:, :, 3] = blended_alpha[:, :, 0] * 255

        return result

    def clear(self):
        """Remove all layers."""
        self._layers.clear()

    @property
    def layers(self) -> Dict[str, Layer]:
        """Get all layers."""
        return self._layers.copy()


class AlphaHandler:
    """
    Utilities for alpha channel operations.
    """

    @staticmethod
    def premultiply_alpha(image: np.ndarray) -> np.ndarray:
        """
        Premultiply RGB by alpha channel.

        Args:
            image: BGRA image

        Returns:
            Premultiplied BGRA image
        """
        result = image.copy().astype(float)
        alpha = result[:, :, 3:4] / 255
        result[:, :, :3] *= alpha
        return result.astype(np.uint8)

    @staticmethod
    def unpremultiply_alpha(image: np.ndarray) -> np.ndarray:
        """
        Unpremultiply RGB from alpha channel.

        Args:
            image: Premultiplied BGRA image

        Returns:
            Straight-alpha BGRA image
        """
        result = image.copy().astype(float)
        alpha = result[:, :, 3:4] / 255
        alpha = np.maximum(alpha, 1e-6)  # Avoid division by zero
        result[:, :, :3] /= alpha
        result[:, :, :3] = np.clip(result[:, :, :3], 0, 255)
        return result.astype(np.uint8)

    @staticmethod
    def extract_alpha(image: np.ndarray) -> np.ndarray:
        """
        Extract alpha channel as grayscale image.

        Args:
            image: BGRA image

        Returns:
            Grayscale alpha mask
        """
        if len(image.shape) == 2:
            return np.ones(image.shape, dtype=np.uint8) * 255
        if image.shape[2] == 3:
            return np.ones(image.shape[:2], dtype=np.uint8) * 255
        return image[:, :, 3]

    @staticmethod
    def apply_alpha_mask(
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Apply an alpha mask to an image.

        Args:
            image: BGR or BGRA image
            mask: Grayscale mask

        Returns:
            BGRA image with mask applied
        """
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)

        result = image.copy()
        result[:, :, 3] = cv2.multiply(
            result[:, :, 3],
            mask,
            scale=1/255,
        ).astype(np.uint8)

        return result

    @staticmethod
    def feather_alpha(
        image: np.ndarray,
        radius: int = 5,
    ) -> np.ndarray:
        """
        Feather (blur) the alpha channel edges.

        Args:
            image: BGRA image
            radius: Feather radius

        Returns:
            BGRA image with feathered alpha
        """
        result = image.copy()

        if result.shape[2] == 4:
            alpha = result[:, :, 3]
            # Use Gaussian blur for feathering
            kernel_size = radius * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (kernel_size, kernel_size), radius)
            result[:, :, 3] = alpha

        return result
