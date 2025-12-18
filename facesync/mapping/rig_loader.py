"""
Character rig loading and management.

Loads 2D character rig definitions from JSON files and manages
multiple views and control points.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


@dataclass
class ControlPoint:
    """
    A control point that maps to facial landmarks.

    Attributes:
        name: Unique identifier for this control point
        position: Normalized position (0-1) within the rig image
        linked_landmarks: MediaPipe landmark indices this point tracks
        influence_radius: How far the deformation extends
        deformation_type: Type of deformation ("translate", "rotate", "scale", "puppet")
    """
    name: str
    position: Tuple[float, float]
    linked_landmarks: List[int]
    influence_radius: float = 0.05
    deformation_type: str = "translate"

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "position": list(self.position),
            "linked_landmarks": self.linked_landmarks,
            "influence_radius": self.influence_radius,
            "deformation_type": self.deformation_type,
        }

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "ControlPoint":
        """Create from dictionary."""
        return cls(
            name=name,
            position=tuple(data["position"]),
            linked_landmarks=data.get("linked_landmarks", []),
            influence_radius=data.get("influence_radius", 0.05),
            deformation_type=data.get("deformation_type", "translate"),
        )


@dataclass
class RigLayer:
    """
    A layer in the character rig.

    Layers allow for separate handling of eyes, mouth, etc.

    Attributes:
        name: Layer name
        image_path: Path to layer image
        image: Loaded RGBA image
        z_index: Stacking order (-1 = behind, 0 = base, 1 = front)
        visible: Whether layer is visible
    """
    name: str
    image_path: str
    image: Optional[np.ndarray] = None
    z_index: int = 0
    visible: bool = True


@dataclass
class SpriteSheet:
    """
    A sprite sheet for animated elements (eyes, mouth states).

    Attributes:
        states: List of state names in order
        image_path: Path to sprite sheet image
        image: Loaded image
        position: Position in rig (normalized 0-1)
        frame_size: Size of each frame (width, height) in pixels
    """
    states: List[str]
    image_path: str
    image: Optional[np.ndarray] = None
    position: Tuple[float, float] = (0.5, 0.5)
    frame_size: Optional[Tuple[int, int]] = None

    def get_state_frame(self, state: str) -> Optional[np.ndarray]:
        """Get the frame for a specific state."""
        if self.image is None or state not in self.states:
            return None

        idx = self.states.index(state)
        if self.frame_size is None:
            # Assume horizontal strip
            n_states = len(self.states)
            frame_width = self.image.shape[1] // n_states
            frame_height = self.image.shape[0]
        else:
            frame_width, frame_height = self.frame_size

        x = idx * frame_width
        return self.image[:frame_height, x:x + frame_width]


@dataclass
class RigView:
    """
    A single view of a character rig.

    Each view (front, side, etc.) has its own image and control points.

    Attributes:
        image_path: Path to view image
        image: Loaded RGBA image
        control_points: Dictionary of control points
        layers: List of layers for this view
        eye_sprites: Optional sprite sheets for eyes
        mouth_sprites: Optional viseme sprites for mouth
    """
    image_path: str
    image: Optional[np.ndarray] = None
    control_points: Dict[str, ControlPoint] = field(default_factory=dict)
    layers: List[RigLayer] = field(default_factory=list)
    eye_sprites: Optional[Dict[str, SpriteSheet]] = None
    mouth_sprites: Optional[Dict[str, str]] = None

    @property
    def size(self) -> Tuple[int, int]:
        """Get image size as (width, height)."""
        if self.image is None:
            return (0, 0)
        return (self.image.shape[1], self.image.shape[0])


@dataclass
class CharacterRig:
    """
    Complete character rig with multiple views.

    Attributes:
        name: Rig name
        views: Dictionary of views (front, side, etc.)
        base_path: Base path for resolving relative paths
    """
    name: str
    views: Dict[str, RigView]
    base_path: Optional[Path] = None

    @property
    def available_views(self) -> List[str]:
        """Get list of available view names."""
        return list(self.views.keys())

    def get_view(self, view_name: str) -> Optional[RigView]:
        """Get a specific view by name."""
        return self.views.get(view_name)

    @property
    def default_view(self) -> Optional[RigView]:
        """Get the default (front) view."""
        if "front" in self.views:
            return self.views["front"]
        if self.views:
            return list(self.views.values())[0]
        return None


class RigLoader:
    """
    Load character rigs from various formats.

    Supports:
    - JSON rig definition files
    - Image folder with naming convention
    - Single image with auto-generated control points
    """

    # Default control point configuration for common rig types
    DEFAULT_CONTROL_POINTS = {
        "left_eye_center": {
            "position": [0.35, 0.35],
            "linked_landmarks": [468, 469, 470, 471, 472],
            "influence_radius": 0.05,
        },
        "right_eye_center": {
            "position": [0.65, 0.35],
            "linked_landmarks": [473, 474, 475, 476, 477],
            "influence_radius": 0.05,
        },
        "left_eyebrow": {
            "position": [0.35, 0.28],
            "linked_landmarks": [70, 63, 105, 66, 107],
            "influence_radius": 0.04,
        },
        "right_eyebrow": {
            "position": [0.65, 0.28],
            "linked_landmarks": [300, 293, 334, 296, 336],
            "influence_radius": 0.04,
        },
        "mouth_top": {
            "position": [0.5, 0.7],
            "linked_landmarks": [13],
            "influence_radius": 0.03,
        },
        "mouth_bottom": {
            "position": [0.5, 0.75],
            "linked_landmarks": [14],
            "influence_radius": 0.03,
        },
        "mouth_corner_left": {
            "position": [0.4, 0.72],
            "linked_landmarks": [61],
            "influence_radius": 0.025,
        },
        "mouth_corner_right": {
            "position": [0.6, 0.72],
            "linked_landmarks": [291],
            "influence_radius": 0.025,
        },
        "jaw": {
            "position": [0.5, 0.85],
            "linked_landmarks": [152],
            "influence_radius": 0.06,
        },
        "left_cheek": {
            "position": [0.25, 0.55],
            "linked_landmarks": [117, 118, 119],
            "influence_radius": 0.04,
        },
        "right_cheek": {
            "position": [0.75, 0.55],
            "linked_landmarks": [346, 347, 348],
            "influence_radius": 0.04,
        },
        "nose": {
            "position": [0.5, 0.55],
            "linked_landmarks": [4],
            "influence_radius": 0.03,
        },
    }

    @classmethod
    def load(cls, path: Union[str, Path]) -> CharacterRig:
        """
        Load a character rig from file or directory.

        Args:
            path: Path to rig JSON file, image, or directory

        Returns:
            Loaded CharacterRig

        Raises:
            FileNotFoundError: If path doesn't exist
            ValueError: If rig format is invalid
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Rig path not found: {path}")

        if path.is_dir():
            return cls._load_from_directory(path)
        elif path.suffix.lower() == ".json":
            return cls._load_from_json(path)
        elif path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            return cls._load_from_image(path)
        else:
            raise ValueError(f"Unsupported rig format: {path.suffix}")

    @classmethod
    def _load_from_json(cls, json_path: Path) -> CharacterRig:
        """Load rig from JSON definition file."""
        with open(json_path, "r") as f:
            data = json.load(f)

        base_path = json_path.parent
        name = data.get("name", json_path.stem)

        views = {}
        for view_name, view_data in data.get("views", {}).items():
            view = cls._parse_view(view_data, base_path)
            views[view_name] = view

        return CharacterRig(
            name=name,
            views=views,
            base_path=base_path,
        )

    @classmethod
    def _parse_view(cls, view_data: dict, base_path: Path) -> RigView:
        """Parse a view from JSON data."""
        # Load main image
        image_path = view_data.get("image", "")
        image = None
        if image_path:
            full_path = base_path / image_path
            if full_path.exists():
                image = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
                if image is not None and image.shape[2] == 3:
                    # Add alpha channel if missing
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)

        # Parse control points
        control_points = {}
        for cp_name, cp_data in view_data.get("control_points", {}).items():
            control_points[cp_name] = ControlPoint.from_dict(cp_name, cp_data)

        # Parse layers
        layers = []
        for layer_data in view_data.get("layers", []):
            layer_path = base_path / layer_data.get("image", "")
            layer_image = None
            if layer_path.exists():
                layer_image = cv2.imread(str(layer_path), cv2.IMREAD_UNCHANGED)
                if layer_image is not None and len(layer_image.shape) == 3 and layer_image.shape[2] == 3:
                    layer_image = cv2.cvtColor(layer_image, cv2.COLOR_BGR2BGRA)

            layers.append(RigLayer(
                name=layer_data.get("name", ""),
                image_path=layer_data.get("image", ""),
                image=layer_image,
                z_index=layer_data.get("z_index", 0),
            ))

        # Parse eye sprites
        eye_sprites = None
        if "eye_sprites" in view_data:
            eye_sprites = {}
            for eye_name, sprite_data in view_data["eye_sprites"].items():
                sprite_path = base_path / sprite_data.get("sprite_sheet", "")
                sprite_image = None
                if sprite_path.exists():
                    sprite_image = cv2.imread(str(sprite_path), cv2.IMREAD_UNCHANGED)

                eye_sprites[eye_name] = SpriteSheet(
                    states=sprite_data.get("states", []),
                    image_path=sprite_data.get("sprite_sheet", ""),
                    image=sprite_image,
                    position=tuple(sprite_data.get("position", [0.5, 0.5])),
                )

        # Parse mouth sprites (visemes)
        mouth_sprites = view_data.get("mouth_sprites", {}).get("visemes")

        return RigView(
            image_path=image_path,
            image=image,
            control_points=control_points,
            layers=layers,
            eye_sprites=eye_sprites,
            mouth_sprites=mouth_sprites,
        )

    @classmethod
    def _load_from_directory(cls, dir_path: Path) -> CharacterRig:
        """Load rig from directory with image files."""
        name = dir_path.name

        # Look for view images
        views = {}
        view_patterns = {
            "front": ["front", "character", "main"],
            "left_quarter": ["left_quarter", "quarter_left", "3-4_left"],
            "right_quarter": ["right_quarter", "quarter_right", "3-4_right"],
            "left_side": ["left_side", "side_left", "left"],
            "right_side": ["right_side", "side_right", "right"],
        }

        image_extensions = [".png", ".jpg", ".jpeg"]

        for view_name, patterns in view_patterns.items():
            for pattern in patterns:
                for ext in image_extensions:
                    image_path = dir_path / f"{pattern}{ext}"
                    if image_path.exists():
                        view = cls._create_view_from_image(image_path)
                        views[view_name] = view
                        break
                if view_name in views:
                    break

        # If no specific views found, look for any image
        if not views:
            for ext in image_extensions:
                images = list(dir_path.glob(f"*{ext}"))
                if images:
                    view = cls._create_view_from_image(images[0])
                    views["front"] = view
                    break

        if not views:
            raise ValueError(f"No images found in directory: {dir_path}")

        return CharacterRig(
            name=name,
            views=views,
            base_path=dir_path,
        )

    @classmethod
    def _load_from_image(cls, image_path: Path) -> CharacterRig:
        """Load rig from a single image file."""
        view = cls._create_view_from_image(image_path)

        return CharacterRig(
            name=image_path.stem,
            views={"front": view},
            base_path=image_path.parent,
        )

    @classmethod
    def _create_view_from_image(cls, image_path: Path) -> RigView:
        """Create a view from an image with default control points."""
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)

        # Create default control points
        control_points = {}
        for name, cp_data in cls.DEFAULT_CONTROL_POINTS.items():
            control_points[name] = ControlPoint(
                name=name,
                position=tuple(cp_data["position"]),
                linked_landmarks=cp_data["linked_landmarks"],
                influence_radius=cp_data["influence_radius"],
            )

        return RigView(
            image_path=str(image_path),
            image=image,
            control_points=control_points,
        )

    @classmethod
    def save(cls, rig: CharacterRig, output_path: Union[str, Path]) -> None:
        """
        Save rig configuration to JSON file.

        Args:
            rig: CharacterRig to save
            output_path: Path for output JSON file
        """
        output_path = Path(output_path)

        data = {
            "name": rig.name,
            "views": {},
        }

        for view_name, view in rig.views.items():
            view_data = {
                "image": view.image_path,
                "control_points": {},
            }

            for cp_name, cp in view.control_points.items():
                view_data["control_points"][cp_name] = cp.to_dict()

            if view.layers:
                view_data["layers"] = [
                    {
                        "name": layer.name,
                        "image": layer.image_path,
                        "z_index": layer.z_index,
                    }
                    for layer in view.layers
                ]

            data["views"][view_name] = view_data

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
