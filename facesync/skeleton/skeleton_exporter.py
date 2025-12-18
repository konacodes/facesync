"""
Export facial skeleton data to various formats.

Supports JSON, binary, and per-frame exports for use in other applications
or for debugging purposes.
"""

import json
import struct
from pathlib import Path
from typing import BinaryIO, List, Optional, TextIO, Union
import numpy as np

from facesync.skeleton.facial_skeleton import FacialSkeleton


class SkeletonExporter:
    """
    Export facial skeleton data to files.

    Supports multiple output formats:
    - JSON: Human-readable, good for debugging and external tools
    - Binary: Compact format for efficient storage and loading
    - Per-frame JSON: Individual files per frame for streaming workflows
    """

    # Binary format version for compatibility checking
    BINARY_VERSION = 1
    BINARY_MAGIC = b"FSKL"  # FaceSync Skeleton

    def __init__(self, output_path: Union[str, Path]):
        """
        Initialize exporter with output path.

        Args:
            output_path: Base path for output files
        """
        self.output_path = Path(output_path)

    def export_json(
        self,
        skeletons: List[FacialSkeleton],
        pretty: bool = True,
        include_landmarks: bool = True,
    ) -> None:
        """
        Export skeleton sequence to JSON file.

        Args:
            skeletons: List of skeleton frames to export
            pretty: If True, format with indentation
            include_landmarks: If True, include full landmark data
        """
        data = {
            "version": "1.0",
            "frame_count": len(skeletons),
            "frames": [],
        }

        for skeleton in skeletons:
            frame_data = skeleton.to_dict()

            if not include_landmarks:
                # Remove large landmark arrays to reduce file size
                del frame_data["landmarks_normalized"]
                del frame_data["landmarks_pixel"]

            data["frames"].append(frame_data)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w") as f:
            if pretty:
                json.dump(data, f, indent=2)
            else:
                json.dump(data, f)

    def export_binary(self, skeletons: List[FacialSkeleton]) -> None:
        """
        Export skeleton sequence to compact binary format.

        Binary format structure:
        - 4 bytes: Magic number "FSKL"
        - 4 bytes: Version (uint32)
        - 4 bytes: Frame count (uint32)
        - Per frame:
            - 4 bytes: Frame number (uint32)
            - 8 bytes: Timestamp (float64)
            - Landmarks: 468 * 3 * 4 bytes (float32 array)
            - Scalars: Various float32 values
            - Categorical: Variable length strings
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "wb") as f:
            # Write header
            f.write(self.BINARY_MAGIC)
            f.write(struct.pack("<I", self.BINARY_VERSION))
            f.write(struct.pack("<I", len(skeletons)))

            # Write frames
            for skeleton in skeletons:
                self._write_binary_frame(f, skeleton)

    def _write_binary_frame(self, f: BinaryIO, skeleton: FacialSkeleton) -> None:
        """Write a single skeleton frame in binary format."""
        # Frame identification
        f.write(struct.pack("<I", skeleton.frame_number))
        f.write(struct.pack("<d", skeleton.timestamp_ms))

        # Landmarks (normalized only, pixel can be reconstructed)
        landmarks_flat = skeleton.landmarks_normalized.astype(np.float32).flatten()
        f.write(landmarks_flat.tobytes())

        # Scalar values (pack as float32)
        scalars = [
            skeleton.left_eye_openness,
            skeleton.right_eye_openness,
            skeleton.left_eye_gaze[0],
            skeleton.left_eye_gaze[1],
            skeleton.right_eye_gaze[0],
            skeleton.right_eye_gaze[1],
            skeleton.left_eyebrow_raise,
            skeleton.right_eyebrow_raise,
            skeleton.eyebrow_squeeze,
            skeleton.mouth_open,
            skeleton.mouth_wide,
            skeleton.mouth_pucker,
            skeleton.jaw_open,
            skeleton.left_cheek_puff,
            skeleton.right_cheek_puff,
            skeleton.nose_wrinkle,
            skeleton.left_squint,
            skeleton.right_squint,
            skeleton.head_rotation[0],
            skeleton.head_rotation[1],
            skeleton.head_rotation[2],
            skeleton.head_position[0],
            skeleton.head_position[1],
            skeleton.head_position[2],
            skeleton.detection_confidence,
            skeleton.landmark_confidence,
        ]
        f.write(struct.pack(f"<{len(scalars)}f", *scalars))

        # Categorical values as length-prefixed strings
        self._write_string(f, skeleton.blink_state)
        self._write_string(f, skeleton.wink_eye or "")
        self._write_string(f, skeleton.current_viseme)

        # Boolean
        f.write(struct.pack("<?", skeleton.is_winking))

        # Lip sync weights as count + (name, weight) pairs
        f.write(struct.pack("<I", len(skeleton.lip_sync_weights)))
        for viseme, weight in skeleton.lip_sync_weights.items():
            self._write_string(f, viseme)
            f.write(struct.pack("<f", weight))

    def _write_string(self, f: BinaryIO, s: str) -> None:
        """Write a length-prefixed string."""
        encoded = s.encode("utf-8")
        f.write(struct.pack("<H", len(encoded)))
        f.write(encoded)

    def export_per_frame(
        self,
        skeletons: List[FacialSkeleton],
        format: str = "json",
    ) -> None:
        """
        Export each frame to a separate file.

        Useful for streaming workflows or when frames need individual access.

        Args:
            skeletons: List of skeleton frames
            format: Output format ("json" or "binary")
        """
        output_dir = self.output_path
        output_dir.mkdir(parents=True, exist_ok=True)

        for skeleton in skeletons:
            frame_num = skeleton.frame_number
            if format == "json":
                frame_path = output_dir / f"frame_{frame_num:08d}.json"
                with open(frame_path, "w") as f:
                    json.dump(skeleton.to_dict(), f)
            else:
                frame_path = output_dir / f"frame_{frame_num:08d}.bin"
                with open(frame_path, "wb") as f:
                    self._write_binary_frame(f, skeleton)


class SkeletonImporter:
    """
    Import facial skeleton data from files.

    Supports the same formats as SkeletonExporter.
    """

    def __init__(self, input_path: Union[str, Path]):
        """
        Initialize importer with input path.

        Args:
            input_path: Path to skeleton data file or directory
        """
        self.input_path = Path(input_path)

    def import_json(self) -> List[FacialSkeleton]:
        """
        Import skeleton sequence from JSON file.

        Returns:
            List of FacialSkeleton objects
        """
        with open(self.input_path, "r") as f:
            data = json.load(f)

        skeletons = []
        for frame_data in data["frames"]:
            # Handle missing landmark data
            if "landmarks_normalized" not in frame_data:
                frame_data["landmarks_normalized"] = np.zeros((468, 3)).tolist()
            if "landmarks_pixel" not in frame_data:
                frame_data["landmarks_pixel"] = np.zeros((468, 2)).tolist()

            skeletons.append(FacialSkeleton.from_dict(frame_data))

        return skeletons

    def import_binary(self) -> List[FacialSkeleton]:
        """
        Import skeleton sequence from binary file.

        Returns:
            List of FacialSkeleton objects
        """
        with open(self.input_path, "rb") as f:
            # Read and verify header
            magic = f.read(4)
            if magic != SkeletonExporter.BINARY_MAGIC:
                raise ValueError(f"Invalid binary skeleton file: {self.input_path}")

            version = struct.unpack("<I", f.read(4))[0]
            if version != SkeletonExporter.BINARY_VERSION:
                raise ValueError(f"Unsupported binary version: {version}")

            frame_count = struct.unpack("<I", f.read(4))[0]

            skeletons = []
            for _ in range(frame_count):
                skeleton = self._read_binary_frame(f)
                skeletons.append(skeleton)

            return skeletons

    def _read_binary_frame(self, f: BinaryIO) -> FacialSkeleton:
        """Read a single skeleton frame from binary format."""
        # Frame identification
        frame_number = struct.unpack("<I", f.read(4))[0]
        timestamp_ms = struct.unpack("<d", f.read(8))[0]

        # Landmarks
        landmarks_bytes = f.read(468 * 3 * 4)
        landmarks_normalized = np.frombuffer(landmarks_bytes, dtype=np.float32).reshape(468, 3)

        # Scalars
        scalar_count = 26
        scalars = struct.unpack(f"<{scalar_count}f", f.read(scalar_count * 4))

        # Categorical values
        blink_state = self._read_string(f)
        wink_eye = self._read_string(f) or None
        current_viseme = self._read_string(f)

        # Boolean
        is_winking = struct.unpack("<?", f.read(1))[0]

        # Lip sync weights
        weight_count = struct.unpack("<I", f.read(4))[0]
        lip_sync_weights = {}
        for _ in range(weight_count):
            viseme = self._read_string(f)
            weight = struct.unpack("<f", f.read(4))[0]
            lip_sync_weights[viseme] = weight

        return FacialSkeleton(
            frame_number=frame_number,
            timestamp_ms=timestamp_ms,
            landmarks_normalized=landmarks_normalized.copy(),
            landmarks_pixel=np.zeros((468, 2)),  # Not stored in binary
            left_eye_openness=scalars[0],
            right_eye_openness=scalars[1],
            left_eye_gaze=(scalars[2], scalars[3]),
            right_eye_gaze=(scalars[4], scalars[5]),
            blink_state=blink_state,
            is_winking=is_winking,
            wink_eye=wink_eye,
            left_eyebrow_raise=scalars[6],
            right_eyebrow_raise=scalars[7],
            eyebrow_squeeze=scalars[8],
            mouth_open=scalars[9],
            mouth_wide=scalars[10],
            mouth_pucker=scalars[11],
            jaw_open=scalars[12],
            current_viseme=current_viseme,
            lip_sync_weights=lip_sync_weights,
            left_cheek_puff=scalars[13],
            right_cheek_puff=scalars[14],
            nose_wrinkle=scalars[15],
            left_squint=scalars[16],
            right_squint=scalars[17],
            head_rotation=(scalars[18], scalars[19], scalars[20]),
            head_position=(scalars[21], scalars[22], scalars[23]),
            detection_confidence=scalars[24],
            landmark_confidence=scalars[25],
        )

    def _read_string(self, f: BinaryIO) -> str:
        """Read a length-prefixed string."""
        length = struct.unpack("<H", f.read(2))[0]
        return f.read(length).decode("utf-8")

    def import_per_frame(self, format: str = "json") -> List[FacialSkeleton]:
        """
        Import skeleton data from per-frame files.

        Args:
            format: File format ("json" or "binary")

        Returns:
            List of FacialSkeleton objects sorted by frame number
        """
        input_dir = self.input_path

        if format == "json":
            pattern = "frame_*.json"
        else:
            pattern = "frame_*.bin"

        files = sorted(input_dir.glob(pattern))

        skeletons = []
        for file_path in files:
            if format == "json":
                with open(file_path, "r") as f:
                    data = json.load(f)
                    skeletons.append(FacialSkeleton.from_dict(data))
            else:
                with open(file_path, "rb") as f:
                    skeletons.append(self._read_binary_frame(f))

        return skeletons
