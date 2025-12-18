"""
Video I/O and frame extraction.

Handles reading video files, extracting frames, and managing video metadata.
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Generator, Optional, Tuple, Union
import cv2
import numpy as np


class VideoProcessor:
    """
    Video file processor for reading and extracting frames.

    Handles video loading, frame iteration, metadata extraction,
    and audio extraction for muxing.

    Attributes:
        video_path: Path to the input video file
        fps: Frames per second of the video
        frame_count: Total number of frames
        width: Frame width in pixels
        height: Frame height in pixels
        duration_ms: Video duration in milliseconds
    """

    def __init__(self, video_path: Union[str, Path]):
        """
        Initialize video processor with video file.

        Args:
            video_path: Path to input video file

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video file cannot be opened
        """
        self.video_path = Path(video_path)

        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self._cap = cv2.VideoCapture(str(self.video_path))

        if not self._cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Extract metadata
        self.fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_ms = (self.frame_count / self.fps) * 1000 if self.fps > 0 else 0

        # Seek back to start
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def __del__(self):
        """Release video capture on destruction."""
        if hasattr(self, "_cap") and self._cap is not None:
            self._cap.release()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def close(self):
        """Release video capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
    ) -> Generator[np.ndarray, None, None]:
        """
        Iterate over video frames.

        Args:
            start_frame: First frame to yield (0-indexed)
            end_frame: Last frame to yield (exclusive), None for all
            step: Frame step (1 = every frame, 2 = every other, etc.)

        Yields:
            Frame as BGR numpy array (H, W, 3)
        """
        if end_frame is None:
            end_frame = self.frame_count

        # Seek to start frame
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx = start_frame
        while frame_idx < end_frame:
            ret, frame = self._cap.read()
            if not ret:
                break

            yield frame

            # Skip frames if step > 1
            if step > 1:
                for _ in range(step - 1):
                    frame_idx += 1
                    if frame_idx >= end_frame:
                        break
                    self._cap.read()  # Skip frame

            frame_idx += 1

    def get_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """
        Get a specific frame by number.

        Args:
            frame_number: Zero-indexed frame number

        Returns:
            Frame as BGR numpy array, or None if frame doesn't exist
        """
        if frame_number < 0 or frame_number >= self.frame_count:
            return None

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self._cap.read()

        if not ret:
            return None

        return frame

    def get_timestamp(self, frame_number: int) -> float:
        """
        Get timestamp in milliseconds for a frame number.

        Args:
            frame_number: Zero-indexed frame number

        Returns:
            Timestamp in milliseconds
        """
        if self.fps <= 0:
            return 0.0
        return (frame_number / self.fps) * 1000

    def get_frame_number(self, timestamp_ms: float) -> int:
        """
        Get frame number for a timestamp.

        Args:
            timestamp_ms: Timestamp in milliseconds

        Returns:
            Nearest frame number
        """
        if self.fps <= 0:
            return 0
        return int((timestamp_ms / 1000) * self.fps)

    def extract_audio(
        self,
        output_path: Optional[Union[str, Path]] = None,
        format: str = "wav",
    ) -> Optional[Path]:
        """
        Extract audio track from video using FFmpeg.

        Args:
            output_path: Path for extracted audio, auto-generated if None
            format: Audio format (wav, mp3, aac)

        Returns:
            Path to extracted audio file, or None if no audio track
        """
        if output_path is None:
            temp_dir = Path(tempfile.gettempdir())
            output_path = temp_dir / f"facesync_audio_{self.video_path.stem}.{format}"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if video has audio
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(self.video_path),
        ]

        try:
            result = subprocess.run(probe_cmd, capture_output=True, text=True)
            if "audio" not in result.stdout:
                return None
        except (subprocess.SubprocessError, FileNotFoundError):
            # FFprobe not available, try extraction anyway
            pass

        # Extract audio
        cmd = [
            "ffmpeg", "-y",
            "-i", str(self.video_path),
            "-vn",  # No video
            "-acodec", "pcm_s16le" if format == "wav" else "aac",
            str(output_path),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            return output_path
        except subprocess.CalledProcessError:
            return None
        except FileNotFoundError:
            raise RuntimeError("FFmpeg not found. Please install FFmpeg.")

    def get_resolution(self) -> Tuple[int, int]:
        """Get video resolution as (width, height)."""
        return (self.width, self.height)

    def get_aspect_ratio(self) -> float:
        """Get video aspect ratio (width / height)."""
        if self.height == 0:
            return 0.0
        return self.width / self.height

    @property
    def has_audio(self) -> bool:
        """Check if video has an audio track."""
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(self.video_path),
        ]

        try:
            result = subprocess.run(probe_cmd, capture_output=True, text=True)
            return "audio" in result.stdout
        except (subprocess.SubprocessError, FileNotFoundError):
            return False


class FrameBuffer:
    """
    Buffer for storing and accessing video frames.

    Useful for temporal operations that need access to past/future frames.
    """

    def __init__(self, max_size: int = 30):
        """
        Initialize frame buffer.

        Args:
            max_size: Maximum number of frames to store
        """
        self.max_size = max_size
        self._frames: list = []
        self._frame_numbers: list = []

    def add(self, frame: np.ndarray, frame_number: int):
        """Add a frame to the buffer."""
        self._frames.append(frame.copy())
        self._frame_numbers.append(frame_number)

        # Remove oldest if over capacity
        while len(self._frames) > self.max_size:
            self._frames.pop(0)
            self._frame_numbers.pop(0)

    def get(self, frame_number: int) -> Optional[np.ndarray]:
        """Get a frame by number from buffer."""
        try:
            idx = self._frame_numbers.index(frame_number)
            return self._frames[idx]
        except ValueError:
            return None

    def get_recent(self, count: int = 1) -> list:
        """Get most recent frames."""
        return self._frames[-count:]

    def clear(self):
        """Clear the buffer."""
        self._frames.clear()
        self._frame_numbers.clear()

    def __len__(self) -> int:
        return len(self._frames)
