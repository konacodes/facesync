"""
Video encoding with FFmpeg integration and audio muxing.

Handles encoding rendered frames to video with proper codec
configuration and audio synchronization.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class VideoEncoder:
    """
    Encode rendered frames to video with proper audio sync.

    Uses FFmpeg for high-quality encoding with support for
    various codecs and formats.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        resolution: Tuple[int, int],
        codec: str = "libx264",
        crf: int = 18,
        pixel_format: str = "yuv420p",
    ):
        """
        Initialize video encoder.

        Args:
            output_path: Path for output video file
            fps: Frames per second
            resolution: (width, height) of output video
            codec: Video codec (libx264, libx265, etc.)
            crf: Constant Rate Factor (quality, lower = better)
            pixel_format: Pixel format for output
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.resolution = resolution
        self.codec = codec
        self.crf = crf
        self.pixel_format = pixel_format

        # Create temp directory for frames
        self.temp_dir = Path(tempfile.mkdtemp(prefix="facesync_"))
        self.frame_count = 0

        # Verify FFmpeg is available
        self._check_ffmpeg()

    def _check_ffmpeg(self):
        """Check if FFmpeg is available."""
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                check=True,
            )
        except (subprocess.SubprocessError, FileNotFoundError):
            raise RuntimeError(
                "FFmpeg not found. Please install FFmpeg."
            )

    def add_frame(self, frame: np.ndarray):
        """
        Add a frame to the render queue.

        Args:
            frame: Frame as numpy array (BGR or BGRA)
        """
        # Ensure correct size
        h, w = frame.shape[:2]
        target_w, target_h = self.resolution

        if (w, h) != (target_w, target_h):
            frame = cv2.resize(frame, (target_w, target_h))

        # Convert BGRA to BGR if needed
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # Save frame
        frame_path = self.temp_dir / f"frame_{self.frame_count:08d}.png"
        cv2.imwrite(str(frame_path), frame)
        self.frame_count += 1

    def add_frames(self, frames: List[np.ndarray]):
        """Add multiple frames."""
        for frame in frames:
            self.add_frame(frame)

    def finalize(
        self,
        audio_path: Optional[Union[str, Path]] = None,
        cleanup: bool = True,
    ) -> Path:
        """
        Encode all frames to video with optional audio.

        Args:
            audio_path: Path to audio file to mux
            cleanup: Remove temporary frame files after encoding

        Returns:
            Path to output video file
        """
        if self.frame_count == 0:
            raise ValueError("No frames to encode")

        # Ensure output directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build FFmpeg command
        frame_pattern = str(self.temp_dir / "frame_%08d.png")

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(self.fps),
            "-i", frame_pattern,
        ]

        # Add audio if provided
        if audio_path and Path(audio_path).exists():
            cmd.extend([
                "-i", str(audio_path),
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
            ])

        # Video encoding settings
        cmd.extend([
            "-c:v", self.codec,
            "-crf", str(self.crf),
            "-pix_fmt", self.pixel_format,
            "-preset", "medium",
            "-movflags", "+faststart",
            str(self.output_path),
        ])

        # Run FFmpeg
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg encoding failed: {e.stderr}")

        # Cleanup
        if cleanup:
            self._cleanup()

        return self.output_path

    def _cleanup(self):
        """Remove temporary files."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Cleanup temp files on exit
        self._cleanup()

    def __del__(self):
        # Ensure cleanup on destruction
        try:
            self._cleanup()
        except Exception:
            pass


class StreamingEncoder:
    """
    Streaming video encoder using FFmpeg pipe.

    Writes frames directly to FFmpeg process for memory efficiency.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        resolution: Tuple[int, int],
        codec: str = "libx264",
        crf: int = 18,
    ):
        """
        Initialize streaming encoder.

        Args:
            output_path: Output video path
            fps: Frames per second
            resolution: (width, height)
            codec: Video codec
            crf: Quality setting
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.resolution = resolution
        self.codec = codec
        self.crf = crf

        self._process: Optional[subprocess.Popen] = None
        self._frame_count = 0

    def start(self):
        """Start the FFmpeg encoder process."""
        width, height = self.resolution

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(self.fps),
            "-i", "-",  # Read from pipe
            "-c:v", self.codec,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            str(self.output_path),
        ]

        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write_frame(self, frame: np.ndarray):
        """
        Write a frame to the encoder.

        Args:
            frame: BGR numpy array
        """
        if self._process is None:
            self.start()

        # Ensure correct format
        h, w = frame.shape[:2]
        target_w, target_h = self.resolution

        if (w, h) != (target_w, target_h):
            frame = cv2.resize(frame, (target_w, target_h))

        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # Write to pipe
        self._process.stdin.write(frame.tobytes())
        self._frame_count += 1

    def finish(self) -> Path:
        """
        Finish encoding and close the process.

        Returns:
            Path to output video
        """
        if self._process is not None:
            self._process.stdin.close()
            self._process.wait()
            self._process = None

        return self.output_path

    @property
    def frame_count(self) -> int:
        """Get number of frames written."""
        return self._frame_count

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()


class VideoMuxer:
    """
    Mux audio and video streams together.
    """

    @staticmethod
    def mux(
        video_path: Union[str, Path],
        audio_path: Union[str, Path],
        output_path: Union[str, Path],
        copy_video: bool = True,
        copy_audio: bool = False,
    ) -> Path:
        """
        Combine video and audio into single file.

        Args:
            video_path: Input video file
            audio_path: Input audio file
            output_path: Output muxed file
            copy_video: Copy video stream without re-encoding
            copy_audio: Copy audio stream without re-encoding

        Returns:
            Path to output file
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy" if copy_video else "libx264",
            "-c:a", "copy" if copy_audio else "aac",
            "-shortest",
            str(output_path),
        ]

        subprocess.run(cmd, capture_output=True, check=True)
        return output_path

    @staticmethod
    def extract_audio(
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        format: str = "wav",
    ) -> Optional[Path]:
        """
        Extract audio from video file.

        Args:
            video_path: Input video
            output_path: Output audio path
            format: Audio format

        Returns:
            Path to audio file, or None if no audio
        """
        video_path = Path(video_path)
        output_path = Path(output_path)

        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le" if format == "wav" else "aac",
            str(output_path),
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
            if output_path.exists() and output_path.stat().st_size > 0:
                return output_path
        except subprocess.CalledProcessError:
            pass

        return None

    @staticmethod
    def adjust_audio_speed(
        audio_path: Union[str, Path],
        output_path: Union[str, Path],
        speed_factor: float,
    ) -> Path:
        """
        Adjust audio playback speed.

        Args:
            audio_path: Input audio
            output_path: Output audio
            speed_factor: Speed multiplier (1.0 = normal)

        Returns:
            Path to adjusted audio
        """
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        cmd = [
            "ffmpeg", "-y",
            "-i", str(audio_path),
            "-filter:a", f"atempo={speed_factor}",
            str(output_path),
        ]

        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
