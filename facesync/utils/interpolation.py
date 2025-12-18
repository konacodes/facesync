"""
Frame interpolation utilities.

Provides interpolation for skeleton data and rendered frames
for temporal smoothing and frame rate conversion.
"""

from typing import List, Optional
import numpy as np
from scipy import interpolate

from facesync.skeleton.facial_skeleton import FacialSkeleton


class Interpolator:
    """
    Interpolation utilities for skeleton and frame data.

    Provides linear, cubic, and custom interpolation methods
    for smooth animation and frame rate conversion.
    """

    def __init__(self, method: str = "linear"):
        """
        Initialize interpolator.

        Args:
            method: Interpolation method ("linear", "cubic", "nearest")
        """
        self.method = method

    def interpolate_skeletons(
        self,
        skeletons: List[FacialSkeleton],
        target_frame_count: int,
    ) -> List[FacialSkeleton]:
        """
        Interpolate skeleton sequence to target frame count.

        Useful for frame rate conversion.

        Args:
            skeletons: Source skeleton sequence
            target_frame_count: Desired number of frames

        Returns:
            Interpolated skeleton sequence
        """
        if not skeletons:
            return []

        if len(skeletons) == 1:
            return [skeletons[0].copy() for _ in range(target_frame_count)]

        source_count = len(skeletons)

        # Calculate interpolation positions
        source_positions = np.linspace(0, 1, source_count)
        target_positions = np.linspace(0, 1, target_frame_count)

        result = []

        for t_pos in target_positions:
            # Find surrounding frames
            idx = np.searchsorted(source_positions, t_pos)

            if idx == 0:
                result.append(skeletons[0].copy())
            elif idx >= source_count:
                result.append(skeletons[-1].copy())
            else:
                # Interpolate between frames
                s1 = skeletons[idx - 1]
                s2 = skeletons[idx]

                local_t = (t_pos - source_positions[idx - 1]) / (
                    source_positions[idx] - source_positions[idx - 1]
                )

                if self.method == "cubic":
                    local_t = self._smooth_step(local_t)

                interpolated = s1.interpolate(s2, local_t)
                result.append(interpolated)

        # Update frame numbers
        for i, skeleton in enumerate(result):
            skeleton.frame_number = i
            skeleton.timestamp_ms = (i / target_frame_count) * skeletons[-1].timestamp_ms

        return result

    def interpolate_missing(
        self,
        skeletons: List[Optional[FacialSkeleton]],
    ) -> List[FacialSkeleton]:
        """
        Interpolate missing frames in a sequence.

        Fills None entries with interpolated data from neighbors.

        Args:
            skeletons: Sequence with some None entries

        Returns:
            Complete sequence with all frames filled
        """
        if not skeletons:
            return []

        result = []
        valid_indices = [i for i, s in enumerate(skeletons) if s is not None]

        if not valid_indices:
            raise ValueError("No valid skeletons to interpolate from")

        for i in range(len(skeletons)):
            if skeletons[i] is not None:
                result.append(skeletons[i].copy())
            else:
                # Find nearest valid frames
                before_idx = None
                after_idx = None

                for vi in valid_indices:
                    if vi < i:
                        before_idx = vi
                    elif vi > i and after_idx is None:
                        after_idx = vi
                        break

                if before_idx is None and after_idx is None:
                    raise ValueError("No valid frames to interpolate from")
                elif before_idx is None:
                    result.append(skeletons[after_idx].copy())
                elif after_idx is None:
                    result.append(skeletons[before_idx].copy())
                else:
                    # Interpolate
                    t = (i - before_idx) / (after_idx - before_idx)
                    interpolated = skeletons[before_idx].interpolate(
                        skeletons[after_idx], t
                    )
                    result.append(interpolated)

        # Update frame numbers
        for i, skeleton in enumerate(result):
            skeleton.frame_number = i

        return result

    def _smooth_step(self, t: float) -> float:
        """Apply smooth step function for easing."""
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    def interpolate_values(
        self,
        values: List[float],
        target_count: int,
    ) -> List[float]:
        """
        Interpolate a sequence of scalar values.

        Args:
            values: Source values
            target_count: Target number of values

        Returns:
            Interpolated values
        """
        if len(values) < 2:
            return [values[0] if values else 0.0] * target_count

        x = np.linspace(0, 1, len(values))
        target_x = np.linspace(0, 1, target_count)

        if self.method == "linear":
            f = interpolate.interp1d(x, values, kind="linear")
        elif self.method == "cubic":
            f = interpolate.interp1d(x, values, kind="cubic")
        else:
            f = interpolate.interp1d(x, values, kind="nearest")

        return list(f(target_x))


class FrameInterpolator:
    """
    Interpolate between rendered frames for smooth playback.
    """

    def __init__(self):
        """Initialize frame interpolator."""
        pass

    def interpolate_frames(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        t: float,
    ) -> np.ndarray:
        """
        Interpolate between two frames.

        Uses simple alpha blending for now.
        More sophisticated optical flow could be added.

        Args:
            frame1: First frame
            frame2: Second frame
            t: Interpolation factor (0 = frame1, 1 = frame2)

        Returns:
            Interpolated frame
        """
        t = np.clip(t, 0, 1)

        # Simple blend
        blended = (
            frame1.astype(float) * (1 - t) +
            frame2.astype(float) * t
        )

        return blended.astype(np.uint8)

    def generate_intermediate_frames(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        count: int,
    ) -> List[np.ndarray]:
        """
        Generate intermediate frames between two keyframes.

        Args:
            frame1: Start frame
            frame2: End frame
            count: Number of intermediate frames

        Returns:
            List of intermediate frames
        """
        result = []

        for i in range(count):
            t = (i + 1) / (count + 1)
            interpolated = self.interpolate_frames(frame1, frame2, t)
            result.append(interpolated)

        return result


class TimingInterpolator:
    """
    Handle timing interpolation for audio sync.
    """

    def __init__(
        self,
        source_fps: float,
        target_fps: float,
    ):
        """
        Initialize timing interpolator.

        Args:
            source_fps: Source video frame rate
            target_fps: Target output frame rate
        """
        self.source_fps = source_fps
        self.target_fps = target_fps

    def map_frame(self, target_frame: int) -> float:
        """
        Map target frame number to source frame position.

        Args:
            target_frame: Target frame number

        Returns:
            Source frame position (can be fractional)
        """
        target_time = target_frame / self.target_fps
        return target_time * self.source_fps

    def map_time(self, time_seconds: float) -> int:
        """
        Map time to target frame number.

        Args:
            time_seconds: Time in seconds

        Returns:
            Target frame number
        """
        return int(time_seconds * self.target_fps)

    def get_blend_info(
        self,
        target_frame: int,
    ) -> tuple:
        """
        Get blending information for frame interpolation.

        Args:
            target_frame: Target frame number

        Returns:
            Tuple of (source_frame_1, source_frame_2, blend_factor)
        """
        source_pos = self.map_frame(target_frame)
        frame1 = int(source_pos)
        frame2 = frame1 + 1
        blend = source_pos - frame1

        return frame1, frame2, blend
