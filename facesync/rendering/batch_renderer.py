"""
Parallel batch rendering for faster frame processing.

Renders multiple frames concurrently using thread pool
for improved throughput.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import threading

from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.mapping.rig_loader import CharacterRig
from facesync.mapping.multi_view_handler import MultiViewHandler
from facesync.rendering.frame_renderer import FrameRenderer, RenderSettings


@dataclass
class RenderJob:
    """
    A rendering job for batch processing.

    Attributes:
        frame_number: Frame index in sequence
        skeleton: Facial skeleton data
        view: Optional view override
    """
    frame_number: int
    skeleton: FacialSkeleton
    view: Optional[str] = None


@dataclass
class RenderResult:
    """
    Result of a render job.

    Attributes:
        frame_number: Frame index
        image: Rendered frame
        success: Whether rendering succeeded
        error: Error message if failed
    """
    frame_number: int
    image: Optional[np.ndarray] = None
    success: bool = True
    error: Optional[str] = None


class BatchRenderer:
    """
    Parallel frame rendering for faster processing.

    Uses a thread pool to render multiple frames concurrently.
    """

    def __init__(
        self,
        rig: CharacterRig,
        num_workers: int = 4,
        settings: Optional[RenderSettings] = None,
    ):
        """
        Initialize batch renderer.

        Args:
            rig: Character rig to render
            num_workers: Number of parallel workers
            settings: Render settings
        """
        self.rig = rig
        self.num_workers = num_workers
        self.settings = settings or RenderSettings()

        # Create per-worker renderers (thread-safe)
        self._renderers: Dict[int, FrameRenderer] = {}
        self._renderer_lock = threading.Lock()

        # Statistics
        self._total_frames = 0
        self._completed_frames = 0
        self._failed_frames = 0

    def _get_renderer(self, worker_id: int) -> FrameRenderer:
        """Get or create renderer for worker."""
        with self._renderer_lock:
            if worker_id not in self._renderers:
                self._renderers[worker_id] = FrameRenderer(
                    self.rig, self.settings
                )
            return self._renderers[worker_id]

    def render_all(
        self,
        skeletons: List[FacialSkeleton],
        progress_callback: Optional[Callable[[int, int], None]] = None,
        view: Optional[str] = None,
    ) -> List[np.ndarray]:
        """
        Render all frames, optionally in parallel.

        Args:
            skeletons: List of facial skeletons
            progress_callback: Called with (completed, total) after each frame
            view: Force specific view

        Returns:
            List of rendered frames in order
        """
        self._total_frames = len(skeletons)
        self._completed_frames = 0
        self._failed_frames = 0

        # Create jobs
        jobs = [
            RenderJob(
                frame_number=i,
                skeleton=skeleton,
                view=view,
            )
            for i, skeleton in enumerate(skeletons)
        ]

        # Process in parallel
        results: Dict[int, RenderResult] = {}

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all jobs
            futures = {
                executor.submit(self._render_job, job, worker_id): job
                for worker_id, job in enumerate(jobs)
            }

            # Collect results
            for future in as_completed(futures):
                job = futures[future]
                try:
                    result = future.result()
                    results[result.frame_number] = result

                    if result.success:
                        self._completed_frames += 1
                    else:
                        self._failed_frames += 1

                except Exception as e:
                    results[job.frame_number] = RenderResult(
                        frame_number=job.frame_number,
                        success=False,
                        error=str(e),
                    )
                    self._failed_frames += 1

                # Progress callback
                if progress_callback:
                    progress_callback(
                        self._completed_frames + self._failed_frames,
                        self._total_frames,
                    )

        # Sort by frame number and extract images
        sorted_results = [results[i] for i in range(len(skeletons))]
        return [
            r.image if r.success else self._create_error_frame()
            for r in sorted_results
        ]

    def _render_job(
        self,
        job: RenderJob,
        worker_id: int,
    ) -> RenderResult:
        """Render a single job."""
        try:
            renderer = self._get_renderer(worker_id % self.num_workers)
            image = renderer.render(job.skeleton, job.view)

            return RenderResult(
                frame_number=job.frame_number,
                image=image,
                success=True,
            )

        except Exception as e:
            return RenderResult(
                frame_number=job.frame_number,
                success=False,
                error=str(e),
            )

    def _create_error_frame(self) -> np.ndarray:
        """Create a placeholder frame for errors."""
        if self.settings.output_size:
            w, h = self.settings.output_size
        else:
            w, h = 640, 480

        # Red frame to indicate error
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 2] = 128  # Red channel

        return frame

    def render_sequential(
        self,
        skeletons: List[FacialSkeleton],
        progress_callback: Optional[Callable[[int, int], None]] = None,
        view: Optional[str] = None,
    ) -> List[np.ndarray]:
        """
        Render frames sequentially (non-parallel).

        Useful for debugging or when parallelism causes issues.

        Args:
            skeletons: List of facial skeletons
            progress_callback: Progress callback
            view: Force specific view

        Returns:
            List of rendered frames
        """
        renderer = self._get_renderer(0)
        frames = []

        for i, skeleton in enumerate(skeletons):
            try:
                frame = renderer.render(skeleton, view)
                frames.append(frame)
            except Exception:
                frames.append(self._create_error_frame())

            if progress_callback:
                progress_callback(i + 1, len(skeletons))

        return frames

    @property
    def statistics(self) -> Dict[str, int]:
        """Get rendering statistics."""
        return {
            "total": self._total_frames,
            "completed": self._completed_frames,
            "failed": self._failed_frames,
        }

    def reset_statistics(self):
        """Reset rendering statistics."""
        self._total_frames = 0
        self._completed_frames = 0
        self._failed_frames = 0


class ChunkRenderer:
    """
    Render frames in chunks for memory efficiency.

    Processes frames in batches to limit memory usage
    for long videos.
    """

    def __init__(
        self,
        rig: CharacterRig,
        chunk_size: int = 100,
        num_workers: int = 4,
    ):
        """
        Initialize chunk renderer.

        Args:
            rig: Character rig
            chunk_size: Number of frames per chunk
            num_workers: Parallel workers per chunk
        """
        self.rig = rig
        self.chunk_size = chunk_size
        self.num_workers = num_workers

        self._batch_renderer = BatchRenderer(rig, num_workers)

    def render_to_encoder(
        self,
        skeletons: List[FacialSkeleton],
        encoder,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        """
        Render frames directly to video encoder.

        Memory efficient - doesn't hold all frames in memory.

        Args:
            skeletons: List of facial skeletons
            encoder: VideoEncoder instance
            progress_callback: Progress callback
        """
        total = len(skeletons)

        for chunk_start in range(0, total, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, total)
            chunk = skeletons[chunk_start:chunk_end]

            # Render chunk
            def chunk_progress(done: int, chunk_total: int):
                if progress_callback:
                    progress_callback(
                        chunk_start + done,
                        total,
                    )

            frames = self._batch_renderer.render_all(
                chunk,
                progress_callback=chunk_progress,
            )

            # Write to encoder
            for frame in frames:
                encoder.add_frame(frame)

    def render_generator(
        self,
        skeletons: List[FacialSkeleton],
    ):
        """
        Generator that yields rendered frames.

        Memory efficient - processes one chunk at a time.

        Args:
            skeletons: List of facial skeletons

        Yields:
            Rendered frames one at a time
        """
        total = len(skeletons)

        for chunk_start in range(0, total, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, total)
            chunk = skeletons[chunk_start:chunk_end]

            frames = self._batch_renderer.render_all(chunk)

            for frame in frames:
                yield frame
