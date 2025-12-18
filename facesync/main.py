"""
FaceSync Studio - Facial motion capture to 2D character animation pipeline.

CLI entry point for processing videos and applying facial motion
to 2D character rigs.
"""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from facesync.core.video_processor import VideoProcessor
from facesync.core.landmark_extractor import LandmarkExtractor
from facesync.core.audio_processor import AudioProcessor
from facesync.tracking.eye_tracker import EyeTracker
from facesync.tracking.eyebrow_tracker import EyebrowTracker
from facesync.tracking.lip_tracker import LipTracker
from facesync.tracking.muscle_tracker import MuscleTracker
from facesync.tracking.head_tracker import HeadTracker
from facesync.skeleton.facial_skeleton import FacialSkeleton
from facesync.skeleton.skeleton_smoother import SkeletonSmoother
from facesync.skeleton.skeleton_exporter import SkeletonExporter
from facesync.mapping.rig_loader import RigLoader
from facesync.rendering.batch_renderer import BatchRenderer
from facesync.rendering.video_encoder import VideoEncoder
from facesync.utils.visualizer import Visualizer

console = Console()


class FacialTracker:
    """
    Combined facial tracking from all sub-trackers.
    """

    def __init__(self, smoothing: float = 0.5):
        """
        Initialize facial tracker.

        Args:
            smoothing: Temporal smoothing strength (0-1)
        """
        self.smoothing = smoothing

        self._extractor = LandmarkExtractor()
        self._eye_tracker = EyeTracker()
        self._eyebrow_tracker = EyebrowTracker()
        self._lip_tracker = LipTracker()
        self._muscle_tracker = MuscleTracker()
        self._head_tracker = HeadTracker()
        self._smoother = SkeletonSmoother(smoothing_strength=smoothing)

    def process_frame(
        self,
        frame_idx: int,
        frame,
        timestamp_ms: float,
    ) -> FacialSkeleton:
        """
        Process a video frame and extract facial skeleton.

        Args:
            frame_idx: Frame number
            frame: BGR video frame
            timestamp_ms: Frame timestamp in milliseconds

        Returns:
            FacialSkeleton with all tracking data
        """
        # Extract landmarks
        result = self._extractor.extract(frame)

        if result is None:
            # Return empty skeleton for frames without faces
            return FacialSkeleton(
                frame_number=frame_idx,
                timestamp_ms=timestamp_ms,
                detection_confidence=0.0,
                landmark_confidence=0.0,
            )

        landmarks = result.landmarks_normalized
        h, w = frame.shape[:2]

        # Track all facial features
        left_eye, right_eye, blink_state, is_winking, wink_eye = self._eye_tracker.process(
            landmarks, frame_idx
        )
        eyebrow_state = self._eyebrow_tracker.process(landmarks)
        lip_state = self._lip_tracker.process(landmarks)
        muscle_state = self._muscle_tracker.process(landmarks)
        head_pose, head_motion = self._head_tracker.process(landmarks, (w, h))

        # Build skeleton
        skeleton = FacialSkeleton(
            frame_number=frame_idx,
            timestamp_ms=timestamp_ms,
            landmarks_normalized=landmarks,
            landmarks_pixel=result.landmarks_pixel,
            # Eye tracking
            left_eye_openness=left_eye.openness,
            right_eye_openness=right_eye.openness,
            left_eye_gaze=left_eye.gaze,
            right_eye_gaze=right_eye.gaze,
            blink_state=blink_state,
            is_winking=is_winking,
            wink_eye=wink_eye,
            # Eyebrow tracking
            left_eyebrow_raise=eyebrow_state.left_raise,
            right_eyebrow_raise=eyebrow_state.right_raise,
            eyebrow_squeeze=eyebrow_state.squeeze,
            # Lip/mouth tracking
            mouth_open=lip_state.mouth_open,
            mouth_wide=lip_state.mouth_wide,
            mouth_pucker=lip_state.mouth_pucker,
            jaw_open=lip_state.jaw_open,
            current_viseme=lip_state.current_viseme,
            lip_sync_weights=lip_state.viseme_weights,
            # Muscle tracking
            left_cheek_puff=muscle_state.left_cheek_puff,
            right_cheek_puff=muscle_state.right_cheek_puff,
            nose_wrinkle=muscle_state.nose_wrinkle,
            left_squint=muscle_state.left_squint,
            right_squint=muscle_state.right_squint,
            # Head pose
            head_rotation=(head_pose.pitch, head_pose.yaw, head_pose.roll),
            head_position=head_pose.position,
            # Confidence
            detection_confidence=result.confidence,
            landmark_confidence=result.confidence,
        )

        # Apply temporal smoothing
        skeleton = self._smoother.smooth_realtime(skeleton)

        return skeleton

    def close(self):
        """Release resources."""
        self._extractor.close()


@click.group()
@click.version_option(version="1.0.0", prog_name="FaceSync Studio")
def cli():
    """FaceSync Studio - Facial motion capture to 2D animation pipeline."""
    pass


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.argument("rig_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--view", default="front", help="Character view to use (front/side/quarter)")
@click.option("--preview", is_flag=True, help="Show preview during processing")
@click.option("--debug-skeleton", is_flag=True, help="Output skeleton visualization")
@click.option("--fps", default=None, type=float, help="Override output FPS")
@click.option("--smoothing", default=0.5, type=float, help="Temporal smoothing strength (0-1)")
@click.option("--workers", default=4, type=int, help="Number of parallel render workers")
def process(
    video_path: str,
    rig_path: str,
    output_path: str,
    view: str,
    preview: bool,
    debug_skeleton: bool,
    fps: Optional[float],
    smoothing: float,
    workers: int,
):
    """
    Process video and apply facial motion to 2D character rig.

    VIDEO_PATH: Input video with face to track
    RIG_PATH: Character rig definition (JSON) or image folder
    OUTPUT_PATH: Output video path
    """
    console.print("[bold blue]FaceSync Studio[/bold blue]")
    console.print(f"Processing: {video_path}")

    try:
        # Load video
        video = VideoProcessor(video_path)
        if fps is None:
            fps = video.fps

        console.print(f"Video: {video.width}x{video.height} @ {video.fps:.2f}fps, {video.frame_count} frames")

        # Load rig
        rig = RigLoader.load(rig_path)
        console.print(f"Loaded rig: {rig.name} with views: {rig.available_views}")

        if view not in rig.available_views:
            console.print(f"[yellow]Warning: View '{view}' not found, using '{rig.available_views[0]}'[/yellow]")
            view = rig.available_views[0]

        # Extract audio
        audio_path = None
        if video.has_audio:
            console.print("Extracting audio...")
            audio_path = video.extract_audio()

        # Initialize tracker
        tracker = FacialTracker(smoothing=smoothing)

        # Process frames
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
        ) as progress:

            # Phase 1: Extract skeletons
            task1 = progress.add_task("Extracting facial data...", total=video.frame_count)

            skeletons = []
            visualizer = Visualizer() if debug_skeleton else None

            for frame_idx, frame in enumerate(video.frames()):
                skeleton = tracker.process_frame(
                    frame_idx,
                    frame,
                    video.get_timestamp(frame_idx),
                )
                skeletons.append(skeleton)

                if preview:
                    import cv2
                    display = visualizer.draw_landmarks(frame, skeleton) if visualizer else frame
                    display = visualizer.draw_tracking_info(display, skeleton) if visualizer else display
                    cv2.imshow("FaceSync Preview", display)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                progress.update(task1, advance=1)

            if preview:
                import cv2
                cv2.destroyAllWindows()

            # Phase 2: Render frames
            task2 = progress.add_task("Rendering animation...", total=len(skeletons))

            renderer = BatchRenderer(rig, num_workers=workers)

            def render_progress(done: int, total: int):
                progress.update(task2, completed=done)

            rendered_frames = renderer.render_all(
                skeletons,
                progress_callback=render_progress,
                view=view,
            )

            # Phase 3: Encode video
            task3 = progress.add_task("Encoding video...", total=len(rendered_frames))

            # Determine output resolution
            if rendered_frames:
                h, w = rendered_frames[0].shape[:2]
                resolution = (w, h)
            else:
                resolution = (video.width, video.height)

            encoder = VideoEncoder(output_path, fps, resolution)

            for i, frame in enumerate(rendered_frames):
                encoder.add_frame(frame)
                progress.update(task3, advance=1)

            encoder.finalize(audio_path)

        # Cleanup
        tracker.close()
        video.close()

        console.print(f"[bold green]✓[/bold green] Output saved to: {output_path}")

        # Export skeleton if debug mode
        if debug_skeleton:
            skeleton_path = Path(output_path).with_suffix(".json")
            exporter = SkeletonExporter(skeleton_path)
            exporter.export_json(skeletons, include_landmarks=False)
            console.print(f"[bold green]✓[/bold green] Skeleton data saved to: {skeleton_path}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise click.Abort()


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.argument("rig_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--face-padding", default=0.3, type=float, help="Padding around detected face")
def process_fullbody(
    video_path: str,
    rig_path: str,
    output_path: str,
    face_padding: float,
):
    """
    Process full-body video with automatic face detection and recompositing.

    Detects face in each frame, processes it, then composites back onto body.
    """
    console.print("[bold blue]FaceSync Studio - Full Body Mode[/bold blue]")
    console.print(f"Processing: {video_path}")

    try:
        from facesync.advanced.body_detector import BodyDetector
        from facesync.advanced.face_cropper import FaceCropper, CropSettings
        from facesync.advanced.scale_tracker import ScaleTracker
        from facesync.advanced.recompositor import Recompositor

        video = VideoProcessor(video_path)
        rig = RigLoader.load(rig_path)

        body_detector = BodyDetector()
        cropper = FaceCropper(CropSettings(padding_ratio=face_padding))
        scale_tracker = ScaleTracker()
        recompositor = Recompositor()
        tracker = FacialTracker()

        renderer = BatchRenderer(rig, num_workers=4)

        # Extract audio
        audio_path = video.extract_audio() if video.has_audio else None

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        ) as progress:

            task = progress.add_task("Processing frames...", total=video.frame_count)

            original_frames = []
            skeletons = []
            scale_infos = []

            # Phase 1: Extract and track
            for frame_idx, frame in enumerate(video.frames()):
                original_frames.append(frame.copy())

                # Detect and crop face
                roi = body_detector.detect_face_roi(frame, face_padding)

                if roi:
                    cropped, used_roi = cropper.crop(frame, roi)
                    scale_info = scale_tracker.update(frame_idx, used_roi)
                    scale_infos.append(scale_info)

                    # Process cropped face
                    skeleton = tracker.process_frame(
                        frame_idx,
                        cropped,
                        video.get_timestamp(frame_idx),
                    )
                else:
                    skeleton = FacialSkeleton(
                        frame_number=frame_idx,
                        timestamp_ms=video.get_timestamp(frame_idx),
                    )
                    scale_infos.append(None)

                skeletons.append(skeleton)
                progress.update(task, advance=1)

            # Phase 2: Render and composite
            task2 = progress.add_task("Rendering...", total=len(skeletons))

            rendered_faces = renderer.render_all(skeletons)

            output_frames = []
            for i, (original, rendered, scale_info) in enumerate(
                zip(original_frames, rendered_faces, scale_infos)
            ):
                if scale_info:
                    composited = recompositor.composite(
                        original, rendered, scale_info.roi, scale_info
                    )
                else:
                    composited = original

                output_frames.append(composited)
                progress.update(task2, advance=1)

            # Phase 3: Encode
            task3 = progress.add_task("Encoding...", total=len(output_frames))

            h, w = output_frames[0].shape[:2]
            encoder = VideoEncoder(output_path, video.fps, (w, h))

            for frame in output_frames:
                encoder.add_frame(frame)
                progress.update(task3, advance=1)

            encoder.finalize(audio_path)

        tracker.close()
        body_detector.close()
        video.close()

        console.print(f"[bold green]✓[/bold green] Output saved to: {output_path}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise click.Abort()


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--format", "output_format", default="json", type=click.Choice(["json", "binary"]))
@click.option("--smoothing", default=0.5, type=float, help="Smoothing strength")
def extract_skeleton(
    video_path: str,
    output_path: str,
    output_format: str,
    smoothing: float,
):
    """
    Extract facial skeleton data from video and save to file.

    Useful for debugging or using skeleton data in other applications.
    """
    console.print("[bold blue]FaceSync Studio - Skeleton Extraction[/bold blue]")
    console.print(f"Processing: {video_path}")

    try:
        video = VideoProcessor(video_path)
        tracker = FacialTracker(smoothing=smoothing)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        ) as progress:

            task = progress.add_task("Extracting...", total=video.frame_count)

            skeletons = []
            for frame_idx, frame in enumerate(video.frames()):
                skeleton = tracker.process_frame(
                    frame_idx,
                    frame,
                    video.get_timestamp(frame_idx),
                )
                skeletons.append(skeleton)
                progress.update(task, advance=1)

        # Export
        exporter = SkeletonExporter(output_path)

        if output_format == "json":
            exporter.export_json(skeletons)
        else:
            exporter.export_binary(skeletons)

        tracker.close()
        video.close()

        console.print(f"[bold green]✓[/bold green] Skeleton data saved to: {output_path}")
        console.print(f"   Frames: {len(skeletons)}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise click.Abort()


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--output", "-o", default="rig_config.json", help="Output rig config path")
@click.option("--auto", is_flag=True, help="Use automatic calibration")
def create_rig(
    image_path: str,
    output: str,
    auto: bool,
):
    """
    Interactive rig creation tool.

    Opens GUI to place control points on character image.
    """
    console.print("[bold blue]FaceSync Studio - Rig Creator[/bold blue]")

    try:
        from facesync.utils.calibration import RigCalibrator, AutoCalibrator
        import cv2

        if auto:
            console.print("Running automatic calibration...")
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            calibrator = AutoCalibrator()
            points = calibrator.calibrate(image)

            # Create rig config
            import json
            config = {
                "name": Path(image_path).stem,
                "views": {
                    "front": {
                        "image": Path(image_path).name,
                        "control_points": {
                            name: {
                                "position": list(point.rig_position),
                                "linked_landmarks": point.landmark_indices,
                                "influence_radius": 0.05,
                            }
                            for name, point in points.items()
                        }
                    }
                }
            }

            with open(output, "w") as f:
                json.dump(config, f, indent=2)

            console.print(f"[bold green]✓[/bold green] Auto-calibrated rig saved to: {output}")
            console.print(f"   Control points: {len(points)}")

        else:
            calibrator = RigCalibrator(image_path)
            if calibrator.run():
                calibrator.save(output)
                console.print(f"[bold green]✓[/bold green] Rig saved to: {output}")
            else:
                console.print("[yellow]Calibration cancelled[/yellow]")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise click.Abort()


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output image path")
def preview_landmarks(
    video_path: str,
    output: Optional[str],
):
    """
    Preview facial landmark detection on video.

    Shows landmarks overlaid on video for debugging.
    """
    console.print("[bold blue]FaceSync Studio - Landmark Preview[/bold blue]")

    try:
        import cv2

        video = VideoProcessor(video_path)
        extractor = LandmarkExtractor()
        visualizer = Visualizer()

        console.print("Press Q to quit, S to save frame")

        for frame in video.frames():
            result = extractor.extract(frame)

            if result:
                skeleton = FacialSkeleton(
                    frame_number=0,
                    timestamp_ms=0,
                    landmarks_normalized=result.landmarks_normalized,
                    landmarks_pixel=result.landmarks_pixel,
                )
                display = visualizer.draw_landmarks(frame, skeleton)
                display = visualizer.draw_connections(display, skeleton)
            else:
                display = frame

            cv2.imshow("Landmark Preview", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and output:
                cv2.imwrite(output, display)
                console.print(f"Saved: {output}")

        cv2.destroyAllWindows()
        extractor.close()
        video.close()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise click.Abort()


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
