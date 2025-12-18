"""
FaceSync Studio - Facial motion capture to 2D character animation pipeline.

This package provides tools for:
- Extracting facial skeletal data from video (landmarks, expressions, eye tracking, lip sync)
- Mapping motion data onto 2D character images
- Rendering frame-synchronized video output with audio
- Full-body video processing with face auto-cropping and recompositing

Usage:
    facesync process input.mp4 character_rig.json output.mp4
    facesync extract-skeleton input.mp4 skeleton.json
    facesync create-rig character.png --output rig.json
"""

__version__ = "1.0.0"
__author__ = "FaceSync Studio"

# Core exports
from facesync.skeleton.facial_skeleton import FacialSkeleton, LandmarkIndices
from facesync.mapping.rig_loader import CharacterRig, RigLoader, RigView, ControlPoint

# Processing
from facesync.core.video_processor import VideoProcessor
from facesync.core.landmark_extractor import LandmarkExtractor
from facesync.core.face_detector import FaceDetector

# Rendering
from facesync.rendering.frame_renderer import FrameRenderer
from facesync.rendering.video_encoder import VideoEncoder
from facesync.rendering.batch_renderer import BatchRenderer

__all__ = [
    # Version
    "__version__",
    # Skeleton
    "FacialSkeleton",
    "LandmarkIndices",
    # Rig
    "CharacterRig",
    "RigLoader",
    "RigView",
    "ControlPoint",
    # Processing
    "VideoProcessor",
    "LandmarkExtractor",
    "FaceDetector",
    # Rendering
    "FrameRenderer",
    "VideoEncoder",
    "BatchRenderer",
]
