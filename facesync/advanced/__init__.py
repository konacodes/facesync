"""Advanced modules for full-body processing and recompositing."""

from facesync.advanced.body_detector import BodyDetector, FaceROI
from facesync.advanced.face_cropper import FaceCropper
from facesync.advanced.scale_tracker import ScaleTracker
from facesync.advanced.recompositor import Recompositor

__all__ = [
    "BodyDetector",
    "FaceROI",
    "FaceCropper",
    "ScaleTracker",
    "Recompositor",
]
