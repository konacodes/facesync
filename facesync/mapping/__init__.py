"""Mapping modules for character rig loading and deformation."""

from facesync.mapping.rig_loader import RigLoader, CharacterRig, RigView, ControlPoint
from facesync.mapping.landmark_mapper import LandmarkMapper
from facesync.mapping.deformation_engine import DeformationEngine
from facesync.mapping.multi_view_handler import MultiViewHandler

__all__ = [
    "RigLoader",
    "CharacterRig",
    "RigView",
    "ControlPoint",
    "LandmarkMapper",
    "DeformationEngine",
    "MultiViewHandler",
]
