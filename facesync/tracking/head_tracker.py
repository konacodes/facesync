"""
Head pose tracking for rotation, tilt, and nod detection.

Estimates 3D head pose from 2D facial landmarks using perspective-n-point
(PnP) algorithm.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple
import cv2
import numpy as np


@dataclass
class HeadPose:
    """
    Complete head pose information.

    Attributes:
        pitch: Rotation around X-axis (nodding) in degrees
        yaw: Rotation around Y-axis (turning left/right) in degrees
        roll: Rotation around Z-axis (tilting) in degrees
        position: (x, y, z) translation in camera coordinates
        rotation_vector: Raw rotation vector from PnP
        translation_vector: Raw translation vector from PnP
    """
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_vector: Optional[np.ndarray] = None
    translation_vector: Optional[np.ndarray] = None

    @property
    def rotation(self) -> Tuple[float, float, float]:
        """Get rotation as (pitch, yaw, roll) tuple."""
        return (self.pitch, self.yaw, self.roll)

    @property
    def is_facing_camera(self) -> bool:
        """Check if head is roughly facing camera."""
        return abs(self.yaw) < 30 and abs(self.pitch) < 30


@dataclass
class HeadMotion:
    """
    Detected head motion events.

    Attributes:
        is_nodding: True if nod detected
        is_shaking: True if head shake detected
        nod_direction: "up" or "down" if nodding
        shake_direction: "left" or "right" if shaking
        motion_intensity: Overall motion intensity (0 to 1)
    """
    is_nodding: bool = False
    is_shaking: bool = False
    nod_direction: Optional[str] = None
    shake_direction: Optional[str] = None
    motion_intensity: float = 0.0


class HeadTracker:
    """
    Track head pose and detect motion events.

    Uses perspective-n-point (PnP) algorithm to estimate 3D head pose
    from 2D facial landmarks. Also detects nodding and head shaking.
    """

    # 3D model points for head pose estimation
    # These are approximate positions of facial landmarks in a normalized 3D space
    MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),   # Right eye right corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ], dtype=np.float64)

    # MediaPipe landmark indices for the 6 model points
    LANDMARK_INDICES = [
        4,    # Nose tip
        152,  # Chin
        33,   # Left eye outer corner
        263,  # Right eye outer corner
        61,   # Left mouth corner
        291,  # Right mouth corner
    ]

    def __init__(
        self,
        temporal_buffer_size: int = 10,
        motion_threshold: float = 5.0,
    ):
        """
        Initialize head tracker.

        Args:
            temporal_buffer_size: Frames to buffer for motion detection
            motion_threshold: Minimum angle change (degrees) to detect motion
        """
        self.temporal_buffer_size = temporal_buffer_size
        self.motion_threshold = motion_threshold

        # Temporal buffers for motion detection
        self._pitch_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)
        self._yaw_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)
        self._roll_buffer: Deque[float] = deque(maxlen=temporal_buffer_size)

        # Camera parameters (will be estimated from frame size)
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((4, 1))

        # Current state
        self._current_pose = HeadPose()
        self._frame_size: Optional[Tuple[int, int]] = None

    def process(
        self,
        landmarks: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> Tuple[HeadPose, HeadMotion]:
        """
        Process landmarks and extract head pose data.

        Args:
            landmarks: MediaPipe face mesh landmarks (normalized 0-1)
            frame_size: (width, height) of the video frame

        Returns:
            Tuple of (HeadPose, HeadMotion)
        """
        # Update camera matrix if frame size changed
        if frame_size != self._frame_size:
            self._frame_size = frame_size
            self._update_camera_matrix(frame_size)

        # Convert normalized landmarks to pixel coordinates
        landmarks_px = landmarks[:, :2] * np.array(frame_size)

        # Get the 6 key points for pose estimation
        image_points = landmarks_px[self.LANDMARK_INDICES]

        # Solve PnP
        pose = self._solve_pnp(image_points)

        # Add to buffers for motion detection
        self._pitch_buffer.append(pose.pitch)
        self._yaw_buffer.append(pose.yaw)
        self._roll_buffer.append(pose.roll)

        # Detect motion
        motion = self._detect_motion()

        self._current_pose = pose
        return pose, motion

    def _update_camera_matrix(self, frame_size: Tuple[int, int]):
        """Update camera intrinsic matrix for frame size."""
        width, height = frame_size

        # Approximate camera intrinsics
        focal_length = width  # Approximate focal length
        center = (width / 2, height / 2)

        self._camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)

    def _solve_pnp(self, image_points: np.ndarray) -> HeadPose:
        """
        Solve perspective-n-point problem to get head pose.

        Args:
            image_points: 2D image points in pixel coordinates

        Returns:
            HeadPose with rotation and translation
        """
        if self._camera_matrix is None:
            return HeadPose()

        # Ensure correct shape
        image_points = image_points.astype(np.float64).reshape(-1, 1, 2)

        try:
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.MODEL_POINTS,
                image_points,
                self._camera_matrix,
                self._dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

            if not success:
                return HeadPose()

            # Convert rotation vector to rotation matrix
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

            # Extract Euler angles
            pitch, yaw, roll = self._rotation_matrix_to_euler(rotation_matrix)

            return HeadPose(
                pitch=float(pitch),
                yaw=float(yaw),
                roll=float(roll),
                position=(
                    float(translation_vector[0]),
                    float(translation_vector[1]),
                    float(translation_vector[2]),
                ),
                rotation_vector=rotation_vector,
                translation_vector=translation_vector,
            )

        except cv2.error:
            return HeadPose()

    def _rotation_matrix_to_euler(
        self,
        rotation_matrix: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Convert rotation matrix to Euler angles (pitch, yaw, roll).

        Returns angles in degrees.
        """
        # Extract angles using the convention:
        # pitch = rotation around X
        # yaw = rotation around Y
        # roll = rotation around Z

        sy = np.sqrt(
            rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2
        )

        singular = sy < 1e-6

        if not singular:
            pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = 0

        # Convert to degrees
        pitch = np.degrees(pitch)
        yaw = np.degrees(yaw)
        roll = np.degrees(roll)

        return pitch, yaw, roll

    def _detect_motion(self) -> HeadMotion:
        """
        Detect head motion (nodding, shaking) from pose history.

        Returns:
            HeadMotion with detected motion events
        """
        if len(self._pitch_buffer) < 5:
            return HeadMotion()

        # Calculate pitch and yaw changes
        pitch_values = list(self._pitch_buffer)
        yaw_values = list(self._yaw_buffer)

        pitch_range = max(pitch_values) - min(pitch_values)
        yaw_range = max(yaw_values) - min(yaw_values)

        # Detect nodding (pitch oscillation)
        is_nodding = False
        nod_direction = None
        if pitch_range > self.motion_threshold * 2:
            # Check for direction changes (oscillation)
            pitch_diff = np.diff(pitch_values)
            sign_changes = np.sum(np.diff(np.sign(pitch_diff)) != 0)
            if sign_changes >= 2:
                is_nodding = True
                # Current direction
                if pitch_values[-1] > pitch_values[-2]:
                    nod_direction = "down"  # Pitch increasing = head going down
                else:
                    nod_direction = "up"

        # Detect head shaking (yaw oscillation)
        is_shaking = False
        shake_direction = None
        if yaw_range > self.motion_threshold * 2:
            yaw_diff = np.diff(yaw_values)
            sign_changes = np.sum(np.diff(np.sign(yaw_diff)) != 0)
            if sign_changes >= 2:
                is_shaking = True
                if yaw_values[-1] > yaw_values[-2]:
                    shake_direction = "right"
                else:
                    shake_direction = "left"

        # Calculate overall motion intensity
        motion_intensity = np.sqrt(pitch_range ** 2 + yaw_range ** 2) / 90.0
        motion_intensity = float(np.clip(motion_intensity, 0, 1))

        return HeadMotion(
            is_nodding=is_nodding,
            is_shaking=is_shaking,
            nod_direction=nod_direction,
            shake_direction=shake_direction,
            motion_intensity=motion_intensity,
        )

    def get_view_direction(self) -> str:
        """
        Get approximate view direction based on head pose.

        Returns:
            One of: "front", "left", "right", "up", "down"
        """
        pose = self._current_pose

        # Determine primary direction
        if abs(pose.yaw) > 30:
            return "left" if pose.yaw < 0 else "right"
        elif abs(pose.pitch) > 25:
            return "up" if pose.pitch < 0 else "down"
        else:
            return "front"

    def get_smoothed_pose(self) -> HeadPose:
        """
        Get temporally smoothed head pose.

        Returns:
            HeadPose with smoothed rotation values
        """
        if not self._pitch_buffer:
            return self._current_pose

        avg_pitch = np.mean(self._pitch_buffer)
        avg_yaw = np.mean(self._yaw_buffer)
        avg_roll = np.mean(self._roll_buffer)

        return HeadPose(
            pitch=float(avg_pitch),
            yaw=float(avg_yaw),
            roll=float(avg_roll),
            position=self._current_pose.position,
            rotation_vector=self._current_pose.rotation_vector,
            translation_vector=self._current_pose.translation_vector,
        )

    def reset(self):
        """Reset tracker state."""
        self._pitch_buffer.clear()
        self._yaw_buffer.clear()
        self._roll_buffer.clear()

    @property
    def current_pose(self) -> HeadPose:
        """Get current head pose."""
        return self._current_pose
