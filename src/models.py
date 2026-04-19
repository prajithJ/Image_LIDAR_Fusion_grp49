from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CalibrationData:
    projection_matrix: np.ndarray
    rectification_matrix: np.ndarray
    lidar_to_camera: np.ndarray


@dataclass(frozen=True)
class SensorFrame:
    sample_id: str
    image_path: Path
    lidar_path: Path
    calibration_path: Path
    calibration: CalibrationData


@dataclass(frozen=True)
class PointCloudFrame:
    xyz: np.ndarray
    intensity: np.ndarray


@dataclass(frozen=True)
class BoundingBox2D:
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min


@dataclass(frozen=True)
class FusionCandidate:
    cluster_id: int
    label: str
    box_2d: BoundingBox2D
    point_count: int
    median_depth_m: float
    median_distance_m: float
    centroid_xyz: np.ndarray
    support_xyz: np.ndarray
    box_3d: np.ndarray | None = None


@dataclass(frozen=True)
class TrackletPose:
    frame_index: int
    translation_xyz: np.ndarray
    rotation_xyz: np.ndarray
    occlusion: int
    truncation: float


@dataclass(frozen=True)
class TrackletObject:
    object_type: str
    height: float
    width: float
    length: float
    first_frame: int
    poses: list[TrackletPose]


@dataclass(frozen=True)
class TrackletCandidate:
    tracklet_index: int
    pose_index: int
    label: str
    box_2d: BoundingBox2D
    point_count: int
    median_depth_m: float
    median_distance_m: float
    centroid_xyz: np.ndarray
    support_xyz: np.ndarray
    object_type: str
    box_3d: np.ndarray | None = None


@dataclass(frozen=True)
class TrackletGroundTruth:
    tracklet_index: int
    pose_index: int
    label: str
    box_2d: BoundingBox2D
    object_type: str


@dataclass(frozen=True)
class DetectionCandidate:
    detection_index: int
    label: str
    confidence: float
    box_2d: BoundingBox2D
    point_count: int
    median_depth_m: float
    median_distance_m: float
    centroid_xyz: np.ndarray
    support_xyz: np.ndarray
    box_3d: np.ndarray | None = None
