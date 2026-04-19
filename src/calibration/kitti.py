from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models import CalibrationData


def _parse_row(values: str, rows: int, cols: int) -> np.ndarray:
    data = np.fromstring(values, dtype=float, sep=" ")
    return data.reshape(rows, cols)


def load_kitti_calibration(path: Path) -> CalibrationData:
    raw: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(":", maxsplit=1)
            raw[key] = value.strip()

    projection = _parse_row(raw["P2"], 3, 4)
    rectification = np.eye(4, dtype=float)
    rectification[:3, :3] = _parse_row(raw["R0_rect"], 3, 3)
    lidar_to_camera = np.eye(4, dtype=float)
    lidar_to_camera[:3, :] = _parse_row(raw["Tr_velo_to_cam"], 3, 4)

    return CalibrationData(
        projection_matrix=projection,
        rectification_matrix=rectification,
        lidar_to_camera=lidar_to_camera,
    )


def _load_key_value_file(path: Path) -> dict[str, str]:
    raw: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", maxsplit=1)
            raw[key] = value.strip()
    return raw


def load_kitti_raw_calibration(
    cam_to_cam_path: Path,
    velo_to_cam_path: Path,
    camera: str = "image_02",
) -> CalibrationData:
    camera_index = camera.split("_")[-1]
    raw_cam = _load_key_value_file(cam_to_cam_path)
    raw_velo = _load_key_value_file(velo_to_cam_path)

    projection = _parse_row(raw_cam[f"P_rect_{camera_index}"], 3, 4)

    rectification = np.eye(4, dtype=float)
    rectification[:3, :3] = _parse_row(raw_cam["R_rect_00"], 3, 3)

    lidar_to_camera = np.eye(4, dtype=float)
    lidar_to_camera[:3, :3] = _parse_row(raw_velo["R"], 3, 3)
    lidar_to_camera[:3, 3] = np.fromstring(raw_velo["T"], dtype=float, sep=" ")

    return CalibrationData(
        projection_matrix=projection,
        rectification_matrix=rectification,
        lidar_to_camera=lidar_to_camera,
    )


def project_lidar_to_image(points_xyz: np.ndarray, calibration: CalibrationData) -> np.ndarray:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")

    homogeneous = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1), dtype=points_xyz.dtype)])
    camera_points = (calibration.rectification_matrix @ calibration.lidar_to_camera @ homogeneous.T).T
    image_points = (calibration.projection_matrix @ camera_points[:, :4].T).T

    valid_depth = image_points[:, 2] > 0
    projected = np.full((points_xyz.shape[0], 3), np.nan, dtype=float)
    projected[valid_depth, 0] = image_points[valid_depth, 0] / image_points[valid_depth, 2]
    projected[valid_depth, 1] = image_points[valid_depth, 1] / image_points[valid_depth, 2]
    projected[valid_depth, 2] = image_points[valid_depth, 2]
    return projected


def project_camera_to_image(points_xyz: np.ndarray, projection_matrix: np.ndarray) -> np.ndarray:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    if projection_matrix.shape != (3, 4):
        raise ValueError("projection_matrix must have shape (3, 4)")

    homogeneous = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1), dtype=points_xyz.dtype)])
    image_points = (projection_matrix @ homogeneous.T).T
    valid_depth = image_points[:, 2] > 0
    projected = np.full((points_xyz.shape[0], 3), np.nan, dtype=float)
    projected[valid_depth, 0] = image_points[valid_depth, 0] / image_points[valid_depth, 2]
    projected[valid_depth, 1] = image_points[valid_depth, 1] / image_points[valid_depth, 2]
    projected[valid_depth, 2] = image_points[valid_depth, 2]
    return projected
