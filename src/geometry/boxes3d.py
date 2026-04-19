from __future__ import annotations

import numpy as np

from src.calibration.kitti import project_lidar_to_image
from src.models import BoundingBox2D, CalibrationData


def box3d_to_corners_lidar(box_3d: np.ndarray) -> np.ndarray:
    box = np.asarray(box_3d, dtype=float).reshape(-1)
    if box.shape[0] < 7:
        raise ValueError("box_3d must contain at least 7 values: x, y, z, dx, dy, dz, heading")

    x, y, z, dx, dy, dz, heading = box[:7]
    half_dx = float(dx) / 2.0
    half_dy = float(dy) / 2.0
    half_dz = float(dz) / 2.0

    corners_local = np.array(
        [
            [half_dx, half_dy, -half_dz],
            [half_dx, -half_dy, -half_dz],
            [-half_dx, -half_dy, -half_dz],
            [-half_dx, half_dy, -half_dz],
            [half_dx, half_dy, half_dz],
            [half_dx, -half_dy, half_dz],
            [-half_dx, -half_dy, half_dz],
            [-half_dx, half_dy, half_dz],
        ],
        dtype=float,
    )

    cos_yaw = float(np.cos(heading))
    sin_yaw = float(np.sin(heading))
    rotation = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    corners = (rotation @ corners_local.T).T
    corners += np.array([x, y, z], dtype=float).reshape(1, 3)
    return corners


def box3d_to_bev_footprint(box_3d: np.ndarray) -> np.ndarray:
    corners = box3d_to_corners_lidar(box_3d)
    return corners[:4, :2]


def box3d_to_image_box(
    box_3d: np.ndarray,
    calibration: CalibrationData,
    image_shape: tuple[int, int, int],
) -> BoundingBox2D | None:
    corners = box3d_to_corners_lidar(box_3d)
    projected = project_lidar_to_image(corners, calibration)
    valid = np.isfinite(projected).all(axis=1)
    if not np.any(valid):
        return None

    valid_points = projected[valid]
    height, width = image_shape[:2]
    x_min = int(max(0, np.floor(np.min(valid_points[:, 0]))))
    y_min = int(max(0, np.floor(np.min(valid_points[:, 1]))))
    x_max = int(min(width - 1, np.ceil(np.max(valid_points[:, 0]))))
    y_max = int(min(height - 1, np.ceil(np.max(valid_points[:, 1]))))
    if x_max <= x_min or y_max <= y_min:
        return None
    return BoundingBox2D(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def points_inside_box3d(points_xyz: np.ndarray, box_3d: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")

    box = np.asarray(box_3d, dtype=float).reshape(-1)
    if box.shape[0] < 7:
        raise ValueError("box_3d must contain at least 7 values: x, y, z, dx, dy, dz, heading")

    center = box[:3]
    dims = box[3:6]
    heading = float(box[6])

    cos_yaw = float(np.cos(-heading))
    sin_yaw = float(np.sin(-heading))
    rotation_inv = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    local = (rotation_inv @ (points - center.reshape(1, 3)).T).T
    half_dims = np.asarray(dims, dtype=float).reshape(1, 3) / 2.0
    finite = np.isfinite(local).all(axis=1)
    return finite & np.all(np.abs(local) <= (half_dims + 1e-6), axis=1)
