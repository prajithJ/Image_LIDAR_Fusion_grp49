from __future__ import annotations

import numpy as np


def filter_points_in_front(points_xyz: np.ndarray) -> np.ndarray:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    return points_xyz[:, 0] > 0.0


def clip_point_cloud_range(
    points_xyz: np.ndarray,
    x_range: tuple[float, float] = (0.0, 70.0),
    y_range: tuple[float, float] = (-40.0, 40.0),
    z_range: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")

    mask_x = (points_xyz[:, 0] >= x_range[0]) & (points_xyz[:, 0] <= x_range[1])
    mask_y = (points_xyz[:, 1] >= y_range[0]) & (points_xyz[:, 1] <= y_range[1])
    mask_z = (points_xyz[:, 2] >= z_range[0]) & (points_xyz[:, 2] <= z_range[1])
    return mask_x & mask_y & mask_z
