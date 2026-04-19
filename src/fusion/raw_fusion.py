from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN

from src.models import BoundingBox2D, FusionCandidate


@dataclass(frozen=True)
class FusionConfig:
    min_cluster_points: int = 80
    lidar_eps_m: float = 1.2
    lidar_min_samples: int = 24
    bbox_padding_px: int = 8
    max_candidates: int = 12
    ground_z_cutoff_m: float = -1.2


def _clip_box(x_min: float, y_min: float, x_max: float, y_max: float, width: int, height: int) -> BoundingBox2D | None:
    x0 = int(max(0, np.floor(x_min)))
    y0 = int(max(0, np.floor(y_min)))
    x1 = int(min(width - 1, np.ceil(x_max)))
    y1 = int(min(height - 1, np.ceil(y_max)))
    if x1 <= x0 or y1 <= y0:
        return None
    return BoundingBox2D(x_min=x0, y_min=y0, x_max=x1, y_max=y1)


def _label_candidate(box: BoundingBox2D, point_count: int) -> str:
    area = box.width * box.height
    if point_count > 180 and box.width > 80:
        return "car"
    if point_count > 90 and box.height > 40 and area < 8000:
        return "cyclist"
    if point_count > 40 and box.height > 25 and box.width < 50:
        return "pedestrian"
    return "object"


def fuse_projected_lidar_clusters(
    projected_points: np.ndarray,
    lidar_points_xyz: np.ndarray,
    image_shape: tuple[int, int, int],
    config: FusionConfig | None = None,
) -> list[FusionCandidate]:
    if projected_points.ndim != 2 or projected_points.shape[1] != 3:
        raise ValueError("projected_points must have shape (N, 3)")
    if lidar_points_xyz.ndim != 2 or lidar_points_xyz.shape[1] != 3:
        raise ValueError("lidar_points_xyz must have shape (N, 3)")
    if projected_points.shape[0] != lidar_points_xyz.shape[0]:
        raise ValueError("projected_points and lidar_points_xyz must have matching length")

    cfg = config or FusionConfig()
    height, width = image_shape[:2]

    finite = np.isfinite(projected_points).all(axis=1)
    in_bounds = (
        (projected_points[:, 0] >= 0)
        & (projected_points[:, 0] < width)
        & (projected_points[:, 1] >= 0)
        & (projected_points[:, 1] < height)
    )
    front = lidar_points_xyz[:, 0] > 0
    above_ground = lidar_points_xyz[:, 2] > cfg.ground_z_cutoff_m
    valid = finite & in_bounds & front & above_ground

    if not np.any(valid):
        return []

    candidate_points_2d = projected_points[valid, :2]
    candidate_points_3d = lidar_points_xyz[valid]

    labels = DBSCAN(
        eps=cfg.lidar_eps_m,
        min_samples=cfg.lidar_min_samples,
    ).fit_predict(candidate_points_3d)

    candidates: list[FusionCandidate] = []
    cluster_ids = [cluster_id for cluster_id in sorted(set(labels)) if cluster_id != -1]
    for cluster_id in cluster_ids:
        cluster_mask = labels == cluster_id
        if int(np.sum(cluster_mask)) < cfg.min_cluster_points:
            continue

        cluster_points_2d = candidate_points_2d[cluster_mask]
        cluster_points_3d = candidate_points_3d[cluster_mask]

        x_min = float(np.min(cluster_points_2d[:, 0])) - cfg.bbox_padding_px
        y_min = float(np.min(cluster_points_2d[:, 1])) - cfg.bbox_padding_px
        x_max = float(np.max(cluster_points_2d[:, 0])) + cfg.bbox_padding_px
        y_max = float(np.max(cluster_points_2d[:, 1])) + cfg.bbox_padding_px
        box = _clip_box(x_min, y_min, x_max, y_max, width, height)
        if box is None:
            continue

        centroid_xyz = np.median(cluster_points_3d, axis=0)
        median_depth_m = float(np.median(cluster_points_3d[:, 0]))
        median_distance_m = float(np.linalg.norm(centroid_xyz))
        label = _label_candidate(box, int(cluster_mask.sum()))

        candidates.append(
            FusionCandidate(
                cluster_id=int(cluster_id),
                label=label,
                box_2d=box,
                point_count=int(cluster_mask.sum()),
                median_depth_m=median_depth_m,
                median_distance_m=median_distance_m,
                centroid_xyz=centroid_xyz,
                support_xyz=cluster_points_3d,
            )
        )

    candidates.sort(key=lambda item: (item.median_distance_m, -item.point_count))
    return candidates[: cfg.max_candidates]
