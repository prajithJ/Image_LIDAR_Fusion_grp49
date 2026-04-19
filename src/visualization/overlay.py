from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.geometry.boxes3d import box3d_to_bev_footprint, box3d_to_corners_lidar
from src.models import CalibrationData, FusionCandidate


def load_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def project_points_to_image(
    projected_points: np.ndarray,
    image_shape: tuple[int, int, int],
) -> np.ndarray:
    if projected_points.ndim != 2 or projected_points.shape[1] != 3:
        raise ValueError("projected_points must have shape (N, 3)")

    height, width = image_shape[:2]
    finite = np.isfinite(projected_points).all(axis=1)
    in_bounds = (
        (projected_points[:, 0] >= 0)
        & (projected_points[:, 0] < width)
        & (projected_points[:, 1] >= 0)
        & (projected_points[:, 1] < height)
    )
    return finite & in_bounds


def draw_depth_overlay(
    image_bgr: np.ndarray,
    projected_points: np.ndarray,
    point_mask: np.ndarray,
    output_path: Path,
    *,
    draw_points: bool = True,
) -> Path:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must have shape (H, W, 3)")
    if projected_points.ndim != 2 or projected_points.shape[1] != 3:
        raise ValueError("projected_points must have shape (N, 3)")
    if point_mask.ndim != 1 or point_mask.shape[0] != projected_points.shape[0]:
        raise ValueError("point_mask must be a 1D mask matching projected_points")

    overlay = image_bgr.copy()
    if not draw_points:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), overlay)
        return output_path
    valid_points = projected_points[point_mask]
    if valid_points.size == 0:
        cv2.imwrite(str(output_path), overlay)
        return output_path

    depths = valid_points[:, 2]
    depth_min = float(np.min(depths))
    depth_max = float(np.max(depths))
    denom = max(depth_max - depth_min, 1e-6)
    normalized = ((depths - depth_min) / denom * 255.0).astype(np.uint8)
    colors = cv2.applyColorMap(normalized.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)

    order = np.argsort(depths)[::-1]
    for index in order:
        x = int(round(valid_points[index, 0]))
        y = int(round(valid_points[index, 1]))
        color = tuple(int(channel) for channel in colors[index])
        cv2.circle(overlay, (x, y), 1, color, thickness=-1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    return output_path


def draw_fusion_overlay(
    image_bgr: np.ndarray,
    projected_points: np.ndarray,
    point_mask: np.ndarray,
    proposals: list[FusionCandidate],
    calibration: CalibrationData,
    output_path: Path,
    *,
    draw_points: bool = True,
) -> Path:
    overlay = image_bgr.copy()
    if draw_points:
        valid_points = projected_points[point_mask]
        if valid_points.size:
            depths = valid_points[:, 2]
            depth_min = float(np.min(depths))
            depth_max = float(np.max(depths))
            denom = max(depth_max - depth_min, 1e-6)
            normalized = ((depths - depth_min) / denom * 255.0).astype(np.uint8)
            colors = cv2.applyColorMap(normalized.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
            order = np.argsort(depths)[::-1]
            for index in order:
                x = int(round(valid_points[index, 0]))
                y = int(round(valid_points[index, 1]))
                color = tuple(int(channel) for channel in colors[index])
                cv2.circle(overlay, (x, y), 1, color, thickness=-1)

    for proposal in proposals:
        color = _label_color(proposal.label)
        box = proposal.box_2d
        cv2.rectangle(
            overlay,
            (box.x_min, box.y_min),
            (box.x_max, box.y_max),
            color,
            thickness=2,
        )
        confidence = getattr(proposal, "confidence", None)
        confidence_text = f" {confidence:.2f}" if isinstance(confidence, (float, int)) else ""
        depth_value = getattr(proposal, "median_distance_m", float("nan"))
        depth_text = f"{depth_value:.1f}m" if np.isfinite(depth_value) else "lidar?"
        point_count = getattr(proposal, "point_count", 0)
        caption = (
            f"{proposal.label}{confidence_text} "
            f"{depth_text} "
            f"n={point_count}"
        )
        _draw_label(overlay, caption, box.x_min, max(0, box.y_min - 6), color)
        box_3d = getattr(proposal, "box_3d", None)
        if isinstance(box_3d, np.ndarray) and box_3d.shape[0] >= 7:
            projected_corners = _project_lidar_box_corners(box_3d, calibration)
            if projected_corners is not None:
                _draw_3d_box(overlay, projected_corners, color)
        else:
            support_xyz = getattr(proposal, "support_xyz", np.empty((0, 3), dtype=float))
            if isinstance(support_xyz, np.ndarray) and support_xyz.shape[0] >= 6:
                support_camera = _lidar_points_to_camera(support_xyz, calibration)
                box_corners = _estimate_3d_box_corners(support_camera)
                if box_corners is not None:
                    projected_corners = _project_camera_corners(box_corners, calibration.projection_matrix)
                    if projected_corners is not None:
                        _draw_3d_box(overlay, projected_corners, color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    return output_path


def draw_birds_eye_view(
    lidar_points_xyz: np.ndarray,
    proposals: list[FusionCandidate],
    output_path: Path,
    canvas_size: int = 960,
    forward_range_m: tuple[float, float] = (0.0, 45.0),
    side_range_m: tuple[float, float] = (-20.0, 20.0),
) -> Path:
    if lidar_points_xyz.ndim != 2 or lidar_points_xyz.shape[1] != 3:
        raise ValueError("lidar_points_xyz must have shape (N, 3)")

    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    x_min, x_max = forward_range_m
    y_min, y_max = side_range_m

    _draw_bev_grid(canvas, x_min, x_max, y_min, y_max)

    finite = np.isfinite(lidar_points_xyz).all(axis=1)
    in_range = (
        finite
        & (lidar_points_xyz[:, 0] >= x_min)
        & (lidar_points_xyz[:, 0] <= x_max)
        & (lidar_points_xyz[:, 1] >= y_min)
        & (lidar_points_xyz[:, 1] <= y_max)
    )
    visible_points = lidar_points_xyz[in_range]

    if visible_points.size:
        distances = np.linalg.norm(visible_points[:, :2], axis=1)
        distance_min = float(np.min(distances))
        distance_max = float(np.max(distances))
        denom = max(distance_max - distance_min, 1e-6)
        normalized = ((distances - distance_min) / denom * 255.0).astype(np.uint8)
        colors = cv2.applyColorMap(normalized.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        order = np.argsort(distances)[::-1]
        for index in order:
            px, py = _bev_project_point(visible_points[index], canvas_size, x_min, x_max, y_min, y_max)
            color = tuple(int(channel) for channel in colors[index])
            cv2.circle(canvas, (px, py), 1, color, thickness=-1, lineType=cv2.LINE_AA)

    for proposal in proposals:
        support_xyz = getattr(proposal, "support_xyz", np.empty((0, 3), dtype=float))
        color = _label_color(proposal.label)
        box_3d = getattr(proposal, "box_3d", None)
        if isinstance(box_3d, np.ndarray) and box_3d.shape[0] >= 7:
            footprint = box3d_to_bev_footprint(box_3d)
            points = np.array(
                [_bev_project_xy(point[0], point[1], canvas_size, x_min, x_max, y_min, y_max) for point in footprint],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [points], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            anchor = tuple(points[np.argmin(points[:, 1])])
        elif isinstance(support_xyz, np.ndarray) and support_xyz.ndim == 2 and support_xyz.shape[1] == 3 and support_xyz.shape[0] >= 6:
            footprint = _estimate_bev_footprint(support_xyz)
            if footprint is not None:
                points = np.array(
                    [_bev_project_xy(point[0], point[1], canvas_size, x_min, x_max, y_min, y_max) for point in footprint],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [points], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
                anchor = tuple(points[np.argmin(points[:, 1])])
            else:
                anchor = _bev_project_centroid(getattr(proposal, "centroid_xyz", np.array([np.nan, np.nan, np.nan], dtype=float)), canvas_size, x_min, x_max, y_min, y_max)
        else:
            anchor = _bev_project_centroid(getattr(proposal, "centroid_xyz", np.array([np.nan, np.nan, np.nan], dtype=float)), canvas_size, x_min, x_max, y_min, y_max)

        if anchor is not None:
            distance_value = getattr(proposal, "median_distance_m", float("nan"))
            distance_text = f"{distance_value:.1f}m" if np.isfinite(distance_value) else "n/a"
            caption = f"{proposal.label} {distance_text}"
            _draw_label(canvas, caption, max(0, anchor[0] - 18), max(20, anchor[1] - 10), color)

    ego_x, ego_y = _bev_project_xy(0.0, 0.0, canvas_size, x_min, x_max, y_min, y_max)
    cv2.circle(canvas, (ego_x, ego_y), 10, (50, 50, 50), thickness=-1, lineType=cv2.LINE_AA)
    cv2.putText(canvas, "ego", (ego_x + 14, ego_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def compose_playback_frame(
    left_image: np.ndarray,
    right_image: np.ndarray,
    output_path: Path,
    left_title: str = "Camera Fusion",
    right_title: str = "Bird's Eye View",
    gap_px: int = 24,
    margin_px: int = 24,
    title_band_px: int = 48,
    background_color: tuple[int, int, int] = (245, 245, 245),
) -> Path:
    target_height = max(left_image.shape[0], right_image.shape[0])
    left_resized = _resize_to_height(left_image, target_height)
    right_resized = _resize_to_height(right_image, target_height)

    canvas_height = target_height + margin_px * 2 + title_band_px
    canvas_width = left_resized.shape[1] + right_resized.shape[1] + margin_px * 2 + gap_px
    canvas = np.full((canvas_height, canvas_width, 3), background_color, dtype=np.uint8)

    left_x = margin_px
    right_x = left_x + left_resized.shape[1] + gap_px
    image_y = margin_px + title_band_px

    canvas[image_y:image_y + left_resized.shape[0], left_x:left_x + left_resized.shape[1]] = left_resized
    canvas[image_y:image_y + right_resized.shape[0], right_x:right_x + right_resized.shape[1]] = right_resized

    _draw_panel_title(canvas, left_title, left_x, margin_px + 30)
    _draw_panel_title(canvas, right_title, right_x, margin_px + 30)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def _label_color(label: str) -> tuple[int, int, int]:
    palette = {
        "car": (0, 140, 255),
        "cyclist": (0, 220, 120),
        "pedestrian": (255, 180, 0),
        "object": (255, 80, 80),
    }
    return palette.get(label, (255, 80, 80))


def _draw_label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    ((text_width, text_height), baseline) = cv2.getTextSize(text, font, scale, thickness)
    top_left = (x, max(0, y - text_height - baseline - 4))
    bottom_right = (min(image.shape[1] - 1, x + text_width + 4), min(image.shape[0] - 1, y + baseline + 2))
    cv2.rectangle(image, top_left, bottom_right, color, thickness=-1)
    text_origin = (x + 2, max(0, y - 4))
    cv2.putText(image, text, text_origin, font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _estimate_3d_box_corners(points_xyz: np.ndarray) -> np.ndarray | None:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        return None
    finite = np.isfinite(points_xyz).all(axis=1)
    points_xyz = points_xyz[finite]
    if points_xyz.shape[0] < 6:
        return None

    centroid = np.median(points_xyz, axis=0)
    centered = points_xyz - centroid.reshape(1, 3)
    xz = centered[:, [0, 2]]
    if np.allclose(xz, 0.0):
        return None

    cov = np.cov(xz, rowvar=False)
    if not np.isfinite(cov).all():
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(axis[1], axis[0]))

    rotation = np.array(
        [
            [np.cos(-yaw), 0.0, np.sin(-yaw)],
            [0.0, 1.0, 0.0],
            [-np.sin(-yaw), 0.0, np.cos(-yaw)],
        ],
        dtype=float,
    )
    aligned = (rotation @ centered.T).T
    mins = np.percentile(aligned, 5.0, axis=0)
    maxs = np.percentile(aligned, 95.0, axis=0)
    if np.any(maxs <= mins):
        return None

    corners_local = np.array(
        [
            [mins[0], mins[1], mins[2]],
            [maxs[0], mins[1], mins[2]],
            [maxs[0], mins[1], maxs[2]],
            [mins[0], mins[1], maxs[2]],
            [mins[0], maxs[1], mins[2]],
            [maxs[0], maxs[1], mins[2]],
            [maxs[0], maxs[1], maxs[2]],
            [mins[0], maxs[1], maxs[2]],
        ],
        dtype=float,
    )
    inv_rotation = rotation.T
    corners_xyz = (inv_rotation @ corners_local.T).T + centroid.reshape(1, 3)
    return corners_xyz


def _lidar_points_to_camera(points_xyz: np.ndarray, calibration: CalibrationData) -> np.ndarray:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    homogeneous = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1), dtype=float)])
    camera_points = (calibration.rectification_matrix @ calibration.lidar_to_camera @ homogeneous.T).T
    return camera_points[:, :3]


def _project_camera_corners(corners_xyz: np.ndarray, projection_matrix: np.ndarray) -> np.ndarray | None:
    if corners_xyz.ndim != 2 or corners_xyz.shape != (8, 3):
        return None
    homogeneous = np.hstack([corners_xyz, np.ones((corners_xyz.shape[0], 1), dtype=float)])
    image_points = (projection_matrix @ homogeneous.T).T
    valid = image_points[:, 2] > 0
    if np.count_nonzero(valid) < 4:
        return None
    projected = np.full((8, 2), np.nan, dtype=float)
    projected[valid, 0] = image_points[valid, 0] / image_points[valid, 2]
    projected[valid, 1] = image_points[valid, 1] / image_points[valid, 2]
    return projected


def _project_lidar_box_corners(box_3d: np.ndarray, calibration: CalibrationData) -> np.ndarray | None:
    corners_lidar = box3d_to_corners_lidar(box_3d)
    corners_camera = _lidar_points_to_camera(corners_lidar, calibration)
    return _project_camera_corners(corners_camera, calibration.projection_matrix)


def _draw_3d_box(image: np.ndarray, corners_2d: np.ndarray, color: tuple[int, int, int]) -> None:
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for start, end in edges:
        if not (np.isfinite(corners_2d[start]).all() and np.isfinite(corners_2d[end]).all()):
            continue
        p1 = tuple(int(round(v)) for v in corners_2d[start])
        p2 = tuple(int(round(v)) for v in corners_2d[end])
        cv2.line(image, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)


def _draw_bev_grid(
    canvas: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    spacing_m: float = 5.0,
) -> None:
    canvas_size = canvas.shape[0]
    grid_color = (225, 225, 225)
    axis_color = (160, 160, 160)

    for x_coord in np.arange(np.ceil(x_min / spacing_m) * spacing_m, x_max + 1e-6, spacing_m):
        x0, y0 = _bev_project_xy(x_coord, y_min, canvas_size, x_min, x_max, y_min, y_max)
        x1, y1 = _bev_project_xy(x_coord, y_max, canvas_size, x_min, x_max, y_min, y_max)
        cv2.line(canvas, (x0, y0), (x1, y1), grid_color, 1, cv2.LINE_AA)

    for y_coord in np.arange(np.ceil(y_min / spacing_m) * spacing_m, y_max + 1e-6, spacing_m):
        x0, y0 = _bev_project_xy(x_min, y_coord, canvas_size, x_min, x_max, y_min, y_max)
        x1, y1 = _bev_project_xy(x_max, y_coord, canvas_size, x_min, x_max, y_min, y_max)
        cv2.line(canvas, (x0, y0), (x1, y1), grid_color, 1, cv2.LINE_AA)

    x0, y0 = _bev_project_xy(x_min, 0.0, canvas_size, x_min, x_max, y_min, y_max)
    x1, y1 = _bev_project_xy(x_max, 0.0, canvas_size, x_min, x_max, y_min, y_max)
    cv2.line(canvas, (x0, y0), (x1, y1), axis_color, 1, cv2.LINE_AA)


def _estimate_bev_footprint(points_xyz: np.ndarray) -> np.ndarray | None:
    finite = np.isfinite(points_xyz).all(axis=1)
    points_xyz = points_xyz[finite]
    if points_xyz.shape[0] < 6:
        return None

    centroid = np.median(points_xyz[:, :2], axis=0)
    centered = points_xyz[:, :2] - centroid.reshape(1, 2)
    if np.allclose(centered, 0.0):
        return None

    cov = np.cov(centered, rowvar=False)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        return None

    eigvals, eigvecs = np.linalg.eigh(cov)
    primary_axis = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(primary_axis[1], primary_axis[0]))
    rotation = np.array(
        [
            [np.cos(-yaw), -np.sin(-yaw)],
            [np.sin(-yaw), np.cos(-yaw)],
        ],
        dtype=float,
    )
    aligned = (rotation @ centered.T).T
    mins = np.percentile(aligned, 5.0, axis=0)
    maxs = np.percentile(aligned, 95.0, axis=0)
    if np.any(maxs <= mins):
        return None

    corners_local = np.array(
        [
            [mins[0], mins[1]],
            [maxs[0], mins[1]],
            [maxs[0], maxs[1]],
            [mins[0], maxs[1]],
        ],
        dtype=float,
    )
    return (rotation.T @ corners_local.T).T + centroid.reshape(1, 2)


def _bev_project_centroid(
    centroid_xyz: np.ndarray,
    canvas_size: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[int, int] | None:
    centroid = np.asarray(centroid_xyz, dtype=float).reshape(-1)
    if centroid.shape[0] < 2 or not np.isfinite(centroid[:2]).all():
        return None
    x_coord = float(centroid[0])
    y_coord = float(centroid[1])
    if not (x_min <= x_coord <= x_max and y_min <= y_coord <= y_max):
        return None
    return _bev_project_xy(x_coord, y_coord, canvas_size, x_min, x_max, y_min, y_max)


def _bev_project_point(
    point_xyz: np.ndarray,
    canvas_size: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[int, int]:
    return _bev_project_xy(float(point_xyz[0]), float(point_xyz[1]), canvas_size, x_min, x_max, y_min, y_max)


def _bev_project_xy(
    x_coord: float,
    y_coord: float,
    canvas_size: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[int, int]:
    x_norm = (x_coord - x_min) / max(x_max - x_min, 1e-6)
    y_norm = (y_coord - y_min) / max(y_max - y_min, 1e-6)
    px = int(np.clip(y_norm * (canvas_size - 1), 0, canvas_size - 1))
    py = int(np.clip((1.0 - x_norm) * (canvas_size - 1), 0, canvas_size - 1))
    return px, py


def _resize_to_height(image: np.ndarray, target_height: int) -> np.ndarray:
    if image.shape[0] == target_height:
        return image
    scale = target_height / max(image.shape[0], 1)
    target_width = max(1, int(round(image.shape[1] * scale)))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _draw_panel_title(image: np.ndarray, text: str, x: int, baseline_y: int) -> None:
    cv2.putText(image, text, (x, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2, cv2.LINE_AA)
