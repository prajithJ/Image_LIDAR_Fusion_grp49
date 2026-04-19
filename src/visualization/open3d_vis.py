from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from src.geometry.boxes3d import box3d_to_corners_lidar


def export_open3d_scene(
    lidar_points_xyz: np.ndarray,
    proposals,
    output_prefix: Path,
    screenshot: bool = False,
    show_viewer: bool = False,
    *,
    image_bgr: np.ndarray | None = None,
    projected_points: np.ndarray | None = None,
    point_mask: np.ndarray | None = None,
    colorize_with_camera: bool = False,
    point_size: float = 1.5,
) -> dict[str, str | None]:
    try:
        import open3d as o3d  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Open3D is not available: {exc}") from exc

    if lidar_points_xyz.ndim != 2 or lidar_points_xyz.shape[1] != 3:
        raise ValueError("lidar_points_xyz must have shape (N, 3)")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    point_cloud = _build_point_cloud(
        o3d,
        lidar_points_xyz,
        image_bgr=image_bgr,
        projected_points=projected_points,
        point_mask=point_mask,
        colorize_with_camera=colorize_with_camera,
    )
    line_set, metadata = _build_boxes(o3d, proposals)

    point_cloud_path = f"{output_prefix}_open3d_points.ply"
    line_set_path = f"{output_prefix}_open3d_boxes.ply"
    scene_json_path = f"{output_prefix}_open3d_scene.json"
    screenshot_path = f"{output_prefix}_open3d.png" if screenshot else None

    if not o3d.io.write_point_cloud(point_cloud_path, point_cloud):
        raise RuntimeError(f"Failed to write point cloud: {point_cloud_path}")
    if not o3d.io.write_line_set(line_set_path, line_set):
        raise RuntimeError(f"Failed to write line set: {line_set_path}")

    with Path(scene_json_path).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)

    if screenshot_path is not None:
        _try_capture_screenshot(
            o3d=o3d,
            point_cloud=point_cloud,
            line_set=line_set,
            screenshot_path=screenshot_path,
            show_viewer=show_viewer,
            point_size=point_size,
        )

    return {
        "point_cloud": point_cloud_path,
        "boxes": line_set_path,
        "scene_json": scene_json_path,
        "screenshot": screenshot_path if screenshot and Path(screenshot_path).exists() else None,
    }


def _build_point_cloud(
    o3d,
    lidar_points_xyz: np.ndarray,
    *,
    image_bgr: np.ndarray | None,
    projected_points: np.ndarray | None,
    point_mask: np.ndarray | None,
    colorize_with_camera: bool,
):
    finite = np.isfinite(lidar_points_xyz).all(axis=1)
    finite_indices = np.flatnonzero(finite)
    points = lidar_points_xyz[finite]
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)

    if points.size:
        distances = np.linalg.norm(points[:, :2], axis=1)
        colors = _turbo_colormap(distances)
        if (
            colorize_with_camera
            and image_bgr is not None
            and projected_points is not None
            and point_mask is not None
            and projected_points.shape[0] == lidar_points_xyz.shape[0]
            and point_mask.shape[0] == lidar_points_xyz.shape[0]
        ):
            height, width = image_bgr.shape[:2]
            valid = finite & point_mask & np.isfinite(projected_points).all(axis=1)
            if np.any(valid):
                valid_indices = np.flatnonzero(valid)
                u = np.rint(projected_points[valid_indices, 0]).astype(int)
                v = np.rint(projected_points[valid_indices, 1]).astype(int)
                in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
                if np.any(in_bounds):
                    valid_indices = valid_indices[in_bounds]
                    u = u[in_bounds]
                    v = v[in_bounds]

                    original_to_points = np.full(lidar_points_xyz.shape[0], -1, dtype=int)
                    original_to_points[finite_indices] = np.arange(finite_indices.shape[0], dtype=int)
                    target_positions = original_to_points[valid_indices]
                    keep = target_positions >= 0
                    if np.any(keep):
                        target_positions = target_positions[keep]
                        u = u[keep]
                        v = v[keep]
                        sampled_bgr = image_bgr[v, u].astype(np.float32) / 255.0
                        sampled_rgb = sampled_bgr[:, ::-1]
                        colors[target_positions] = sampled_rgb
        point_cloud.colors = o3d.utility.Vector3dVector(colors)
    return point_cloud


def _build_boxes(o3d, proposals):
    corners_all: list[np.ndarray] = []
    lines_all: list[list[int]] = []
    colors_all: list[list[float]] = []
    objects: list[dict[str, object]] = []
    corner_offset = 0

    for proposal in proposals:
        box_3d = getattr(proposal, "box_3d", None)
        if isinstance(box_3d, np.ndarray) and box_3d.shape[0] >= 7:
            corners = box3d_to_corners_lidar(box_3d)
        else:
            support_xyz = np.asarray(getattr(proposal, "support_xyz", np.empty((0, 3), dtype=float)), dtype=float)
            corners = _estimate_3d_box_corners_lidar(support_xyz)
        if corners is None:
            continue

        color_rgb = np.array(_label_color(getattr(proposal, "label", "object")), dtype=float) / 255.0
        box_lines = [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ]
        corners_all.extend(corners)
        lines_all.extend([[corner_offset + start, corner_offset + end] for start, end in box_lines])
        colors_all.extend([color_rgb.tolist()] * len(box_lines))
        corner_offset += 8

        centroid_xyz = np.asarray(getattr(proposal, "centroid_xyz", np.array([np.nan, np.nan, np.nan], dtype=float)), dtype=float)
        objects.append(
            {
                "label": getattr(proposal, "label", "object"),
                "distance_m": float(getattr(proposal, "median_distance_m", float("nan"))),
                "point_count": int(getattr(proposal, "point_count", 0)),
                "centroid_xyz": centroid_xyz[:3].tolist() if centroid_xyz.size >= 3 else [None, None, None],
            }
        )

    line_set = o3d.geometry.LineSet()
    if corners_all:
        line_set.points = o3d.utility.Vector3dVector(np.asarray(corners_all, dtype=float))
        line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines_all, dtype=np.int32))
        line_set.colors = o3d.utility.Vector3dVector(np.asarray(colors_all, dtype=float))

    metadata = {"object_count": len(objects), "objects": objects}
    return line_set, metadata


def _try_capture_screenshot(o3d, point_cloud, line_set, screenshot_path: str, show_viewer: bool, point_size: float) -> None:
    try:
        visualizer = o3d.visualization.Visualizer()
        if not visualizer.create_window(window_name="LiDAR Camera Fusion Open3D", width=1440, height=900, visible=show_viewer):
            return
        visualizer.add_geometry(point_cloud)
        if len(line_set.lines) > 0:
            visualizer.add_geometry(line_set)
        visualizer.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0))
        render_option = visualizer.get_render_option()
        render_option.point_size = float(point_size)
        render_option.background_color = np.array([1.0, 1.0, 1.0], dtype=float)

        view_control = visualizer.get_view_control()
        if view_control is not None:
            bbox = point_cloud.get_axis_aligned_bounding_box()
            center = bbox.get_center()
            extent = bbox.get_extent()
            radius = float(max(np.max(extent), 1.0))
            view_control.set_front(np.array([0.35, -1.0, 0.55], dtype=float))
            view_control.set_lookat(center)
            view_control.set_up(np.array([0.0, 0.0, 1.0], dtype=float))
            view_control.set_zoom(float(np.clip(0.8 / radius, 0.05, 0.35)))

        visualizer.poll_events()
        visualizer.update_renderer()
        visualizer.capture_screen_image(screenshot_path, do_render=True)
        if show_viewer:
            visualizer.run()
        visualizer.destroy_window()
    except Exception:
        return


def _estimate_3d_box_corners_lidar(points_xyz: np.ndarray) -> np.ndarray | None:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        return None
    finite = np.isfinite(points_xyz).all(axis=1)
    points_xyz = points_xyz[finite]
    if points_xyz.shape[0] < 6:
        return None

    centroid = np.median(points_xyz, axis=0)
    centered = points_xyz - centroid.reshape(1, 3)
    xy = centered[:, :2]
    if np.allclose(xy, 0.0):
        return None

    cov = np.cov(xy, rowvar=False)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(axis[1], axis[0]))

    rotation = np.array(
        [
            [np.cos(-yaw), -np.sin(-yaw), 0.0],
            [np.sin(-yaw), np.cos(-yaw), 0.0],
            [0.0, 0.0, 1.0],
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
            [maxs[0], maxs[1], mins[2]],
            [mins[0], maxs[1], mins[2]],
            [mins[0], mins[1], maxs[2]],
            [maxs[0], mins[1], maxs[2]],
            [maxs[0], maxs[1], maxs[2]],
            [mins[0], maxs[1], maxs[2]],
        ],
        dtype=float,
    )
    return (rotation.T @ corners_local.T).T + centroid.reshape(1, 3)


def _turbo_colormap(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.empty((0, 3), dtype=float)
    value_min = float(np.min(values))
    value_max = float(np.max(values))
    normalized = (values - value_min) / max(value_max - value_min, 1e-6)
    red = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=1)


def _label_color(label: str) -> tuple[int, int, int]:
    palette = {
        "car": (0, 140, 255),
        "cyclist": (0, 220, 120),
        "pedestrian": (255, 180, 0),
        "object": (255, 80, 80),
    }
    return palette.get(label, (255, 80, 80))
