from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from src.calibration.kitti import project_camera_to_image
from src.models import CalibrationData
from src.models import BoundingBox2D, TrackletCandidate, TrackletGroundTruth, TrackletObject, TrackletPose


def find_tracklet_xml(root: Path) -> Path | None:
    candidates = [
        root / "tracklet_labels.xml",
        root.parent / "tracklet_labels.xml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    for candidate in root.rglob("tracklet_labels.xml"):
        return candidate
    for candidate in root.rglob("*tracklet*.xml"):
        return candidate
    return None


def parse_tracklet_xml(path: Path) -> list[TrackletObject]:
    tree = ET.parse(path)
    root = tree.getroot()
    tracklets_node = root.find("./tracklets")
    if tracklets_node is None:
        tracklets_node = root
    items = tracklets_node.findall("./item")
    tracklets: list[TrackletObject] = []

    for tracklet_node in items:
        object_type = _text(tracklet_node, "objectType")
        height = float(_text(tracklet_node, "h"))
        width = float(_text(tracklet_node, "w"))
        length = float(_text(tracklet_node, "l"))
        first_frame = int(_text(tracklet_node, "first_frame"))
        poses_node = tracklet_node.find("poses")
        poses: list[TrackletPose] = []
        if poses_node is not None:
            for pose_index, pose_node in enumerate(poses_node.findall("item")):
                frame_index = first_frame + pose_index
                poses.append(
                    TrackletPose(
                        frame_index=frame_index,
                        translation_xyz=np.array(
                            [
                                float(_text(pose_node, "tx")),
                                float(_text(pose_node, "ty")),
                                float(_text(pose_node, "tz")),
                            ],
                            dtype=float,
                        ),
                        rotation_xyz=np.array(
                            [
                                float(_text(pose_node, "rx")),
                                float(_text(pose_node, "ry")),
                                float(_text(pose_node, "rz")),
                            ],
                            dtype=float,
                        ),
                        occlusion=int(float(_text(pose_node, "occlusion"))),
                        truncation=float(_text(pose_node, "truncation")),
                    )
                )

        tracklets.append(
            TrackletObject(
                object_type=object_type,
                height=height,
                width=width,
                length=length,
                first_frame=first_frame,
                poses=poses,
            )
        )

    return tracklets


def build_tracklet_candidates(
    tracklets: list[TrackletObject],
    frame_index: int,
    projected_lidar_points: np.ndarray,
    lidar_points_xyz: np.ndarray,
    calibration: CalibrationData,
    image_shape: tuple[int, int, int],
    max_candidates: int = 12,
) -> list[TrackletCandidate]:
    if projected_lidar_points.ndim != 2 or projected_lidar_points.shape[1] != 3:
        raise ValueError("projected_lidar_points must have shape (N, 3)")
    if lidar_points_xyz.ndim != 2 or lidar_points_xyz.shape[1] != 3:
        raise ValueError("lidar_points_xyz must have shape (N, 3)")
    if calibration.projection_matrix.shape != (3, 4):
        raise ValueError("calibration.projection_matrix must have shape (3, 4)")

    height_px, width_px = image_shape[:2]
    candidates: list[TrackletCandidate] = []

    for tracklet_index, tracklet in enumerate(tracklets):
        pose_index = frame_index - tracklet.first_frame
        if pose_index < 0 or pose_index >= len(tracklet.poses):
            continue

        pose = tracklet.poses[pose_index]
        box_points_camera = _tracklet_box_corners_camera(tracklet, pose, calibration)
        projected_box = project_camera_to_image(box_points_camera, calibration.projection_matrix)
        mask = np.isfinite(projected_box).all(axis=1)
        if not np.any(mask):
            continue

        projected_valid = projected_box[mask]
        x_min = int(max(0, np.floor(np.min(projected_valid[:, 0]))))
        y_min = int(max(0, np.floor(np.min(projected_valid[:, 1]))))
        x_max = int(min(width_px - 1, np.ceil(np.max(projected_valid[:, 0]))))
        y_max = int(min(height_px - 1, np.ceil(np.max(projected_valid[:, 1]))))
        if x_max <= x_min or y_max <= y_min:
            continue

        box = BoundingBox2D(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)

        in_box = _points_inside_tracklet_box(lidar_points_xyz, pose, tracklet)
        if not np.any(in_box):
            continue

        selected_xyz = lidar_points_xyz[in_box]
        centroid_xyz = np.median(selected_xyz, axis=0)
        median_depth_m = float(np.median(selected_xyz[:, 0]))
        median_distance_m = float(np.linalg.norm(centroid_xyz))

        candidates.append(
            TrackletCandidate(
                tracklet_index=tracklet_index,
                pose_index=pose_index,
                label=tracklet.object_type.lower(),
                box_2d=box,
                point_count=int(np.sum(in_box)),
                median_depth_m=median_depth_m,
                median_distance_m=median_distance_m,
                centroid_xyz=centroid_xyz,
                support_xyz=selected_xyz,
                object_type=tracklet.object_type,
            )
        )

    candidates.sort(key=lambda item: (item.median_distance_m, -item.point_count))
    return candidates[:max_candidates]


def build_tracklet_ground_truth(
    tracklets: list[TrackletObject],
    frame_index: int,
    calibration: CalibrationData,
    image_shape: tuple[int, int, int],
) -> list[TrackletGroundTruth]:
    if calibration.projection_matrix.shape != (3, 4):
        raise ValueError("calibration.projection_matrix must have shape (3, 4)")

    height_px, width_px = image_shape[:2]
    ground_truth: list[TrackletGroundTruth] = []

    for tracklet_index, tracklet in enumerate(tracklets):
        pose_index = frame_index - tracklet.first_frame
        if pose_index < 0 or pose_index >= len(tracklet.poses):
            continue

        pose = tracklet.poses[pose_index]
        box_points_camera = _tracklet_box_corners_camera(tracklet, pose, calibration)
        projected_box = project_camera_to_image(box_points_camera, calibration.projection_matrix)
        mask = np.isfinite(projected_box).all(axis=1)
        if not np.any(mask):
            continue

        projected_valid = projected_box[mask]
        x_min = int(max(0, np.floor(np.min(projected_valid[:, 0]))))
        y_min = int(max(0, np.floor(np.min(projected_valid[:, 1]))))
        x_max = int(min(width_px - 1, np.ceil(np.max(projected_valid[:, 0]))))
        y_max = int(min(height_px - 1, np.ceil(np.max(projected_valid[:, 1]))))
        if x_max <= x_min or y_max <= y_min:
            continue

        ground_truth.append(
            TrackletGroundTruth(
                tracklet_index=tracklet_index,
                pose_index=pose_index,
                label=tracklet.object_type.lower(),
                box_2d=BoundingBox2D(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
                object_type=tracklet.object_type,
            )
        )

    return ground_truth


def _tracklet_box_corners_camera(
    tracklet: TrackletObject,
    pose: TrackletPose,
    calibration: CalibrationData,
) -> np.ndarray:
    l = tracklet.length
    w = tracklet.width
    h = tracklet.height

    x_corners = np.array(
        [
            l / 2.0,
            l / 2.0,
            -l / 2.0,
            -l / 2.0,
            l / 2.0,
            l / 2.0,
            -l / 2.0,
            -l / 2.0,
        ],
        dtype=float,
    )
    y_corners = np.array(
        [
            w / 2.0,
            -w / 2.0,
            -w / 2.0,
            w / 2.0,
            w / 2.0,
            -w / 2.0,
            -w / 2.0,
            w / 2.0,
        ],
        dtype=float,
    )
    z_corners = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            h,
            h,
            h,
            h,
        ],
        dtype=float,
    )

    rotation = np.array(
        [
            [np.cos(pose.rotation_xyz[2]), -np.sin(pose.rotation_xyz[2]), 0.0],
            [np.sin(pose.rotation_xyz[2]), np.cos(pose.rotation_xyz[2]), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    corners = np.vstack([x_corners, y_corners, z_corners])
    rotated = rotation @ corners
    translated = rotated + pose.translation_xyz.reshape(3, 1)
    homogeneous = np.hstack([translated.T, np.ones((translated.shape[1], 1))])
    camera_points = (calibration.rectification_matrix @ calibration.lidar_to_camera @ homogeneous.T).T
    return camera_points[:, :3]


def _points_inside_tracklet_box(
    lidar_points_xyz: np.ndarray,
    pose: TrackletPose,
    tracklet: TrackletObject,
) -> np.ndarray:
    points = lidar_points_xyz - pose.translation_xyz.reshape(1, 3)
    rotation = np.array(
        [
            [np.cos(pose.rotation_xyz[2]), -np.sin(pose.rotation_xyz[2]), 0.0],
            [np.sin(pose.rotation_xyz[2]), np.cos(pose.rotation_xyz[2]), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    local = (rotation.T @ points.T).T
    half_length = tracklet.length / 2.0
    half_width = tracklet.width / 2.0
    height = tracklet.height
    return (
        (local[:, 0] >= -half_length)
        & (local[:, 0] <= half_length)
        & (local[:, 1] >= -half_width)
        & (local[:, 1] <= half_width)
        & (local[:, 2] >= 0.0)
        & (local[:, 2] <= height)
    )


def _text(parent: ET.Element, tag: str) -> str:
    node = parent.find(tag)
    if node is None or node.text is None:
        raise ValueError(f"Missing tracklet field: {tag}")
    return node.text.strip()
