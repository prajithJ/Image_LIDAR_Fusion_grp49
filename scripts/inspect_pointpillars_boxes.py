from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import cv2

from src.calibration.kitti import project_lidar_to_image
from src.config import load_config
from src.data_loader.kitti_raw_loader import KittiRawFrameLoader
from src.geometry.boxes3d import box3d_to_corners_lidar, box3d_to_image_box
from src.perception.pointpillars import infer_pointpillars, load_pointpillars_runtime
from src.preprocessing.point_cloud import clip_point_cloud_range, filter_points_in_front
from src.visualization.open3d_vis import export_open3d_scene
from src.visualization.overlay import _draw_3d_box, _project_lidar_box_corners, load_bgr_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect PointPillars boxes in LiDAR space and RGB projection space")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample-id", default="0000000008")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--openpcdet-root", type=Path, default=Path("../OpenPCDet"))
    parser.add_argument("--pointpillars-cfg", type=Path, default=Path("tools/cfgs/kitti_models/pointpillar.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--max-candidates", type=int, default=24)
    parser.add_argument("--allow-fit-for-cars", action="store_true", help="Also draw the fitted support-point box for cars in debug outputs")
    return parser.parse_args()


def _fit_box_from_support(points_xyz: np.ndarray) -> np.ndarray | None:
    points_xyz = np.asarray(points_xyz, dtype=float)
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


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    loader = KittiRawFrameLoader(dataset_root=args.dataset_root, config=config["dataset"])
    frame = loader.load_frame(args.sample_id)
    point_cloud = loader.load_point_cloud(args.sample_id)
    mask = filter_points_in_front(point_cloud.xyz) & clip_point_cloud_range(point_cloud.xyz)
    filtered_points = point_cloud.xyz[mask]
    filtered_xyzi = np.column_stack([filtered_points, point_cloud.intensity[mask]])
    image_bgr = load_bgr_image(frame.image_path)

    pointpillars_root = args.openpcdet_root.resolve()
    cfg_file = (pointpillars_root / args.pointpillars_cfg).resolve()
    ckpt_file = args.checkpoint.resolve()
    runtime = load_pointpillars_runtime(
        cfg_file=cfg_file,
        ckpt_file=ckpt_file,
        score_threshold=float(args.score_threshold),
        max_candidates=int(args.max_candidates),
        device="cuda",
    )

    proposals = infer_pointpillars(
        runtime=runtime,
        points_xyzi=filtered_xyzi,
        calibration=frame.calibration,
        image_shape=image_bgr.shape,
        frame_id=frame.sample_id,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lidar_debug = []
    fitted_debug = []
    projected_debug = image_bgr.copy()
    projected_compare = image_bgr.copy()
    projected_3d_only = image_bgr.copy()

    for proposal in proposals:
        box_3d = np.asarray(getattr(proposal, "box_3d", np.empty((0,), dtype=float)), dtype=float).reshape(-1)
        if box_3d.shape[0] < 7:
            continue

        corners_lidar = box3d_to_corners_lidar(box_3d)
        support_xyz = np.asarray(getattr(proposal, "support_xyz", np.empty((0, 3), dtype=float)), dtype=float)
        label = str(getattr(proposal, "label", "object"))
        fitted_corners = None if (label.lower() == "car" and not args.allow_fit_for_cars) else _fit_box_from_support(support_xyz)
        corners_image = _project_lidar_box_corners(box_3d, frame.calibration)
        box_2d = box3d_to_image_box(box_3d, frame.calibration, image_bgr.shape)
        confidence = float(getattr(proposal, "confidence", float("nan")))
        point_count = int(getattr(proposal, "point_count", 0))
        fitted_box_3d = None
        fitted_image = None
        if fitted_corners is not None:
            mins = np.min(fitted_corners, axis=0)
            maxs = np.max(fitted_corners, axis=0)
            fitted_center = np.mean(fitted_corners, axis=0)
            fitted_dims = maxs - mins
            fitted_box_3d = np.array(
                [
                    fitted_center[0],
                    fitted_center[1],
                    fitted_center[2],
                    fitted_dims[0],
                    fitted_dims[1],
                    fitted_dims[2],
                    0.0,
                ],
                dtype=float,
            )
            fitted_image = _project_lidar_box_corners(fitted_box_3d, frame.calibration)

        lidar_debug.append(
            {
                "label": label,
                "confidence": confidence,
                "point_count": point_count,
                "box_3d": box_3d[:7].tolist(),
                "lidar_corners": corners_lidar.tolist(),
                "image_corners": None if corners_image is None else corners_image.tolist(),
                "box_2d": None if box_2d is None else box_2d.__dict__,
                "median_distance_m": float(getattr(proposal, "median_distance_m", float("nan"))),
                "median_depth_m": float(getattr(proposal, "median_depth_m", float("nan"))),
            }
        )
        fitted_debug.append(
            {
                "label": label,
                "confidence": confidence,
                "point_count": point_count,
                "fitted_box_3d": None if fitted_box_3d is None else fitted_box_3d.tolist(),
                "fitted_lidar_corners": None if fitted_corners is None else fitted_corners.tolist(),
                "fitted_image_corners": None if fitted_image is None else fitted_image.tolist(),
            }
        )

        color = (0, 0, 255) if label.lower() == "car" else (0, 255, 0)
        if corners_image is not None:
            _draw_3d_box(projected_debug, corners_image, color)
            _draw_3d_box(projected_compare, corners_image, color)
            _draw_3d_box(projected_3d_only, corners_image, color)
        if fitted_image is not None:
            _draw_3d_box(projected_compare, fitted_image, (255, 0, 255))
        if box_2d is not None:
            cv2.rectangle(projected_debug, (box_2d.x_min, box_2d.y_min), (box_2d.x_max, box_2d.y_max), color, 2)
            cv2.putText(
                projected_debug,
                f"{label} {confidence:.2f} n={point_count}",
                (box_2d.x_min, max(0, box_2d.y_min - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    export_open3d_scene(
        lidar_points_xyz=filtered_points,
        proposals=proposals,
        output_prefix=args.output_dir / f"{frame.sample_id}_inspect",
        screenshot=False,
        show_viewer=False,
        image_bgr=image_bgr,
        projected_points=project_lidar_to_image(filtered_points, frame.calibration),
        point_mask=np.ones(filtered_points.shape[0], dtype=bool),
        colorize_with_camera=False,
    )

    cv2.imwrite(str(args.output_dir / f"{frame.sample_id}_projected_boxes.png"), projected_debug)
    cv2.imwrite(str(args.output_dir / f"{frame.sample_id}_projected_boxes_compare.png"), projected_compare)
    cv2.imwrite(str(args.output_dir / f"{frame.sample_id}_rgb_3d_only.png"), projected_3d_only)
    with (args.output_dir / f"{frame.sample_id}_lidar_boxes.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "frame_id": frame.sample_id,
                "image": str(frame.image_path),
                "lidar": str(frame.lidar_path),
                "proposal_count": len(lidar_debug),
                "proposals": lidar_debug,
                "fitted_proposals": fitted_debug,
            },
            handle,
            indent=2,
            sort_keys=True,
        )

    print(f"Wrote LiDAR debug JSON: {args.output_dir / f'{frame.sample_id}_lidar_boxes.json'}")
    print(f"Wrote RGB projection debug image: {args.output_dir / f'{frame.sample_id}_projected_boxes.png'}")
    print(f"Wrote RGB comparison image: {args.output_dir / f'{frame.sample_id}_projected_boxes_compare.png'}")
    print(f"Wrote RGB 3D-only image: {args.output_dir / f'{frame.sample_id}_rgb_3d_only.png'}")
    print(f"Wrote Open3D assets with prefix: {args.output_dir / f'{frame.sample_id}_inspect'}")


if __name__ == "__main__":
    main()
