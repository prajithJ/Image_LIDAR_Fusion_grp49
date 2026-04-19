from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from src.calibration.kitti import project_lidar_to_image
from src.config import load_config
from src.data_loader.kitti_raw_loader import KittiRawFrameLoader
from src.perception.pointpillars import infer_pointpillars, load_pointpillars_runtime
from src.preprocessing.point_cloud import clip_point_cloud_range, filter_points_in_front
from src.visualization.overlay import (
    compose_playback_frame,
    draw_birds_eye_view,
    draw_depth_overlay,
    load_bgr_image,
    project_points_to_image,
)
from src.visualization.open3d_vis import export_open3d_scene
from src.reporting import build_distance_rows, save_distance_report, save_summary, save_table_csv, summarize_proposals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone PointPillars demo for KITTI raw data")
    parser.add_argument("--dataset-root", type=Path, required=True, help="KITTI raw date directory or *_sync sequence directory")
    parser.add_argument("--sample-id", default="0000000008", help="Raw frame id without extension")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Path to YAML config")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for rendered outputs")
    parser.add_argument("--openpcdet-root", type=Path, default=Path("../OpenPCDet"), help="Path to the OpenPCDet checkout")
    parser.add_argument("--pointpillars-cfg", type=Path, default=Path("tools/cfgs/kitti_models/pointpillar.yaml"), help="PointPillars config relative to OpenPCDet root")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to pretrained PointPillars checkpoint")
    parser.add_argument("--score-threshold", type=float, default=0.35, help="Score threshold for predicted boxes")
    parser.add_argument("--max-candidates", type=int, default=24, help="Maximum number of boxes to keep")
    parser.add_argument("--open3d-export", action="store_true", help="Export Open3D point-cloud and 3D box assets")
    parser.add_argument("--open3d-screenshot", action="store_true", help="Try to capture an Open3D render image")
    parser.add_argument("--open3d-viewer", action="store_true", help="Open an interactive Open3D viewer")
    parser.add_argument("--open3d-colorize-camera", action="store_true", help="Color Open3D point cloud using the camera image")
    parser.add_argument("--open3d-point-size", type=float, default=1.5, help="Point size for Open3D screenshots")
    parser.add_argument("--hide-lidar-points", action="store_true", help="Hide projected LiDAR dots in the RGB overlay")
    return parser.parse_args()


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
    projected = project_lidar_to_image(filtered_points, frame.calibration)
    valid_projection = project_points_to_image(projected, image_bgr.shape)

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

    overlay_path = args.output_dir / f"{frame.sample_id}_overlay.png"
    fusion_path = args.output_dir / f"{frame.sample_id}_fusion.png"
    bev_path = args.output_dir / f"{frame.sample_id}_bev.png"
    playback_path = args.output_dir / f"{frame.sample_id}_playback.png"

    saved_overlay = draw_depth_overlay(
        image_bgr=image_bgr,
        projected_points=projected,
        point_mask=valid_projection,
        output_path=overlay_path,
        draw_points=not args.hide_lidar_points,
    )
    saved_fusion = draw_fusion_overlay_pointpillars(
        image_bgr=image_bgr,
        projected_points=projected,
        point_mask=valid_projection,
        proposals=proposals,
        calibration=frame.calibration,
        output_path=fusion_path,
        draw_points=not args.hide_lidar_points,
    )
    saved_bev = draw_birds_eye_view(filtered_points, proposals, bev_path)
    saved_playback = compose_playback_frame(
        left_image=load_bgr_image(saved_fusion),
        right_image=load_bgr_image(saved_bev),
        output_path=playback_path,
    )

    print(f"Frame: {frame.sample_id}")
    print(f"Image: {frame.image_path}")
    print(f"LiDAR: {frame.lidar_path}")
    print(f"Predicted boxes: {len(proposals)}")
    print(f"Overlay saved to: {saved_overlay}")
    print(f"Fusion saved to: {saved_fusion}")
    print(f"BEV saved to: {saved_bev}")
    print(f"Playback saved to: {saved_playback}")

    summary = summarize_proposals(proposals)
    summary_path = args.output_dir / f"{frame.sample_id}_summary.json"
    save_summary(summary, summary_path)
    distance_rows = build_distance_rows(proposals, frame.sample_id)
    save_table_csv(distance_rows, args.output_dir / f"{frame.sample_id}_distances.csv")
    save_distance_report(
        distance_rows,
        args.output_dir / f"{frame.sample_id}_distances.json",
        title=f"PointPillars Demo - Frame {frame.sample_id}",
    )

    if args.open3d_export:
        export_open3d_scene(
            lidar_points_xyz=filtered_points,
            proposals=proposals,
            output_prefix=args.output_dir / frame.sample_id,
            screenshot=args.open3d_screenshot,
            show_viewer=args.open3d_viewer,
            image_bgr=image_bgr,
            projected_points=projected,
            point_mask=valid_projection,
            colorize_with_camera=bool(args.open3d_colorize_camera),
            point_size=float(args.open3d_point_size),
        )

    for label, stats in sorted(summary.items()):
        print(f"{label}: count={stats['count']} mean_distance={stats['mean_distance_m']:.2f}m")


def draw_fusion_overlay_pointpillars(
    image_bgr: np.ndarray,
    projected_points: np.ndarray,
    point_mask: np.ndarray,
    proposals,
    calibration,
    output_path: Path,
    *,
    draw_points: bool = True,
) -> Path:
    from src.visualization.overlay import draw_fusion_overlay

    return draw_fusion_overlay(
        image_bgr=image_bgr,
        projected_points=projected_points,
        point_mask=point_mask,
        proposals=proposals,
        calibration=calibration,
        output_path=output_path,
        draw_points=draw_points,
    )


if __name__ == "__main__":
    main()
