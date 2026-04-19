from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from src.calibration.kitti import project_lidar_to_image
from src.config import load_config
from src.data_loader.kitti_raw_loader import KittiRawFrameLoader
from src.fusion.raw_fusion import FusionConfig, fuse_projected_lidar_clusters
from src.fusion.tracklets import build_tracklet_candidates, build_tracklet_ground_truth, find_tracklet_xml, parse_tracklet_xml
from src.perception.mobilenet_ssd import associate_detections_with_lidar, detect_objects, load_detector
from src.perception.pointpillars import PointPillarsRuntime, infer_pointpillars, load_pointpillars_runtime
from src.evaluation import evaluate_proposals_against_ground_truth, save_evaluation
from src.evaluation import aggregate_sequence_metrics, save_sequence_evaluation
from src.preprocessing.point_cloud import clip_point_cloud_range, filter_points_in_front
from src.reporting import (
    build_distance_rows,
    filter_target_proposals,
    save_distance_report,
    save_markdown_report,
    save_metrics_figure,
    save_summary,
    save_table_csv,
    summarize_proposals,
)
from src.visualization.overlay import (
    compose_playback_frame,
    draw_birds_eye_view,
    draw_depth_overlay,
    draw_fusion_overlay,
    load_bgr_image,
    project_points_to_image,
)
from src.visualization.open3d_vis import export_open3d_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LiDAR-camera fusion pipeline for KITTI raw")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="KITTI raw date directory or *_sync sequence directory",
    )
    parser.add_argument("--sample-id", default="0000000000", help="Raw frame id without extension")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for rendered outputs",
    )
    parser.add_argument(
        "--proposal-source",
        choices=("auto", "pointpillars", "detector", "tracklets", "clusters"),
        default="auto",
        help="Source for object proposals",
    )
    parser.add_argument(
        "--evaluate-sequence",
        action="store_true",
        help="Run frame-level evaluation across a sequence and aggregate results",
    )
    parser.add_argument(
        "--frame-limit",
        type=int,
        default=None,
        help="Optional cap on the number of frames to process in sequence mode",
    )
    parser.add_argument(
        "--no-min-points-filter",
        action="store_true",
        help="Do not drop proposals based on fusion.min_points_by_label thresholds",
    )
    parser.add_argument(
        "--detector-imgsz",
        type=int,
        default=None,
        help="Override detector.imgsz (YOLO input resolution); higher improves small objects but is slower",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print stage-by-stage progress while processing frames",
    )
    parser.add_argument(
        "--open3d-export",
        action="store_true",
        help="Export Open3D point-cloud and 3D box assets for each frame",
    )
    parser.add_argument(
        "--open3d-screenshot",
        action="store_true",
        help="Try to capture an Open3D render image for each frame",
    )
    parser.add_argument(
        "--open3d-viewer",
        action="store_true",
        help="Open an interactive Open3D viewer while processing a frame",
    )
    parser.add_argument(
        "--open3d-colorize-camera",
        action="store_true",
        help="Color Open3D point cloud using the camera image (when projection is available)",
    )
    parser.add_argument(
        "--open3d-point-size",
        type=float,
        default=None,
        help="Point size for Open3D screenshots (default comes from config or 1.5)",
    )
    parser.add_argument(
        "--hide-lidar-points",
        action="store_true",
        help="Hide projected LiDAR point dots in camera overlays (keeps boxes/labels)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    loader = KittiRawFrameLoader(dataset_root=args.dataset_root, config=config["dataset"])
    pointpillars_runtime = None
    if args.proposal_source in {"auto", "pointpillars"}:
        pointpillars_runtime = _load_pointpillars_runtime(config, args)

    if args.evaluate_sequence:
        sample_ids = loader.list_sample_ids(limit=args.frame_limit)
        all_frame_metrics: list[dict[str, dict[str, float | int]]] = []
        all_distance_rows: list[dict[str, object]] = []
        total_frames = len(sample_ids)
        _log(args.verbose, f"Starting sequence run over {total_frames} frame(s)")
        for index, sample_id in enumerate(sample_ids, start=1):
            _log(args.verbose, f"[{index}/{total_frames}] Frame {sample_id}: start")
            _run_single_frame(
                loader,
                config,
                args,
                sample_id,
                pointpillars_runtime=pointpillars_runtime,
                collect_metrics=all_frame_metrics,
                collect_distance_rows=all_distance_rows,
            )
            _log(args.verbose, f"[{index}/{total_frames}] Frame {sample_id}: done")
        sequence_metrics = aggregate_sequence_metrics(all_frame_metrics)
        sequence_path = args.output_dir / "sequence_evaluation.json"
        distance_csv_path = args.output_dir / "sequence_distances.csv"
        distance_json_path = args.output_dir / "sequence_distances.json"
        save_sequence_evaluation(sequence_metrics, sequence_path)
        save_table_csv(all_distance_rows, distance_csv_path)
        save_distance_report(
            all_distance_rows,
            distance_json_path,
            title="KITTI Raw Sequence Object Distance Report",
        )
        report_path = args.output_dir / "sequence_report.md"
        csv_path = args.output_dir / "sequence_report.csv"
        figure_path = args.output_dir / "sequence_report.png"
        save_markdown_report(sequence_metrics, report_path)
        save_metrics_figure(sequence_metrics, figure_path)
        save_table_csv(
            [
                {
                    "class": label,
                    "predictions": stats["predictions"],
                    "ground_truth": stats["ground_truth"],
                    "precision": f"{stats['precision']:.4f}",
                    "recall": f"{stats['recall']:.4f}",
                    "mean_iou": f"{stats['mean_iou']:.4f}" if np.isfinite(stats["mean_iou"]) else "nan",
                    "frame_count": stats["frame_count"],
                }
                for label, stats in sequence_metrics.items()
            ],
            csv_path,
        )
        print(f"Sequence evaluation saved to: {sequence_path}")
        print(f"Sequence report saved to: {report_path}")
        print(f"Sequence CSV saved to: {csv_path}")
        print(f"Sequence figure saved to: {figure_path}")
        print(f"Sequence distances CSV saved to: {distance_csv_path}")
        print(f"Sequence distances JSON saved to: {distance_json_path}")
        for label in sorted(sequence_metrics):
            stats = sequence_metrics[label]
            mean_iou = stats["mean_iou"]
            mean_iou_text = f"{mean_iou:.2f}" if np.isfinite(mean_iou) else "n/a"
            print(
                f"   seq {label}: "
                f"precision={stats['precision']:.2f} "
                f"recall={stats['recall']:.2f} "
                f"mean_iou={mean_iou_text} "
                f"frames={stats['frame_count']}"
            )
        return

    _run_single_frame(
        loader,
        config,
        args,
        args.sample_id,
        pointpillars_runtime=pointpillars_runtime,
        collect_metrics=None,
        collect_distance_rows=None,
    )


def _run_single_frame(
    loader: KittiRawFrameLoader,
    config: dict,
    args: argparse.Namespace,
    sample_id: str,
    pointpillars_runtime: PointPillarsRuntime | None,
    collect_metrics: list[dict[str, dict[str, float | int]]] | None,
    collect_distance_rows: list[dict[str, object]] | None,
) -> dict[str, dict[str, float | int]] | None:
    start_time = time.perf_counter()
    _log(args.verbose, f"Frame {sample_id}: loading sensor data")
    frame = loader.load_frame(sample_id)
    point_cloud = loader.load_point_cloud(sample_id)
    _log(args.verbose, f"Frame {sample_id}: filtering points")
    mask = filter_points_in_front(point_cloud.xyz) & clip_point_cloud_range(point_cloud.xyz)
    filtered_points = point_cloud.xyz[mask]
    _log(args.verbose, f"Frame {sample_id}: projecting LiDAR into image")
    projected = project_lidar_to_image(filtered_points, frame.calibration)
    image_bgr = load_bgr_image(frame.image_path)
    valid_projection = project_points_to_image(projected, image_bgr.shape)
    visualization_cfg = dict(config.get("visualization", {}))
    draw_lidar_points = bool(visualization_cfg.get("draw_lidar_points", True)) and not args.hide_lidar_points
    open3d_point_size = float(visualization_cfg.get("open3d_point_size", 1.5))
    if args.open3d_point_size is not None:
        open3d_point_size = float(args.open3d_point_size)
    open3d_colorize_camera = bool(visualization_cfg.get("open3d_colorize_camera", False)) or bool(args.open3d_colorize_camera)
    depth_overlay_path = args.output_dir / f"{frame.sample_id}_overlay.png"
    fusion_overlay_path = args.output_dir / f"{frame.sample_id}_fusion.png"
    bev_output_path = args.output_dir / f"{frame.sample_id}_bev.png"
    playback_output_path = args.output_dir / f"{frame.sample_id}_playback.png"
    saved_path = draw_depth_overlay(
        image_bgr,
        projected,
        valid_projection,
        depth_overlay_path,
        draw_points=draw_lidar_points,
    )
    fusion_config = FusionConfig(
        min_cluster_points=int(config.get("fusion", {}).get("min_cluster_points", 80)),
        lidar_eps_m=float(config.get("fusion", {}).get("lidar_eps_m", 1.2)),
        lidar_min_samples=int(config.get("fusion", {}).get("lidar_min_samples", 24)),
        bbox_padding_px=int(config.get("fusion", {}).get("bbox_padding_px", 8)),
        max_candidates=int(config.get("fusion", {}).get("max_candidates", 12)),
        ground_z_cutoff_m=float(config.get("fusion", {}).get("ground_z_cutoff_m", -1.2)),
    )
    target_labels = tuple(str(label).lower() for label in config.get("fusion", {}).get("target_labels", ("car", "pedestrian", "cyclist")))
    min_points_by_label = {
        str(label).lower(): int(count)
        for label, count in dict(config.get("fusion", {}).get("min_points_by_label", {})).items()
    }

    proposals = []
    proposal_source = "cluster fallback"

    if args.proposal_source in {"auto", "detector"}:
        detector_config = dict(config.get("detector", {}))
        detector_backend = str(detector_config.get("backend", "auto"))
        detector_model = str(detector_config.get("model_name", "yolov8s.pt"))
        detector_threshold = float(detector_config.get("confidence_threshold", 0.25))
        detector_thresholds = dict(detector_config.get("confidence_thresholds", {}))
        detector_max_candidates = int(detector_config.get("max_candidates", fusion_config.max_candidates))
        detector_imgsz = detector_config.get("imgsz", None)
        detector_imgsz = int(detector_imgsz) if detector_imgsz is not None else None
        if args.detector_imgsz is not None:
            detector_imgsz = int(args.detector_imgsz)

        try:
            _log(args.verbose, f"Frame {sample_id}: running detector proposals ({detector_backend})")
            detector = load_detector(
                model_dir=args.output_dir / "models",
                backend=detector_backend,
                model_name=detector_model,
            )
            detections = detect_objects(
                image_bgr=image_bgr,
                detector=detector,
                confidence_threshold=detector_threshold,
                confidence_thresholds=detector_thresholds,
                imgsz=detector_imgsz,
            )
            _log(args.verbose, f"Frame {sample_id}: raw detections={len(detections)}")
            proposals = associate_detections_with_lidar(
                detections=detections,
                projected_points=projected,
                lidar_points_xyz=filtered_points,
                max_candidates=detector_max_candidates,
            )
            proposal_source = f"detector ({detector.backend}:{detector.model_name or detector_model})"
            _log(args.verbose, f"Frame {sample_id}: detector produced {len(proposals)} proposal(s)")
        except Exception as exc:
            _log(args.verbose, f"Frame {sample_id}: detector unavailable, falling back ({exc})")
    if not proposals and args.proposal_source in {"auto", "pointpillars"}:
        if pointpillars_runtime is not None:
            try:
                _log(args.verbose, f"Frame {sample_id}: running PointPillars proposals")
                lidar_points_xyzi = np.column_stack([filtered_points, point_cloud.intensity[mask]])
                proposals = infer_pointpillars(
                    runtime=pointpillars_runtime,
                    points_xyzi=lidar_points_xyzi,
                    calibration=frame.calibration,
                    image_shape=image_bgr.shape,
                    frame_id=frame.sample_id,
                )
                proposal_source = f"pointpillars ({pointpillars_runtime.cfg_file})"
                _log(args.verbose, f"Frame {sample_id}: PointPillars produced {len(proposals)} proposal(s)")
            except Exception as exc:
                if args.proposal_source == "pointpillars":
                    raise
                _log(args.verbose, f"Frame {sample_id}: PointPillars unavailable, falling back ({exc})")
        elif args.proposal_source == "pointpillars":
            raise RuntimeError(
                "PointPillars is selected but could not be initialized. "
                "Check the pointpillars config and checkpoint paths."
            )
    if not proposals and args.proposal_source in {"auto", "tracklets"}:
        _log(args.verbose, f"Frame {sample_id}: running tracklet proposal generation")
        tracklet_xml = find_tracklet_xml(args.dataset_root)
        frame_index = int(frame.sample_id)
        tracklet_objects = parse_tracklet_xml(tracklet_xml) if tracklet_xml is not None else []
        if tracklet_objects:
            proposals = build_tracklet_candidates(
                tracklets=tracklet_objects,
                frame_index=frame_index,
                projected_lidar_points=projected,
                lidar_points_xyz=filtered_points,
                calibration=frame.calibration,
                image_shape=image_bgr.shape,
                max_candidates=fusion_config.max_candidates,
            )
            proposal_source = f"tracklets ({tracklet_xml})"
            _log(args.verbose, f"Frame {sample_id}: tracklets produced {len(proposals)} proposal(s)")

    if not proposals or args.proposal_source == "clusters":
        _log(args.verbose, f"Frame {sample_id}: using cluster fallback proposals")
        proposals = fuse_projected_lidar_clusters(
            projected_points=projected,
            lidar_points_xyz=filtered_points,
            image_shape=image_bgr.shape,
            config=fusion_config,
        )
        proposal_source = "cluster fallback"

    enforce_min_points = bool(config.get("fusion", {}).get("enforce_min_points", True)) and not args.no_min_points_filter
    filtered_proposals = []
    for proposal in filter_target_proposals(proposals, target_labels):
        if enforce_min_points:
            label = getattr(proposal, "label", "").lower()
            min_points = min_points_by_label.get(label, 0)
            if getattr(proposal, "point_count", 0) < min_points:
                continue
        filtered_proposals.append(proposal)
    if filtered_proposals:
        proposals = filtered_proposals
    _log(args.verbose, f"Frame {sample_id}: {len(proposals)} proposal(s) after class filtering")

    evaluation = {}
    evaluation_path = None
    if args.proposal_source != "clusters":
        tracklet_xml = find_tracklet_xml(args.dataset_root)
        if tracklet_xml is not None:
            frame_index = int(frame.sample_id)
            gt_tracklets = parse_tracklet_xml(tracklet_xml)
            ground_truth = build_tracklet_ground_truth(
                tracklets=gt_tracklets,
                frame_index=frame_index,
                calibration=frame.calibration,
                image_shape=image_bgr.shape,
            )
            if ground_truth:
                evaluation = evaluate_proposals_against_ground_truth(
                    proposals=proposals,
                    ground_truth=ground_truth,
                    iou_threshold=0.5,
                )
                evaluation_path = args.output_dir / f"{frame.sample_id}_evaluation.json"
                save_evaluation(evaluation, evaluation_path)
                if collect_metrics is not None:
                    collect_metrics.append(evaluation)
                _log(args.verbose, f"Frame {sample_id}: evaluation written")

    _log(args.verbose, f"Frame {sample_id}: rendering overlays")
    fusion_saved_path = draw_fusion_overlay(
        image_bgr=image_bgr,
        projected_points=projected,
        point_mask=valid_projection,
        proposals=proposals,
        calibration=frame.calibration,
        output_path=fusion_overlay_path,
        draw_points=draw_lidar_points,
    )
    bev_saved_path = draw_birds_eye_view(
        lidar_points_xyz=filtered_points,
        proposals=proposals,
        output_path=bev_output_path,
    )
    fusion_image = load_bgr_image(fusion_saved_path)
    bev_image = load_bgr_image(bev_saved_path)
    playback_saved_path = compose_playback_frame(
        left_image=fusion_image,
        right_image=bev_image,
        output_path=playback_output_path,
    )
    open3d_outputs = None
    if args.open3d_export:
        open3d_prefix = args.output_dir / frame.sample_id
        try:
            open3d_outputs = export_open3d_scene(
                lidar_points_xyz=filtered_points,
                proposals=proposals,
                output_prefix=open3d_prefix,
                screenshot=args.open3d_screenshot,
                show_viewer=args.open3d_viewer,
                image_bgr=image_bgr,
                projected_points=projected,
                point_mask=valid_projection,
                colorize_with_camera=open3d_colorize_camera,
                point_size=open3d_point_size,
            )
        except Exception as exc:
            print(f"Open3D export unavailable: {exc}")
    summary = summarize_proposals(proposals)
    summary_path = args.output_dir / f"{frame.sample_id}_summary.json"
    save_summary(summary, summary_path)
    distance_rows = build_distance_rows(proposals, frame.sample_id)
    distance_csv_path = args.output_dir / f"{frame.sample_id}_distances.csv"
    distance_json_path = args.output_dir / f"{frame.sample_id}_distances.json"
    save_table_csv(distance_rows, distance_csv_path)
    save_distance_report(
        distance_rows,
        distance_json_path,
        title=f"KITTI Raw Object Distance Report - Frame {frame.sample_id}",
    )
    if collect_distance_rows is not None:
        collect_distance_rows.extend(distance_rows)

    print(f"Loaded sample: {frame.sample_id}")
    print(f"Image path: {frame.image_path}")
    print(f"LiDAR path: {frame.lidar_path}")
    print(f"Calibration path: {frame.calibration_path}")
    print(f"Raw LiDAR points: {point_cloud.xyz.shape[0]}")
    print(f"Filtered LiDAR points: {filtered_points.shape[0]}")
    print(f"Projected LiDAR points: {valid_projection.sum()}")
    print(f"Overlay saved to: {saved_path}")
    print(f"Fusion overlay saved to: {fusion_saved_path}")
    print(f"Bird's-eye view saved to: {bev_saved_path}")
    print(f"Playback frame saved to: {playback_saved_path}")
    if open3d_outputs is not None:
        print(f"Open3D point cloud saved to: {open3d_outputs['point_cloud']}")
        print(f"Open3D boxes saved to: {open3d_outputs['boxes']}")
        print(f"Open3D scene saved to: {open3d_outputs['scene_json']}")
        if open3d_outputs["screenshot"] is not None:
            print(f"Open3D screenshot saved to: {open3d_outputs['screenshot']}")
    print(f"Proposal source: {proposal_source}")
    print(f"Fusion proposals: {len(proposals)}")
    print(f"Summary saved to: {summary_path}")
    print(f"Distance CSV saved to: {distance_csv_path}")
    print(f"Distance JSON saved to: {distance_json_path}")
    if evaluation_path is not None:
        print(f"Evaluation saved to: {evaluation_path}")
    for label in sorted(summary):
        stats = summary[label]
        mean_distance = stats["mean_distance_m"]
        mean_distance_text = f"{mean_distance:.2f}m" if np.isfinite(mean_distance) else "n/a"
        print(
            f"   {label}: count={stats['count']} "
            f"mean_distance={mean_distance_text} "
            f"mean_points={stats['mean_points']:.1f}"
        )
    for label in sorted(evaluation):
        stats = evaluation[label]
        print(
            f"   eval {label}: "
            f"precision={stats['precision']:.2f} "
            f"recall={stats['recall']:.2f} "
            f"mean_iou={stats['mean_iou']:.2f}"
        )
    for proposal in proposals[:5]:
        box = proposal.box_2d
        print(
            " - "
            f"{proposal.label} "
            f"bbox=({box.x_min}, {box.y_min}, {box.x_max}, {box.y_max}) "
            f"distance={proposal.median_distance_m:.2f}m "
            f"points={proposal.point_count}"
        )
    print(f"Projection matrix shape: {frame.calibration.projection_matrix.shape}")
    print(f"LiDAR-to-camera matrix shape: {frame.calibration.lidar_to_camera.shape}")
    _log(args.verbose, f"Frame {sample_id}: finished in {time.perf_counter() - start_time:.1f}s")

    return evaluation if evaluation else None


def _load_pointpillars_runtime(config: dict, args: argparse.Namespace) -> PointPillarsRuntime | None:
    pointpillars_config = dict(config.get("pointpillars", {}))
    if not bool(pointpillars_config.get("enabled", True)):
        return None

    cfg_path = pointpillars_config.get("config_path")
    ckpt_path = pointpillars_config.get("checkpoint_path")
    if not cfg_path or not ckpt_path:
        if args.proposal_source == "pointpillars":
            raise RuntimeError("pointpillars.config_path and pointpillars.checkpoint_path must be set")
        return None

    base_root = Path.cwd()
    openpcdet_root = pointpillars_config.get("openpcdet_root")
    if openpcdet_root:
        openpcdet_root_path = _resolve_path(base_root, str(openpcdet_root))
        cfg_file = _resolve_path(openpcdet_root_path, str(cfg_path))
        ckpt_file = _resolve_path(openpcdet_root_path, str(ckpt_path))
    else:
        cfg_file = _resolve_path(base_root, str(cfg_path))
        ckpt_file = _resolve_path(base_root, str(ckpt_path))

    if not cfg_file.exists() or not ckpt_file.exists():
        if args.proposal_source == "pointpillars":
            raise FileNotFoundError(
                f"PointPillars files not found: cfg={cfg_file} ckpt={ckpt_file}"
            )
        return None

    try:
        return load_pointpillars_runtime(
            cfg_file=cfg_file,
            ckpt_file=ckpt_file,
            score_threshold=float(pointpillars_config.get("score_threshold", 0.35)),
            max_candidates=int(pointpillars_config.get("max_candidates", 24)),
            device=str(pointpillars_config.get("device", "cuda")),
        )
    except Exception:
        if args.proposal_source == "pointpillars":
            raise
        return None


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def _log(enabled: bool, message: str) -> None:
    if enabled:
        print(message, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
