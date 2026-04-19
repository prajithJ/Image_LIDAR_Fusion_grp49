# LiDAR + Camera Fusion for 3D Perception

## Abstract

This project implements an offline LiDAR-camera fusion pipeline for 3D perception on KITTI raw sequences. The system loads synchronized RGB and Velodyne data, projects LiDAR points into the image plane, runs a 2D detector, associates detections with LiDAR support, estimates per-object distance, and exports both qualitative overlays and structured per-object distance reports. The goal is a reproducible research demo that combines visual detection, geometric alignment, and multimodal reporting in a single pipeline.

## Method

The pipeline follows a simple multimodal flow:

1. Load a KITTI raw sequence frame, image, LiDAR scan, and calibration files.
2. Filter LiDAR points to remove invalid and behind-the-sensor returns.
3. Project the LiDAR cloud into the camera image using the raw KITTI calibration matrices.
4. Run a 2D detector on the RGB frame.
5. Associate detections with projected LiDAR points inside each box.
6. Refine the support points and estimate object distance from the 3D LiDAR subset.
7. Render depth overlays, fused bounding boxes, and approximate 3D box visualizations.
8. Compare proposals against tracklet-derived ground truth when available.

The implementation keeps three proposal sources:

- Detector proposals, which are the main path.
- Tracklet proposals, which are used for raw-annotation evaluation.
- Cluster fallback proposals, which keep the demo runnable even without detections.

## Experiments

The pipeline was verified on KITTI raw sequence `2011_09_26_drive_0009_sync`. A 10-frame run was executed end-to-end and produced:

- `sequence_evaluation.json`
- `sequence_report.md`
- `sequence_report.csv`
- `sequence_report.png`
- `sequence_distances.csv`
- `sequence_distances.json`
- per-frame overlays and fusion visualizations

The final 10-frame sequence report reported:

- Car: precision `0.89`, recall `0.47`, mean IoU `0.86`
- Pedestrian: precision `0.00`, recall `0.00`

The system also emits per-frame evaluation files, which makes it easy to inspect frame-level successes and failures.

## Limitations

This is a research demo, not a full KITTI benchmark submission. The main limitations are:

- Performance is strongest on cars; pedestrian and cyclist detection remain weak.
- The detector-to-LiDAR association is geometric and heuristic, not a learned fusion module.
- The 3D box visualization is approximate and is intended for interpretation, not benchmark scoring.
- The sequence-level evaluation is based on tracklet-derived frame boxes and a limited run, not a full benchmark protocol.

## Reproducibility

Run the packaged demo from the repo root:

```bash
./run_final_demo.sh ~/RJ/Datasets/KITTI/extracted/2011_09_26 10
```

This produces the final artifacts in `outputs/` and is the recommended command for presentations or a quick verification run.
