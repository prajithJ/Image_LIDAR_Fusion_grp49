# LiDAR + Camera Fusion Demo

Offline KITTI raw LiDAR-camera fusion demo with:

- camera overlays
- LiDAR-to-camera projection
- 2D detection with LiDAR association
- fallback cluster proposals
- 3D box rendering
- Open3D point cloud and box export
- browser-based job runner and playback UI

## What This Project Does

The pipeline loads a KITTI raw frame, projects LiDAR into the camera view, builds 2D/3D object proposals, and renders:

- a camera overlay
- a fusion image with 3D boxes
- a bird's-eye-view image
- a side-by-side playback image
- optional Open3D point cloud and box assets

The web UI can run jobs locally and display the generated outputs from `outputs/`.

## Repository Layout

```text
configs/default.yaml         Runtime, detector, and fusion settings
src/main.py                  Main CLI pipeline
src/calibration/             KITTI calibration and projection helpers
src/data_loader/             KITTI raw frame loading
src/preprocessing/           Point-cloud filtering
src/perception/              Detector and PointPillars integration
src/fusion/                  Fusion and fallback proposal logic
src/visualization/           Overlay and Open3D rendering
src/reporting.py             CSV / JSON / Markdown export helpers
webapp/server.py             FastAPI web UI backend
webapp/templates/            Browser UI templates
scripts/                     Utility scripts
run_web.sh                   Start the web UI
run_final_demo.sh            Sequence demo launcher
```

## Requirements

- Python 3.10+
- KITTI raw dataset files
- Optional: a GPU machine for heavier 3D proposal generation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Layout

The code expects a KITTI raw date directory:

```text
datasets/2011_09_26/
├── calib_cam_to_cam.txt
├── calib_velo_to_cam.txt
└── 2011_09_26_drive_0009_sync/
    ├── image_02/data/
    └── velodyne_points/data/
```

Pass the date directory to `--dataset-root`, not the `*_sync` folder.

## Run a Single Frame

```bash
python3 -m src.main \
  --dataset-root ./datasets/2011_09_26 \
  --sample-id 0000000008 \
  --open3d-export \
  --open3d-colorize-camera
```

Useful options:

- `--proposal-source detector|pointpillars|tracklets|clusters|auto`
- `--hide-lidar-points` to keep camera overlays clean
- `--no-min-points-filter` to relax proposal filtering
- `--detector-imgsz 960` or `1280` for better small-object detection
- `--open3d-export` to save 3D point cloud and box assets

## Run a Sequence Demo

```bash
./run_final_demo.sh ./datasets/2011_09_26 50
```

This generates per-frame outputs plus sequence-level reports.

## Web UI

```bash
./run_web.sh
```

Open:

- `http://localhost:8000`

The web UI provides:

- job submission
- output previews
- playback controls
- log tail
- point cloud preview
- scene playback for pre-rendered exports

## Output Files

Typical frame outputs:

- `<frame>_overlay.png`
- `<frame>_fusion.png`
- `<frame>_fusion_lidar.png`
- `<frame>_bev.png`
- `<frame>_playback.png`
- `<frame>_summary.json`
- `<frame>_distances.csv`
- `<frame>_distances.json`
- `<frame>_evaluation.json`
- `<frame>_open3d_points.ply`
- `<frame>_open3d_boxes.ply`
- `<frame>_open3d_scene.json`
- `<frame>_open3d.png`

## What To Commit

Commit the source code and configuration:

- `src/`
- `webapp/`
- `scripts/`
- `configs/default.yaml`
- `run_web.sh`
- `run_final_demo.sh`
- `README.md`
- `REMOTE_ACCESS.md`
- `SUBMISSION.md`
- `CODEX.md` if you want the handoff notes in the repo

Do not commit generated data:

- `outputs/`
- `datasets/`
- `__pycache__/`
- model checkpoints
- large exported scenes

## GitHub Push

Create a GitHub personal access token with write access, then push with HTTPS:

```bash
git init
git add .
git commit -m "Initial LiDAR-camera fusion demo"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

When Git asks for credentials:

- username: your GitHub username
- password: the personal access token

## Notes

- The clean camera overlay is `fusion.png`.
- The LiDAR-dense camera view is `fusion_lidar.png`.
- The playback viewer lets you switch between both.

