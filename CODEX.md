# CODEX Session Notes

This file is the current handoff state for the project so another model can resume without rereading the entire conversation.

## Project

- Repository: `lidar_camera_fusion_raw`
- Goal: offline KITTI raw LiDAR-camera fusion demo with:
  - image overlays
  - LiDAR-to-camera projection
  - 2D detection + LiDAR association
  - fallback cluster proposals
  - Open3D point cloud and box export
  - browser-based job runner and preview UI

## Current Status

- The core LiDAR-camera pipeline exists and runs from `src/main.py`.
- A FastAPI web app exists under `webapp/` and is the main GUI entry point.
- The local KITTI dataset has been copied to:
  - `datasets/2011_09_26/`
- The GUI default dataset root now points to:
  - `./datasets/2011_09_26`
- The GUI normalizes sample ids to 10-digit KITTI frame ids:
  - `8` -> `0000000008`
  - `000008` -> `0000000008`
- PointPillars is now the preferred 3D proposal source for the demo, but inference should be run on the remote GPU machine and copied back locally for playback.
- The main remote machine for GPU precompute is:
  - `cs671_user13@10.8.1.106`
- The remote export workflow has already been validated for a 50-frame sequence pack.
- The local precomputed scene that should be used for the current demo is:
  - `outputs/scenes/pointpillars-drive0009-seq50/`
- That scene is imported and ready for the web UI scene player.

## Main Entry Points

- CLI pipeline: `src/main.py`
- Web UI launcher: `run_web.sh`
- Sequence demo launcher: `run_final_demo.sh`
- Scene importer for precomputed remote exports: `scripts/import_scene_pack.py`
- Scene playback page: `webapp/templates/scene.html`

## How To Run

### CLI single frame

```bash
python -m src.main \
  --dataset-root ./datasets/2011_09_26 \
  --sample-id 0000000008 \
  --open3d-export \
  --open3d-colorize-camera
```

### CLI sequence demo

```bash
python -m src.main \
  --dataset-root ./datasets/2011_09_26 \
  --evaluate-sequence \
  --frame-limit 50 \
  --proposal-source detector \
  --no-min-points-filter
```

### Web UI

```bash
./run_web.sh
```

Open:

- `http://localhost:8000`

### Scene playback

- Open the imported precomputed PointPillars scene directly from the web UI:
  - `/scenes/pointpillars-drive0009-seq50`
- The scene viewer is the correct place to inspect the remote GPU export.
- Do not use `outputs/scenes/...` as a live `dataset_root`.
- Use the live inference form only for KITTI dataset roots such as `datasets/2011_09_26`.

## Dataset Layout

The copied dataset is KITTI raw style and contains:

- `datasets/2011_09_26/calib_cam_to_cam.txt`
- `datasets/2011_09_26/calib_velo_to_cam.txt`
- `datasets/2011_09_26/2011_09_26_drive_0009_sync/...`

Important note:

- `--dataset-root` should point to the date directory, not the `*_sync` directory.
- Example: `./datasets/2011_09_26`

## Web UI Features

- Job submission form for single-frame or sequence runs
- Dataset root selection from a base dataset directory
- Scrollable outputs list with filtering
- Per-job log tail
- Frame slider playback viewer
- Fullscreen playback option
- Open3D point cloud preview page
- Embedded point cloud preview in the job page
- Optional 3D box overlay in the point cloud viewer
- Imported scene playback for precomputed remote exports
- Scene controls that automatically expose only the views actually present in the imported scene pack
- `Hide LiDAR dots` option in the scene viewer to switch to a cleaner camera render when available

## Important Web Routes

- `/` main UI
- `/jobs/{job_id}` job status and previews
- `/browse` output browser
- `/view/pointcloud?path=...` point cloud preview
- `/api/pointcloud?path=...` point cloud JSON payload
- `/api/lineset?path=...` 3D box line payload
- `/scenes/{scene_id}` imported precomputed scene player
- `/scenes/import` importer for copied remote scene packs

## Current UI Behavior

- The job page no longer grows without bound when many frames are generated.
- Generated files are grouped and shown in a scrollable panel.
- The right side of the job page is used for:
  - log tail
  - playback preview
- Playback controls:
  - `Prev`
  - `Play`
  - `Next`
  - speed selector
  - view selector
  - `Open image`
  - `Fullscreen`
- The scene player now only offers view options that exist in the imported pack:
  - `playback`
  - `camera 3d boxes`
  - `camera + lidar dots`
  - `bev`
- The scene player includes a `Hide LiDAR dots` checkbox to reduce visual clutter in demo playback.

## Known Issue Fixed

- A recent failure happened because the GUI sent `000008` and the KITTI loader expected `0000000008`.
- That is now fixed in the web server by zero-padding numeric sample ids to 10 digits before launching the pipeline.

## Open Problems / Caveats

- Detector quality is still imperfect on some frames.
- If object detection is weak on a frame, likely causes are:
  - detector backend choice
  - confidence thresholds
  - `fusion.min_points_by_label` filtering
  - small-object resolution
- Useful knobs already exist:
  - `--proposal-source detector`
  - `--no-min-points-filter`
  - `--detector-imgsz 960` or `1280`
  - `configs/default.yaml` detector thresholds
- For the demo workflow, favor offline scene export on the remote GPU machine, then import locally for stable playback.

## Helpful Files

- `src/main.py`
- `src/data_loader/kitti_raw_loader.py`
- `src/perception/mobilenet_ssd.py`
- `src/fusion/raw_fusion.py`
- `src/visualization/open3d_vis.py`
- `webapp/server.py`
- `webapp/templates/index.html`
- `webapp/templates/job.html`
- `webapp/templates/pointcloud.html`
- `configs/default.yaml`
- `README.md`

## Recent Changes Made

- Added camera-colored Open3D point cloud rendering.
- Added Open3D screenshot export and browser preview.
- Added 3D box line rendering in the point cloud viewer.
- Added a FastAPI-based browser UI.
- Added dataset directory selection in the UI.
- Added frame playback controls and fullscreen playback.
- Added scrollable and filterable outputs handling.
- Added sample-id normalization in the web form.

## Notes For Next Model

- Resume from the imported scene player first, not the live inference form, unless the user explicitly wants fresh runtime inference.
- The current demo scene to inspect is:
  - `outputs/scenes/pointpillars-drive0009-seq50/`
- If the user wants more scenes, repeat the remote precompute on `cs671_user13@10.8.1.106`, copy the exported folder back, and import it with `scripts/import_scene_pack.py`.
- If a job errors with file-not-found, first verify sample id padding and the actual KITTI frame ids under `datasets/2011_09_26/2011_09_26_drive_0009_sync/image_02/data/`.
