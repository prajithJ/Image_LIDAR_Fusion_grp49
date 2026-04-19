# Remote Access Notes

This project is ready for remote access because the full pipeline is CLI-driven and writes artifacts to disk. No local GUI is required for the core demo.

## Recommended Remote Workflow

1. SSH into the machine hosting the dataset and repo.
2. Activate the environment.
3. Run either a single-frame command or `./run_final_demo.sh`.
4. Review artifacts inside `outputs/`.
5. If needed, download `outputs/` or serve it through your preferred remote file browser.

## Minimal Commands

```bash
cd /home/boss/Project/lidar_camera_fusion_raw
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m src.main --dataset-root /path/to/2011_09_26 --sample-id 0000000007
```

For the sequence demo:

```bash
./run_final_demo.sh /path/to/2011_09_26 10
```

## Remote Demo Outputs

The most useful files to inspect remotely are:

- `outputs/<frame>_fusion.png`
- `outputs/<frame>_distances.csv`
- `outputs/<frame>_distances.json`
- `outputs/sequence_report.md`
- `outputs/sequence_report.png`
- `outputs/sequence_distances.csv`

## Practical Notes

- If Ultralytics is not installed on the remote machine, the code falls back to OpenCV MobileNet-SSD.
- If the remote machine has no display server, that is fine; the project saves rendered images directly to files.
- If you want browser-based inspection later, the clean next step is to add a lightweight Flask or FastAPI wrapper around `outputs/` rather than changing the fusion pipeline itself.
