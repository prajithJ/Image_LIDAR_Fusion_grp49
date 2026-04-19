from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration.kitti import load_kitti_raw_calibration
from src.models import PointCloudFrame, SensorFrame


class KittiRawFrameLoader:
    def __init__(self, dataset_root: Path, config: dict[str, str]) -> None:
        sequence_name = config.get("sequence")
        if (dataset_root / "velodyne_points").exists():
            self.sequence_root = dataset_root
            self.calibration_root = dataset_root.parent
        else:
            if not sequence_name:
                raise ValueError(
                    "Raw KITTI loading from a date directory requires dataset.sequence in the config"
                )
            self.sequence_root = dataset_root / sequence_name
            self.calibration_root = dataset_root

        self.camera = config.get("camera", "image_02")
        self.image_dir = self.sequence_root / self.camera / "data"
        self.lidar_dir = self.sequence_root / config.get("lidar_dir", "velodyne_points") / "data"

        self.cam_to_cam_path = self.calibration_root / "calib_cam_to_cam.txt"
        self.velo_to_cam_path = self.calibration_root / "calib_velo_to_cam.txt"

    def list_sample_ids(self, limit: int | None = None) -> list[str]:
        image_ids = {path.stem for path in self.image_dir.glob("*.png")}
        lidar_ids = {path.stem for path in self.lidar_dir.glob("*.bin")}
        sample_ids = sorted(image_ids & lidar_ids)
        if limit is not None:
            return sample_ids[:limit]
        return sample_ids

    def load_frame(self, sample_id: str) -> SensorFrame:
        image_path = self.image_dir / f"{sample_id}.png"
        lidar_path = self.lidar_dir / f"{sample_id}.bin"
        missing = [
            str(path)
            for path in (image_path, lidar_path, self.cam_to_cam_path, self.velo_to_cam_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(f"Missing KITTI raw files: {', '.join(missing)}")

        calibration = load_kitti_raw_calibration(
            cam_to_cam_path=self.cam_to_cam_path,
            velo_to_cam_path=self.velo_to_cam_path,
            camera=self.camera,
        )
        return SensorFrame(
            sample_id=sample_id,
            image_path=image_path,
            lidar_path=lidar_path,
            calibration_path=self.cam_to_cam_path,
            calibration=calibration,
        )

    def load_point_cloud(self, sample_id: str) -> PointCloudFrame:
        lidar_path = self.lidar_dir / f"{sample_id}.bin"
        if not lidar_path.exists():
            raise FileNotFoundError(f"Missing LiDAR file: {lidar_path}")

        raw = np.fromfile(lidar_path, dtype=np.float32)
        if raw.size % 4 != 0:
            raise ValueError(f"Unexpected LiDAR point cloud shape in {lidar_path}")

        points = raw.reshape(-1, 4)
        return PointCloudFrame(xyz=points[:, :3], intensity=points[:, 3])
