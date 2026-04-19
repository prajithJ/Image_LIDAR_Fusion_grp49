from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View a KITTI velodyne .bin file in Open3D")
    parser.add_argument("lidar_bin", type=Path, help="Path to a KITTI velodyne .bin file")
    parser.add_argument("--point-size", type=float, default=1.5, help="Open3D point size")
    return parser.parse_args()


def load_kitti_bin(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    if data.size % 4 != 0:
        raise ValueError(f"{path} does not contain a valid KITTI point cloud")
    return data.reshape(-1, 4)


def main() -> None:
    args = parse_args()
    points = load_kitti_bin(args.lidar_bin)

    try:
        import open3d as o3d
    except Exception as exc:
        raise RuntimeError(f"Open3D import failed: {exc}") from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points[:, :3].astype(np.float64))

    if points.shape[0] > 0:
        intensity = points[:, 3]
        lo = float(np.min(intensity))
        hi = float(np.max(intensity))
        denom = max(hi - lo, 1e-6)
        normalized = (intensity - lo) / denom
        colors = np.stack([normalized, normalized, normalized], axis=1)
        cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0)
    o3d.visualization.draw_geometries(
        [cloud, axis],
        window_name=f"Open3D LiDAR Viewer - {args.lidar_bin.name}",
        point_show_normal=False,
    )


if __name__ == "__main__":
    main()
