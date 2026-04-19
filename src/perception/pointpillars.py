from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from src.geometry.boxes3d import box3d_to_image_box, points_inside_box3d
from src.models import CalibrationData, DetectionCandidate


@dataclass(frozen=True)
class PointPillarsRuntime:
    cfg_file: Path
    ckpt_file: Path
    model: object
    dataset: object
    class_names: tuple[str, ...]
    score_threshold: float = 0.35
    max_candidates: int = 24


_MIN_SUPPORT_POINTS = {
    "car": 48,
    "pedestrian": 12,
    "cyclist": 16,
}

_BOX_LIMITS = {
    "car": {"long": (2.5, 7.5), "short": (1.2, 3.2), "height": (1.0, 3.5)},
    "pedestrian": {"long": (0.2, 1.5), "short": (0.2, 1.2), "height": (1.0, 2.6)},
    "cyclist": {"long": (0.8, 2.6), "short": (0.3, 1.3), "height": (1.0, 2.6)},
}


def _is_stable_pointpillars_box(
    box_3d: np.ndarray,
    *,
    label: str,
    confidence: float,
    point_count: int,
) -> bool:
    if not np.isfinite(box_3d[:7]).all():
        return False

    dims = np.abs(np.asarray(box_3d[3:6], dtype=float))
    footprint = np.sort(dims[:2])
    short_side = float(footprint[0])
    long_side = float(footprint[1])
    height = float(dims[2])
    area = long_side * short_side

    min_points = _MIN_SUPPORT_POINTS.get(label, 10)
    if point_count < min_points:
        return False
    if confidence < 0.45 and point_count < (min_points * 2):
        return False
    if area < 0.2 or area > 24.0:
        return False

    limits = _BOX_LIMITS.get(label)
    if limits is None:
        return True

    if not (limits["long"][0] <= long_side <= limits["long"][1]):
        return False
    if not (limits["short"][0] <= short_side <= limits["short"][1]):
        return False
    if not (limits["height"][0] <= height <= limits["height"][1]):
        return False
    return True


def load_pointpillars_runtime(
    cfg_file: Path,
    ckpt_file: Path,
    *,
    score_threshold: float = 0.35,
    max_candidates: int = 24,
    device: str = "cuda",
) -> PointPillarsRuntime:
    try:
        import torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for PointPillars inference")
        repo_root = next((parent for parent in cfg_file.parents if (parent / "pcdet").exists()), None)
        if repo_root is not None:
            repo_root_text = str(repo_root)
            if repo_root_text not in sys.path:
                sys.path.insert(0, repo_root_text)
        from pcdet.config import cfg, cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network
        from pcdet.utils import common_utils
    except Exception as exc:  # pragma: no cover - import error path is environment-specific
        raise RuntimeError(
            "OpenPCDet and its dependencies are required for PointPillars inference. "
            "Install OpenPCDet, PyTorch, and spconv, then retry."
        ) from exc

    cfg_from_yaml_file(str(cfg_file), cfg)
    logger = common_utils.create_logger()

    class _SingleFrameDataset(DatasetTemplate):
        def __init__(self, dataset_cfg, class_names, logger):
            super().__init__(
                dataset_cfg=dataset_cfg,
                class_names=class_names,
                training=False,
                root_path=None,
                logger=logger,
            )
            self._points: np.ndarray | None = None
            self._frame_id: str = "0"

        def set_sample(self, points: np.ndarray, frame_id: str) -> None:
            self._points = np.asarray(points, dtype=np.float32)
            self._frame_id = str(frame_id)

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int):
            if self._points is None:
                raise RuntimeError("PointPillars dataset sample was not set")
            input_dict = {
                "points": self._points,
                "frame_id": self._frame_id,
            }
            return self.prepare_data(input_dict)

    dataset = _SingleFrameDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, logger)
    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(filename=str(ckpt_file), logger=logger, to_cpu=False)
    model.to(device)
    model.eval()

    return PointPillarsRuntime(
        cfg_file=Path(cfg_file),
        ckpt_file=Path(ckpt_file),
        model=model,
        dataset=dataset,
        class_names=tuple(cfg.CLASS_NAMES),
        score_threshold=float(score_threshold),
        max_candidates=int(max_candidates),
    )


def infer_pointpillars(
    runtime: PointPillarsRuntime,
    points_xyzi: np.ndarray,
    calibration: CalibrationData,
    image_shape: tuple[int, int, int],
    *,
    frame_id: str = "0",
) -> list[DetectionCandidate]:
    try:
        import torch
        from pcdet.models import load_data_to_gpu
    except Exception as exc:  # pragma: no cover - import error path is environment-specific
        raise RuntimeError("OpenPCDet inference requires torch and pcdet to be installed") from exc

    points = np.asarray(points_xyzi, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("points_xyzi must have shape (N, 4)")

    runtime.dataset.set_sample(points, frame_id)
    batch_dict = runtime.dataset.collate_batch([runtime.dataset[0]])
    load_data_to_gpu(batch_dict)

    with torch.no_grad():
        pred_dicts, _ = runtime.model.forward(batch_dict)

    if not pred_dicts:
        return []

    pred = pred_dicts[0]
    boxes = pred.get("pred_boxes")
    scores = pred.get("pred_scores")
    labels = pred.get("pred_labels")
    if boxes is None or scores is None or labels is None:
        return []

    boxes_np = boxes.detach().cpu().numpy()
    scores_np = scores.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    candidates: list[DetectionCandidate] = []
    for index, (box_3d, score, label_idx) in enumerate(zip(boxes_np, scores_np, labels_np, strict=False)):
        confidence = float(score)
        if confidence < runtime.score_threshold:
            continue

        label_index = int(label_idx) - 1
        if label_index < 0 or label_index >= len(runtime.class_names):
            continue
        label = str(runtime.class_names[label_index]).lower()

        box_2d = box3d_to_image_box(box_3d, calibration, image_shape)
        if box_2d is None:
            continue

        support_mask = points_inside_box3d(points[:, :3], box_3d)
        support_xyz = points[support_mask, :3]
        if not _is_stable_pointpillars_box(
            np.asarray(box_3d, dtype=float),
            label=label,
            confidence=confidence,
            point_count=int(support_xyz.shape[0]),
        ):
            continue
        if support_xyz.size == 0:
            centroid_xyz = np.asarray(box_3d[:3], dtype=float)
            median_depth_m = float(box_3d[0])
            median_distance_m = float(np.linalg.norm(centroid_xyz))
        else:
            centroid_xyz = np.median(support_xyz, axis=0)
            median_depth_m = float(np.median(support_xyz[:, 0]))
            median_distance_m = float(np.linalg.norm(centroid_xyz))

        candidates.append(
            DetectionCandidate(
                detection_index=index,
                label=label,
                confidence=confidence,
                box_2d=box_2d,
                point_count=int(support_xyz.shape[0]),
                median_depth_m=median_depth_m,
                median_distance_m=median_distance_m,
                centroid_xyz=centroid_xyz,
                support_xyz=support_xyz,
                box_3d=np.asarray(box_3d, dtype=float),
            )
        )

    candidates.sort(key=lambda item: item.confidence, reverse=True)
    return candidates[: runtime.max_candidates]
