from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import site
import sys

import cv2
import numpy as np

from src.models import BoundingBox2D, DetectionCandidate


VOC_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

VOC_TO_KITTI = {
    "aeroplane": "object",
    "bicycle": "cyclist",
    "bus": "car",
    "car": "car",
    "motorbike": "cyclist",
    "person": "pedestrian",
    "train": "car",
}

COCO_TO_KITTI = {
    "car": "car",
    "bus": "car",
    "truck": "car",
    "train": "car",
    "person": "pedestrian",
    "bicycle": "cyclist",
    "motorcycle": "cyclist",
}

YOLO_DEFAULT_MODEL = "yolov8s.pt"

PROTO_URL = (
    "https://raw.githubusercontent.com/Qengineering/"
    "MobileNetV1_SSD_OpenCV_Caffe/master/MobileNetSSD_deploy.prototxt"
)
MODEL_URL = (
    "https://raw.githubusercontent.com/Qengineering/"
    "MobileNetV1_SSD_OpenCV_Caffe/master/MobileNetSSD_deploy.caffemodel"
)


@dataclass
class DetectorBundle:
    backend: str
    model: Any
    names: dict[int, str] | list[str] | None = None
    model_name: str | None = None


def ensure_mobilenet_ssd(model_dir: Path) -> tuple[Path, Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    proto_path = model_dir / "MobileNetSSD_deploy.prototxt"
    model_path = model_dir / "MobileNetSSD_deploy.caffemodel"
    if not proto_path.exists():
        _download(PROTO_URL, proto_path)
    if not model_path.exists():
        _download(MODEL_URL, model_path)
    return proto_path, model_path


def load_detector(
    model_dir: Path,
    backend: str = "auto",
    model_name: str = YOLO_DEFAULT_MODEL,
) -> DetectorBundle:
    if backend in {"auto", "ultralytics"}:
        try:
            YOLO = _import_yolo()
            model = YOLO(model_name)
            return DetectorBundle(backend="ultralytics", model=model, names=model.names, model_name=model_name)
        except Exception:
            if backend == "ultralytics":
                raise

    proto_path, model_path = ensure_mobilenet_ssd(model_dir)
    net = cv2.dnn.readNetFromCaffe(str(proto_path), str(model_path))
    return DetectorBundle(backend="opencv_mobilenet", model=net, names=VOC_CLASSES, model_name="mobilenet_ssd")


def _import_yolo():
    try:
        from ultralytics import YOLO  # type: ignore
        return YOLO
    except ModuleNotFoundError:
        user_site = site.getusersitepackages()
        if isinstance(user_site, str) and user_site not in sys.path:
            sys.path.append(user_site)
        from ultralytics import YOLO  # type: ignore
        return YOLO


def detect_objects(
    image_bgr: np.ndarray,
    detector: DetectorBundle,
    confidence_threshold: float = 0.35,
    confidence_thresholds: dict[str, float] | None = None,
    imgsz: int | None = None,
) -> list[tuple[str, float, BoundingBox2D]]:
    if detector.backend == "ultralytics":
        return _detect_with_ultralytics(image_bgr, detector, confidence_threshold, confidence_thresholds, imgsz=imgsz)
    return _detect_with_opencv_mobilenet(image_bgr, detector, confidence_threshold, confidence_thresholds)


def _detect_with_ultralytics(
    image_bgr: np.ndarray,
    detector: DetectorBundle,
    confidence_threshold: float,
    confidence_thresholds: dict[str, float] | None = None,
    *,
    imgsz: int | None = None,
) -> list[tuple[str, float, BoundingBox2D]]:
    threshold_map = {str(label).lower(): float(value) for label, value in (confidence_thresholds or {}).items()}
    base_threshold = confidence_threshold
    if threshold_map:
        base_threshold = min([confidence_threshold, *threshold_map.values()])

    kwargs: dict[str, Any] = {"verbose": False, "conf": base_threshold}
    if imgsz is not None:
        kwargs["imgsz"] = int(imgsz)
    results = detector.model.predict(image_bgr, **kwargs)
    detections: list[tuple[str, float, BoundingBox2D]] = []
    if not results:
        return detections

    names = detector.names or {}
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for coords, confidence, class_index in zip(xyxy, confs, clss, strict=False):
            raw_label = names[class_index] if isinstance(names, dict) else names[class_index]
            label = COCO_TO_KITTI.get(str(raw_label).lower())
            if label is None:
                continue
            if confidence < threshold_map.get(label, confidence_threshold):
                continue
            x_min, y_min, x_max, y_max = coords.astype(int)
            box = _sanitize_box(x_min, y_min, x_max, y_max, image_bgr.shape[1], image_bgr.shape[0])
            if box is None:
                continue
            detections.append((label, float(confidence), box))

    return _merge_cyclist_candidates(detections)


def _detect_with_opencv_mobilenet(
    image_bgr: np.ndarray,
    detector: DetectorBundle,
    confidence_threshold: float,
    confidence_thresholds: dict[str, float] | None = None,
) -> list[tuple[str, float, BoundingBox2D]]:
    threshold_map = {str(label).lower(): float(value) for label, value in (confidence_thresholds or {}).items()}
    height, width = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        image_bgr,
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5,
        swapRB=False,
        crop=False,
    )
    detector.model.setInput(blob)
    detections = detector.model.forward()
    results: list[tuple[str, float, BoundingBox2D]] = []
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < confidence_threshold:
            continue
        class_index = int(detections[0, 0, i, 1])
        if class_index < 0 or class_index >= len(VOC_CLASSES):
            continue
        label = VOC_CLASSES[class_index]
        if label not in VOC_TO_KITTI:
            continue
        kitti_label = VOC_TO_KITTI[label]
        if confidence < threshold_map.get(kitti_label, confidence_threshold):
            continue

        box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
        x_min, y_min, x_max, y_max = box.astype(int)
        sanitized = _sanitize_box(x_min, y_min, x_max, y_max, width, height)
        if sanitized is None:
            continue
        results.append((kitti_label, confidence, sanitized))
    return _merge_cyclist_candidates(results)


def associate_detections_with_lidar(
    detections: list[tuple[str, float, BoundingBox2D]],
    projected_points: np.ndarray,
    lidar_points_xyz: np.ndarray,
    max_candidates: int = 12,
) -> list[DetectionCandidate]:
    if projected_points.ndim != 2 or projected_points.shape[1] != 3:
        raise ValueError("projected_points must have shape (N, 3)")
    if lidar_points_xyz.ndim != 2 or lidar_points_xyz.shape[1] != 3:
        raise ValueError("lidar_points_xyz must have shape (N, 3)")

    candidates: list[DetectionCandidate] = []
    for index, (label, confidence, box) in enumerate(detections):
        in_box = (
            np.isfinite(projected_points).all(axis=1)
            & (projected_points[:, 0] >= box.x_min)
            & (projected_points[:, 0] <= box.x_max)
            & (projected_points[:, 1] >= box.y_min)
            & (projected_points[:, 1] <= box.y_max)
        )
        selected_xyz = lidar_points_xyz[in_box]
        selected_points_2d = projected_points[in_box, :2]
        if selected_xyz.size:
            selected_xyz, selected_points_2d = _refine_points_for_association(
                selected_xyz=selected_xyz,
                selected_points_2d=selected_points_2d,
                box=box,
            )
            centroid_xyz = np.median(selected_xyz, axis=0)
            median_depth_m = float(np.median(selected_xyz[:, 0]))
            median_distance_m = float(np.linalg.norm(centroid_xyz))
            point_count = int(selected_xyz.shape[0])
        else:
            centroid_xyz = np.array([np.nan, np.nan, np.nan], dtype=float)
            median_depth_m = float("nan")
            median_distance_m = float("nan")
            point_count = 0
            selected_xyz = np.empty((0, 3), dtype=float)

        candidates.append(
            DetectionCandidate(
                detection_index=index,
                label=label,
                confidence=confidence,
                box_2d=box,
                point_count=point_count,
                median_depth_m=median_depth_m,
                median_distance_m=median_distance_m,
                centroid_xyz=centroid_xyz,
                support_xyz=selected_xyz,
            )
        )

    return candidates[:max_candidates]


def _sanitize_box(x_min: int, y_min: int, x_max: int, y_max: int, width: int, height: int) -> BoundingBox2D | None:
    x_min = max(0, min(width - 1, x_min))
    y_min = max(0, min(height - 1, y_min))
    x_max = max(0, min(width - 1, x_max))
    y_max = max(0, min(height - 1, y_max))
    if x_max <= x_min or y_max <= y_min:
        return None
    return BoundingBox2D(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _merge_cyclist_candidates(
    detections: list[tuple[str, float, BoundingBox2D]]
) -> list[tuple[str, float, BoundingBox2D]]:
    pedestrians = [(idx, det) for idx, det in enumerate(detections) if det[0] == "pedestrian"]
    bicycles = [(idx, det) for idx, det in enumerate(detections) if det[0] == "cyclist"]
    used_pedestrians: set[int] = set()
    used_bicycles: set[int] = set()
    merged: list[tuple[str, float, BoundingBox2D]] = []

    for bicycle_index, bicycle_det in bicycles:
        best_match = None
        best_iou = 0.0
        for pedestrian_index, pedestrian_det in pedestrians:
            if pedestrian_index in used_pedestrians:
                continue
            iou = _box_iou(bicycle_det[2], pedestrian_det[2])
            if iou > best_iou:
                best_iou = iou
                best_match = (pedestrian_index, pedestrian_det)
        if best_match is not None and best_iou >= 0.10:
            pedestrian_index, pedestrian_det = best_match
            used_pedestrians.add(pedestrian_index)
            used_bicycles.add(bicycle_index)
            merged_box = _union_box(bicycle_det[2], pedestrian_det[2])
            merged_confidence = float((bicycle_det[1] + pedestrian_det[1]) / 2.0)
            merged.append(("cyclist", merged_confidence, merged_box))

    for index, det in enumerate(detections):
        label, confidence, box = det
        if label == "cyclist" and index in used_bicycles:
            continue
        if label == "pedestrian" and index in used_pedestrians:
            continue
        merged.append((label, confidence, box))

    merged.sort(key=lambda item: item[1], reverse=True)
    return merged


def _union_box(box_a: BoundingBox2D, box_b: BoundingBox2D) -> BoundingBox2D:
    return BoundingBox2D(
        x_min=min(box_a.x_min, box_b.x_min),
        y_min=min(box_a.y_min, box_b.y_min),
        x_max=max(box_a.x_max, box_b.x_max),
        y_max=max(box_a.y_max, box_b.y_max),
    )


def _box_iou(box_a: BoundingBox2D, box_b: BoundingBox2D) -> float:
    x_left = max(box_a.x_min, box_b.x_min)
    y_top = max(box_a.y_min, box_b.y_min)
    x_right = min(box_a.x_max, box_b.x_max)
    y_bottom = min(box_a.y_max, box_b.y_max)
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0, box_a.width) * max(0, box_a.height)
    area_b = max(0, box_b.width) * max(0, box_b.height)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _refine_points_for_association(
    selected_xyz: np.ndarray,
    selected_points_2d: np.ndarray,
    box: BoundingBox2D,
) -> tuple[np.ndarray, np.ndarray]:
    if selected_xyz.shape[0] < 6:
        return selected_xyz, selected_points_2d

    box_center = np.array([(box.x_min + box.x_max) / 2.0, (box.y_min + box.y_max) / 2.0], dtype=float)
    point_offsets = selected_points_2d - box_center.reshape(1, 2)
    point_distance = np.linalg.norm(point_offsets, axis=1)
    spatial_cutoff = np.percentile(point_distance, 65.0)
    depth_values = selected_xyz[:, 0]
    depth_median = float(np.median(depth_values))
    depth_mad = float(np.median(np.abs(depth_values - depth_median))) + 1e-6
    depth_mask = np.abs(depth_values - depth_median) <= 2.5 * depth_mad
    support_mask = (point_distance <= spatial_cutoff) & depth_mask
    if np.count_nonzero(support_mask) < 4:
        support_mask = point_distance <= spatial_cutoff
    refined_xyz = selected_xyz[support_mask]
    refined_points_2d = selected_points_2d[support_mask]
    if refined_xyz.size == 0:
        return selected_xyz, selected_points_2d
    return refined_xyz, refined_points_2d


def _download(url: str, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with urllib.request.urlopen(url) as response, tmp_path.open("wb") as handle:
        handle.write(response.read())
    tmp_path.replace(path)
