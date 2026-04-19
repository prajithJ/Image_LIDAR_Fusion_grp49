from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from src.models import BoundingBox2D


def box_iou(box_a: BoundingBox2D, box_b: BoundingBox2D) -> float:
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


def evaluate_proposals_against_ground_truth(
    proposals,
    ground_truth,
    iou_threshold: float = 0.5,
) -> dict[str, dict[str, float | int]]:
    grouped_predictions = defaultdict(list)
    grouped_truth = defaultdict(list)

    for proposal in proposals:
        grouped_predictions[getattr(proposal, "label", "unknown").lower()].append(proposal)
    for truth in ground_truth:
        grouped_truth[getattr(truth, "label", "unknown").lower()].append(truth)

    labels = sorted(set(grouped_predictions) | set(grouped_truth))
    metrics: dict[str, dict[str, float | int]] = {}

    for label in labels:
        preds = sorted(grouped_predictions.get(label, []), key=lambda item: getattr(item, "confidence", 1.0), reverse=True)
        truths = grouped_truth.get(label, [])
        matched_truth: set[int] = set()
        true_positive = 0
        ious: list[float] = []

        for pred in preds:
            best_truth = None
            best_iou = 0.0
            for truth_index, truth in enumerate(truths):
                if truth_index in matched_truth:
                    continue
                iou = box_iou(pred.box_2d, truth.box_2d)
                if iou > best_iou:
                    best_iou = iou
                    best_truth = truth_index
            if best_truth is not None and best_iou >= iou_threshold:
                matched_truth.add(best_truth)
                true_positive += 1
                ious.append(best_iou)

        false_positive = len(preds) - true_positive
        false_negative = len(truths) - true_positive
        precision = true_positive / max(len(preds), 1)
        recall = true_positive / max(len(truths), 1)
        metrics[label] = {
            "predictions": int(len(preds)),
            "ground_truth": int(len(truths)),
            "true_positive": int(true_positive),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "precision": float(precision),
            "recall": float(recall),
            "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        }

    return metrics


def save_evaluation(metrics: dict[str, dict[str, float | int]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    return output_path


def aggregate_sequence_metrics(frame_metrics: list[dict[str, dict[str, float | int]]]) -> dict[str, dict[str, float | int]]:
    aggregated: dict[str, dict[str, float | int]] = {}
    labels = sorted({label for frame in frame_metrics for label in frame})

    for label in labels:
        totals = {
            "predictions": 0,
            "ground_truth": 0,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
        }
        ious: list[float] = []
        for frame in frame_metrics:
            if label not in frame:
                continue
            stats = frame[label]
            for key in totals:
                totals[key] += int(stats.get(key, 0))
            mean_iou = stats.get("mean_iou", float("nan"))
            if np.isfinite(mean_iou):
                ious.append(float(mean_iou))
        precision = totals["true_positive"] / max(totals["predictions"], 1)
        recall = totals["true_positive"] / max(totals["ground_truth"], 1)
        aggregated[label] = {
            **totals,
            "precision": float(precision),
            "recall": float(recall),
            "mean_iou": float(np.mean(ious)) if ious else float("nan"),
            "frame_count": int(len(frame_metrics)),
        }
    return aggregated


def save_sequence_evaluation(metrics: dict[str, dict[str, float | int]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    return output_path
