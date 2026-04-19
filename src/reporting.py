from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TARGET_LABELS = ("car", "pedestrian", "cyclist")


def filter_target_proposals(proposals, target_labels: tuple[str, ...] = TARGET_LABELS):
    allowed = {label.lower() for label in target_labels}
    return [proposal for proposal in proposals if getattr(proposal, "label", "").lower() in allowed]


def summarize_proposals(proposals) -> dict[str, dict[str, float | int]]:
    grouped = defaultdict(list)
    for proposal in proposals:
        grouped[getattr(proposal, "label", "unknown").lower()].append(proposal)

    summary: dict[str, dict[str, float | int]] = {}
    for label in sorted(grouped):
        items = grouped[label]
        distances = np.array([getattr(item, "median_distance_m", np.nan) for item in items], dtype=float)
        valid_distances = distances[np.isfinite(distances)]
        summary[label] = {
            "count": int(len(items)),
            "mean_distance_m": float(np.mean(valid_distances)) if valid_distances.size else float("nan"),
            "min_distance_m": float(np.min(valid_distances)) if valid_distances.size else float("nan"),
            "max_distance_m": float(np.max(valid_distances)) if valid_distances.size else float("nan"),
            "mean_points": float(np.mean([getattr(item, "point_count", 0) for item in items])) if items else 0.0,
        }
    return summary


def save_summary(summary: dict[str, dict[str, float | int]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return output_path


def build_distance_rows(proposals, frame_id: str, reference_point: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[dict[str, object]]:
    reference_xyz = np.asarray(reference_point, dtype=float)
    rows: list[dict[str, object]] = []
    for index, proposal in enumerate(proposals, start=1):
        centroid_xyz = np.asarray(getattr(proposal, "centroid_xyz", np.array([np.nan, np.nan, np.nan], dtype=float)), dtype=float)
        centroid_xyz = centroid_xyz.reshape(-1)[:3] if centroid_xyz.size else np.array([np.nan, np.nan, np.nan], dtype=float)
        if centroid_xyz.shape[0] < 3:
            centroid_xyz = np.pad(centroid_xyz, (0, 3 - centroid_xyz.shape[0]), constant_values=np.nan)
        distance_m = float(np.linalg.norm(centroid_xyz - reference_xyz)) if np.isfinite(centroid_xyz).all() else float("nan")
        box = getattr(proposal, "box_2d", None)
        confidence = getattr(proposal, "confidence", None)
        rows.append(
            {
                "frame_id": frame_id,
                "object_id": f"{frame_id}_{index:02d}",
                "label": getattr(proposal, "label", "unknown"),
                "confidence": float(confidence) if isinstance(confidence, (float, int)) else None,
                "distance_m": distance_m,
                "depth_m": float(getattr(proposal, "median_depth_m", float("nan"))),
                "point_count": int(getattr(proposal, "point_count", 0)),
                "centroid_x_m": float(centroid_xyz[0]),
                "centroid_y_m": float(centroid_xyz[1]),
                "centroid_z_m": float(centroid_xyz[2]),
                "bbox_x_min": int(getattr(box, "x_min", -1)),
                "bbox_y_min": int(getattr(box, "y_min", -1)),
                "bbox_x_max": int(getattr(box, "x_max", -1)),
                "bbox_y_max": int(getattr(box, "y_max", -1)),
                "reference_x_m": float(reference_xyz[0]),
                "reference_y_m": float(reference_xyz[1]),
                "reference_z_m": float(reference_xyz[2]),
            }
        )
    return rows


def save_distance_report(
    rows: list[dict[str, object]],
    output_path: Path,
    reference_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    title: str = "Object Distance Report",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": title,
        "reference_point_m": {
            "x": float(reference_point[0]),
            "y": float(reference_point[1]),
            "z": float(reference_point[2]),
        },
        "object_count": int(len(rows)),
        "objects": rows,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output_path


def save_table_csv(rows: list[dict[str, object]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output_path


def save_markdown_report(
    sequence_metrics: dict[str, dict[str, float | int]],
    output_path: Path,
    title: str = "KITTI Raw Fusion Report",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        "| Class | Predictions | Ground Truth | Precision | Recall | Mean IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in sorted(sequence_metrics):
        stats = sequence_metrics[label]
        mean_iou = stats.get("mean_iou", float("nan"))
        mean_iou_text = f"{float(mean_iou):.2f}" if np.isfinite(mean_iou) else "n/a"
        lines.append(
            "| "
            f"{label} | "
            f"{int(stats.get('predictions', 0))} | "
            f"{int(stats.get('ground_truth', 0))} | "
            f"{float(stats.get('precision', 0.0)):.2f} | "
            f"{float(stats.get('recall', 0.0)):.2f} | "
            f"{mean_iou_text} |"
        )
    lines.append("")
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return output_path


def save_metrics_figure(
    sequence_metrics: dict[str, dict[str, float | int]],
    output_path: Path,
    title: str = "KITTI Raw Sequence Metrics",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(sequence_metrics.keys())
    if not labels:
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No sequence metrics available", ha="center", va="center")
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path

    precision = [float(sequence_metrics[label].get("precision", 0.0)) for label in labels]
    recall = [float(sequence_metrics[label].get("recall", 0.0)) for label in labels]
    mean_iou = [float(sequence_metrics[label].get("mean_iou", float("nan"))) for label in labels]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.bar(x - width, precision, width, label="Precision", color="#2b8cbe")
    ax.bar(x, recall, width, label="Recall", color="#f03b20")
    ax.bar(x + width, [0.0 if np.isnan(v) else v for v in mean_iou], width, label="Mean IoU", color="#31a354")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
