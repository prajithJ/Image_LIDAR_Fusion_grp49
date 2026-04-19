from __future__ import annotations

import os
import base64
import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT_DIR / "outputs"
JOBS_DIR = OUTPUTS_DIR / "jobs"
SCENES_DIR = OUTPUTS_DIR / "scenes"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_DATASETS_DIR = Path(os.environ.get("DATASETS_DIR", str(ROOT_DIR / "datasets")))


@dataclass
class Job:
    job_id: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    status: str = "queued"  # queued|running|done|error
    command: list[str] = field(default_factory=list)
    cwd: str = str(ROOT_DIR)
    returncode: int | None = None
    duration_s: float | None = None
    log_path: str | None = None
    outputs: dict[str, str] = field(default_factory=dict)
    generated_files: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class Scene:
    scene_id: str
    source_dir: str
    scene_dir: str
    created_at: float
    frame_count: int
    representative_frame: str | None = None


app = FastAPI(title="LiDAR-Camera Fusion Web UI", version="0.1.0")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def _now() -> float:
    return time.time()


def _job_log_path(job_id: str) -> Path:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    return JOBS_DIR / f"{job_id}.log"


def _is_kitti_raw_root(path: Path) -> bool:
    return (path / "calib_cam_to_cam.txt").exists() and (path / "calib_velo_to_cam.txt").exists()


def _list_dataset_roots(base_dir: Path, limit: int = 50) -> list[str]:
    base_dir = base_dir.expanduser().resolve()
    if not base_dir.exists() or not base_dir.is_dir():
        return []

    roots: list[Path] = []
    if _is_kitti_raw_root(base_dir):
        roots.append(base_dir)
    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        if _is_kitti_raw_root(child):
            roots.append(child)
        if len(roots) >= limit:
            break
    return [str(path) for path in roots]


def _scan_outputs(*, since: float | None, q: str | None, limit: int = 500) -> list[dict[str, object]]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, object]] = []
    q_lower = (q or "").lower().strip()
    for path in sorted(OUTPUTS_DIR.rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_dir():
            continue
        if JOBS_DIR in path.parents:
            continue
        stat = path.stat()
        if since is not None and float(stat.st_mtime) < float(since):
            continue
        rel = path.relative_to(ROOT_DIR).as_posix()
        if q_lower and q_lower not in rel.lower():
            continue
        files.append(
            {
                "path": rel,
                "size_kb": int(stat.st_size // 1024),
                "mtime": float(stat.st_mtime),
            }
        )
        if len(files) >= limit:
            break
    return files


def _sanitize_scene_id(raw: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(raw).strip())
    parts = [part for part in text.split("-") if part]
    return "-".join(parts) or f"scene-{uuid.uuid4().hex[:8]}"


def _list_scenes(limit: int = 50) -> list[Scene]:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    scenes: list[Scene] = []
    for path in sorted(SCENES_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_dir():
            continue
        manifest_path = path / "scene_manifest.json"
        frame_count = 0
        representative_frame = None
        source_dir = str(path)
        created_at = float(path.stat().st_mtime)
        if manifest_path.exists():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                frame_count = int(payload.get("frame_count", 0))
                representative_frame = payload.get("representative_frame")
                source_dir = str(payload.get("source_dir", source_dir))
                created_at = float(payload.get("created_at", created_at))
            except Exception:
                pass
        else:
            frame_ids = {item.name.split("_", maxsplit=1)[0] for item in path.iterdir() if item.is_file() and "_" in item.name}
            frame_count = len([fid for fid in frame_ids if fid.isdigit()])
        scenes.append(
            Scene(
                scene_id=path.name,
                source_dir=source_dir,
                scene_dir=str(path),
                created_at=created_at,
                frame_count=frame_count,
                representative_frame=representative_frame,
            )
        )
        if len(scenes) >= limit:
            break
    return scenes


def _scan_scene_files(scene_dir: Path) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    for path in sorted(scene_dir.rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_dir():
            continue
        rel = path.relative_to(ROOT_DIR).as_posix()
        stat = path.stat()
        files.append({"path": rel, "size_kb": int(stat.st_size // 1024), "mtime": float(stat.st_mtime)})
    return files


def _build_scene_manifest(scene_id: str, scene_dir: Path, source_dir: Path) -> dict[str, object]:
    files = _scan_scene_files(scene_dir)
    frame_artifacts, _ = _group_frame_artifacts(files)
    representative_frame = frame_artifacts[0]["frame_id"] if frame_artifacts else None
    manifest = {
        "scene_id": scene_id,
        "source_dir": str(source_dir),
        "scene_dir": str(scene_dir),
        "created_at": _now(),
        "frame_count": len(frame_artifacts),
        "representative_frame": representative_frame,
    }
    (scene_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _import_scene(source_dir: Path, scene_id: str) -> Path:
    source_dir = source_dir.expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"source_dir does not exist: {source_dir}")

    scene_id = _sanitize_scene_id(scene_id)
    scene_dir = (SCENES_DIR / scene_id).resolve()
    scene_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(source_dir.iterdir()):
        if not src.is_file():
            continue
        if src.name == "scene_manifest.json":
            continue
        dst = scene_dir / src.name
        shutil.copy2(src, dst)

    _build_scene_manifest(scene_id, scene_dir, source_dir)
    return scene_dir


def _group_sequence_frames(files: list[dict[str, object]]) -> list[dict[str, object]]:
    frames: dict[str, dict[str, str]] = {}
    for item in files:
        rel = str(item.get("path", ""))
        name = Path(rel).name
        if not name.lower().endswith(".png"):
            continue
        parts = name.split("_", maxsplit=1)
        if len(parts) != 2:
            continue
        frame_id, rest = parts
        if not frame_id.isdigit():
            continue
        kind = rest[:-4]  # strip .png
        frames.setdefault(frame_id, {})[kind] = rel

    def _sort_key(fid: str) -> int:
        try:
            return int(fid)
        except Exception:
            return 0

    return [{"frame_id": fid, "images": images} for fid, images in sorted(frames.items(), key=lambda kv: _sort_key(kv[0]))]


def _group_frame_artifacts(files: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    frame_map: dict[str, dict[str, object]] = {}
    others: list[dict[str, object]] = []

    for item in files:
        rel = str(item.get("path", ""))
        name = Path(rel).name
        parts = name.split("_", maxsplit=1)
        if len(parts) != 2 or not parts[0].isdigit():
            others.append(item)
            continue
        frame_id, rest = parts
        kind = rest
        # Store artifact under frame_id and kind
        entry = frame_map.setdefault(frame_id, {"frame_id": frame_id, "artifacts": {}})
        artifacts = entry["artifacts"]
        if isinstance(artifacts, dict):
            artifacts[kind] = rel

    def _sort_key(fid: str) -> int:
        try:
            return int(fid)
        except Exception:
            return 0

    frames = [frame_map[fid] for fid in sorted(frame_map.keys(), key=_sort_key)]
    return frames, others


def _safe_outputs_path(rel_path: str) -> Path:
    rel = rel_path.lstrip("/").replace("\\", "/")
    path = (ROOT_DIR / rel).resolve()
    outputs_root = OUTPUTS_DIR.resolve()
    if path == outputs_root:
        return path
    if outputs_root not in path.parents:
        raise HTTPException(status_code=400, detail="path must be under outputs/")
    return path


def _extract_arg(command: list[str], flag: str) -> str | None:
    try:
        index = command.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def _normalize_sample_id(sample_id: str) -> str:
    raw = str(sample_id).strip()
    raw = raw.replace(".png", "").replace(".bin", "")
    if raw.isdigit():
        return raw.zfill(10)
    return raw


def _predict_outputs(sample_id: str, open3d: bool, sequence: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    if sequence:
        out["sequence_evaluation"] = f"outputs/sequence_evaluation.json"
        out["sequence_report_md"] = f"outputs/sequence_report.md"
        out["sequence_report_csv"] = f"outputs/sequence_report.csv"
        out["sequence_report_png"] = f"outputs/sequence_report.png"
        out["sequence_distances_csv"] = f"outputs/sequence_distances.csv"
        out["sequence_distances_json"] = f"outputs/sequence_distances.json"
        return out

    out["overlay"] = f"outputs/{sample_id}_overlay.png"
    out["fusion"] = f"outputs/{sample_id}_fusion.png"
    out["bev"] = f"outputs/{sample_id}_bev.png"
    out["playback"] = f"outputs/{sample_id}_playback.png"
    out["summary"] = f"outputs/{sample_id}_summary.json"
    out["distances_csv"] = f"outputs/{sample_id}_distances.csv"
    out["distances_json"] = f"outputs/{sample_id}_distances.json"
    out["evaluation"] = f"outputs/{sample_id}_evaluation.json"
    if open3d:
        out["open3d_points"] = f"outputs/{sample_id}_open3d_points.ply"
        out["open3d_boxes"] = f"outputs/{sample_id}_open3d_boxes.ply"
        out["open3d_scene"] = f"outputs/{sample_id}_open3d_scene.json"
        out["open3d_screenshot"] = f"outputs/{sample_id}_open3d.png"
    return out


def _build_command(
    dataset_root: str,
    sample_id: str,
    config_path: str,
    proposal_source: str,
    *,
    evaluate_sequence: bool,
    frame_limit: int | None,
    verbose: bool,
    hide_lidar_points: bool,
    no_min_points_filter: bool,
    open3d_export: bool,
    open3d_colorize_camera: bool,
    open3d_screenshot: bool,
    open3d_point_size: float | None,
    detector_imgsz: int | None,
) -> list[str]:
    cmd = [sys.executable, "-m", "src.main", "--dataset-root", dataset_root, "--config", config_path]
    if evaluate_sequence:
        cmd.append("--evaluate-sequence")
        if frame_limit is not None:
            cmd.extend(["--frame-limit", str(int(frame_limit))])
    else:
        cmd.extend(["--sample-id", sample_id])
    cmd.extend(["--proposal-source", proposal_source])
    if verbose:
        cmd.append("--verbose")
    if hide_lidar_points:
        cmd.append("--hide-lidar-points")
    if no_min_points_filter:
        cmd.append("--no-min-points-filter")
    if open3d_export:
        cmd.append("--open3d-export")
    if open3d_colorize_camera:
        cmd.append("--open3d-colorize-camera")
    if open3d_screenshot:
        cmd.append("--open3d-screenshot")
    if open3d_point_size is not None:
        cmd.extend(["--open3d-point-size", str(float(open3d_point_size))])
    if detector_imgsz is not None:
        cmd.extend(["--detector-imgsz", str(int(detector_imgsz))])
    return cmd


def _run_job(job: Job) -> None:
    start = time.perf_counter()
    log_path = _job_log_path(job.job_id)
    started_at = _now()
    with JOBS_LOCK:
        job.status = "running"
        job.log_path = str(log_path)
        job.started_at = float(started_at)

    env = os.environ.copy()
    env.setdefault("PYTHONNOUSERSITE", "1")
    env.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("Command:\n")
        handle.write(" ".join(job.command) + "\n\n")
        handle.flush()
        proc = subprocess.Popen(
            job.command,
            cwd=job.cwd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        returncode = proc.wait()

    duration = time.perf_counter() - start
    finished_at = _now()
    generated = _scan_outputs(since=started_at - 1.0, q=None, limit=2000)
    with JOBS_LOCK:
        job.returncode = int(returncode)
        job.duration_s = float(duration)
        job.finished_at = float(finished_at)
        job.generated_files = [str(item["path"]) for item in generated]
        if returncode == 0:
            job.status = "done"
        else:
            job.status = "error"
            job.error = f"Process exited with code {returncode}"


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> Any:
    datasets_dir = request.query_params.get("datasets_dir")
    base_dir = Path(datasets_dir).expanduser() if datasets_dir else DEFAULT_DATASETS_DIR
    dataset_roots = _list_dataset_roots(base_dir)
    preferred = (ROOT_DIR / "datasets" / "2011_09_26").resolve()
    default_dataset_root = str(preferred) if preferred.exists() else (dataset_roots[0] if dataset_roots else str(preferred))
    with JOBS_LOCK:
        jobs = sorted(JOBS.values(), key=lambda j: j.created_at, reverse=True)[:20]
    scenes = _list_scenes(limit=20)
    latest_scene = scenes[0] if scenes else None
    default_scene_source = ROOT_DIR / "outputs_v2"
    for candidate in (
        Path("/tmp/pointpillars_drive0009_seq50"),
        ROOT_DIR / "outputs_v2",
    ):
        if candidate.exists():
            default_scene_source = candidate
            break
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "jobs": jobs,
            "datasets_dir": str(base_dir),
            "dataset_roots": dataset_roots,
            "default_dataset_root": default_dataset_root,
            "default_sample_id": "0000000008",
            "scenes": scenes,
            "latest_scene": latest_scene,
            "default_scene_source": str(default_scene_source),
        },
    )


@app.get("/browse", response_class=HTMLResponse)
def browse_outputs(request: Request) -> Any:
    q = request.query_params.get("q")
    since_raw = request.query_params.get("since")
    since = float(since_raw) if since_raw else None
    files = _scan_outputs(since=since, q=q, limit=500)
    return templates.TemplateResponse(request, "browse.html", {"request": request, "files": files})


@app.post("/run")
def run_job(
    dataset_root: str = Form(...),
    sample_id: str = Form("0000000008"),
    config_path: str = Form("configs/default.yaml"),
    proposal_source: str = Form("auto"),
    evaluate_sequence: bool = Form(False),
    frame_limit: int | None = Form(None),
    verbose: bool = Form(False),
    hide_lidar_points: bool = Form(False),
    no_min_points_filter: bool = Form(False),
    open3d_export: bool = Form(False),
    open3d_colorize_camera: bool = Form(False),
    open3d_screenshot: bool = Form(False),
    open3d_point_size: float | None = Form(None),
    detector_imgsz: int | None = Form(None),
) -> Any:
    dataset_path = Path(os.path.expanduser(dataset_root)).resolve()
    if not dataset_path.exists():
        raise HTTPException(status_code=400, detail=f"dataset_root does not exist: {dataset_path}")

    cfg_path = (ROOT_DIR / config_path).resolve() if not Path(config_path).is_absolute() else Path(config_path).resolve()
    if not cfg_path.exists():
        raise HTTPException(status_code=400, detail=f"config does not exist: {cfg_path}")

    job_id = uuid.uuid4().hex[:10]
    normalized_sample_id = _normalize_sample_id(sample_id)
    cmd = _build_command(
        dataset_root=str(dataset_path),
        sample_id=str(normalized_sample_id),
        config_path=str(cfg_path),
        proposal_source=str(proposal_source),
        evaluate_sequence=bool(evaluate_sequence),
        frame_limit=frame_limit,
        verbose=bool(verbose),
        hide_lidar_points=bool(hide_lidar_points),
        no_min_points_filter=bool(no_min_points_filter),
        open3d_export=bool(open3d_export),
        open3d_colorize_camera=bool(open3d_colorize_camera),
        open3d_screenshot=bool(open3d_screenshot),
        open3d_point_size=open3d_point_size,
        detector_imgsz=detector_imgsz,
    )

    job = Job(job_id=job_id, created_at=_now(), command=cmd, cwd=str(ROOT_DIR))
    job.outputs = _predict_outputs(str(normalized_sample_id), open3d=bool(open3d_export), sequence=bool(evaluate_sequence))
    with JOBS_LOCK:
        JOBS[job_id] = job

    thread = threading.Thread(target=_run_job, args=(job,), daemon=True)
    thread.start()
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.post("/scenes/import")
def import_scene(
    scene_id: str = Form(...),
    source_dir: str = Form(...),
) -> Any:
    scene_dir = _import_scene(Path(source_dir), scene_id)
    return RedirectResponse(url=f"/scenes/{scene_dir.name}", status_code=303)


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(job_id: str, request: Request) -> Any:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    generated: list[dict[str, object]] = []
    if job.started_at is not None:
        generated = _scan_outputs(since=float(job.started_at) - 1.0, q=None, limit=1000)

    images = [item["path"] for item in generated if str(item["path"]).lower().endswith((".png", ".jpg", ".jpeg"))]
    previews = images[:12]
    sequence_frames = _group_sequence_frames(generated)
    sample_id = _extract_arg(job.command, "--sample-id")
    frame_artifacts, other_files = _group_frame_artifacts(generated)

    key_images: dict[str, str] = {}
    open3d_ply: str | None = None
    if sample_id:
        expected = {
            "playback": f"outputs/{sample_id}_playback.png",
            "fusion": f"outputs/{sample_id}_fusion.png",
            "overlay": f"outputs/{sample_id}_overlay.png",
            "bev": f"outputs/{sample_id}_bev.png",
            "open3d": f"outputs/{sample_id}_open3d.png",
        }
        present = {str(item["path"]) for item in generated}
        for name, path in expected.items():
            if path in present:
                key_images[name] = path
        ply_path = f"outputs/{sample_id}_open3d_points.ply"
        if ply_path in present:
            open3d_ply = ply_path
    if open3d_ply is None:
        for item in generated:
            path = str(item.get("path", ""))
            if path.endswith("_open3d_points.ply"):
                open3d_ply = path
                break

    log_tail = ""
    if job.log_path and Path(job.log_path).exists():
        try:
            log_text = Path(job.log_path).read_text(encoding="utf-8", errors="replace")
            log_tail = "\n".join(log_text.splitlines()[-200:])
        except Exception:
            log_tail = ""

    return templates.TemplateResponse(
        request,
        "job.html",
        {
            "request": request,
            "job": job,
            "log_tail": log_tail,
            "outputs_dir": str(OUTPUTS_DIR),
            "generated": generated,
            "other_files": other_files,
            "preview_images": previews,
            "sequence_frames": sequence_frames,
            "sequence_frames_json": json.dumps(sequence_frames),
            "frame_artifacts": frame_artifacts,
            "frame_artifacts_json": json.dumps(frame_artifacts),
            "sample_id": sample_id,
            "key_images": key_images,
            "open3d_ply": open3d_ply,
        },
    )


@app.get("/scenes/{scene_id}", response_class=HTMLResponse)
def scene_page(scene_id: str, request: Request) -> Any:
    scene_dir = (SCENES_DIR / scene_id).resolve()
    if not scene_dir.exists() or not scene_dir.is_dir():
        raise HTTPException(status_code=404, detail="scene not found")

    files = _scan_scene_files(scene_dir)
    frame_artifacts, other_files = _group_frame_artifacts(files)
    manifest_path = scene_dir / "scene_manifest.json"
    manifest: dict[str, object] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    representative_frame = str(manifest.get("representative_frame", "")) or (frame_artifacts[0]["frame_id"] if frame_artifacts else None)
    key_images: dict[str, str] = {}
    open3d_ply: str | None = None
    if representative_frame:
        prefix = f"outputs/scenes/{scene_id}/{representative_frame}_"
        candidates = {
            "playback": prefix + "playback.png",
            "fusion": prefix + "fusion.png",
            "overlay": prefix + "overlay.png",
            "bev": prefix + "bev.png",
            "open3d": prefix + "open3d.png",
        }
        present = {str(item["path"]) for item in files}
        for name, path in candidates.items():
            if path in present:
                key_images[name] = path
        ply_path = prefix + "open3d_points.ply"
        if ply_path in present:
            open3d_ply = ply_path

    return templates.TemplateResponse(
        request,
        "scene.html",
        {
            "request": request,
            "scene_id": scene_id,
            "manifest": manifest,
            "generated": files,
            "other_files": other_files,
            "frame_artifacts": frame_artifacts,
            "frame_artifacts_json": json.dumps(frame_artifacts),
            "key_images": key_images,
            "open3d_ply": open3d_ply,
        },
    )


@app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
def job_log(job_id: str) -> Any:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or not job.log_path:
        raise HTTPException(status_code=404, detail="log not found")
    path = Path(job.log_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="log not found")
    return path.read_text(encoding="utf-8", errors="replace")


@app.get("/api/jobs/{job_id}")
def job_api(job_id: str) -> Any:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {
        "job_id": job.job_id,
        "created_at": job.created_at,
        "status": job.status,
        "command": job.command,
        "cwd": job.cwd,
        "returncode": job.returncode,
        "duration_s": job.duration_s,
        "log_path": job.log_path,
        "outputs": job.outputs,
        "error": job.error,
    }


@app.get("/view/pointcloud", response_class=HTMLResponse)
def view_pointcloud(request: Request, path: str) -> Any:
    ply_path = _safe_outputs_path(path)
    if not ply_path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    if ply_path.suffix.lower() != ".ply":
        raise HTTPException(status_code=400, detail="only .ply is supported")
    rel = ply_path.relative_to(ROOT_DIR).as_posix()
    boxes_rel = None
    if rel.endswith("_open3d_points.ply"):
        candidate = rel.replace("_open3d_points.ply", "_open3d_boxes.ply")
        if (ROOT_DIR / candidate).exists():
            boxes_rel = candidate
    return templates.TemplateResponse(
        request,
        "pointcloud.html",
        {"request": request, "ply_path": rel, "boxes_path": boxes_rel},
    )


@app.get("/api/pointcloud")
def api_pointcloud(path: str, max_points: int = 60000) -> Any:
    ply_path = _safe_outputs_path(path)
    if not ply_path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    if ply_path.suffix.lower() != ".ply":
        raise HTTPException(status_code=400, detail="only .ply is supported")

    max_points = max(1000, min(int(max_points), 300000))
    try:
        import open3d as o3d  # type: ignore
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Open3D not available: {exc}") from exc

    pcd = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(pcd.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise HTTPException(status_code=500, detail="invalid point cloud")

    colors = None
    if pcd.has_colors():
        colors_arr = np.asarray(pcd.colors, dtype=np.float32)
        if colors_arr.shape == points.shape:
            colors = colors_arr

    n = int(points.shape[0])
    if n > max_points:
        step = max(1, n // max_points)
        points = points[::step]
        if colors is not None:
            colors = colors[::step]

    points_b64 = base64.b64encode(points.astype(np.float32, copy=False).tobytes(order="C")).decode("ascii")
    payload: dict[str, object] = {"count": int(points.shape[0]), "points_b64": points_b64}
    if colors is not None:
        colors_u8 = np.clip(colors * 255.0, 0.0, 255.0).astype(np.uint8)
        payload["colors_b64"] = base64.b64encode(colors_u8.tobytes(order="C")).decode("ascii")
    return payload


@app.get("/api/lineset")
def api_lineset(path: str, max_lines: int = 20000) -> Any:
    ls_path = _safe_outputs_path(path)
    if not ls_path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    if ls_path.suffix.lower() != ".ply":
        raise HTTPException(status_code=400, detail="only .ply is supported")

    max_lines = max(100, min(int(max_lines), 200000))
    try:
        import open3d as o3d  # type: ignore
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Open3D not available: {exc}") from exc

    line_set = o3d.io.read_line_set(str(ls_path))
    points = np.asarray(line_set.points, dtype=np.float32)
    lines = np.asarray(line_set.lines, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3 or lines.ndim != 2 or lines.shape[1] != 2:
        raise HTTPException(status_code=500, detail="invalid line set")

    colors = None
    if hasattr(line_set, "colors") and len(line_set.colors) == len(lines):
        colors_arr = np.asarray(line_set.colors, dtype=np.float32)
        if colors_arr.ndim == 2 and colors_arr.shape[1] == 3:
            colors = colors_arr

    n_lines = int(lines.shape[0])
    if n_lines > max_lines:
        step = max(1, n_lines // max_lines)
        lines = lines[::step]
        if colors is not None:
            colors = colors[::step]
        n_lines = int(lines.shape[0])

    # Expand to per-vertex arrays (2 vertices per line) for simpler WebGL rendering
    a = points[lines[:, 0]]
    b = points[lines[:, 1]]
    segments = np.empty((n_lines * 2, 3), dtype=np.float32)
    segments[0::2] = a
    segments[1::2] = b

    payload: dict[str, object] = {
        "line_count": int(n_lines),
        "segments_b64": base64.b64encode(segments.tobytes(order="C")).decode("ascii"),
    }

    if colors is not None:
        colors_u8 = np.clip(colors * 255.0, 0.0, 255.0).astype(np.uint8)
        colors2 = np.empty((n_lines * 2, 3), dtype=np.uint8)
        colors2[0::2] = colors_u8
        colors2[1::2] = colors_u8
        payload["colors_b64"] = base64.b64encode(colors2.tobytes(order="C")).decode("ascii")
    return payload


# Serve outputs (images, csv/json, Open3D assets, logs)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
