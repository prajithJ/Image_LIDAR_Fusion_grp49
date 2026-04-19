from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _sanitize_scene_id(raw: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(raw).strip())
    parts = [part for part in text.split("-") if part]
    return "-".join(parts) or "scene"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a precomputed scene folder into outputs/scenes/")
    parser.add_argument("--source-dir", type=Path, required=True, help="Folder containing frame outputs such as 0000000008_playback.png")
    parser.add_argument("--scene-id", required=True, help="Scene identifier for outputs/scenes/<scene-id>")
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parents[1], help="Project root")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    source_dir = args.source_dir.expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise SystemExit(f"source directory does not exist: {source_dir}")

    scene_id = _sanitize_scene_id(args.scene_id)
    scene_dir = (root_dir / "outputs" / "scenes" / scene_id).resolve()
    scene_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(source_dir.iterdir()):
        if src.is_file() and src.name != "scene_manifest.json":
            shutil.copy2(src, scene_dir / src.name)

    frame_ids = sorted({p.name.split("_", maxsplit=1)[0] for p in scene_dir.iterdir() if p.is_file() and "_" in p.name})
    representative_frame = next((fid for fid in frame_ids if fid.isdigit()), None)
    manifest = {
        "scene_id": scene_id,
        "source_dir": str(source_dir),
        "scene_dir": str(scene_dir),
        "frame_count": len([fid for fid in frame_ids if fid.isdigit()]),
        "representative_frame": representative_frame,
    }
    (scene_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Imported scene: {scene_id}")
    print(f"Scene directory: {scene_dir}")
    print(f"Frame count: {manifest['frame_count']}")


if __name__ == "__main__":
    main()
