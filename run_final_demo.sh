#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${1:-$HOME/RJ/Datasets/KITTI/extracted/2011_09_26}"
FRAME_LIMIT="${2:-10}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lidar_fusion}"
set +e
conda activate "$CONDA_ENV_NAME" 2>/dev/null
activated="$?"
if [ "$activated" -ne 0 ]; then
  conda activate lidarfusion 2>/dev/null
  activated="$?"
fi
set -e
if [ "$activated" -ne 0 ]; then
  echo "Could not activate conda env '$CONDA_ENV_NAME' (or fallback 'lidarfusion')." >&2
  echo "Set CONDA_ENV_NAME to your env name, or activate manually before running." >&2
  exit 1
fi
export PYTHONNOUSERSITE=1

cd "$ROOT_DIR"
python -m src.main \
  --dataset-root "$DATASET_ROOT" \
  --evaluate-sequence \
  --frame-limit "$FRAME_LIMIT"
