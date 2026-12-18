#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SESSION_NAME="${TMUX_SESSION:-fabric_exp002_004}"
NO_TMUX="${NO_TMUX:-0}"

if [[ "${1:-}" != "--inner" && "$NO_TMUX" != "1" && -z "${TMUX:-}" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] tmux is not installed. Run with NO_TMUX=1 for foreground mode."
    exit 2
  fi
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "[INFO] tmux session '$SESSION_NAME' already exists. Attaching..."
    exec tmux attach -t "$SESSION_NAME"
  fi
  echo "[INFO] Starting tmux session: $SESSION_NAME"
  exec tmux new-session -s "$SESSION_NAME" "$SCRIPT_PATH" --inner
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x /root/fabric-env/bin/python ]]; then
    PYTHON_BIN="/root/fabric-env/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
if ! command -v yolo >/dev/null 2>&1; then
  echo "[ERROR] yolo executable not found in PATH: $(dirname "$PYTHON_BIN")"
  exit 2
fi

EXP001="experiments/exp001_tianchi_yolov12n_baseline_1280"
if [[ ! -f "$EXP001/.complete" ]]; then
  echo "[ERROR] exp001 is not marked complete: $EXP001/.complete"
  exit 2
fi

run_experiment() {
  local exp_id="$1"
  local exp_dir="experiments/$exp_id"

  if [[ ! -f "$exp_dir/config.yaml" ]]; then
    echo "[ERROR] Missing experiment config: $exp_dir/config.yaml"
    return 2
  fi
  if [[ -f "$exp_dir/.complete" ]]; then
    echo "[SKIP] Already complete: $exp_id"
    return 0
  fi
  if [[ -f "$exp_dir/.running" ]]; then
    echo "[ERROR] Active or stale run marker: $exp_dir/.running"
    return 2
  fi
  if [[ -e "$exp_dir/results.csv" || -e "$exp_dir/weights/best.pt" || -e "$exp_dir/weights/last.pt" || -e "$exp_dir/logs/train.log" ]]; then
    echo "[ERROR] Partial outputs found: $exp_id"
    echo "        Archive this experiment before starting:"
    echo "        bash scripts/archive_experiment.sh $exp_id"
    return 2
  fi

  echo ""
  echo "============================================================"
  echo "[START] $exp_id  $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"
  "$PYTHON_BIN" scripts/run_experiment.py "$exp_id"
  echo "[FINISH] $exp_id  $(date '+%Y-%m-%d %H:%M:%S')"
}

echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] Project: $ROOT"
echo "[INFO] Running environment and dataset checks..."
"$PYTHON_BIN" scripts/check_env.py
"$PYTHON_BIN" scripts/check_data.py

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
  echo "[CHECK] Preflight passed. No experiment was started."
  exit 0
fi

run_experiment "exp002_tianchi_yolov12n_aug_1280"
run_experiment "exp003_tianchi_yolov12n_1536_baseline"
run_experiment "exp004_tianchi_yolov12n_1536_aug"

echo ""
echo "============================================================"
echo "[COMPLETE] All follow-up experiments finished."
echo "============================================================"
