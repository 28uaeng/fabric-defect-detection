#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: bash scripts/archive_experiment.sh <experiment_id>"
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXP_DIR="$ROOT/experiments/$1"
ARCHIVE_DIR="$ROOT/experiments/archive"

if [ ! -d "$EXP_DIR" ]; then
  echo "Experiment not found: $EXP_DIR"
  exit 2
fi

if [ -f "$EXP_DIR/.running" ]; then
  echo "Experiment is running. Wait for it to finish before archiving."
  exit 2
fi

mkdir -p "$ARCHIVE_DIR"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
TARGET="$ARCHIVE_DIR/${1}-${TIMESTAMP}"

mv "$EXP_DIR" "$TARGET"
echo "Archived: $TARGET"

