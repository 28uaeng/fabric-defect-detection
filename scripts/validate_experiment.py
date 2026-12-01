"""Validate required outputs and basic metrics for one experiment."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a managed experiment")
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    return parser.parse_args()


def read_best_metrics(exp_dir: Path) -> dict | None:
    csv_path = exp_dir / "results.csv"
    if not csv_path.exists():
        return None

    rows = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)

    if not rows:
        return None

    def find_column(names: list[str], token: str) -> str | None:
        for name in names:
            if token in name:
                return name
        return None

    names = list(rows[0].keys())
    map_column = find_column(names, "mAP50(B)")
    map_column = map_column or find_column(names, "mAP50")
    map95_column = find_column(names, "mAP50-95")
    recall_column = find_column(names, "recall")

    if not map_column:
        return {"rows": len(rows)}

    best_row = max(
        rows,
        key=lambda row: float(row.get(map_column, 0) or 0),
    )
    return {
        "rows": len(rows),
        "epoch": best_row.get("epoch"),
        "mAP50": best_row.get(map_column),
        "mAP50-95": best_row.get(map95_column) if map95_column else None,
        "recall": best_row.get(recall_column) if recall_column else None,
    }


def validate(exp_id: str) -> tuple[int, list[str]]:
    import yaml

    exp_dir = EXPERIMENTS_DIR / exp_id
    errors: list[str] = []
    if not exp_dir.exists():
        return 2, [f"Experiment directory not found: {exp_dir}"]

    checks = {
        "config.yaml": "Configuration file",
        "command.sh": "Command snapshot",
        "logs/train.log": "Training log",
        ".complete": "Completion marker",
    }
    for relative, label in checks.items():
        path = exp_dir / relative
        if not path.exists() or (path.is_file() and path.stat().st_size == 0):
            errors.append(f"Missing or empty {label}: {path}")

    config_path = exp_dir / "config.yaml"
    config = {}
    if config_path.exists():
        with config_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)

    for pattern in config.get("required_outputs", []):
        path = Path(pattern)
        if path.is_absolute():
            found = path.exists()
        else:
            found = any(exp_dir.glob(pattern))
        if not found:
            errors.append(f"Missing required output: {pattern}")

    metrics = read_best_metrics(exp_dir)
    report_lines = [
        f"Experiment: {exp_id}",
        f"Config: {config_path}",
    ]
    if metrics:
        report_lines += [
            f"CSV rows: {metrics.get('rows')}",
            f"Best epoch: {metrics.get('epoch')}",
            f"Best mAP50: {metrics.get('mAP50')}",
            f"Best mAP50-95: {metrics.get('mAP50-95')}",
            f"Recall at best mAP50: {metrics.get('recall')}",
        ]
    report_lines.append("VALID" if not errors else "INVALID")
    (exp_dir / "validation_report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return (1 if errors else 0), errors


def main() -> int:
    args = parse_args()
    code, errors = validate(args.experiment_id)
    for error in errors:
        print(f"[FAIL] {error}")
    if code == 0:
        print("[PASS] Experiment outputs are complete.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

