"""Run one experiment from its immutable experiment directory."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"

YOLO_BASE_KEYS = (
    "model",
    "data",
    "epochs",
    "batch",
    "imgsz",
    "seed",
    "patience",
    "close_mosaic",
    "device",
    "workers",
)
YOLO_BOOL_KEYS = ("rect", "exist_ok")
YOLO_EXTRA_KEYS = {
    "mosaic",
    "mixup",
    "copy_paste",
    "auto_augment",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "erasing",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a managed experiment")
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    return parser.parse_args()


def load_config(exp_dir: Path) -> dict:
    import yaml

    config_path = exp_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment config: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def output_already_exists(config: dict, exp_dir: Path) -> str | None:
    for pattern in config.get("required_outputs", []):
        path = Path(pattern)
        if path.is_absolute():
            if path.exists():
                return pattern
            continue
        if any(exp_dir.glob(pattern)):
            return pattern
    return None


def check_dependencies(config: dict) -> None:
    for dep in config.get("depends_on", []):
        dep_dir = EXPERIMENTS_DIR / dep
        if not dep_dir.exists():
            raise RuntimeError(f"Dependency experiment not found: {dep}")
        if not (dep_dir / ".complete").exists():
            raise RuntimeError(
                f"Dependency experiment is not complete: {dep}. "
                "Run it and validate it first."
            )


def build_command(config: dict, exp_id: str) -> list[str]:
    exp_type = config.get("type", "yolo")
    if exp_type == "yolo":
        command = ["yolo", "detect", "train"]
        command += [f"{key}={config[key]}" for key in YOLO_BASE_KEYS if key in config]
        command += [
            f"{key}={bool(config[key])}" for key in YOLO_BOOL_KEYS if key in config
        ]
        command += [
            f"{key}={config[key]}" for key in YOLO_EXTRA_KEYS if key in config
        ]
        command += ["project=experiments", f"name={exp_id}"]
        return command

    if exp_type == "python":
        script = config.get("script")
        if not script:
            raise ValueError("Python experiments must define `script`.")
        return [sys.executable, str(ROOT / script), *map(str, config.get("args", []))]

    raise ValueError(f"Unsupported experiment type: {exp_type}")


def write_command_snapshot(command: list[str], exp_dir: Path) -> None:
    command_file = exp_dir / "command.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"',
        'cd "$ROOT"',
        " ".join(shlex.quote(part) for part in command),
        "",
    ]
    command_file.write_text("\n".join(lines), encoding="utf-8")


def write_marker(exp_dir: Path, name: str, payload: dict) -> None:
    marker = exp_dir / name
    marker.write_text(
        json.dumps(
            {
                "timestamp": datetime.now().astimezone().isoformat(),
                **payload,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    exp_dir = EXPERIMENTS_DIR / args.experiment_id
    if not exp_dir.exists():
        print(f"[ERROR] Experiment directory not found: {exp_dir}")
        return 2

    config = load_config(exp_dir)
    if output_already_exists(config, exp_dir):
        print("[ERROR] Required outputs already exist. Archive this experiment first.")
        print("       bash scripts/archive_experiment.sh " + args.experiment_id)
        return 2

    check_dependencies(config)

    log_dir = exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"
    if log_path.exists():
        print(f"[ERROR] Existing training log: {log_path}")
        print("       Archive this experiment before rerunning it.")
        return 2

    command = build_command(config, exp_dir.name)
    write_command_snapshot(command, exp_dir)
    write_marker(exp_dir, ".running", {"command": command})

    print(f"[RUN] {args.experiment_id}")
    print(f"[LOG] {log_path}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    exit_code = 0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        exit_code = process.wait()

    (exp_dir / ".running").unlink(missing_ok=True)
    if exit_code != 0:
        write_marker(exp_dir, ".failed", {"command": command, "exit_code": exit_code})
        print(f"[FAILED] Exit code {exit_code}")
        return exit_code

    write_marker(exp_dir, ".complete", {"command": command})
    print("[DONE] Training finished. Running validation...")
    validation = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_experiment.py"), exp_dir.name]
    )
    return validation.returncode


if __name__ == "__main__":
    raise SystemExit(main())

