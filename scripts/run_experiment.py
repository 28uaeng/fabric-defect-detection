"""Run one experiment from its immutable experiment directory."""
from __future__ import annotations

import argparse
import json
import os
import platform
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
    "optimizer",
    "lr0",
    "lrf",
    "cos_lr",
    "warmup_epochs",
    "warmup_momentum",
    "weight_decay",
    "momentum",
    "multi_scale",
    "freeze",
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
        trainer_script = config.get("trainer_script")
        if trainer_script:
            script_path = (ROOT / trainer_script).resolve()
            if not script_path.is_file():
                raise FileNotFoundError(f"Trainer script not found: {script_path}")
            return [sys.executable, str(script_path), exp_id]

        # The managed directory is created before Ultralytics starts. The runner
        # checks required outputs first, so reusing that exact directory is safe.
        effective = dict(config)
        effective["exist_ok"] = True
        if "data" in effective:
            data_path = Path(effective["data"])
            if not data_path.is_absolute():
                effective["data"] = str((ROOT / data_path).resolve())
        command = ["yolo", "detect", "train"]
        command += [f"{key}={effective[key]}" for key in YOLO_BASE_KEYS if key in effective]
        command += [
            f"{key}={bool(effective[key])}" for key in YOLO_BOOL_KEYS if key in effective
        ]
        command += [
            f"{key}={effective[key]}" for key in YOLO_EXTRA_KEYS if key in effective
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


def write_console(data: bytes) -> None:
    stream = getattr(sys.stdout, "buffer", None)
    if stream is not None:
        stream.write(data)
        stream.flush()
    else:
        sys.stdout.write(data.decode("utf-8", errors="replace"))
        sys.stdout.flush()


def stream_process_output(process: subprocess.Popen, log_path: Path) -> int:
    with log_path.open("wb") as log:
        if os.name != "nt":
            import select

            descriptor = process.stdout.fileno()
            while True:
                ready, _, _ = select.select([descriptor], [], [], 0.25)
                if ready:
                    data = os.read(descriptor, 8192)
                    if not data:
                        break
                    log.write(data)
                    log.flush()
                    write_console(data)
                elif process.poll() is not None:
                    break
        else:
            for data in process.stdout:
                log.write(data)
                log.flush()
                write_console(data)

    return process.wait()


def collect_environment_metadata() -> dict:
    git_commit = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout = getattr(result, "stdout", None)
        if result.returncode == 0 and stdout:
            git_commit = str(stdout).strip()
    except OSError:
        pass

    return {
        "git_commit": git_commit,
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{os.name}",
    }


def check_running_state(exp_dir: Path) -> None:
    running = exp_dir / ".running"
    if running.exists():
        raise RuntimeError(
            f"Stale or active run marker found: {running}. "
            "Inspect the experiment before starting it again."
        )
    stopped = exp_dir / ".stopped"
    if stopped.exists():
        raise RuntimeError(
            f"Experiment is marked stopped: {stopped}. "
            "Archive it before starting a replacement experiment."
        )
    complete = exp_dir / ".complete"
    if complete.exists():
        raise RuntimeError(
            f"Experiment is already marked complete: {complete}. "
            "Archive it before rerunning."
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

    try:
        check_running_state(exp_dir)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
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
    environment = collect_environment_metadata()
    write_marker(
        exp_dir,
        ".running",
        {
            "command": command,
            "started_at": datetime.now().astimezone().isoformat(),
            **environment,
        },
    )

    print(f"[RUN] {args.experiment_id}")
    print(f"[LOG] {log_path}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
        )
    except OSError as exc:
        (exp_dir / ".running").unlink(missing_ok=True)
        write_marker(
            exp_dir,
            ".failed",
            {"command": command, "exit_code": 127, "error": str(exc)},
        )
        print(f"[FAILED] Could not start training command: {exc}")
        return 127
    exit_code = stream_process_output(process, log_path)

    (exp_dir / ".running").unlink(missing_ok=True)
    if exit_code != 0:
        write_marker(exp_dir, ".failed", {"command": command, "exit_code": exit_code})
        print(f"[FAILED] Exit code {exit_code}")
        return exit_code

    print("[DONE] Training finished. Running validation...")
    validation = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_experiment.py"), exp_dir.name]
    )
    if validation.returncode != 0:
        write_marker(
            exp_dir,
            ".validation_failed",
            {"command": command, "exit_code": validation.returncode},
        )
        print(f"[INVALID] Validation failed with exit code {validation.returncode}")
        return validation.returncode

    if config.get("type", "yolo") == "yolo":
        print("[VALID] Outputs are complete. Running model evaluation...")
        evaluation = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "evaluate_experiment.py"),
                exp_dir.name,
            ]
        )
        if evaluation.returncode != 0:
            write_marker(
                exp_dir,
                ".evaluation_failed",
                {"command": command, "exit_code": evaluation.returncode},
            )
            print(
                f"[FAILED] Model evaluation failed with exit code "
                f"{evaluation.returncode}"
            )
            return evaluation.returncode

    write_marker(
        exp_dir,
        ".complete",
        {
            "command": command,
            "finished_at": datetime.now().astimezone().isoformat(),
            "validation": "passed",
            "evaluation": "passed" if config.get("type", "yolo") == "yolo" else "not-applicable",
            **environment,
        },
    )
    print("[COMPLETE] Experiment outputs passed validation and evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

