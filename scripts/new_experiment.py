"""Create a new experiment directory from the managed template."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
TEMPLATE_DIR = EXPERIMENTS_DIR / "_template"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a new managed experiment")
    parser.add_argument("experiment_id")
    parser.add_argument("--name", help="Human-readable experiment name")
    parser.add_argument("--purpose", default="待填写", help="Experiment purpose")
    parser.add_argument(
        "--base-config",
        type=Path,
        help="Copy config.yaml from an existing experiment instead of the template",
    )
    return parser.parse_args()


def render(path: Path, values: dict) -> str:
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def main() -> int:
    args = parse_args()
    exp_dir = EXPERIMENTS_DIR / args.experiment_id
    if exp_dir.exists():
        print(f"[ERROR] Experiment already exists: {exp_dir}")
        return 2

    name = args.name or args.experiment_id
    exp_dir.mkdir(parents=True)
    for subdir in ("logs", "results", "weights"):
        (exp_dir / subdir).mkdir()
        (exp_dir / subdir / ".gitkeep").touch()

    config_source = args.base_config or TEMPLATE_DIR / "config.yaml"
    if not config_source.exists():
        print(f"[ERROR] Config source not found: {config_source}")
        return 2

    shutil.copy2(config_source, exp_dir / "config.yaml")
    if config_source == TEMPLATE_DIR / "config.yaml":
        config_path = exp_dir / "config.yaml"
        config_path.write_text(
            render(config_path, {"NAME": name}),
            encoding="utf-8",
        )

    readme_path = exp_dir / "README.md"
    readme_path.write_text(
        render(
            TEMPLATE_DIR / "README.md",
            {
                "EXP_ID": args.experiment_id,
                "NAME": name,
                "PURPOSE": args.purpose,
            },
        ),
        encoding="utf-8",
    )

    print(f"[OK] Created {exp_dir}")
    print("Next steps:")
    print("  1. Review config.yaml")
    print("  2. Add the experiment to experiments/manifest.yaml")
    print(f"  3. python scripts/run_experiment.py {args.experiment_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

