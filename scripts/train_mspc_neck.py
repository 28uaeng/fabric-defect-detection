"""Run a managed YOLO experiment with MSPC blocks in the neck."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fabric_models.blocks import replace_neck_convs


CONFIG_ONLY_KEYS = {
    "type",
    "trainer_script",
    "mspc_layers",
    "depends_on",
    "required_outputs",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a managed MSPC-neck experiment")
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Build the modified model and verify initialization equivalence only",
    )
    return parser.parse_args()


def load_config(exp_dir: Path) -> dict:
    with (exp_dir / "config.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_from_root(value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def build_overrides(config: dict, exp_id: str) -> dict:
    overrides = {
        key: value
        for key, value in config.items()
        if key not in CONFIG_ONLY_KEYS
    }
    for path_key in ("data", "model"):
        if path_key in overrides:
            overrides[path_key] = resolve_from_root(overrides[path_key])
    overrides.update(
        {
            "project": str(ROOT / "experiments"),
            "name": exp_id,
            "exist_ok": True,
        }
    )
    return overrides


def max_abs_difference(left, right) -> float:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return float((left - right).abs().max().item())
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return max(max_abs_difference(a, b) for a, b in zip(left, right))
    raise TypeError(f"Unsupported output types: {type(left)} and {type(right)}")


def load_reference_model(checkpoint: str):
    from ultralytics.nn.tasks import attempt_load_one_weight

    model, _ = attempt_load_one_weight(checkpoint, device="cpu")
    model = model.float().eval()
    # ModelEMA parameters are frozen in checkpoints. Re-enable them here so the
    # trainer behaves like the standard new-model-from-state-dict path.
    model.requires_grad_(True)
    return model


def write_architecture_report(
    exp_dir: Path,
    checkpoint: str,
    layers: list[int],
    reports: list[dict],
    parameter_count: int,
    initialization_max_abs_diff: float,
) -> None:
    checkpoint_path = Path(checkpoint).resolve()
    try:
        checkpoint_display = str(checkpoint_path.relative_to(ROOT.resolve()))
    except ValueError:
        checkpoint_display = str(checkpoint_path)
    payload = {
        "architecture": "yolov12n_mspc_neck",
        "source_checkpoint": checkpoint_display.replace("\\", "/"),
        "replaced_layers": layers,
        "branches": ["3x3", "1x3", "3x1"],
        "initialization": "3x3 weights copied; 1x3 and 3x1 branches zero-initialized",
        "initialization_max_abs_diff": initialization_max_abs_diff,
        "total_parameters": parameter_count,
        "layers": reports,
    }
    path = exp_dir / "model_architecture.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    exp_dir = ROOT / "experiments" / args.experiment_id
    config = load_config(exp_dir)
    layers = [int(layer) for layer in config.get("mspc_layers", [15, 18])]
    overrides = build_overrides(config, args.experiment_id)
    checkpoint = overrides["model"]

    reference = load_reference_model(checkpoint)
    modified = copy.deepcopy(reference)
    reports = replace_neck_convs(modified, layer_indices=layers)

    sample = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        reference_output = reference(sample)
        modified_output = modified(sample)
    initialization_diff = max_abs_difference(reference_output, modified_output)
    if initialization_diff > 1e-5:
        raise RuntimeError(
            f"MSPC initialization changed model output by {initialization_diff:.3e}"
        )

    parameter_count = sum(parameter.numel() for parameter in modified.parameters())
    write_architecture_report(
        exp_dir,
        checkpoint,
        layers,
        reports,
        parameter_count,
        initialization_diff,
    )
    print(
        f"[OK] MSPC layers={layers}, params={parameter_count:,}, "
        f"max_init_diff={initialization_diff:.3e}"
    )
    if args.smoke_test:
        return 0

    from ultralytics.models.yolo.detect import DetectionTrainer

    trainer = DetectionTrainer(overrides=overrides)
    trainer.model = modified
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
