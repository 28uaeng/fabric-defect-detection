"""Train YOLOv12 with class-balanced positive BCE weights."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fabric_models.class_balanced_loss import (
    ClassBalancedBCEWithLogitsLoss,
    compute_class_weights,
    count_dataset_instances,
)
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss


CONFIG_ONLY_KEYS = {
    "type",
    "trainer_script",
    "classification_loss",
    "depends_on",
    "required_outputs",
}


class ClassBalancedDetectionLoss(v8DetectionLoss):
    """YOLO detection loss with class-balanced positive BCE terms."""

    def __init__(self, model, class_weights: torch.Tensor, tal_topk: int = 10):
        super().__init__(model, tal_topk=tal_topk)
        weights = torch.as_tensor(class_weights, dtype=torch.float32)
        if weights.ndim != 1 or weights.numel() != self.nc:
            raise ValueError(
                f"Expected {self.nc} class weights, got shape {tuple(weights.shape)}"
            )
        self.class_weights = weights.detach().to(self.device)
        self.bce = ClassBalancedBCEWithLogitsLoss(weights).to(self.device)


class ClassBalancedDetectionModel(DetectionModel):
    """Detection model whose criterion applies class-balanced positive BCE."""

    def init_criterion(self):
        class_weights = getattr(self, "class_weights", None)
        if class_weights is None:
            raise RuntimeError(
                "ClassBalancedDetectionModel requires a class_weights tensor"
            )
        if getattr(self, "end2end", False):
            raise NotImplementedError(
                "Class-balanced loss only supports standard YOLO detection heads."
            )
        return ClassBalancedDetectionLoss(self, class_weights)


class ClassBalancedDetectionTrainer(DetectionTrainer):
    """Managed trainer that attaches class weights before criterion creation."""

    def __init__(
        self,
        overrides: dict,
        exp_dir: Path,
        weight_settings: dict,
    ):
        self.class_balance_exp_dir = exp_dir
        self.weight_settings = weight_settings
        self.class_weight_cache = None
        super().__init__(overrides=overrides)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = ClassBalancedDetectionModel(
            cfg,
            nc=self.data["nc"],
            verbose=verbose and RANK == -1,
        )
        if weights:
            model.load(weights)
        return model

    def set_model_attributes(self):
        super().set_model_attributes()
        class_weights, _ = self.get_class_weights()
        self.model.class_weights = class_weights.to(self.device)

    def get_class_weights(self) -> tuple[torch.Tensor, dict]:
        if self.class_weight_cache is None:
            self.class_weight_cache = build_class_weights(
                exp_dir=self.class_balance_exp_dir,
                train_images=Path(self.data["train"]),
                num_classes=int(self.data["nc"]),
                class_names=self.data["names"],
                settings=self.weight_settings,
            )
        return self.class_weight_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO experiment with class-balanced classification BCE"
    )
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Compute and write class_weights.json without loading the model",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one synthetic forward/loss/backward pass on device 0",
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


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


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
            "task": "detect",
            "project": str(ROOT / "experiments"),
            "name": exp_id,
            "exist_ok": True,
        }
    )
    return overrides


def load_data_metadata(data_path: str) -> tuple[Path, int, dict]:
    path = Path(data_path).resolve()
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    train_images = resolve_path(path.parent, str(data["train"]))
    return train_images, int(data["nc"]), dict(data["names"])


def normalized_weight_settings(config: dict) -> dict:
    raw = dict(config.get("classification_loss") or {})
    method = raw.get("method", "inverse_frequency_sqrt")
    if method != "inverse_frequency_sqrt":
        raise ValueError(f"Unsupported classification loss method: {method}")
    if raw.get("apply_to", "positive_bce_term") != "positive_bce_term":
        raise ValueError("Class-balanced BCE must apply to positive_bce_term only.")
    return {
        "method": method,
        "apply_to": "positive_bce_term",
        "power": float(raw.get("power", 0.5)),
        "min_weight": float(raw.get("min_weight", 0.5)),
        "max_weight": float(raw.get("max_weight", 3.0)),
    }


def build_class_weights(
    exp_dir: Path,
    train_images: Path,
    num_classes: int,
    class_names: dict,
    settings: dict,
) -> tuple[torch.Tensor, dict]:
    labels_dir = train_images.parent / "labels"
    counts = count_dataset_instances(
        train_images,
        num_classes=num_classes,
        labels_dir=labels_dir,
    )
    weights = compute_class_weights(
        counts["class_counts"],
        power=settings["power"],
        min_weight=settings["min_weight"],
        max_weight=settings["max_weight"],
    )
    names = {int(key): str(value) for key, value in class_names.items()}
    raw_weights = weights["raw_weights"].tolist()
    clipped_weights = weights["weights"].tolist()
    report = {
        **settings,
        "formula": (
            "clip((total_boxes / (num_classes * class_boxes)) ** power, "
            "min_weight, max_weight)"
        ),
        "num_classes": num_classes,
        **{key: value for key, value in counts.items() if key != "class_counts"},
        "classes": [
            {
                "class_id": class_id,
                "name": names.get(class_id, str(class_id)),
                "boxes": counts["class_counts"][class_id],
                "raw_weight": raw_weights[class_id],
                "weight": clipped_weights[class_id],
            }
            for class_id in range(num_classes)
        ],
    }
    report_path = exp_dir / "class_weights.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[CLASS_WEIGHTS] images={report['images']}, "
        f"labeled={report['labeled_images']}, "
        f"background={report['background_images']}, "
        f"boxes={report['boxes']}, "
        f"range=[{min(clipped_weights):.3f}, {max(clipped_weights):.3f}], "
        f"report={report_path}"
    )
    return weights["weights"], report


def run_smoke_test(
    overrides: dict,
    exp_dir: Path,
    train_images: Path,
    num_classes: int,
    class_names: dict,
    settings: dict,
) -> None:
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.torch_utils import select_device

    class_weights, report = build_class_weights(
        exp_dir,
        train_images,
        num_classes,
        class_names,
        settings,
    )
    source_model, _ = attempt_load_one_weight(overrides["model"])
    cfg = getattr(source_model, "yaml", None)
    if not isinstance(cfg, dict):
        raise RuntimeError("Could not read model YAML from source checkpoint.")

    device = select_device(str(overrides.get("device", "0")))
    model = ClassBalancedDetectionModel(
        cfg,
        nc=num_classes,
        verbose=False,
    )
    model.load(source_model, verbose=False)
    model.args = get_cfg(overrides=overrides)
    model.class_weights = class_weights.to(device)
    model = model.to(device).train()

    image = torch.rand(1, 3, 256, 256, device=device)
    batch = {
        "img": image,
        "batch_idx": torch.tensor([0.0], device=device),
        "cls": torch.tensor([[0.0]], device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]], device=device),
    }
    loss, loss_items = model(batch)
    if not torch.isfinite(loss) or loss.item() <= 0:
        raise RuntimeError(f"Invalid smoke-test loss: {loss}")
    loss.backward()
    print(
        f"[OK] smoke loss={loss.item():.4f}, "
        f"items={loss_items.detach().cpu().tolist()}, "
        f"weight_range=[{min(item['weight'] for item in report['classes']):.3f}, "
        f"{max(item['weight'] for item in report['classes']):.3f}]"
    )


def main() -> int:
    args = parse_args()
    exp_dir = ROOT / "experiments" / args.experiment_id
    config = load_config(exp_dir)
    overrides = build_overrides(config, args.experiment_id)
    settings = normalized_weight_settings(config)
    train_images, num_classes, class_names = load_data_metadata(overrides["data"])

    if args.prepare_only:
        build_class_weights(
            exp_dir,
            train_images,
            num_classes,
            class_names,
            settings,
        )
        print("[OK] Class weights prepared.")
        return 0

    if args.smoke_test:
        run_smoke_test(
            overrides,
            exp_dir,
            train_images,
            num_classes,
            class_names,
            settings,
        )
        return 0

    trainer = ClassBalancedDetectionTrainer(
        overrides=overrides,
        exp_dir=exp_dir,
        weight_settings=settings,
    )
    print(
        "[LOSS] class-balanced positive BCE: "
        f"power={settings['power']}, "
        f"range=[{settings['min_weight']}, {settings['max_weight']}]"
    )
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
