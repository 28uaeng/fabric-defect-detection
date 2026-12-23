"""Train a YOLO detector with deterministic rare-class image oversampling."""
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

from fabric_data.repeat_sampler import RepeatedIndicesSampler, build_repeat_plan


CONFIG_ONLY_KEYS = {
    "type",
    "trainer_script",
    "balance_target_images",
    "max_repeat",
    "depends_on",
    "required_outputs",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a class-balanced YOLO experiment")
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build the dataset sampler and write sampling_report.json without training",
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
            "task": "detect",
            "project": str(ROOT / "experiments"),
            "name": exp_id,
            "exist_ok": True,
        }
    )
    return overrides


def write_sampling_report(exp_dir: Path, report: dict) -> None:
    path = exp_dir / "sampling_report.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def prepare_sampler_report(exp_dir: Path, config: dict, overrides: dict) -> dict:
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(overrides=overrides)
    data = check_det_dataset(cfg.data)
    dataset = build_yolo_dataset(
        cfg,
        data["train"],
        cfg.batch,
        data,
        mode="train",
        rect=False,
        stride=32,
    )
    _, report = build_repeat_plan(
        dataset.labels,
        num_classes=int(data["nc"]),
        target_images=int(config["balance_target_images"]),
        max_repeat=int(config["max_repeat"]),
    )
    report["sampler_seed"] = int(cfg.seed)
    write_sampling_report(exp_dir, report)
    return report


def main() -> int:
    args = parse_args()
    exp_dir = ROOT / "experiments" / args.experiment_id
    config = load_config(exp_dir)
    overrides = build_overrides(config, args.experiment_id)
    target_images = int(config["balance_target_images"])
    max_repeat = int(config["max_repeat"])

    if args.prepare_only:
        report = prepare_sampler_report(exp_dir, config, overrides)
        print(
            f"[OK] expanded images={report['images_after']} "
            f"({report['expansion_ratio']:.3f}x), "
            f"min class images={report['minimum_class_images_after']}, "
            f"background fraction={report['background_fraction_after']:.3f}"
        )
        return 0

    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.data.utils import PIN_MEMORY
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    class BalancedDetectionTrainer(DetectionTrainer):
        def __init__(self, overrides: dict):
            self.balance_exp_dir = exp_dir
            self.balance_target_images = target_images
            self.balance_max_repeat = max_repeat
            self.sampling_report_written = False
            super().__init__(overrides=overrides)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            if rank != -1:
                raise NotImplementedError(
                    "Balanced sampler currently supports single-process training only."
                )

            with torch_distributed_zero_first(rank):
                dataset = self.build_dataset(dataset_path, mode, batch_size)

            indices, report = build_repeat_plan(
                dataset.labels,
                num_classes=int(self.data["nc"]),
                target_images=self.balance_target_images,
                max_repeat=self.balance_max_repeat,
            )
            if not self.sampling_report_written:
                report["sampler_seed"] = int(self.args.seed)
                write_sampling_report(self.balance_exp_dir, report)
                self.sampling_report_written = True
                print(
                    f"[SAMPLER] images={report['images_before']}->{report['images_after']}, "
                    f"min_class_images={report['minimum_class_images_after']}, "
                    f"background={report['background_fraction_before']:.3f}"
                    f"->{report['background_fraction_after']:.3f}"
                )

            sampler = RepeatedIndicesSampler(indices, seed=int(self.args.seed))
            generator = torch.Generator()
            generator.manual_seed(6148914691236517205)
            workers = self.args.workers
            return InfiniteDataLoader(
                dataset=dataset,
                batch_size=min(batch_size, len(dataset)),
                shuffle=False,
                num_workers=workers,
                sampler=sampler,
                pin_memory=PIN_MEMORY,
                collate_fn=getattr(dataset, "collate_fn", None),
                worker_init_fn=seed_worker,
                generator=generator,
            )

    trainer = BalancedDetectionTrainer(overrides=overrides)
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
