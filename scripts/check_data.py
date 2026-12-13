"""Validate a Tianchi YOLO dataset split and write a quality report."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the Tianchi YOLO dataset")
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=ROOT / "data" / "tianchi_fabric" / "data_v2.yaml",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "data_quality_report.json",
    )
    return parser.parse_args()


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def collect_images(images_dir: Path) -> set[str]:
    if not images_dir.exists():
        return set()
    return {path.stem for path in images_dir.glob("*.jpg")} | {
        path.stem for path in images_dir.glob("*.png")
    }


def check_split(
    data_yaml: Path,
    images_dir: Path,
    split_name: str,
    class_count: int,
) -> tuple[list[str], Counter]:
    errors = []
    labels_dir = images_dir.parent / "labels"
    images = collect_images(images_dir)
    label_stems = {
        path.stem for path in labels_dir.glob("*.txt")
    } if labels_dir.exists() else set()
    class_counts: Counter = Counter()

    if not images:
        errors.append(f"{split_name}: no images found in {images_dir}")

    for stem in sorted(label_stems - images):
        errors.append(f"{split_name}: label without image: {stem}.txt")

    for label_path in labels_dir.glob("*.txt"):
        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                errors.append(
                    f"{split_name}/{label_path.name}:{line_number}: "
                    f"expected 5 fields, found {len(parts)}"
                )
                continue
            try:
                class_id = int(float(parts[0]))
                cx, cy, width, height = (float(value) for value in parts[1:5])
            except ValueError:
                errors.append(
                    f"{split_name}/{label_path.name}:{line_number}: "
                    "non-numeric label value"
                )
                continue
            if class_id < 0 or class_id >= class_count:
                errors.append(
                    f"{split_name}/{label_path.name}:{line_number}: "
                    f"class {class_id} outside [0, {class_count - 1}]"
                )
            if width <= 0 or height <= 0:
                errors.append(
                    f"{split_name}/{label_path.name}:{line_number}: "
                    "non-positive box size"
                )
            if (
                cx - width / 2 < -1e-6
                or cy - height / 2 < -1e-6
                or cx + width / 2 > 1 + 1e-6
                or cy + height / 2 > 1 + 1e-6
            ):
                errors.append(
                    f"{split_name}/{label_path.name}:{line_number}: "
                    "box extends outside [0, 1]"
                )
            class_counts[class_id] += 1

    return errors, class_counts


def main() -> int:
    args = parse_args()
    if not args.data_yaml.exists():
        print(f"[ERROR] Data config not found: {args.data_yaml}")
        return 2

    import yaml

    with args.data_yaml.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    base = args.data_yaml.parent
    train_images = resolve_path(base, config["train"])
    valid_images = resolve_path(base, config["val"])
    test_images = resolve_path(base, config.get("test", ""))
    class_names = config.get("names", {})
    class_count = int(config.get("nc", len(class_names)))

    train_errors, train_counts = check_split(
        args.data_yaml, train_images, "train", class_count
    )
    valid_errors, valid_counts = check_split(
        args.data_yaml, valid_images, "valid", class_count
    )
    test_errors = []

    train_stems = collect_images(train_images)
    valid_stems = collect_images(valid_images)
    test_stems = collect_images(test_images)
    overlap_train_valid = sorted(train_stems & valid_stems)
    overlap_train_test = sorted(train_stems & test_stems)
    overlap_valid_test = sorted(valid_stems & test_stems)

    if overlap_train_valid:
        train_errors.append(f"train/valid overlap: {overlap_train_valid}")
    if overlap_train_test:
        train_errors.append(f"train/test overlap: {overlap_train_test}")
    if overlap_valid_test:
        valid_errors.append(f"valid/test overlap: {overlap_valid_test}")
    if test_images.exists() and not test_stems:
        test_errors.append(f"test: no images found in {test_images}")

    missing_valid_classes = sorted(
        class_id for class_id in range(class_count) if class_id not in valid_counts
    )
    errors = train_errors + valid_errors + test_errors
    try:
        data_yaml_value = str(
            args.data_yaml.resolve().relative_to(ROOT.resolve())
        ).replace("\\", "/")
    except ValueError:
        data_yaml_value = str(args.data_yaml.resolve())
    report = {
        "data_yaml": data_yaml_value,
        "valid": not errors and not missing_valid_classes,
        "errors": errors,
        "missing_valid_classes": missing_valid_classes,
        "train_images": len(train_stems),
        "valid_images": len(valid_stems),
        "test_images": len(test_stems),
        "train_boxes": sum(train_counts.values()),
        "valid_boxes": sum(valid_counts.values()),
        "min_train_boxes": min(train_counts.values(), default=0),
        "min_valid_boxes": min(valid_counts.values(), default=0),
        "class_counts": {
            "train": dict(sorted(train_counts.items())),
            "valid": dict(sorted(valid_counts.items())),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if report["valid"]:
        print("[PASS] Dataset checks passed.")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print("[FAIL] Dataset checks failed.")
    for error in errors:
        print(f"  - {error}")
    for class_id in missing_valid_classes:
        print(f"  - class {class_id} has no validation boxes")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
