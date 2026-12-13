"""Create a class-aware Tianchi train/valid split.

The script combines the current ``train`` and ``valid`` images into a new
``train_v2``/``valid_v2`` split. Rare classes receive a minimum validation
quota while the overall normal-image ratio is preserved. Outputs are created
as hard links when possible, so no extra image bytes are written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = ROOT / "data" / "tianchi_fabric"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a class-aware Tianchi split")
    parser.add_argument("--source-train", type=Path, default=DEFAULT_DATA_ROOT / "train")
    parser.add_argument("--source-valid", type=Path, default=DEFAULT_DATA_ROOT / "valid")
    parser.add_argument("--dest-train", type=Path, default=DEFAULT_DATA_ROOT / "train_v2")
    parser.add_argument("--dest-valid", type=Path, default=DEFAULT_DATA_ROOT / "valid_v2")
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_ROOT / "data_v2.yaml")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_ROOT / "split_manifest_v2.csv")
    parser.add_argument("--summary", type=Path, default=DEFAULT_DATA_ROOT / "split_summary_v2.json")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_boxes(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    classes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        classes.append(int(float(line.split()[0])))
    return classes


def gather_records(source_dir: Path) -> list[dict]:
    records = []
    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"
    for image_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / f"{image_path.stem}.txt"
        classes = read_boxes(label_path)
        records.append(
            {
                "image": image_path,
                "label": label_path if classes else None,
                "source_split": source_dir.name,
                "stem": image_path.stem,
                "classes": classes,
                "n_boxes": len(classes),
            }
        )
    return records


def validation_quota(total_boxes: int, val_ratio: float) -> int:
    if total_boxes < 10:
        return max(1, min(total_boxes - 1, 2))
    if total_boxes < 20:
        return max(2, min(total_boxes - 1, 3))
    return max(2, min(total_boxes - 1, round(total_boxes * val_ratio)))


def assign_split(
    records: list[dict],
    val_ratio: float,
    seed: int,
) -> tuple[set[int], Counter]:
    total_counts: Counter = Counter()
    for record in records:
        total_counts.update(record["classes"])

    target_val_images = round(len(records) * val_ratio)
    normal_count = sum(not record["classes"] for record in records)
    target_val_normal = round(normal_count * val_ratio)
    quotas = {
        class_id: validation_quota(count, val_ratio)
        for class_id, count in total_counts.items()
    }

    by_class = defaultdict(list)
    for index, record in enumerate(records):
        for class_id in record["classes"]:
            by_class[class_id].append(index)

    assigned: set[int] = set()
    val_counts: Counter = Counter()

    for class_id, _ in sorted(total_counts.items(), key=lambda item: item[1]):
        target = quotas[class_id]
        while val_counts[class_id] < target:
            candidates = [index for index in by_class[class_id] if index not in assigned]
            if not candidates:
                break

            def candidate_score(index: int) -> tuple[int, int]:
                record = records[index]
                gain = sum(
                    max(0, quotas[cls] - val_counts[cls]) for cls in record["classes"]
                )
                return gain, -record["n_boxes"]

            selected = max(candidates, key=candidate_score)
            assigned.add(selected)
            val_counts.update(records[selected]["classes"])

    remaining = [index for index in range(len(records)) if index not in assigned]
    normal_candidates = [
        index for index in remaining if not records[index]["classes"]
    ]
    defect_candidates = [
        index for index in remaining if records[index]["classes"]
    ]
    assigned_normal = sum(
        not records[selected]["classes"] for selected in assigned
    )
    remaining_slots = target_val_images - len(assigned)
    target_val_normal = min(target_val_normal, remaining_slots)

    rng = random.Random(seed)
    rng.shuffle(normal_candidates)
    rng.shuffle(defect_candidates)

    for index in normal_candidates:
        if assigned_normal >= target_val_normal:
            break
        assigned.add(index)
        val_counts.update(records[index]["classes"])
        assigned_normal += 1

    for index in defect_candidates:
        if len(assigned) >= target_val_images:
            break
        assigned.add(index)
        val_counts.update(records[index]["classes"])

    return assigned, val_counts


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def write_manifest(
    records: list[dict],
    assigned: set[int],
    manifest_path: Path,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["split", "image", "label", "source_split", "n_boxes", "class_ids"]
        )
        for index, record in enumerate(records):
            split = "valid" if index in assigned else "train"
            writer.writerow(
                [
                    split,
                    record["stem"] + ".jpg",
                    record["stem"] + ".txt" if record["label"] else "",
                    record["source_split"],
                    record["n_boxes"],
                    " ".join(str(value) for value in record["classes"]),
                ]
            )


def write_data_yaml(data_yaml_path: Path) -> None:
    import yaml

    source_data_yaml = DEFAULT_DATA_ROOT / "data.yaml"
    with source_data_yaml.open(encoding="utf-8") as handle:
        source_config = yaml.safe_load(handle)
    names = source_config.get("names", {})
    if len(names) != 34:
        raise RuntimeError(f"Expected 34 class names, found {len(names)}")

    lines = [
        "# Tianchi Fabric Defect Dataset, class-aware split v2",
        "# Generated by scripts/split_tianchi_v2.py",
        "train: ./train_v2/images",
        "val: ./valid_v2/images",
        "test: ./test/images",
        "nc: 34",
        "names:",
    ]
    for class_id in range(34):
        lines.append(f'  {class_id}: "{names[class_id]}"')
    data_yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    records = gather_records(args.source_train) + gather_records(args.source_valid)
    if not records:
        print("[ERROR] No source images found")
        return 2

    assigned, _ = assign_split(records, args.val_ratio, args.seed)
    train_records = [record for index, record in enumerate(records) if index not in assigned]
    valid_records = [records[index] for index in assigned]

    train_classes: Counter = Counter()
    for record in train_records:
        train_classes.update(record["classes"])
    valid_classes: Counter = Counter()
    for record in valid_records:
        valid_classes.update(record["classes"])

    summary = {
        "version": "tianchi-split-v2",
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "total_images": len(records),
        "train_images": len(train_records),
        "valid_images": len(valid_records),
        "train_normal_images": sum(not record["classes"] for record in train_records),
        "valid_normal_images": sum(not record["classes"] for record in valid_records),
        "train_boxes": sum(train_classes.values()),
        "valid_boxes": sum(valid_classes.values()),
        "classes": 34,
        "min_valid_boxes": min(valid_classes.values(), default=0),
        "missing_valid_classes": sorted(
            class_id for class_id in range(34) if class_id not in valid_classes
        ),
        "class_counts": {
            "train": dict(sorted(train_classes.items())),
            "valid": dict(sorted(valid_classes.items())),
        },
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    for destination in (args.dest_train, args.dest_valid):
        if destination.exists():
            print(f"[ERROR] Destination already exists: {destination}")
            print("       Move it out of the way before creating a new split.")
            return 2

    for record in train_records:
        destination_image = args.dest_train / "images" / f"{record['stem']}.jpg"
        link_or_copy(record["image"], destination_image)
        if record["label"]:
            link_or_copy(
                record["label"],
                args.dest_train / "labels" / f"{record['stem']}.txt",
            )
    for record in valid_records:
        destination_image = args.dest_valid / "images" / f"{record['stem']}.jpg"
        link_or_copy(record["image"], destination_image)
        if record["label"]:
            link_or_copy(
                record["label"],
                args.dest_valid / "labels" / f"{record['stem']}.txt",
            )

    write_manifest(records, assigned, args.manifest)
    write_data_yaml(args.data_yaml)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("[OK] Created train_v2/valid_v2.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
