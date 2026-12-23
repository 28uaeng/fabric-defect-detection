"""Evaluate a completed YOLO experiment with class-level metrics.

The script runs Ultralytics validation on ``weights/best.pt`` and saves:

- ``evaluation_report.json``: overall and grouped metrics
- ``evaluation_per_class.csv``: one row per class
- ``evaluation_report.md``: a human-readable summary

It also computes recall at a deployment confidence threshold from the saved
low-confidence predictions, which is useful for long-tail classes.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXPERIMENTS_DIR = ROOT / "experiments"
DEFAULT_TAIL_THRESHOLD = 50
DEFAULT_MID_THRESHOLD = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a managed YOLO experiment")
    parser.add_argument("experiment_id", help="Directory name under experiments/")
    parser.add_argument("--conf", type=float, default=0.25, help="Deployment recall threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for recall")
    parser.add_argument("--tail-threshold", type=int, default=DEFAULT_TAIL_THRESHOLD)
    parser.add_argument("--mid-threshold", type=int, default=DEFAULT_MID_THRESHOLD)
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    import yaml

    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def read_labels(labels_dir: Path) -> dict[str, list[dict]]:
    labels = {}
    if not labels_dir.exists():
        return labels
    for label_path in labels_dir.glob("*.txt"):
        boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            boxes.append(
                {
                    "class_id": int(float(parts[0])),
                    "bbox": tuple(float(value) for value in parts[1:5]),
                }
            )
        labels[label_path.stem] = boxes
    return labels


def read_label_class_counts(labels: dict[str, list[dict]]) -> Counter:
    counts = Counter()
    for boxes in labels.values():
        counts.update(box["class_id"] for box in boxes)
    return counts


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def image_size(image_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as image:
        return image.size


def compute_recall_at_threshold(
    predictions: list[dict],
    labels: dict[str, list[dict]],
    images_dir: Path,
    confidence: float,
    iou_threshold: float,
) -> dict[str, float]:
    predictions_by_image = defaultdict(list)
    for prediction in predictions:
        if prediction.get("score", 0.0) < confidence:
            continue
        image_id = str(prediction["image_id"])
        predictions_by_image[image_id].append(prediction)

    true_positive: Counter = Counter()
    ground_truth: Counter = Counter()
    matched_predictions = 0

    for image_id, image_labels in labels.items():
        image_path = images_dir / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = images_dir / f"{image_id}.png"
        if not image_path.exists():
            continue

        width, height = image_size(image_path)
        gt_by_class = defaultdict(list)
        for box in image_labels:
            class_id = box["class_id"]
            cx, cy, w, h = box["bbox"]
            ground_truth[class_id] += 1
            gt_by_class[class_id].append(
                ((cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height)
            )

        predictions_for_image = predictions_by_image.get(image_id, [])
        pred_by_class = defaultdict(list)
        for prediction in predictions_for_image:
            # Ultralytics writes predictions.json with COCO-style 1-based class
            # ids, while YOLO labels and Ultralytics metrics use 0-based ids.
            class_id = int(prediction["category_id"]) - 1
            if class_id >= 0:
                pred_by_class[class_id].append(prediction)

        for class_id, preds in pred_by_class.items():
            candidates = gt_by_class[class_id]
            if not candidates:
                continue
            unmatched = candidates.copy()
            for prediction in sorted(preds, key=lambda item: item.get("score", 0.0), reverse=True):
                bbox = tuple(float(value) for value in prediction["bbox"])
                best_iou, best_index = 0.0, -1
                for index, gt_box in enumerate(unmatched):
                    current_iou = box_iou(bbox, gt_box)
                    if current_iou > best_iou:
                        best_iou, best_index = current_iou, index
                if best_index >= 0 and best_iou >= iou_threshold:
                    true_positive[class_id] += 1
                    matched_predictions += 1
                    unmatched.pop(best_index)

    recalls = {
        str(class_id): (true_positive[class_id] / ground_truth[class_id])
        for class_id in ground_truth
        if ground_truth[class_id] > 0
    }
    recalls["__matched__"] = matched_predictions
    return recalls


def parse_box_metrics(
    result,
    val_class_counts: Counter,
    val_image_count: int,
) -> tuple[dict, dict[int, dict]]:
    box = result.box
    ap_class_index = [int(value) for value in box.ap_class_index]
    names = getattr(result, "names", {}) or {}
    ap50 = [float(value) for value in box.ap50]
    ap50_95 = [float(value) for value in box.ap]
    precision = [float(value) for value in box.p]
    recall = [float(value) for value in box.r]
    f1 = [float(value) for value in box.f1]

    per_class = {}
    for position, class_id in enumerate(ap_class_index):
        per_class[class_id] = {
            "class_id": class_id,
            "name": str(names.get(class_id, str(class_id))),
            "val_boxes": val_class_counts.get(class_id, 0),
            "AP50": ap50[position],
            "AP50_95": ap50_95[position],
            "precision": precision[position],
            "recall": recall[position],
            "F1": f1[position],
        }

    summary = {
        "images": val_image_count,
        "instances": sum(val_class_counts.values()),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "speed": result.speed if hasattr(result, "speed") else None,
    }
    return summary, per_class


def group_metrics(
    per_class: dict[int, dict],
    recall_at_conf: dict[str, float],
    val_class_counts: Counter,
    tail_threshold: int,
    mid_threshold: int,
) -> dict:
    def group_for(class_id: int) -> str:
        count = val_class_counts.get(class_id, 0)
        if count < tail_threshold:
            return "tail"
        if count < mid_threshold:
            return "mid"
        return "head"

    groups = defaultdict(list)
    for class_id, metrics in per_class.items():
        groups[group_for(class_id)].append(class_id)

    grouped = {}
    for group_name, class_ids in groups.items():
        ap_values = [per_class[class_id]["AP50"] for class_id in class_ids]
        recall_values = [
            float(recall_at_conf.get(str(class_id), 0.0)) for class_id in class_ids
        ]
        grouped[group_name] = {
            "classes": class_ids,
            "class_count": len(class_ids),
            "macro_AP50": sum(ap_values) / len(ap_values),
            "macro_recall_at_conf": sum(recall_values) / len(recall_values),
        }
    return grouped


def run_ultralytics_validation(
    exp_dir: Path,
    data_yaml: Path,
    weights: Path,
    config: dict,
) -> object:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    return model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(config.get("imgsz", 1280)),
        batch=int(config.get("batch", 8)),
        device=str(config.get("device", 0)),
        workers=int(config.get("workers", 8)),
        rect=bool(config.get("rect", True)),
        project=str(exp_dir / "eval"),
        name="run",
        exist_ok=True,
        plots=True,
        save_json=True,
        conf=0.001,
        verbose=False,
    )


def evaluate(
    exp_id: str,
    confidence: float,
    iou_threshold: float,
    tail_threshold: int,
    mid_threshold: int,
) -> tuple[int, dict | None]:
    exp_dir = EXPERIMENTS_DIR / exp_id
    config_path = exp_dir / "config.yaml"
    if not config_path.exists():
        print(f"[ERROR] Missing config: {config_path}")
        return 2, None

    config = load_yaml(config_path)
    data_path = resolve_path(ROOT, config["data"])
    data_config = load_yaml(data_path)
    val_images = resolve_path(data_path.parent, data_config["val"])
    val_labels_dir = val_images.parent / "labels"

    weights = exp_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"[ERROR] Missing best weights: {weights}")
        return 2, None

    labels = read_labels(val_labels_dir)
    val_class_counts = read_label_class_counts(labels)
    val_image_count = len(list(val_images.glob("*.jpg"))) + len(
        list(val_images.glob("*.png"))
    )

    try:
        result = run_ultralytics_validation(exp_dir, data_path, weights, config)
    except Exception as exc:
        print(f"[ERROR] Ultralytics validation failed: {exc}")
        return 1, None

    predictions_path = exp_dir / "eval" / "run" / "predictions.json"
    predictions = read_predictions(predictions_path) if predictions_path.exists() else []
    recall_at_conf = compute_recall_at_threshold(
        predictions,
        labels,
        val_images,
        confidence=confidence,
        iou_threshold=iou_threshold,
    )
    matched = recall_at_conf.pop("__matched__", 0)

    summary, per_class = parse_box_metrics(
        result, val_class_counts, val_image_count
    )
    grouped = group_metrics(
        per_class,
        recall_at_conf,
        val_class_counts,
        tail_threshold,
        mid_threshold,
    )

    payload = {
        "experiment_id": exp_id,
        "data_yaml": project_relative(data_path),
        "weights": project_relative(weights),
        "confidence_threshold": confidence,
        "iou_threshold": iou_threshold,
        "tail_threshold": tail_threshold,
        "mid_threshold": mid_threshold,
        "summary": summary,
        "groups": grouped,
        "recall_at_conf": recall_at_conf,
        "matched_predictions_at_conf": matched,
        "per_class": per_class,
    }

    (exp_dir / "evaluation_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_path = exp_dir / "evaluation_per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["class_id", "name", "val_boxes", "AP50", "precision", "recall", "F1", "recall_at_conf"]
        )
        for class_id, metrics in sorted(per_class.items()):
            writer.writerow(
                [
                    class_id,
                    metrics["name"],
                    metrics["val_boxes"],
                    f"{metrics['AP50']:.6f}",
                    f"{metrics['precision']:.6f}",
                    f"{metrics['recall']:.6f}",
                    f"{metrics['F1']:.6f}",
                    f"{float(recall_at_conf.get(str(class_id), 0.0)):.6f}",
                ]
            )

    lines = [
        f"# {exp_id}",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| mAP50 | {summary['mAP50']:.6f} |",
        f"| mAP50-95 | {summary['mAP50_95']:.6f} |",
        f"| Precision | {summary['precision']:.6f} |",
        f"| Recall | {summary['recall']:.6f} |",
        f"| Recall@{confidence:.2f} | 见 JSON |",
        "",
        "## 分组指标",
        "",
        "| 分组 | 类别数 | macro AP50 | macro Recall@conf |",
        "|---|---|---|---|",
    ]
    for group_name, metrics in grouped.items():
        lines.append(
            f"| {group_name} | {metrics['class_count']} | "
            f"{metrics['macro_AP50']:.6f} | "
            f"{metrics['macro_recall_at_conf']:.6f} |"
        )
    (exp_dir / "evaluation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("[PASS] Evaluation report written.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0, payload


def main() -> int:
    args = parse_args()
    code, _ = evaluate(
        args.experiment_id,
        args.conf,
        args.iou,
        args.tail_threshold,
        args.mid_threshold,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
