"""Analyze detection errors and confidence thresholds from saved predictions."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
DEFAULT_IMAGE_WIDTH = 2446
DEFAULT_IMAGE_HEIGHT = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze YOLO validation errors")
    parser.add_argument("--reference", required=True, help="Reference experiment id")
    parser.add_argument("--target", required=True, help="Target experiment id")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report path",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=None,
        help="Optional Markdown report path",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--low-confidence", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--stable-boxes", type=int, default=20)
    parser.add_argument("--image-width", type=int, default=DEFAULT_IMAGE_WIDTH)
    parser.add_argument("--image-height", type=int, default=DEFAULT_IMAGE_HEIGHT)
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_labels(
    labels_dir: Path,
    image_width: int,
    image_height: int,
) -> dict[str, list[dict]]:
    labels = {}
    images_dir = labels_dir.parent / "images"
    image_stems = sorted(
        {
            path.stem
            for path in images_dir.glob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
    )
    if not image_stems:
        image_stems = sorted(path.stem for path in labels_dir.glob("*.txt"))
    for image_stem in image_stems:
        label_path = labels_dir / f"{image_stem}.txt"
        records = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id = int(float(parts[0]))
                cx, cy, width, height = (float(value) for value in parts[1:5])
                records.append(
                    {
                        "class_id": class_id,
                        "bbox": (
                            (cx - width / 2) * image_width,
                            (cy - height / 2) * image_height,
                            width * image_width,
                            height * image_height,
                        ),
                    }
                )
        labels[image_stem] = records
    return labels


def load_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        predictions = json.load(handle)
    normalized = []
    for prediction in predictions:
        normalized.append(
            {
                "image_id": str(prediction["image_id"]),
                # Ultralytics writes COCO-style 1-based category ids.
                "class_id": int(prediction["category_id"]) - 1,
                "bbox": tuple(float(value) for value in prediction["bbox"]),
                "score": float(prediction["score"]),
            }
        )
    return normalized


def box_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    intersection_width = max(0.0, min(lx + lw, rx + rw) - max(lx, rx))
    intersection_height = max(0.0, min(ly + lh, ry + rh) - max(ly, ry))
    intersection = intersection_width * intersection_height
    union = lw * lh + rw * rh - intersection
    return intersection / union if union > 0 else 0.0


def max_iou(
    box: tuple[float, float, float, float],
    candidates: list[tuple[float, float, float, float]],
) -> tuple[float, int]:
    best_iou = 0.0
    best_index = -1
    for index, candidate in enumerate(candidates):
        current = box_iou(box, candidate)
        if current > best_iou:
            best_iou = current
            best_index = index
    return best_iou, best_index


def aspect_bucket(box: tuple[float, float, float, float]) -> str:
    width, height = box[2], box[3]
    ratio = max(width / max(height, 1e-9), height / max(width, 1e-9))
    if ratio < 2:
        return "ratio_lt_2"
    if ratio < 5:
        return "ratio_2_to_5"
    if ratio < 10:
        return "ratio_5_to_10"
    return "ratio_ge_10"


def threshold_metrics(
    all_scores: list[float],
    matched_scores: list[float],
    gt_count: int,
    threshold: float,
) -> dict:
    predictions = sum(score >= threshold for score in all_scores)
    true_positives = sum(score >= threshold for score in matched_scores)
    false_positives = predictions - true_positives
    false_negatives = gt_count - true_positives
    precision = true_positives / predictions if predictions else 0.0
    recall = true_positives / gt_count if gt_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "predictions": predictions,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def analyze_model(
    experiment_id: str,
    labels: dict[str, list[dict]],
    predictions: list[dict],
    num_classes: int,
    confidence: float,
    low_confidence: float,
    iou_threshold: float,
) -> dict:
    gt_by_image: dict[str, dict[int, list[dict]]] = {}
    for image_id, records in labels.items():
        gt_by_image[image_id] = defaultdict(list)
        for record in records:
            gt_by_image[image_id][record["class_id"]].append(record)

    predictions_by_image: dict[str, dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for prediction in predictions:
        predictions_by_image[prediction["image_id"]][prediction["class_id"]].append(
            prediction
        )
    for image_classes in predictions_by_image.values():
        for items in image_classes.values():
            items.sort(key=lambda item: item["score"], reverse=True)

    per_class = {
        class_id: {
            "gt_boxes": 0,
            "predictions_at_conf": 0,
            "tp_at_conf": 0,
            "fp_at_conf": 0,
            "fn_at_conf": 0,
            "fn_low_conf_correct": 0,
            "fn_high_conf_class_confusion": 0,
            "fn_localization": 0,
            "fn_low_conf_class_confusion": 0,
            "fn_missed": 0,
            "fp_duplicate": 0,
            "fp_localization": 0,
            "fp_class_confusion": 0,
            "fp_background": 0,
        }
        for class_id in range(num_classes)
    }
    aspect_counts = {
        "ratio_lt_2": {"gt": 0, "tp_at_conf": 0},
        "ratio_2_to_5": {"gt": 0, "tp_at_conf": 0},
        "ratio_5_to_10": {"gt": 0, "tp_at_conf": 0},
        "ratio_ge_10": {"gt": 0, "tp_at_conf": 0},
    }
    confusion_pairs: Counter[tuple[int, int]] = Counter()
    all_scores = [prediction["score"] for prediction in predictions]
    matched_scores = []
    total_gt = sum(len(records) for records in labels.values())

    for image_id, image_gt_classes in gt_by_image.items():
        image_predictions = predictions_by_image.get(image_id, {})
        for class_id in range(num_classes):
            gt_records = image_gt_classes.get(class_id, [])
            class_predictions = image_predictions.get(class_id, [])
            per_class[class_id]["gt_boxes"] += len(gt_records)
            per_class[class_id]["predictions_at_conf"] += sum(
                prediction["score"] >= confidence for prediction in class_predictions
            )

            unmatched_gt = list(range(len(gt_records)))
            matched_gt_score: dict[int, float] = {}
            matched_prediction_ids: set[int] = set()
            for prediction_index, prediction in enumerate(class_predictions):
                if not unmatched_gt:
                    break
                best_iou_value = 0.0
                best_gt_position = -1
                for position, gt_index in enumerate(unmatched_gt):
                    current = box_iou(prediction["bbox"], gt_records[gt_index]["bbox"])
                    if current > best_iou_value:
                        best_iou_value = current
                        best_gt_position = position
                if best_iou_value >= iou_threshold:
                    gt_index = unmatched_gt.pop(best_gt_position)
                    matched_gt_score[gt_index] = prediction["score"]
                    matched_prediction_ids.add(prediction_index)
                    matched_scores.append(prediction["score"])

            for gt_index, gt_record in enumerate(gt_records):
                bucket = aspect_bucket(gt_record["bbox"])
                aspect_counts[bucket]["gt"] += 1
                matched_score = matched_gt_score.get(gt_index)
                if matched_score is not None and matched_score >= confidence:
                    per_class[class_id]["tp_at_conf"] += 1
                    aspect_counts[bucket]["tp_at_conf"] += 1
                    continue
                if matched_score is not None and matched_score >= low_confidence:
                    per_class[class_id]["fn_low_conf_correct"] += 1
                    continue

                same_iou, _ = max_iou(
                    gt_record["bbox"],
                    [
                        prediction["bbox"]
                        for prediction in class_predictions
                        if prediction["score"] >= low_confidence
                    ],
                )
                wrong_class_candidates = []
                for other_class, other_predictions in image_predictions.items():
                    if other_class == class_id:
                        continue
                    for prediction in other_predictions:
                        if prediction["score"] < low_confidence:
                            continue
                        wrong_class_candidates.append(
                            (other_class, prediction["score"], prediction["bbox"])
                        )
                high_conf_wrong = [
                    item
                    for item in wrong_class_candidates
                    if item[1] >= confidence
                    and box_iou(gt_record["bbox"], item[2]) >= iou_threshold
                ]
                low_conf_wrong = [
                    item
                    for item in wrong_class_candidates
                    if item[1] < confidence
                    and box_iou(gt_record["bbox"], item[2]) >= iou_threshold
                ]
                if high_conf_wrong:
                    per_class[class_id]["fn_high_conf_class_confusion"] += 1
                    for pred_class, _, _ in high_conf_wrong:
                        confusion_pairs[(class_id, pred_class)] += 1
                elif same_iou >= 0.1:
                    per_class[class_id]["fn_localization"] += 1
                elif low_conf_wrong:
                    per_class[class_id]["fn_low_conf_class_confusion"] += 1
                    for pred_class, _, _ in low_conf_wrong:
                        confusion_pairs[(class_id, pred_class)] += 1
                else:
                    per_class[class_id]["fn_missed"] += 1

            same_class_gt_boxes = [record["bbox"] for record in gt_records]
            wrong_class_gt_boxes = [
                record["bbox"]
                for other_class, other_records in image_gt_classes.items()
                if other_class != class_id
                for record in other_records
            ]
            for prediction_index, prediction in enumerate(class_predictions):
                if prediction_index in matched_prediction_ids:
                    continue
                if prediction["score"] < confidence:
                    continue
                same_iou_value, _ = max_iou(
                    prediction["bbox"], same_class_gt_boxes
                )
                wrong_iou_value, _ = max_iou(
                    prediction["bbox"], wrong_class_gt_boxes
                )
                if same_iou_value >= iou_threshold:
                    per_class[class_id]["fp_duplicate"] += 1
                elif same_iou_value >= 0.1:
                    per_class[class_id]["fp_localization"] += 1
                elif wrong_iou_value >= iou_threshold:
                    per_class[class_id]["fp_class_confusion"] += 1
                else:
                    per_class[class_id]["fp_background"] += 1

    for values in per_class.values():
        values["fn_at_conf"] = values["gt_boxes"] - values["tp_at_conf"]
        values["fp_at_conf"] = values["predictions_at_conf"] - values["tp_at_conf"]
        values["precision_at_conf"] = (
            values["tp_at_conf"] / values["predictions_at_conf"]
            if values["predictions_at_conf"]
            else 0.0
        )
        values["recall_at_conf"] = (
            values["tp_at_conf"] / values["gt_boxes"] if values["gt_boxes"] else 0.0
        )
        values["f1_at_conf"] = (
            2
            * values["precision_at_conf"]
            * values["recall_at_conf"]
            / (values["precision_at_conf"] + values["recall_at_conf"])
            if values["precision_at_conf"] + values["recall_at_conf"]
            else 0.0
        )

    thresholds = [round(value / 100, 2) for value in range(1, 51)]
    sweep = [
        threshold_metrics(all_scores, matched_scores, total_gt, threshold)
        for threshold in thresholds
    ]
    best_f1 = max(sweep, key=lambda item: (item["f1"], item["recall"]))
    at_conf = threshold_metrics(
        all_scores, matched_scores, total_gt, confidence
    )
    aspect_summary = {
        bucket: {
            **counts,
            "recall_at_conf": (
                counts["tp_at_conf"] / counts["gt"] if counts["gt"] else 0.0
            ),
        }
        for bucket, counts in aspect_counts.items()
    }
    total_errors = Counter()
    for values in per_class.values():
        for key in (
            "fn_low_conf_correct",
            "fn_high_conf_class_confusion",
            "fn_localization",
            "fn_low_conf_class_confusion",
            "fn_missed",
            "fp_duplicate",
            "fp_localization",
            "fp_class_confusion",
            "fp_background",
        ):
            total_errors[key] += values[key]

    return {
        "experiment_id": experiment_id,
        "confidence": confidence,
        "low_confidence": low_confidence,
        "iou_threshold": iou_threshold,
        "gt_boxes": total_gt,
        "at_confidence": at_conf,
        "best_micro_f1": best_f1,
        "threshold_sweep": sweep,
        "error_totals": dict(total_errors),
        "per_class": {str(key): value for key, value in per_class.items()},
        "aspect_ratio_buckets": aspect_summary,
        "top_confusions": [
            {"gt_class": gt_class, "pred_class": pred_class, "count": count}
            for (gt_class, pred_class), count in confusion_pairs.most_common(10)
        ],
    }


def experiment_dataset(experiment_id: str) -> tuple[Path, Path, dict, int]:
    exp_dir = EXPERIMENTS_DIR / experiment_id
    config = load_yaml(exp_dir / "config.yaml")
    data_path = resolve_path(ROOT, config["data"])
    data_config = load_yaml(data_path)
    val_images = resolve_path(data_path.parent, data_config["val"])
    return exp_dir / "eval" / "run" / "predictions.json", val_images.parent / "labels", data_config, int(data_config["nc"])


def main() -> int:
    args = parse_args()
    reference_predictions_path, labels_dir, data_config, num_classes = experiment_dataset(
        args.reference
    )
    target_predictions_path, target_labels_dir, target_data_config, target_classes = experiment_dataset(
        args.target
    )
    if labels_dir != target_labels_dir or num_classes != target_classes:
        raise ValueError("Experiments must use the same validation dataset.")

    labels = load_labels(labels_dir, args.image_width, args.image_height)
    class_names = {int(key): value for key, value in data_config["names"].items()}
    reference_predictions = load_predictions(reference_predictions_path)
    target_predictions = load_predictions(target_predictions_path)

    reference_result = analyze_model(
        args.reference,
        labels,
        reference_predictions,
        num_classes,
        args.confidence,
        args.low_confidence,
        args.iou,
    )
    target_result = analyze_model(
        args.target,
        labels,
        target_predictions,
        num_classes,
        args.confidence,
        args.low_confidence,
        args.iou,
    )

    output_path = args.output or ROOT / "reports" / f"error_analysis_{args.reference}_vs_{args.target}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference": args.reference,
        "target": args.target,
        "dataset": {
            "num_classes": num_classes,
            "image_width": args.image_width,
            "image_height": args.image_height,
            "stable_boxes": args.stable_boxes,
        },
        "class_names": {str(key): value for key, value in class_names.items()},
        "reference_result": reference_result,
        "target_result": target_result,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Error analysis written: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
