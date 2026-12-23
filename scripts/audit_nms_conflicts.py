"""Audit cross-class overlap risk for NMS policies on validation predictions."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_errors import (
    box_iou,
    experiment_dataset,
    load_labels,
    load_predictions,
)
from scripts.tune_postprocess import (
    HIGH_CONFIDENCE_CONFLICT,
    WEAK_CONFLICT_CONFIDENCE,
    group_ground_truth,
    group_predictions,
    metrics,
    should_suppress_cross_class,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure whether cross-class NMS suppresses valid detections"
    )
    parser.add_argument("experiments", nargs="+", help="Experiment ids")
    parser.add_argument("--confidence", type=float, default=0.16)
    parser.add_argument("--nms-iou", type=float, default=0.4)
    parser.add_argument("--gt-iou-threshold", type=float, default=0.4)
    parser.add_argument(
        "--high-confidence",
        type=float,
        default=HIGH_CONFIDENCE_CONFLICT,
    )
    parser.add_argument(
        "--weak-confidence",
        type=float,
        default=WEAK_CONFLICT_CONFIDENCE,
    )
    parser.add_argument("--image-width", type=int, default=2446)
    parser.add_argument("--image-height", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "nms_conflict_audit.json",
    )
    return parser.parse_args()


def class_name(names: dict, class_id: int) -> str:
    return str(names.get(class_id, names.get(str(class_id), class_id)))


def audit_ground_truth_overlap(
    labels: dict[str, list[dict]],
    iou_threshold: float,
    names: dict,
) -> dict:
    pairs = []
    overlap_images = set()
    pair_counts: Counter[tuple[int, int]] = Counter()
    for image_id, records in labels.items():
        for index, left in enumerate(records):
            for right in records[index + 1 :]:
                if left["class_id"] == right["class_id"]:
                    continue
                iou = box_iou(left["bbox"], right["bbox"])
                if iou <= iou_threshold:
                    continue
                class_a, class_b = sorted(
                    (int(left["class_id"]), int(right["class_id"]))
                )
                overlap_images.add(image_id)
                pair_counts[(class_a, class_b)] += 1
                pairs.append(
                    {
                        "image_id": image_id,
                        "class_a": class_a,
                        "class_a_name": class_name(names, class_a),
                        "class_b": class_b,
                        "class_b_name": class_name(names, class_b),
                        "iou": iou,
                    }
                )
    pairs.sort(key=lambda item: item["iou"], reverse=True)
    return {
        "iou_threshold": iou_threshold,
        "cross_class_pairs": len(pairs),
        "images_with_cross_class_overlap": len(overlap_images),
        "image_ids": sorted(overlap_images),
        "max_iou": max((pair["iou"] for pair in pairs), default=0.0),
        "class_pairs": [
            {
                "class_a": class_a,
                "class_a_name": class_name(names, class_a),
                "class_b": class_b,
                "class_b_name": class_name(names, class_b),
                "count": count,
            }
            for (class_a, class_b), count in pair_counts.most_common()
        ],
        "pairs": pairs,
    }


def match_prediction_ids(
    image_ids: list[str],
    kept_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    iou_threshold: float = 0.5,
) -> tuple[int, set[tuple[str, int]]]:
    true_positives = 0
    matched_ids: set[tuple[str, int]] = set()
    for image_id in image_ids:
        predictions_by_class = defaultdict(list)
        for prediction in kept_by_image[image_id]:
            predictions_by_class[prediction["class_id"]].append(prediction)
        for class_id, boxes in gt_by_image[image_id].items():
            unmatched = list(boxes)
            for prediction in predictions_by_class.get(class_id, []):
                best_iou = 0.0
                best_index = -1
                for index, box in enumerate(unmatched):
                    current = box_iou(prediction["bbox"], box)
                    if current > best_iou:
                        best_iou, best_index = current, index
                if best_index >= 0 and best_iou >= iou_threshold:
                    true_positives += 1
                    matched_ids.add((image_id, id(prediction)))
                    unmatched.pop(best_index)
    return true_positives, matched_ids


def audit_policy(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    overlap_image_ids: set[str],
    names: dict,
    confidence: float,
    nms_iou: float,
    policy: str,
    high_confidence: float,
    weak_confidence: float,
) -> dict:
    baseline_by_image = {
        image_id: [
            prediction
            for prediction in predictions_by_image.get(image_id, [])
            if prediction["score"] >= confidence
        ]
        for image_id in image_ids
    }
    baseline_tp_count, baseline_matched_ids = match_prediction_ids(
        image_ids,
        baseline_by_image,
        gt_by_image,
    )
    total_ground_truth = sum(
        len(boxes)
        for image_classes in gt_by_image.values()
        for boxes in image_classes.values()
    )
    baseline_metrics = metrics(
        baseline_tp_count,
        sum(len(items) for items in baseline_by_image.values()),
        total_ground_truth,
    )

    kept_by_image = {}
    suppressed_same_class = 0
    suppressed_cross_class = 0
    lost_tp_same_class = 0
    lost_tp_cross_class = 0
    lost_tp_on_overlap_images = 0
    suppression_pairs: Counter[tuple[int, int]] = Counter()
    lost_tp_examples = []
    for image_id in image_ids:
        kept = []
        for prediction in baseline_by_image[image_id]:
            overlapping_same_class = False
            eligible_cross_class = []
            for existing in kept:
                if box_iou(prediction["bbox"], existing["bbox"]) <= nms_iou:
                    continue
                if prediction["class_id"] == existing["class_id"]:
                    overlapping_same_class = True
                elif should_suppress_cross_class(
                    prediction,
                    existing,
                    policy=policy,
                    high_confidence=high_confidence,
                    weak_confidence=weak_confidence,
                ):
                    eligible_cross_class.append(existing)

            if overlapping_same_class:
                suppressed_same_class += 1
                if (image_id, id(prediction)) in baseline_matched_ids:
                    lost_tp_same_class += 1
                    if image_id in overlap_image_ids:
                        lost_tp_on_overlap_images += 1
                    lost_tp_examples.append(
                        {
                            "image_id": image_id,
                            "class_id": prediction["class_id"],
                            "class_name": class_name(names, prediction["class_id"]),
                            "score": prediction["score"],
                            "cause": "same_class",
                        }
                    )
                continue

            if eligible_cross_class:
                suppressed_cross_class += 1
                for existing in eligible_cross_class:
                    suppression_pairs[
                        (prediction["class_id"], existing["class_id"])
                    ] += 1
                if (image_id, id(prediction)) in baseline_matched_ids:
                    lost_tp_cross_class += 1
                    if image_id in overlap_image_ids:
                        lost_tp_on_overlap_images += 1
                    lost_tp_examples.append(
                        {
                            "image_id": image_id,
                            "class_id": prediction["class_id"],
                            "class_name": class_name(names, prediction["class_id"]),
                            "score": prediction["score"],
                            "cause": "cross_class",
                            "kept_classes": sorted(
                                {
                                    existing["class_id"]
                                    for existing in eligible_cross_class
                                }
                            ),
                        }
                    )
                continue

            kept.append(prediction)
        kept_by_image[image_id] = kept

    after_tp_count, after_matched_ids = match_prediction_ids(
        image_ids,
        kept_by_image,
        gt_by_image,
    )
    after_metrics = metrics(
        after_tp_count,
        sum(len(items) for items in kept_by_image.values()),
        total_ground_truth,
    )
    lost_examples = sorted(
        lost_tp_examples,
        key=lambda item: (item["cause"], item["image_id"], item["class_id"]),
    )
    return {
        "policy": policy,
        "thresholds": {
            "confidence": confidence,
            "nms_iou": nms_iou,
            "high_confidence": high_confidence,
            "weak_confidence": weak_confidence,
        },
        "candidates_at_confidence": sum(
            len(items) for items in baseline_by_image.values()
        ),
        "baseline_class_aware": baseline_metrics,
        "after_nms": after_metrics,
        "net_true_positive_delta": after_tp_count - baseline_tp_count,
        "suppressed": {
            "same_class": suppressed_same_class,
            "cross_class": suppressed_cross_class,
        },
        "baseline_matched_true_positives_lost": {
            "same_class": lost_tp_same_class,
            "cross_class": lost_tp_cross_class,
            "distinct_ids": len(baseline_matched_ids - after_matched_ids),
            "on_ground_truth_cross_overlap_images": lost_tp_on_overlap_images,
        },
        "top_cross_class_suppressions": [
            {
                "dropped_class_id": dropped,
                "dropped_class_name": class_name(names, dropped),
                "kept_class_id": kept,
                "kept_class_name": class_name(names, kept),
                "count": count,
            }
            for (dropped, kept), count in suppression_pairs.most_common(10)
        ],
        "lost_true_positive_examples": lost_examples[:20],
    }


def main() -> int:
    args = parse_args()
    shared_labels = None
    overlap_result = None
    names = {}
    per_experiment = []
    for experiment_id in args.experiments:
        predictions_path, labels_dir, data_config, _ = experiment_dataset(experiment_id)
        labels = load_labels(
            labels_dir,
            args.image_width,
            args.image_height,
        )
        if shared_labels is None:
            shared_labels = labels
            names = {
                int(key): value for key, value in data_config["names"].items()
            }
            overlap_result = audit_ground_truth_overlap(
                labels,
                args.gt_iou_threshold,
                names,
            )
        elif labels != shared_labels:
            raise ValueError("All experiments must use the same validation labels.")

        predictions = load_predictions(predictions_path)
        grouped_predictions = group_predictions(predictions)
        grouped_ground_truth = group_ground_truth(labels)
        image_ids = sorted(labels)
        overlap_images = set(overlap_result["image_ids"])
        policies = [
            audit_policy(
                image_ids,
                grouped_predictions,
                grouped_ground_truth,
                overlap_image_ids=overlap_images,
                names=names,
                confidence=args.confidence,
                nms_iou=args.nms_iou,
                policy=policy,
                high_confidence=args.high_confidence,
                weak_confidence=args.weak_confidence,
            )
            for policy in ("agnostic", "guarded_conflict")
        ]
        per_experiment.append(
            {
                "experiment_id": experiment_id,
                "policies": policies,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "dataset": {
                    "images": len(shared_labels or {}),
                    "image_width": args.image_width,
                    "image_height": args.image_height,
                    "ground_truth_cross_class_overlap": overlap_result,
                },
                "experiments": per_experiment,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "[OK] Validation GT cross-class overlaps: "
        f"{overlap_result['cross_class_pairs']} pairs "
        f"(max IoU={overlap_result['max_iou']:.4f})"
    )
    for experiment in per_experiment:
        for policy in experiment["policies"]:
            metrics_after = policy["after_nms"]
            print(
                f"[OK] {experiment['experiment_id']} {policy['policy']}: "
                f"F1={metrics_after['f1']:.4f}, "
                f"TP={metrics_after['true_positives']}, "
                "lost cross-class TPs="
                f"{policy['baseline_matched_true_positives_lost']['cross_class']}"
            )
    print(f"[OK] Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
