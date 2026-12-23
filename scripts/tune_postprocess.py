"""Cross-validate confidence threshold and NMS policies on saved predictions."""
from __future__ import annotations

import argparse
import json
import random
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


HIGH_CONFIDENCE_CONFLICT = 0.50
WEAK_CONFLICT_CONFIDENCE = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune post-processing without retraining")
    parser.add_argument("experiments", nargs="+", help="Experiment ids")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "postprocess_cv.json",
    )
    return parser.parse_args()


def make_folds(
    labels: dict[str, list[dict]],
    num_folds: int,
    seed: int,
) -> list[list[str]]:
    image_ids = sorted(labels)
    random.Random(seed).shuffle(image_ids)
    # Stable sort keeps the randomized order while balancing box counts.
    image_ids.sort(key=lambda image_id: len(labels[image_id]))
    folds = [[] for _ in range(num_folds)]
    for index, image_id in enumerate(image_ids):
        folds[index % num_folds].append(image_id)
    return folds


def group_predictions(predictions: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for prediction in predictions:
        grouped[prediction["image_id"]].append(prediction)
    for items in grouped.values():
        items.sort(key=lambda item: item["score"], reverse=True)
    return grouped


def group_ground_truth(
    labels: dict[str, list[dict]],
) -> dict[str, dict[int, list[tuple[float, float, float, float]]]]:
    grouped = {}
    for image_id, records in labels.items():
        by_class = defaultdict(list)
        for record in records:
            by_class[int(record["class_id"])].append(record["bbox"])
        grouped[image_id] = by_class
    return grouped


def apply_agnostic_nms(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    confidence: float,
    nms_iou: float,
) -> dict[str, list[dict]]:
    return apply_nms(
        image_ids,
        predictions_by_image,
        confidence=confidence,
        nms_iou=nms_iou,
        policy="agnostic",
    )


def should_suppress_cross_class(
    loser: dict,
    winner: dict,
    policy: str,
    high_confidence: float = HIGH_CONFIDENCE_CONFLICT,
    weak_confidence: float = WEAK_CONFLICT_CONFIDENCE,
) -> bool:
    """Decide whether a lower-score cross-class box may be suppressed."""
    if policy == "agnostic":
        return True
    if policy == "guarded_conflict":
        return (
            winner["score"] >= high_confidence
            and loser["score"] <= weak_confidence
        )
    raise ValueError(f"Unknown NMS policy: {policy}")


def apply_nms(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    confidence: float,
    nms_iou: float,
    policy: str = "agnostic",
    high_confidence: float = HIGH_CONFIDENCE_CONFLICT,
    weak_confidence: float = WEAK_CONFLICT_CONFIDENCE,
) -> dict[str, list[dict]]:
    kept_by_image = {}
    for image_id in image_ids:
        candidates = [
            prediction
            for prediction in predictions_by_image.get(image_id, [])
            if prediction["score"] >= confidence
        ]
        kept = []
        for prediction in candidates:
            suppressed = False
            for existing in kept:
                if box_iou(prediction["bbox"], existing["bbox"]) <= nms_iou:
                    continue
                if prediction["class_id"] == existing["class_id"]:
                    suppressed = True
                    break
                if should_suppress_cross_class(
                    prediction,
                    existing,
                    policy=policy,
                    high_confidence=high_confidence,
                    weak_confidence=weak_confidence,
                ):
                    suppressed = True
                    break
            if suppressed:
                continue
            kept.append(prediction)
        kept_by_image[image_id] = kept
    return kept_by_image


def count_matches(
    image_ids: list[str],
    kept_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    true_positives = 0
    predictions = 0
    ground_truth = 0
    for image_id in image_ids:
        gt_by_class = gt_by_image[image_id]
        ground_truth += sum(len(boxes) for boxes in gt_by_class.values())
        kept = kept_by_image[image_id]
        predictions += len(kept)
        predictions_by_class = defaultdict(list)
        for prediction in kept:
            predictions_by_class[prediction["class_id"]].append(prediction)
        for class_id, boxes in gt_by_class.items():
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
                    unmatched.pop(best_index)
    return true_positives, predictions, ground_truth


def metrics(true_positives: int, predictions: int, ground_truth: int) -> dict:
    precision = true_positives / predictions if predictions else 0.0
    recall = true_positives / ground_truth if ground_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positives,
        "predictions": predictions,
        "ground_truth": ground_truth,
        "false_positives": predictions - true_positives,
        "false_negatives": ground_truth - true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_config(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    confidence: float,
    nms_iou: float,
    policy: str = "agnostic",
) -> dict:
    kept = apply_nms(
        image_ids,
        predictions_by_image,
        confidence=confidence,
        nms_iou=nms_iou,
        policy=policy,
    )
    return metrics(*count_matches(image_ids, kept, gt_by_image))


def evaluate_class_aware_baseline(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    confidence: float = 0.25,
) -> dict:
    kept = {
        image_id: [
            prediction
            for prediction in predictions_by_image.get(image_id, [])
            if prediction["score"] >= confidence
        ]
        for image_id in image_ids
    }
    return metrics(*count_matches(image_ids, kept, gt_by_image))


def evaluate_images(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    confidence: float,
    nms_iou: float,
    policy: str,
) -> dict[str, dict]:
    kept_by_image = apply_nms(
        image_ids,
        predictions_by_image,
        confidence=confidence,
        nms_iou=nms_iou,
        policy=policy,
    )
    return {
        image_id: metrics(
            *count_matches([image_id], kept_by_image, gt_by_image)
        )
        for image_id in image_ids
    }


def aggregate_metrics(
    per_image: dict[str, dict],
    image_ids: list[str],
) -> dict:
    return metrics(
        sum(per_image[image_id]["true_positives"] for image_id in image_ids),
        sum(per_image[image_id]["predictions"] for image_id in image_ids),
        sum(per_image[image_id]["ground_truth"] for image_id in image_ids),
    )


def tune_policy(
    image_ids: list[str],
    predictions_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    folds: list[list[str]],
    policy: str,
    confidence_grid: list[float],
    nms_grid: list[float],
) -> dict:
    per_config = {}
    for confidence in confidence_grid:
        for nms_iou in nms_grid:
            per_config[(confidence, nms_iou)] = evaluate_images(
                image_ids,
                predictions_by_image,
                gt_by_image,
                confidence,
                nms_iou,
                policy,
            )

    fold_results = []
    selected_configs = Counter()
    oof_true_positives = 0
    oof_predictions = 0
    oof_ground_truth = 0
    for fold_index, holdout_ids in enumerate(folds):
        holdout_set = set(holdout_ids)
        train_ids = [
            image_id for image_id in image_ids if image_id not in holdout_set
        ]
        best = None
        for config, per_image in per_config.items():
            result = aggregate_metrics(per_image, train_ids)
            confidence, nms_iou = config
            candidate = (result["f1"], result["recall"], confidence, nms_iou)
            if best is None or candidate > best[0]:
                best = (candidate, config, result)

        _, (selected_confidence, selected_iou), train_result = best
        selected_configs[(selected_confidence, selected_iou)] += 1
        holdout_result = aggregate_metrics(
            per_config[(selected_confidence, selected_iou)],
            holdout_ids,
        )
        oof_true_positives += holdout_result["true_positives"]
        oof_predictions += holdout_result["predictions"]
        oof_ground_truth += holdout_result["ground_truth"]
        fold_results.append(
            {
                "fold": fold_index,
                "holdout_images": len(holdout_ids),
                "selected_confidence": selected_confidence,
                "selected_nms_iou": selected_iou,
                "train_best_f1": train_result["f1"],
                "holdout": holdout_result,
            }
        )

    return {
        "folds": fold_results,
        "selected_config_counts": [
            {
                "confidence": confidence,
                "nms_iou": nms_iou,
                "count": count,
            }
            for (confidence, nms_iou), count in selected_configs.most_common()
        ],
        "oof": metrics(
            oof_true_positives,
            oof_predictions,
            oof_ground_truth,
        ),
    }


def cross_validate_experiment(
    experiment_id: str,
    labels: dict[str, list[dict]],
    predictions: list[dict],
    num_folds: int,
    seed: int,
) -> dict:
    folds = make_folds(labels, num_folds=num_folds, seed=seed)
    predictions_by_image = group_predictions(predictions)
    gt_by_image = group_ground_truth(labels)
    all_image_ids = sorted(labels)

    confidence_grid = [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25, 0.30]
    nms_grid = [0.30, 0.40, 0.50, 0.60, 0.70]
    agnostic = tune_policy(
        all_image_ids,
        predictions_by_image,
        gt_by_image,
        folds=folds,
        policy="agnostic",
        confidence_grid=confidence_grid,
        nms_grid=nms_grid,
    )
    guarded_conflict = tune_policy(
        all_image_ids,
        predictions_by_image,
        gt_by_image,
        folds=folds,
        policy="guarded_conflict",
        confidence_grid=confidence_grid,
        nms_grid=nms_grid,
    )

    baseline_tp = baseline_predictions = baseline_gt = 0
    fold_results = []
    for fold_index, holdout_ids in enumerate(folds):
        baseline_result = evaluate_class_aware_baseline(
            holdout_ids,
            predictions_by_image,
            gt_by_image,
        )
        baseline_tp += baseline_result["true_positives"]
        baseline_predictions += baseline_result["predictions"]
        baseline_gt += baseline_result["ground_truth"]
        fold_results.append(
            {
                "fold": fold_index,
                "holdout_images": len(holdout_ids),
                "agnostic": agnostic["folds"][fold_index],
                "guarded_conflict": guarded_conflict["folds"][fold_index],
                "baseline_class_aware_conf_0.25": baseline_result,
            }
        )

    return {
        "experiment_id": experiment_id,
        "folds": fold_results,
        "selected_config_counts": {
            "agnostic": agnostic["selected_config_counts"],
            "guarded_conflict": guarded_conflict["selected_config_counts"],
        },
        "oof_agnostic_nms_tuned": agnostic["oof"],
        "oof_guarded_conflict_nms_tuned": guarded_conflict["oof"],
        "oof_class_aware_conf_0.25": metrics(
            baseline_tp,
            baseline_predictions,
            baseline_gt,
        ),
        "full_validation_class_aware_conf_0.25": evaluate_class_aware_baseline(
            all_image_ids,
            predictions_by_image,
            gt_by_image,
        ),
        "full_validation_agnostic_conf_0.16_nms_0.4": evaluate_config(
            all_image_ids,
            predictions_by_image,
            gt_by_image,
            confidence=0.16,
            nms_iou=0.4,
        ),
        "full_validation_guarded_conflict_conf_0.16_nms_0.4": evaluate_config(
            all_image_ids,
            predictions_by_image,
            gt_by_image,
            confidence=0.16,
            nms_iou=0.4,
            policy="guarded_conflict",
        ),
    }


def main() -> int:
    args = parse_args()
    results = []
    shared_labels = None
    for experiment_id in args.experiments:
        predictions_path, labels_dir, _, _ = experiment_dataset(experiment_id)
        labels = load_labels(labels_dir, 2446, 1000)
        if shared_labels is None:
            shared_labels = labels
        elif labels != shared_labels:
            raise ValueError("All experiments must use the same validation labels.")
        predictions = load_predictions(predictions_path)
        results.append(
            cross_validate_experiment(
                experiment_id,
                labels,
                predictions,
                num_folds=args.folds,
                seed=args.seed,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "folds": args.folds,
                "seed": args.seed,
                "experiments": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for result in results:
        tuned = result["oof_agnostic_nms_tuned"]
        guarded = result["oof_guarded_conflict_nms_tuned"]
        baseline = result["oof_class_aware_conf_0.25"]
        print(
            f"[OK] {result['experiment_id']} "
            f"class-aware@0.25 F1={baseline['f1']:.4f}, "
            f"CV-tuned agnostic F1={tuned['f1']:.4f}, "
            f"CV-tuned guarded-conflict F1={guarded['f1']:.4f}"
        )
    print(f"[OK] Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
