"""Verify a trained model end-to-end through the real prediction pipeline.

Runs the saved Random Forest over images from the PlantVillage dataset using
:func:`prediction.predict_image` (the exact code path the app uses) and reports:

* accuracy / weighted precision-recall-F1,
* per-class classification report,
* confusion matrix (CSV + PNG),
* healthy-vs-diseased label parsing check,
* confidence statistics (correct vs incorrect predictions, low-confidence rate).

Nothing is modified: the trained model, encoder and metadata are only read, and
results are written to ``reports/verification/`` by default.

Usage::

    python verify_model.py                      # 30 images per class
    python verify_model.py --sample-per-class 0 # every image (slow)
    python verify_model.py --classes Tomato_healthy Tomato_Early_blight
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from dataset_utils import parse_class_label, resolve_data_dir, scan_dataset
from prediction import (
    LABEL_ENCODER_PATH,
    LOW_CONFIDENCE_THRESHOLD,
    METADATA_PATH,
    MODEL_PATH,
    class_names,
    load_artifacts,
    predict_image,
)
from train_model import _plot_confusion_matrix


def evaluate(
    data_dir: Path,
    model_path: Path,
    label_encoder_path: Path,
    metadata_path: Path,
    out_dir: Path,
    sample_per_class: int = 30,
    seed: int = 42,
    only_classes: list[str] | None = None,
) -> dict:
    model, encoder, metadata = load_artifacts(model_path, label_encoder_path, metadata_path)
    classes = class_names(model, encoder)

    info = scan_dataset(resolve_data_dir(data_dir))
    if not info.is_valid:
        raise ValueError(f"No dataset found at {data_dir}")
    scan = {c.name: c for c in info.classes}
    selected = [c for c in classes if c in scan]
    missing = [c for c in classes if c not in scan]
    if only_classes:
        selected = [c for c in selected if c in set(only_classes)]
    if not selected:
        raise ValueError("None of the model classes exist in the dataset.")

    rng = random.Random(seed)
    y_true: list[str] = []
    y_pred: list[str] = []
    confs: list[float] = []
    low_conf: list[bool] = []
    healthy_mismatch: list[dict] = []
    n_healthy = n_healthy_ok = 0

    for cls in selected:
        images = list(scan[cls].image_paths)
        if sample_per_class and len(images) > sample_per_class:
            images = sorted(rng.sample(images, sample_per_class), key=lambda p: p.name.lower())
        for image_path in images:
            result = predict_image(
                image_path, model=model, label_encoder=encoder, metadata=metadata
            )
            y_true.append(cls)
            y_pred.append(result.predicted_class)
            confs.append(result.confidence)
            low_conf.append(result.low_confidence)
            truth_healthy = parse_class_label(cls)[2]
            if truth_healthy:
                n_healthy += 1
                if result.is_healthy:
                    n_healthy_ok += 1
                else:
                    healthy_mismatch.append(
                        {"image": str(image_path), "true": cls,
                         "predicted": result.predicted_class, "status": result.status}
                    )

    labels = selected
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float(accuracy_score(y_true, y_pred))
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    conf = np.asarray(confs)
    correct = np.asarray(y_true) == np.asarray(y_pred)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in labels + ["macro avg", "weighted avg"]:
        stats = report[label]
        rows.append(
            {
                "label": label,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1-score"],
                "support": stats["support"],
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "classification_report.csv", index=False)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / "confusion_matrix.csv")
    _plot_confusion_matrix(cm, labels, out_dir / "confusion_matrix.png")

    summary = {
        "model_path": str(model_path),
        "images_evaluated": int(len(y_true)),
        "classes_evaluated": len(labels),
        "accuracy": acc,
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w),
        "n_correct": int(correct.sum()),
        "n_incorrect": int((~correct).sum()),
        "mean_confidence": float(conf.mean()) if len(conf) else 0.0,
        "mean_confidence_correct": float(conf[correct].mean()) if correct.any() else 0.0,
        "mean_confidence_incorrect": float(conf[~correct].mean()) if (~correct).any() else 0.0,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "low_confidence_count": int(np.sum(low_conf)),
        "healthy_images": n_healthy,
        "healthy_reported_healthy": n_healthy_ok,
        "healthy_status_mismatches": healthy_mismatch,
        "label_parse_check": {
            c: {"plant": parse_class_label(c)[0], "disease": parse_class_label(c)[1],
                "is_healthy": parse_class_label(c)[2]}
            for c in labels
        },
        "classes_missing_from_dataset": missing,
    }
    (out_dir / "verification_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the trained model through the app's prediction path.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "PlantVillage")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--label-encoder-path", type=Path, default=LABEL_ENCODER_PATH)
    parser.add_argument("--metadata-path", type=Path, default=METADATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "verification")
    parser.add_argument("--sample-per-class", type=int, default=30, help="Images per class (0 = all).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classes", nargs="*", default=None, help="Restrict to these class names.")
    args = parser.parse_args(argv)

    summary = evaluate(
        data_dir=args.data_dir,
        model_path=args.model_path,
        label_encoder_path=args.label_encoder_path,
        metadata_path=args.metadata_path,
        out_dir=args.out_dir,
        sample_per_class=args.sample_per_class,
        seed=args.seed,
        only_classes=args.classes,
    )

    print(f"Evaluated {summary['images_evaluated']} images across {summary['classes_evaluated']} classes")
    print(f"Accuracy          : {summary['accuracy']:.4f}")
    print(f"Precision (w)     : {summary['precision_weighted']:.4f}")
    print(f"Recall (w)        : {summary['recall_weighted']:.4f}")
    print(f"F1-score (w)      : {summary['f1_weighted']:.4f}")
    print(f"Correct / wrong   : {summary['n_correct']} / {summary['n_incorrect']}")
    print(f"Mean confidence   : correct {summary['mean_confidence_correct']:.3f} | "
          f"incorrect {summary['mean_confidence_incorrect']:.3f}")
    print(f"Low-confidence    : {summary['low_confidence_count']} "
          f"(threshold {summary['low_confidence_threshold']:.2f})")
    print(f"Healthy images reported healthy: "
          f"{summary['healthy_reported_healthy']}/{summary['healthy_images']}")
    if summary["healthy_status_mismatches"]:
        print("  mismatches:", summary["healthy_status_mismatches"][:5])
    if summary["classes_missing_from_dataset"]:
        print("Classes in model but not in dataset:", summary["classes_missing_from_dataset"])
    print(f"\nArtifacts written to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
