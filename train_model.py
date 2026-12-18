"""Train a Random Forest plant-disease classifier on the PlantVillage dataset.

Workflow
--------
1. Validate + scan ``data/PlantVillage`` (all class folders discovered).
2. Extract the *identical* feature vector used at prediction time
   (:func:`feature_extraction.extract_feature_vector`).
3. Encode labels with :class:`sklearn.preprocessing.LabelEncoder`.
4. Stratified 80/20 train/test split (falls back gracefully when a class has
   too few samples).
5. Train :class:`sklearn.ensemble.RandomForestClassifier`.
6. Evaluate on held-out test data: accuracy, precision, recall, F1,
   confusion matrix, classification report.  **Actual** measured results only.
7. Persist artifacts:

   ``models/plant_disease_model.pkl``   - trained Random Forest (Joblib)
   ``models/label_encoder.pkl``         - fitted LabelEncoder (Joblib)
   ``models/model_metadata.json``       - classes, features, hyperparameters
   ``artifacts/metrics.json``           - evaluation metrics
   ``artifacts/classification_report.csv``
   ``artifacts/confusion_matrix.png``
   ``artifacts/confusion_matrix.csv``

CLI::

    python train_model.py \
        --data-dir data/PlantVillage \
        --max-images-per-class 500
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import matplotlib

matplotlib.use("Agg")  # headless / Windows-safe backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from dataset_utils import (
    DEFAULT_DATA_DIR,
    DATASET_MISSING_MESSAGE,
    resolve_data_dir,
    scan_dataset,
    validate_dataset,
)
from feature_extraction import FEATURE_NAMES, NUM_FEATURES, extract_feature_vector
from image_processing import IMG_SIZE, ImageProcessingError

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_FILENAME = "plant_disease_model.pkl"
LABEL_ENCODER_FILENAME = "label_encoder.pkl"
METADATA_FILENAME = "model_metadata.json"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Training hyper-parameters / IO configuration."""

    data_dir: Path = DEFAULT_DATA_DIR
    model_dir: Path = DEFAULT_MODEL_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    max_images_per_class: int = 500  # 0 = no limit
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 200
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: str = "sqrt"
    n_jobs: int = -1
    class_weight: Optional[str] = "balanced"
    img_size: int = IMG_SIZE

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.model_dir = Path(self.model_dir)
        self.artifacts_dir = Path(self.artifacts_dir)
        if not (0.0 < self.test_size < 1.0):
            raise ValueError("test_size must be in (0, 1).")
        if self.max_images_per_class < 0:
            raise ValueError("max_images_per_class must be >= 0 (0 = no limit).")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")


# ---------------------------------------------------------------------------
# Feature extraction over the dataset
# ---------------------------------------------------------------------------


def _log(message: str) -> None:
    """Progress message with flush (Windows-friendly)."""
    print(f"[train_model] {message}", flush=True)


def extract_dataset_features(
    data_dir: Path,
    max_images_per_class: int = 500,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """Extract features for every image in every class folder.

    Returns ``(X, y, class_names, skipped)`` where ``X`` has shape
    ``(n_samples, NUM_FEATURES)``, ``y`` holds raw class-name strings and
    ``skipped`` lists images that could not be processed.
    """
    info = scan_dataset(resolve_data_dir(data_dir))
    if not info.is_valid:
        raise ValueError(DATASET_MISSING_MESSAGE)

    X: list[np.ndarray] = []
    y: list[str] = []
    skipped: list[dict] = []
    rng = random.Random(random_state)

    total_classes = info.num_classes
    for class_index, class_info in enumerate(info.classes, start=1):
        images = list(class_info.image_paths)
        original_count = len(images)
        if max_images_per_class and len(images) > max_images_per_class:
            images = sorted(rng.sample(images, max_images_per_class), key=lambda p: p.name.lower())

        if verbose:
            limit_note = (
                f" (limited to {len(images)} of {original_count})"
                if len(images) != original_count
                else ""
            )
            _log(
                f"[{class_index}/{total_classes}] class '{class_info.name}': "
                f"{original_count} images{limit_note}"
            )

        for img_index, image_path in enumerate(images, start=1):
            try:
                vector = extract_feature_vector(str(image_path))
                if vector.shape[0] != NUM_FEATURES:
                    raise ValueError(
                        f"Feature length mismatch: got {vector.shape[0]}, expected {NUM_FEATURES}"
                    )
                X.append(vector)
                y.append(class_info.name)
            except (ImageProcessingError, ValueError, OSError) as exc:
                skipped.append({"image": str(image_path), "class": class_info.name, "error": str(exc)})
                if verbose:
                    _log(f"    ! skipping '{image_path.name}': {exc}")
            if verbose and (img_index % 50 == 0 or img_index == len(images)):
                _log(f"    ...processed {img_index}/{len(images)} in '{class_info.name}'")

    if not X:
        raise ValueError(
            "No images could be processed into features. "
            "Check that the dataset contains valid, uncorrupted images."
        )

    X_array = np.vstack(X).astype(np.float32)
    y_array = np.array(y, dtype=object)
    if verbose:
        _log(
            f"Feature extraction complete: {X_array.shape[0]} samples, "
            f"{X_array.shape[1]} features, {len(skipped)} skipped."
        )
    return X_array, y_array, info.class_names, skipped


# ---------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    """Save a labelled confusion-matrix PNG."""
    n = len(class_names)
    fig_size = max(6.0, min(24.0, 0.55 * n + 4.0))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    # Annotate cells.
    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=7,
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train(config: Optional[TrainConfig] = None, **overrides) -> dict:
    """Train + evaluate + persist.  Returns the metrics dictionary."""
    if config is None:
        config = TrainConfig(**overrides)
    elif overrides:
        raise ValueError("Pass either a TrainConfig or keyword overrides, not both.")

    start_time = time.time()

    # ---- 1. Validate dataset -------------------------------------------------
    # Resolve the canonical data/PlantVillage path to wherever images actually
    # live (nothing is moved; data/PlantVillage is always checked first).
    data_dir = resolve_data_dir(config.data_dir)
    ok, message = validate_dataset(data_dir)
    if not ok:
        raise ValueError(message)
    _log(message)

    # ---- 2. Feature extraction ----------------------------------------------
    _log("Extracting image features (this may take a while)...")
    X, y_raw, class_names, skipped = extract_dataset_features(
        data_dir,
        max_images_per_class=config.max_images_per_class,
        random_state=config.random_state,
    )

    # Only classes that actually yielded at least one sample can be learned.
    present_classes = sorted(set(y_raw.tolist()))
    if len(present_classes) < 2:
        raise ValueError(
            f"Need at least 2 non-empty classes to train; found {len(present_classes)}."
        )

    # ---- 3. Encode labels ---------------------------------------------------
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    encoded_classes = list(label_encoder.classes_)
    n_classes = len(encoded_classes)
    _log(f"Encoded {n_classes} classes: {encoded_classes}")

    # ---- 4. Stratified 80/20 split (fallback when impossible) ---------------
    class_counts = np.bincount(y)
    min_count = int(class_counts.min()) if len(class_counts) else 0
    stratify: Optional[np.ndarray]
    if min_count >= 2 and len(y) * config.test_size >= n_classes and (len(y) - int(np.ceil(len(y) * config.test_size))) >= n_classes:
        stratify = y
        _log("Using stratified train/test split.")
    else:
        stratify = None
        _log(
            "Warning: not enough samples per class for stratified split; "
            "falling back to a plain random split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify,
    )
    _log(f"Split: {len(X_train)} train / {len(X_test)} test (total {len(X)}).")

    # ---- 5. Train Random Forest --------------------------------------------
    _log(
        f"Training RandomForestClassifier(n_estimators={config.n_estimators}, "
        f"max_features='{config.max_features}', class_weight={config.class_weight})..."
    )
    model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        class_weight=config.class_weight,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )
    model.fit(X_train, y_train)

    # ---- 6. Evaluate on held-out test data ---------------------------------
    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=list(range(n_classes)),
        target_names=encoded_classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))

    metrics = {
        "accuracy": accuracy,
        "precision": float(precision_w),
        "recall": float(recall_w),
        "f1_score": float(f1_w),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "precision_macro": float(precision_m),
        "recall_macro": float(recall_m),
        "f1_macro": float(f1_m),
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "n_total_samples": int(len(X)),
        "n_classes": n_classes,
        "n_features": int(X.shape[1]),
        "test_size": config.test_size,
        "train_fraction": 1.0 - config.test_size,
        "stratified_split": stratify is not None,
        "num_images_skipped": len(skipped),
        "classes": encoded_classes,
        "training_seconds": round(time.time() - start_time, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "RandomForestClassifier",
        "hyperparameters": {
            "n_estimators": config.n_estimators,
            "max_depth": config.max_depth,
            "min_samples_split": config.min_samples_split,
            "min_samples_leaf": config.min_samples_leaf,
            "max_features": config.max_features,
            "class_weight": config.class_weight,
            "random_state": config.random_state,
        },
    }

    # ---- 7. Persist artifacts ----------------------------------------------
    model_dir = config.model_dir
    artifacts_dir = config.artifacts_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / MODEL_FILENAME
    encoder_path = model_dir / LABEL_ENCODER_FILENAME
    metadata_path = model_dir / METADATA_FILENAME

    joblib.dump(model, model_path)
    joblib.dump(label_encoder, encoder_path)

    metadata = {
        "model": "RandomForestClassifier",
        "classes": encoded_classes,
        "n_classes": n_classes,
        "feature_names": FEATURE_NAMES,
        "n_features": int(X.shape[1]),
        "img_size": config.img_size,
        "feature_pipeline": "image_processing.process_image -> feature_extraction.extract_feature_vector",
        "label_format": "Plant___Disease (split on '___')",
        "hyperparameters": metrics["hyperparameters"],
        "metrics": {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1_score")},
        "trained_at_utc": metrics["timestamp_utc"],
        "data_dir": str(data_dir),
        "max_images_per_class": config.max_images_per_class,
        "n_total_samples": int(len(X)),
        "skipped_images": len(skipped),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # classification report CSV
    report_rows = []
    for label, stats in report_dict.items():
        if isinstance(stats, dict):
            report_rows.append(
                {
                    "label": label,
                    "precision": stats.get("precision", 0.0),
                    "recall": stats.get("recall", 0.0),
                    "f1_score": stats.get("f1-score", 0.0),
                    "support": stats.get("support", 0.0),
                }
            )
    pd.DataFrame(report_rows).to_csv(artifacts_dir / "classification_report.csv", index=False)

    # confusion matrix CSV + PNG
    pd.DataFrame(cm, index=encoded_classes, columns=encoded_classes).to_csv(
        artifacts_dir / "confusion_matrix.csv"
    )
    _plot_confusion_matrix(cm, encoded_classes, artifacts_dir / "confusion_matrix.png")

    # record skipped images for transparency
    if skipped:
        pd.DataFrame(skipped).to_csv(artifacts_dir / "skipped_images.csv", index=False)

    _log("Saved artifacts:")
    _log(f"  model      -> {model_path}")
    _log(f"  encoder    -> {encoder_path}")
    _log(f"  metadata   -> {metadata_path}")
    _log(f"  metrics    -> {artifacts_dir / 'metrics.json'}")
    _log(f"  report     -> {artifacts_dir / 'classification_report.csv'}")
    _log(f"  confusion  -> {artifacts_dir / 'confusion_matrix.png'}")

    _log("---- Evaluation (held-out test set) ----")
    _log(f"Accuracy : {accuracy:.4f}")
    _log(f"Precision: {precision_w:.4f} (weighted)")
    _log(f"Recall   : {recall_w:.4f} (weighted)")
    _log(f"F1-score : {f1_w:.4f} (weighted)")
    _log(f"Finished in {metrics['training_seconds']}s.")

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_model.py",
        description="Train a Random Forest plant-disease classifier on PlantVillage.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset root containing class folders.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Output directory for model artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR, help="Output directory for evaluation artifacts.")
    parser.add_argument("--max-images-per-class", type=int, default=500, help="Max images per class (0 = no limit).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (default 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees.")
    parser.add_argument("--max-depth", type=int, default=None, help="Max tree depth (default None=unlimited).")
    parser.add_argument("--min-samples-split", type=int, default=2, help="min_samples_split.")
    parser.add_argument("--min-samples-leaf", type=int, default=1, help="min_samples_leaf.")
    parser.add_argument("--max-features", type=str, default="sqrt", help="max_features for RF.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs (-1 = all cores).")
    parser.add_argument("--class-weight", type=str, default="balanced", choices=["balanced", "none"], help="Class weighting.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        artifacts_dir=args.artifacts_dir,
        max_images_per_class=args.max_images_per_class,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        n_jobs=args.n_jobs,
        class_weight=None if args.class_weight == "none" else args.class_weight,
    )
    try:
        train(config)
    except (ValueError, FileNotFoundError) as exc:
        _log(f"ERROR: {exc}")
        return 1
    except ImageProcessingError as exc:
        _log(f"ERROR processing images: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
