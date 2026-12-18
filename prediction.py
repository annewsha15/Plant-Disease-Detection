"""Prediction module: load the trained Random Forest and classify leaf images.

Guarantees
----------
* **Exactly** the same preprocessing + feature extraction used in training
  (:func:`image_processing.process_image` +
  :func:`feature_extraction.extract_feature_vector`).
* Predicted class -> plant name + disease name + healthy/diseased status.
* Confidence via ``predict_proba``; top-K alternatives.
* **No fake predictions**: if model artifacts are missing an informative
  :class:`ModelNotTrainedError` is raised (the app shows a helpful message).
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np

from dataset_utils import parse_class_label
from disease_info import get_disease_info
from feature_extraction import FEATURE_NAMES, NUM_FEATURES, extract_feature_vector
from image_processing import IMG_SIZE, ImageProcessingError, ProcessedImage, process_image
from image_processing import ImageSource  # re-exported convenience

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = DEFAULT_MODEL_DIR / "plant_disease_model.pkl"
LABEL_ENCODER_PATH = DEFAULT_MODEL_DIR / "label_encoder.pkl"
METADATA_PATH = DEFAULT_MODEL_DIR / "model_metadata.json"

#: Top-1 probability below which a prediction is flagged as low-confidence.
#: On the held-out PlantVillage test set, incorrect predictions had a median
#: confidence of ~0.38 while correct predictions had ~0.72; images from outside
#: the training distribution (different background / lighting / angle) typically
#: fall well below this threshold.  The flag is advisory only: the reported
#: probability is never modified.
LOW_CONFIDENCE_THRESHOLD: float = 0.45

TRAIN_INSTRUCTIONS = (
    "Trained model not found. Train the model first by running:\n\n"
    "    python train_model.py\n\n"
    "This requires the PlantVillage dataset under data/PlantVillage/ with class "
    "folders (e.g. data/PlantVillage/Tomato___Early_blight/*.jpg). "
    "It will create models/plant_disease_model.pkl and models/label_encoder.pkl."
)


class ModelNotTrainedError(Exception):
    """Raised when model artifacts are missing or cannot be loaded."""


class PredictionError(Exception):
    """Raised when a prediction cannot be produced for a given input."""


@dataclass
class PredictionResult:
    """Structured result of a single-image prediction."""

    predicted_class: str
    plant_name: str
    disease_name: str
    is_healthy: bool
    status: str  # "Healthy" / "Diseased"
    confidence: float  # 0..1
    confidence_percentage: float  # 0..100
    low_confidence: bool = False  # advisory flag (confidence < LOW_CONFIDENCE_THRESHOLD)
    top_k: list[dict[str, Any]] = field(default_factory=list)  # [{class, probability, percentage, plant, disease, is_healthy}]
    probabilities: dict[str, float] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)
    feature_vector_length: int = 0
    disease_info: str = ""
    prevention: list[str] = field(default_factory=list)
    disclaimer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "plant_name": self.plant_name,
            "disease_name": self.disease_name,
            "status": self.status,
            "is_healthy": self.is_healthy,
            "confidence": self.confidence,
            "confidence_percentage": self.confidence_percentage,
            "low_confidence": self.low_confidence,
            "top_k": self.top_k,
            "feature_vector_length": self.feature_vector_length,
            "disease_info": self.disease_info,
            "prevention": self.prevention,
        }


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------


def model_files_present(
    model_path: Union[str, Path] = MODEL_PATH,
    label_encoder_path: Union[str, Path] = LABEL_ENCODER_PATH,
) -> bool:
    """True if both model + encoder files exist on disk."""
    return Path(model_path).exists() and Path(label_encoder_path).exists()


def load_artifacts(
    model_path: Union[str, Path] = MODEL_PATH,
    label_encoder_path: Union[str, Path] = LABEL_ENCODER_PATH,
    metadata_path: Union[str, Path] = METADATA_PATH,
) -> tuple[Any, Any, dict]:
    """Load ``(model, label_encoder, metadata)``.

    Raises :class:`ModelNotTrainedError` with actionable instructions if files
    are missing or cannot be unpickled.
    """
    model_path = Path(model_path)
    label_encoder_path = Path(label_encoder_path)
    metadata_path = Path(metadata_path)

    if not model_path.exists() or not label_encoder_path.exists():
        raise ModelNotTrainedError(TRAIN_INSTRUCTIONS)

    try:
        model = joblib.load(model_path)
    except Exception as exc:  # noqa: BLE001 - surface a clean error
        raise ModelNotTrainedError(f"Could not load trained model '{model_path}': {exc}") from exc

    try:
        label_encoder = joblib.load(label_encoder_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelNotTrainedError(f"Could not load label encoder '{label_encoder_path}': {exc}") from exc

    metadata: dict = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}

    # Feature-length safety check.
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and int(expected) != NUM_FEATURES:
        raise ModelNotTrainedError(
            f"Model expects {expected} features but the current pipeline produces "
            f"{NUM_FEATURES}. Retrain the model with `python train_model.py`."
        )

    return model, label_encoder, metadata


def class_names(model: Any, label_encoder: Any) -> list[str]:
    """Ordered class names from the encoder (falls back to model.classes_)."""
    classes = getattr(label_encoder, "classes_", None)
    if classes is not None:
        return [str(c) for c in classes]
    model_classes = getattr(model, "classes_", None)
    if model_classes is not None:
        return [str(c) for c in model_classes]
    return []


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_image(
    image_source: Union[ImageSource, ProcessedImage],
    model_path: Union[str, Path] = MODEL_PATH,
    label_encoder_path: Union[str, Path] = LABEL_ENCODER_PATH,
    metadata_path: Union[str, Path] = METADATA_PATH,
    top_k: int = 3,
    model: Any = None,
    label_encoder: Any = None,
    metadata: Optional[dict] = None,
) -> PredictionResult:
    """Classify a single leaf image.

    ``image_source`` may be a path, raw bytes, a file-like object, a PIL image,
    a NumPy array, or a pre-built :class:`ProcessedImage`.

    Raises :class:`ModelNotTrainedError` if artifacts are missing,
    :class:`ImageProcessingError` if the image is invalid, and
    :class:`PredictionError` for feature/output problems.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    # Load artifacts (allow injection for tests / app caching).
    if model is None or label_encoder is None:
        model, label_encoder, loaded_meta = load_artifacts(model_path, label_encoder_path, metadata_path)
        metadata = loaded_meta if metadata is None else metadata
    metadata = metadata or {}

    classes = class_names(model, label_encoder)
    if not classes:
        raise PredictionError("No class names available from model / label encoder.")

    # ---- Preprocess + extract features EXACTLY like training ----------------
    try:
        if isinstance(image_source, ProcessedImage):
            processed = image_source
        else:
            img_size = int(metadata.get("img_size", IMG_SIZE) or IMG_SIZE)
            processed = process_image(image_source, size=(img_size, img_size))
        vector = extract_feature_vector(processed)
    except ImageProcessingError:
        raise
    except (ValueError, OSError) as exc:
        raise PredictionError(f"Could not process image: {exc}") from exc

    vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)

    # ---- Length validation --------------------------------------------------
    expected = getattr(model, "n_features_in_", vector.shape[1])
    if vector.shape[1] != int(expected):
        raise PredictionError(
            f"Feature-vector length mismatch: model expects {int(expected)}, "
            f"got {vector.shape[1]}. Ensure training and prediction use the same pipeline."
        )

    # ---- Predict ------------------------------------------------------------
    try:
        predicted_encoded = int(model.predict(vector)[0])
    except Exception as exc:  # noqa: BLE001
        raise PredictionError(f"Model prediction failed: {exc}") from exc

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(vector), dtype=np.float64).ravel()
    else:  # pragma: no cover - RF always has predict_proba
        proba = np.zeros(len(classes), dtype=np.float64)
        proba[predicted_encoded] = 1.0

    # Map probabilities back to class names using model.classes_ ordering.
    model_classes = [str(c) for c in getattr(model, "classes_", list(range(len(classes))))]
    probabilities: dict[str, float] = {}
    for idx, label in enumerate(model_classes):
        # label-encoder classes are strings; model.classes_ are encoded ints.
        name = _decode_label(label_encoder, label, classes)
        probabilities[name] = float(proba[idx]) if idx < len(proba) else 0.0

    # Predicted class name.
    predicted_class = _decode_label(label_encoder, str(predicted_encoded), classes)
    # Recover original string label via inverse_transform when possible.
    try:
        predicted_class = str(label_encoder.inverse_transform([predicted_encoded])[0])
    except Exception:  # noqa: BLE001
        if 0 <= predicted_encoded < len(classes):
            predicted_class = classes[predicted_encoded]

    # ---- Top-K --------------------------------------------------------------
    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    k = min(top_k, len(ordered))
    top_k_list: list[dict[str, Any]] = []
    for name, prob in ordered[:k]:
        plant, disease, healthy = parse_class_label(name)
        top_k_list.append(
            {
                "class": name,
                "probability": prob,
                "percentage": prob * 100.0,
                "plant": plant,
                "disease": disease,
                "is_healthy": healthy,
            }
        )

    confidence = float(ordered[0][1]) if ordered else 0.0
    low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD
    plant_name, disease_name, is_healthy = parse_class_label(predicted_class)
    status = "Healthy" if is_healthy else "Diseased"

    info = get_disease_info(predicted_class)

    # ---- Features (named) ---------------------------------------------------
    feature_names = list(FEATURE_NAMES)
    features = {name: float(vector[0, i]) for i, name in enumerate(feature_names)}

    return PredictionResult(
        predicted_class=predicted_class,
        plant_name=plant_name,
        disease_name=disease_name,
        is_healthy=is_healthy,
        status=status,
        confidence=confidence,
        confidence_percentage=confidence * 100.0,
        low_confidence=low_confidence,
        top_k=top_k_list,
        probabilities=probabilities,
        features=features,
        feature_vector_length=int(vector.shape[1]),
        disease_info=str(info["info"]),
        prevention=list(info["prevention"]),  # type: ignore[arg-type]
        disclaimer=str(info["disclaimer"]),
    )


def _decode_label(label_encoder: Any, encoded: str, classes: list[str]) -> str:
    """Best-effort decode of an encoded label back to a class name."""
    try:
        return str(label_encoder.inverse_transform([int(encoded)])[0])
    except Exception:  # noqa: BLE001
        try:
            idx = int(encoded)
            if 0 <= idx < len(classes):
                return classes[idx]
        except (ValueError, TypeError):
            pass
        return str(encoded)


# ---------------------------------------------------------------------------
# Prediction report export
# ---------------------------------------------------------------------------


def build_prediction_report_txt(result: PredictionResult) -> str:
    """Human-readable TXT prediction report."""
    lines = [
        "Smart Agriculture - Plant Disease Detection",
        "Prediction Report",
        "=" * 50,
        f"Predicted class : {result.predicted_class}",
        f"Plant name      : {result.plant_name}",
        f"Disease name    : {result.disease_name}",
        f"Status          : {result.status}",
        f"Confidence      : {result.confidence_percentage:.2f}%"
        + (" (low confidence)" if result.low_confidence else ""),
        "",
        "Top predictions:",
    ]
    for i, item in enumerate(result.top_k, start=1):
        lines.append(f"  {i}. {item['class']} - {item['percentage']:.2f}%")
    lines += ["", "Disease information:", result.disease_info, "", "Basic prevention (non-chemical):"]
    lines += [f"  - {p}" for p in result.prevention]
    lines += ["", result.disclaimer, ""]
    return "\n".join(lines)


def build_prediction_report_csv(result: PredictionResult) -> bytes:
    """CSV prediction report as bytes for download."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["field", "value"])
    writer.writerow(["predicted_class", result.predicted_class])
    writer.writerow(["plant_name", result.plant_name])
    writer.writerow(["disease_name", result.disease_name])
    writer.writerow(["status", result.status])
    writer.writerow(["is_healthy", result.is_healthy])
    writer.writerow(["confidence", f"{result.confidence:.6f}"])
    writer.writerow(["confidence_percentage", f"{result.confidence_percentage:.2f}"])
    writer.writerow(["low_confidence", result.low_confidence])
    writer.writerow(["feature_vector_length", result.feature_vector_length])
    writer.writerow(["disease_info", result.disease_info])
    writer.writerow(["prevention", " | ".join(result.prevention)])
    writer.writerow([])
    writer.writerow(["top_k_class", "probability", "percentage"])
    for item in result.top_k:
        writer.writerow([item["class"], f"{item['probability']:.6f}", f"{item['percentage']:.2f}"])
    return buffer.getvalue().encode("utf-8")




