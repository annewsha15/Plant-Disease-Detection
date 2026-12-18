"""Smart Agriculture - Plant Disease Detection System (Streamlit app).

Professional, responsive dashboard built on a real image-processing +
machine-learning backend.  No fake predictions, no fake metrics: everything
shown is computed from the actual dataset, trained model and artifacts.

Run::

    streamlit run app.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dataset_utils import (
    DEFAULT_DATA_DIR,
    DATASET_MISSING_MESSAGE,
    parse_class_label,
    scan_dataset,
    validate_dataset,
)
from disease_info import DISCLAIMER, get_disease_info
from feature_extraction import FEATURE_NAMES, NUM_FEATURES, extract_features, extract_feature_vector
from image_processing import (
    IMG_SIZE,
    SUPPORTED_EXTENSIONS,
    ImageProcessingError,
    image_properties,
    process_image,
)
from prediction import (
    MODEL_PATH,
    LABEL_ENCODER_PATH,
    METADATA_PATH,
    ModelNotTrainedError,
    build_prediction_report_csv,
    build_prediction_report_txt,
    model_files_present,
    predict_image,
)
from train_model import DEFAULT_ARTIFACTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ARTIFACTS_DIR = DEFAULT_ARTIFACTS_DIR
DATA_DIR = DEFAULT_DATA_DIR
STYLE_PATH = ASSETS_DIR / "style.css"

APP_NAME = "Smart Agriculture"
APP_TITLE = f"🌿 {APP_NAME}"
APP_SUBTITLE = "Plant Disease Detection System"

LOGO_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}
LOGO_NAME_HINTS = ("logo", "brand", "smart_agriculture", "smart-agriculture")
LOGO_SEARCH_DIRS = (ASSETS_DIR, PROJECT_ROOT, PROJECT_ROOT / "image", PROJECT_ROOT / "static")
PREFERRED_LOGO_NAMES = (
    "logo.png",
    "logo.jpg",
    "logo.jpeg",
    "logo.svg",
    "logo.webp",
    "smart_agriculture_logo.png",
    "smart-agriculture-logo.png",
    "smart_agriculture.png",
    "smart-agriculture.png",
    "brand.png",
)


def find_logo() -> Optional[Path]:
    """Locate a real logo file using paths relative to the project root.

    Streamlit may be launched from any working directory, so every candidate
    is resolved from ``PROJECT_ROOT`` rather than from the current directory.
    """
    for directory in LOGO_SEARCH_DIRS:
        if not directory.is_dir():
            continue
        for name in PREFERRED_LOGO_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        for candidate in sorted(directory.iterdir()):
            if not candidate.is_file() or candidate.suffix.lower() not in LOGO_EXTENSIONS:
                continue
            stem = candidate.stem.lower()
            if any(hint in stem for hint in LOGO_NAME_HINTS):
                return candidate
    return None


LOGO_PATH = find_logo()

_LOGO_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


@st.cache_data(show_spinner=False)
def logo_data_uri(path_str: str, _modified_ns: int) -> Optional[str]:
    """Return a base64 data URI for a logo file, or None if unreadable."""
    path = Path(path_str)
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data:
        return None
    mime = _LOGO_MIME_TYPES.get(path.suffix.lower(), "image/png")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def brand_mark_html(size: str = "sidebar") -> str:
    """Render the real logo when present, else a clean typographic badge.

    No logo image is fabricated. If no logo file exists, the dashboard uses a
    leaf badge until the user adds a real logo (for example
    ``assets/logo.png``). CSS keeps the original aspect ratio via
    ``height: fixed`` + ``width: auto`` + ``object-fit: contain``.
    """
    if LOGO_PATH is not None:
        try:
            modified_ns = LOGO_PATH.stat().st_mtime_ns
        except OSError:
            modified_ns = 0
        uri = logo_data_uri(str(LOGO_PATH), modified_ns)
        if uri:
            return (
                f'<span class="brand-logo-wrap brand-logo-wrap--{size}">'
                f'<img class="brand-logo brand-logo--{size}" src="{uri}" '
                f'alt="Smart Agriculture logo" />'
                f"</span>"
            )
    leaf = "🌿"
    return f'<span class="brand-mark brand-mark--{size}" aria-hidden="true">{leaf}</span>'


PAGES = [
    "Home Dashboard",
    "Disease Detection",
    "Image Processing",
    "Dataset Explorer",
    "Model Performance",
    "About Project",
]

ACCEPTED_TYPES = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------


def load_css() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", icon: str = "📊") -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-icon">{icon}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f"</div>"
    )


def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-header"><h2>{title}</h2>'
        f'<p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached data
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def cached_scan_dataset(data_dir: str):
    return scan_dataset(data_dir)


@st.cache_data(show_spinner=False)
def cached_metrics():
    path = ARTIFACTS_DIR / "metrics.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


@st.cache_data(show_spinner=False)
def cached_metadata():
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def model_is_trained() -> bool:
    return model_files_present(MODEL_PATH, LABEL_ENCODER_PATH)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f'<div class="sidebar-brand">'
            f'{brand_mark_html("sidebar")}'
            f'<div class="brand-copy">'
            f'<h1>{APP_NAME}</h1>'
            f'<p>{APP_SUBTITLE}</p>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        if LOGO_PATH is None:
            st.caption("Logo: add `assets/logo.png` to display your own logo.")
        st.markdown("---")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.markdown("---")

        # Live status
        info = cached_scan_dataset(str(DATA_DIR))
        st.markdown("**Dataset**")
        if info.is_valid:
            st.success(f"{info.total_images} images · {info.num_classes} classes")
        else:
            st.warning("Dataset not found")
        st.markdown("**Model**")
        if model_is_trained():
            st.success("Trained model ready")
            metrics = cached_metrics()
            if metrics and metrics.get("accuracy") is not None:
                st.metric("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        else:
            st.error("Model not trained")
            st.caption("Run `python train_model.py`")

        st.markdown("---")
        st.caption(f"Image size: {IMG_SIZE}×{IMG_SIZE} · Features: {NUM_FEATURES}")
        st.caption("© Smart Agriculture · MCA Project")
    return page


# ---------------------------------------------------------------------------
# Page: Home Dashboard
# ---------------------------------------------------------------------------


def page_home() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <span class="hero-kicker">AI-powered crop health</span>
            <h1>{APP_NAME}</h1>
            <p class="hero-sub">{APP_SUBTITLE}</p>
            <p class="hero-desc">
                An end-to-end image-processing &amp; machine-learning system that
                detects plant leaf diseases from uploaded images. It performs
                image enhancement, colour segmentation, feature extraction and
                Random-Forest classification on the PlantVillage dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    info = cached_scan_dataset(str(DATA_DIR))
    metrics = cached_metrics()
    trained = model_is_trained()

    total_images = info.total_images if info.is_valid else 0
    total_classes = info.num_classes if info.is_valid else 0
    accuracy = f"{metrics['accuracy'] * 100:.2f}%" if (metrics and metrics.get("accuracy") is not None) else "—"
    model_status = "Trained" if trained else "Not trained"

    cols = st.columns(4)
    cols[0].markdown(metric_card("Total dataset images", f"{total_images:,}", "PlantVillage", "🍃"), unsafe_allow_html=True)
    cols[1].markdown(metric_card("Disease classes", f"{total_classes}", "auto-detected", "🌱"), unsafe_allow_html=True)
    cols[2].markdown(metric_card("Model status", model_status, "Random Forest", "🤖"), unsafe_allow_html=True)
    cols[3].markdown(metric_card("Model accuracy", accuracy, "held-out test set", "🎯"), unsafe_allow_html=True)

    # Dataset instructions if missing
    if not info.is_valid:
        st.warning(DATASET_MISSING_MESSAGE)
    if not trained:
        st.info(
            "**Model not trained yet.** Once your PlantVillage dataset is in place, "
            "run `python train_model.py`. No predictions are shown until a real "
            "trained model exists."
        )

    section_header("How the system works", "End-to-end pipeline from leaf image to diagnosis")
    _render_pipeline()

    section_header("Image processing pipeline", "Six-stage enhancement & segmentation")
    stages = [
        ("1", "Load & RGB", "Decode any image → 3-channel RGB"),
        ("2", "Resize", f"Scale to {IMG_SIZE}×{IMG_SIZE}"),
        ("3", "Denoise", "Gaussian blur noise reduction"),
        ("4", "CLAHE", "Contrast-limited adaptive histogram equalization"),
        ("5", "Sharpen", "Unsharp-mask sharpening"),
        ("6", "HSV segment", "Green mask + background suppression"),
    ]
    scols = st.columns(3)
    for i, (num, title, desc) in enumerate(stages):
        scols[i % 3].markdown(
            f'<div class="pipeline-step"><span class="step-num">{num}</span>'
            f"<h4>{title}</h4><p>{desc}</p></div>",
            unsafe_allow_html=True,
        )

    section_header("Feature groups", f"{NUM_FEATURES} numeric features per image")
    fcols = st.columns(3)
    fcols[0].markdown(
        metric_card("Colour", "38", "mean RGB · HSV histogram · green/yellow/brown %", "🎨"),
        unsafe_allow_html=True,
    )
    fcols[1].markdown(
        metric_card("Texture", "4", "GLCM contrast · homogeneity · energy · correlation", "🧩"),
        unsafe_allow_html=True,
    )
    fcols[2].markdown(
        metric_card("Shape", "3", "contour area · perimeter · aspect ratio", "📐"),
        unsafe_allow_html=True,
    )


def _render_pipeline() -> None:
    steps = ["Upload image", "Enhance & segment", "Extract features", "Random Forest", "Diagnosis + confidence"]
    html = '<div class="flow">'
    for i, s in enumerate(steps):
        html += f'<div class="flow-node">{s}</div>'
        if i < len(steps) - 1:
            html += '<div class="flow-arrow">→</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: Disease Detection
# ---------------------------------------------------------------------------


def page_disease_detection() -> None:
    section_header("Disease Detection", "Upload a leaf image and get an AI-powered diagnosis")

    if not model_is_trained():
        st.error(
            "**No trained model available.** Predictions are disabled to avoid "
            "showing fake results. Run `python train_model.py`."
        )
        st.markdown(
            "1. Place the PlantVillage dataset in `data/PlantVillage/`.\n"
            "2. Run `python train_model.py`.\n"
            "3. Reload this page."
        )
        return

    uploaded = st.file_uploader(
        "Upload a leaf image",
        type=ACCEPTED_TYPES,
        help="Supported: " + ", ".join(ACCEPTED_TYPES),
    )

    if uploaded is None:
        st.markdown(
            '<div class="empty-state">📤<br>No image uploaded yet. '
            "Drop a leaf image above to begin.</div>",
            unsafe_allow_html=True,
        )
        return

    # Validate the uploaded file
    raw = uploaded.getvalue()
    if not raw:
        st.error("The uploaded file is empty. Please choose a valid image.")
        return

    try:
        processed = process_image(raw, size=(IMG_SIZE, IMG_SIZE))
    except ImageProcessingError as exc:
        st.error(f"Could not read the image: {exc}")
        return

    col_img, col_info = st.columns([1, 1])
    with col_img:
        st.image(processed.original, caption=f"Uploaded: {uploaded.name}", use_column_width=True)
    with col_info:
        props = image_properties(processed.original)
        st.markdown("**Image properties**")
        st.json(
            {
                "filename": uploaded.name,
                "width": props["width"],
                "height": props["height"],
                "channels": props["channels"],
                "format": Path(uploaded.name).suffix.lower(),
            }
        )

    detect = st.button("🔍 Detect Disease", type="primary", use_container_width=True)

    if not detect:
        return

    try:
        with st.spinner("Analyzing leaf image..."):
            result = predict_image(processed, top_k=3)
    except ModelNotTrainedError as exc:
        st.error(str(exc))
        return
    except ImageProcessingError as exc:
        st.error(f"Image processing failed: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - never crash the UI
        st.error(f"Prediction failed: {exc}")
        return

    st.success("Analysis complete.")

    if result.low_confidence:
        st.warning(
            f"Low-confidence prediction ({result.confidence_percentage:.2f}%). "
            "The model is unsure about this image: it may differ from the "
            "PlantVillage training photos (background, lighting, angle). "
            "Treat this result with caution and, if possible, upload a photo "
            "with a plain, uniform background in good light."
        )

    # ---- Headline result ----------------------------------------------------
    status_color = "#2e7d32" if result.is_healthy else "#c62828"
    st.markdown(
        f"""
        <div class="result-card" style="border-left:6px solid {status_color};">
            <h3>{result.predicted_class}</h3>
            <p><b>Plant:</b> {result.plant_name} &nbsp;·&nbsp;
               <b>Disease:</b> {result.disease_name} &nbsp;·&nbsp;
               <b>Status:</b> <span style="color:{status_color};font-weight:700;">{result.status}</span></p>
            <p><b>Confidence:</b> {result.confidence_percentage:.2f}%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(metric_card("Plant name", result.plant_name, "", "🌿"), unsafe_allow_html=True)
    r2.markdown(metric_card("Disease", result.disease_name, "", "🦠"), unsafe_allow_html=True)
    r3.markdown(metric_card("Status", result.status, "", "✅" if result.is_healthy else "⚠️"), unsafe_allow_html=True)
    r4.markdown(metric_card("Confidence", f"{result.confidence_percentage:.2f}%", "", "🎯"), unsafe_allow_html=True)

    st.progress(min(max(result.confidence, 0.0), 1.0), text=f"Confidence: {result.confidence_percentage:.2f}%")

    # ---- Top 3 --------------------------------------------------------------
    section_header("Top 3 predictions", "Highest-probability classes")
    top_df = pd.DataFrame(
        [{"Class": t["class"], "Probability": t["probability"], "Percentage": t["percentage"]} for t in result.top_k]
    )
    fig = px.bar(
        top_df,
        x="Percentage",
        y="Class",
        orientation="h",
        text=top_df["Percentage"].map(lambda v: f"{v:.2f}%"),
        color="Percentage",
        color_continuous_scale="Greens",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=300, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    # ---- Disease information + prevention -----------------------------------
    section_header("Disease information", "Basic, non-chemical guidance")
    st.markdown(f"**{result.disease_info}**")
    if result.prevention:
        st.markdown("**Basic prevention suggestions**")
        for tip in result.prevention:
            st.markdown(f"- {tip}")
    st.warning(DISCLAIMER)

    # ---- Download report ----------------------------------------------------
    section_header("Download prediction report")
    csv_bytes = build_prediction_report_csv(result)
    txt_str = build_prediction_report_txt(result)
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download CSV report",
        data=csv_bytes,
        file_name="prediction_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Download TXT report",
        data=txt_str,
        file_name="prediction_report.txt",
        mime="text/plain",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Page: Image Processing
# ---------------------------------------------------------------------------


def page_image_processing() -> None:
    section_header("Image Processing", "Complete enhancement & segmentation pipeline")

    uploaded = st.file_uploader("Upload an image", type=ACCEPTED_TYPES, key="proc_upload")
    if uploaded is None:
        st.markdown(
            '<div class="empty-state">🖼️<br>Upload an image to run the pipeline.</div>',
            unsafe_allow_html=True,
        )
        return

    raw = uploaded.getvalue()
    if not raw:
        st.error("The uploaded file is empty.")
        return

    run = st.button("▶️ Run complete image processing pipeline", type="primary")

    try:
        processed = process_image(raw, size=(IMG_SIZE, IMG_SIZE))
    except ImageProcessingError as exc:
        st.error(f"Could not process image: {exc}")
        return

    if run:
        with st.spinner("Running pipeline..."):
            processed = process_image(raw, size=(IMG_SIZE, IMG_SIZE))
        st.success("Pipeline complete.")

    ordered = [
        ("1. Original image", processed.original),
        ("2. Resized image", processed.resized),
        ("3. Noise removed (Gaussian)", processed.denoised),
        ("4. Enhanced (CLAHE + sharpen)", processed.enhanced),
        ("5. HSV segmented (green mask)", processed.hsv_segmented),
        ("6. Final processed image", processed.final),
    ]

    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (title, img) in zip(cols, ordered[row_start : row_start + 3]):
            col.image(img, caption=title, use_column_width=True)

    # ---- Properties ---------------------------------------------------------
    section_header("Image properties", "Original vs processed")
    props_original = image_properties(processed.original)
    props_final = image_properties(processed.final)
    pcol1, pcol2 = st.columns(2)
    pcol1.markdown("**Original**")
    pcol1.json(props_original)
    pcol2.markdown("**Final processed**")
    pcol2.json(props_final)

    # ---- Features -----------------------------------------------------------
    section_header("Extracted features", f"{NUM_FEATURES} numeric features")
    features = extract_features(processed)
    vector = extract_feature_vector(processed)
    st.caption(f"Feature vector length: **{len(vector)}**")

    feat_df = pd.DataFrame({"feature": list(features.keys()), "value": list(features.values())})
    st.dataframe(feat_df, use_container_width=True, hide_index=True, height=420)

    c1, c2, c3 = st.columns(3)
    c1.metric("Green pixels", f"{features['green_pixel_percentage']:.2f}%")
    c2.metric("Yellow pixels", f"{features['yellow_pixel_percentage']:.2f}%")
    c3.metric("Brown pixels", f"{features['brown_pixel_percentage']:.2f}%")

    # downloadable feature vector
    csv_buf = feat_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download features (CSV)", data=csv_buf, file_name="features.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Page: Dataset Explorer
# ---------------------------------------------------------------------------


def page_dataset_explorer() -> None:
    section_header("Dataset Explorer", "PlantVillage dataset statistics")

    ok, message = validate_dataset(DATA_DIR)
    info = cached_scan_dataset(str(DATA_DIR))

    if not info.is_valid:
        st.warning(message)
        return

    # ---- Totals -------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("Total images", f"{info.total_images:,}", "", "🖼️"), unsafe_allow_html=True)
    c2.markdown(metric_card("Number of classes", f"{info.num_classes}", "", "🌱"), unsafe_allow_html=True)
    plants = sorted({c.plant for c in info.classes})
    c3.markdown(metric_card("Distinct plants", f"{len(plants)}", "", "🌿"), unsafe_allow_html=True)

    per_class = pd.DataFrame(
        [{"class": c.name, "plant": c.plant, "disease": c.disease,
          "is_healthy": c.is_healthy, "images": c.num_images} for c in info.classes]
    ).sort_values("images", ascending=False).reset_index(drop=True)

    # ---- Images per class ---------------------------------------------------
    section_header("Images per class", "")
    fig = px.bar(per_class, x="class", y="images", color="plant", height=420)
    fig.update_layout(xaxis_tickangle=-45, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(per_class, use_container_width=True, hide_index=True)

    # ---- Plant-wise + disease-wise -----------------------------------------
    left, right = st.columns(2)
    with left:
        section_header("Plant-wise distribution", "")
        plant_df = per_class.groupby("plant", as_index=False)["images"].sum().sort_values("images", ascending=False)
        fig_p = px.pie(plant_df, names="plant", values="images", hole=0.4, height=380)
        st.plotly_chart(fig_p, use_container_width=True)
    with right:
        section_header("Disease-wise distribution", "")
        disease_df = per_class.copy()
        disease_df["status"] = np.where(disease_df["is_healthy"], "Healthy", "Diseased")
        status_df = disease_df.groupby("status", as_index=False)["images"].sum()
        fig_d = px.pie(status_df, names="status", values="images", hole=0.4, height=380,
                       color="status", color_discrete_map={"Healthy": "#2e7d32", "Diseased": "#c62828"})
        st.plotly_chart(fig_d, use_container_width=True)

    # disease counts bar (excluding healthy)
    section_header("Disease-wise counts", "Number of images per disease label")
    dis_df = per_class.groupby("disease", as_index=False)["images"].sum().sort_values("images", ascending=False)
    fig_dis = px.bar(dis_df, x="disease", y="images", color="images", color_continuous_scale="Greens", height=380)
    fig_dis.update_layout(xaxis_tickangle=-45, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_dis, use_container_width=True)

    # ---- Sample images ------------------------------------------------------
    section_header("Dataset sample images", "One preview per class")
    sample_classes = info.classes
    for row_start in range(0, len(sample_classes), 4):
        cols = st.columns(4)
        for col, cinfo in zip(cols, sample_classes[row_start : row_start + 4]):
            try:
                col.image(str(cinfo.image_paths[0]), caption=cinfo.name, use_column_width=True)
            except Exception:  # noqa: BLE001 - skip unreadable previews
                col.warning(f"Cannot preview {cinfo.name}")


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------


def page_model_performance() -> None:
    section_header("Model Performance", "Actual evaluation results on the held-out test set")

    if not model_is_trained():
        st.info(
            "**Training has not been completed.** No metrics are shown (nothing is "
            "faked). Train the model first:\n\n"
            "1. Add PlantVillage to `data/PlantVillage/`.\n"
            "2. Run `python train_model.py`.\n"
            "3. Reload this page."
        )
        return

    metrics = cached_metrics()
    metadata = cached_metadata()

    if metrics is None:
        st.warning(
            "Model files exist but `artifacts/metrics.json` is missing. "
            "Re-run `python train_model.py` to regenerate evaluation artifacts."
        )
        metrics = {}

    acc = metrics.get("accuracy")
    prec = metrics.get("precision", metrics.get("precision_weighted"))
    rec = metrics.get("recall", metrics.get("recall_weighted"))
    f1 = metrics.get("f1_score", metrics.get("f1_weighted"))

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Accuracy", f"{acc * 100:.2f}%" if acc is not None else "—", "", "🎯"), unsafe_allow_html=True)
    c2.markdown(metric_card("Precision", f"{prec * 100:.2f}%" if prec is not None else "—", "weighted", "✅"), unsafe_allow_html=True)
    c3.markdown(metric_card("Recall", f"{rec * 100:.2f}%" if rec is not None else "—", "weighted", "🔁"), unsafe_allow_html=True)
    c4.markdown(metric_card("F1-score", f"{f1 * 100:.2f}%" if f1 is not None else "—", "weighted", "⚖️"), unsafe_allow_html=True)

    # ---- Confusion matrix ---------------------------------------------------
    section_header("Confusion matrix", "Interactive heatmap")
    cm_csv = ARTIFACTS_DIR / "confusion_matrix.csv"
    cm_png = ARTIFACTS_DIR / "confusion_matrix.png"
    shown = False
    if cm_csv.exists():
        try:
            cm_df = pd.read_csv(cm_csv, index_col=0)
            fig = px.imshow(
                cm_df.values,
                x=list(cm_df.columns),
                y=list(cm_df.index),
                color_continuous_scale="Greens",
                labels=dict(x="Predicted", y="True", color="Count"),
                text_auto=True,
                aspect="auto",
            )
            fig.update_layout(height=max(400, 22 * len(cm_df) + 200), margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)
            shown = True
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not render interactive confusion matrix: {exc}")
    if not shown and cm_png.exists():
        st.image(str(cm_png), caption="Confusion matrix", use_column_width=True)
    elif not shown:
        st.info("Confusion matrix not found. Re-run training.")

    # ---- Classification report ---------------------------------------------
    section_header("Classification report", "Per-class precision / recall / F1")
    report_csv = ARTIFACTS_DIR / "classification_report.csv"
    if report_csv.exists():
        try:
            report_df = pd.read_csv(report_csv)
            st.dataframe(report_df, use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not load classification report: {exc}")
    else:
        st.info("Classification report not found. Re-run training.")

    # ---- Model information --------------------------------------------------
    section_header("Model information", "")
    hp = metrics.get("hyperparameters", metadata.get("hyperparameters", {}))
    info_table = {
        "Model type": metrics.get("model", metadata.get("model", "RandomForestClassifier")),
        "Number of trees": hp.get("n_estimators", "—"),
        "Max depth": hp.get("max_depth", "—"),
        "Max features": hp.get("max_features", "—"),
        "Class weight": hp.get("class_weight", "—"),
        "Random state": hp.get("random_state", "—"),
        "Number of classes": metrics.get("n_classes", metadata.get("n_classes", "—")),
        "Number of features": metrics.get("n_features", metadata.get("n_features", NUM_FEATURES)),
        "Training samples": metrics.get("n_train_samples", "—"),
        "Testing samples": metrics.get("n_test_samples", "—"),
        "Total samples": metrics.get("n_total_samples", metadata.get("n_total_samples", "—")),
        "Stratified split": metrics.get("stratified_split", "—"),
        "Images skipped": metrics.get("num_images_skipped", "—"),
        "Training time (s)": metrics.get("training_seconds", "—"),
        "Trained at (UTC)": metrics.get("timestamp_utc", metadata.get("trained_at_utc", "—")),
    }
    st.table(pd.DataFrame(list(info_table.items()), columns=["Property", "Value"]))

    classes = metrics.get("classes", metadata.get("classes", []))
    if classes:
        with st.expander(f"Class names ({len(classes)})"):
            st.write(classes)


# ---------------------------------------------------------------------------
# Page: About Project
# ---------------------------------------------------------------------------


def page_about() -> None:
    section_header("About Project", "Smart Agriculture · Plant Disease Detection System")

    st.markdown(
        """
### Project objective
Develop an image-processing and machine-learning system that detects plant leaf
diseases from uploaded images. The system performs **image enhancement**,
**colour segmentation**, **feature extraction** and **classification** using a
Random Forest model trained on the **PlantVillage** dataset.

### Problem statement
Plant diseases reduce crop yield and quality. Early, accurate identification of
leaf diseases helps farmers act quickly. Manual inspection is slow and requires
expertise; this system provides automated visual screening from a leaf photo.

### Proposed solution
A modular pipeline: robust image loading → CLAHE + sharpening → HSV green
segmentation + background suppression → numeric feature extraction (colour,
GLCM texture, shape) → Random Forest classification with confidence and top-3
predictions. A Streamlit dashboard exposes detection, image-processing
visualisation, dataset exploration, model performance and documentation.
"""
    )

    section_header("Technologies used", "")
    techs = [
        "Python", "Streamlit", "OpenCV", "NumPy", "Pandas", "Scikit-learn",
        "Scikit-image", "Matplotlib", "Plotly", "Joblib", "Pillow",
    ]
    st.markdown(" ".join(f'<span class="chip">{t}</span>' for t in techs), unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
### Machine-learning workflow
1. Scan PlantVillage class folders (all classes auto-detected).
2. Validate + preprocess every image (identical pipeline for train & predict).
3. Extract 45 numeric features per image.
4. Encode labels (`LabelEncoder`).
5. Stratified 80/20 train/test split.
6. Train `RandomForestClassifier`.
7. Evaluate accuracy / precision / recall / F1, confusion matrix, classification report.
8. Persist model + label encoder + metadata; load for inference.
"""
        )
    with col2:
        st.markdown(
            """
### Image-processing techniques
- Robust loading (path / bytes / file-like / PIL / NumPy), corrupted-image handling.
- Resize to 256×256, RGB conversion.
- Gaussian-blur noise reduction.
- CLAHE contrast enhancement (LAB luminance).
- Unsharp-mask sharpening.
- HSV conversion + green-leaf masking.
- Background suppression with safe fallback.
- GLCM texture, colour histograms, contour shape features.
"""
        )

    st.markdown(
        """
### Future scope
- Larger / multi-source datasets and transfer-learning backbones (e.g. CNNs).
- Real-time mobile / edge deployment and multilingual UI.
- Severity grading and spatial localisation of lesions.
- Integration with agricultural advisory services.
- Continuous retraining pipeline with model versioning.

### Safety note
"""
        + DISCLAIMER
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} · {APP_SUBTITLE}",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()

    st.markdown(
        f'<div class="top-bar">'
        f'<div class="top-bar-brand">'
        f'{brand_mark_html("header")}'
        f'<div class="brand-text">'
        f'<span class="brand">{APP_NAME}</span>'
        f'<span class="brand-sub">{APP_SUBTITLE}</span>'
        f'</div></div>'
        f'<span class="top-bar-tag">AI Crop Health</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    page = render_sidebar()

    if page == "Home Dashboard":
        page_home()
    elif page == "Disease Detection":
        page_disease_detection()
    elif page == "Image Processing":
        page_image_processing()
    elif page == "Dataset Explorer":
        page_dataset_explorer()
    elif page == "Model Performance":
        page_model_performance()
    elif page == "About Project":
        page_about()
    else:  # pragma: no cover
        page_home()


if __name__ == "__main__":
    main()

