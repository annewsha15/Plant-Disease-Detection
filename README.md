# 🌿 Smart Agriculture – Plant Disease Detection Using Leaf Image Processing

A **complete, working, professional MCA-level** image-processing and
machine-learning system that detects plant leaf diseases from uploaded images.
It performs **image enhancement**, **colour segmentation**, **feature
extraction** and **classification** with a **Random Forest** model trained on
the **PlantVillage** dataset, exposed through a polished **Streamlit**
dashboard.

> No fake predictions. No hardcoded accuracy. Every metric shown is computed
> from a real trained model on a held-out test set. No unsupported chemical
> treatment recommendations are provided.

---

## Table of contents

- [Project overview](#project-overview)
- [Objectives](#objectives)
- [Features](#features)
- [Technologies](#technologies)
- [Project structure](#project-structure)
- [Dataset download & setup](#dataset-download--setup)
- [Installation](#installation)
- [Model training](#model-training)
- [Run the application](#run-the-application)
- [Image processing explanation](#image-processing-explanation)
- [Feature extraction](#feature-extraction)
- [Machine-learning workflow](#machine-learning-workflow)
- [Evaluation metrics](#evaluation-metrics)
- [Testing](#testing)
- [Disease information & safety](#disease-information--safety)
- [Limitations](#limitations)
- [Future scope](#future-scope)
- [Windows compatibility](#windows-compatibility)

---

## Project overview

Early and accurate identification of plant diseases is critical for protecting
crop yield and quality. Manual inspection is slow and requires expertise. This
project builds an **end-to-end pipeline**: robust image loading → image
enhancement → colour segmentation → numeric feature extraction → supervised
classification, wrapped in a responsive web UI.

The **same** preprocessing + feature-extraction code path is used for both
**training** and **inference**, guaranteeing identical feature vectors (this is
enforced in code and verified by automated tests).

## Objectives

- Detect plant leaf diseases from images with real image processing.
- Perform image enhancement, HSV colour segmentation, feature extraction and ML
  classification.
- Train a **Random Forest** classifier on **all** PlantVillage classes
  (automatically discovered; nothing hardcoded).
- Report **actual** accuracy, precision, recall, F1, confusion matrix and
  classification report.
- Provide a professional, responsive dashboard with clear empty/error states.

## Features

- **Robust image loading**: path / raw bytes / file-like (e.g. Streamlit
  uploads) / PIL / NumPy; corrupted-image and unsupported-format handling.
- **Image enhancement**: resize 256×256, RGB, Gaussian-blur denoising, **CLAHE**,
  sharpening.
- **Colour segmentation**: HSV conversion, green-leaf masking, background
  suppression with safe fallback.
- **Feature extraction**: 45 numeric features (colour + GLCM texture + shape).
- **Random Forest** classifier with `predict_proba` confidence and **top-3**.
- **Plant + disease parsing** from `Plant___Disease` labels; healthy/diseased.
- **Prediction report** download (CSV / TXT).
- **Six-page dashboard** (see below), custom green/white CSS, responsive.
- **Dataset validation** + clear instructions when data/model are missing.
- **Persistence** with Joblib; class names + metadata saved.
- **Tests** for loading, resizing, enhancement, segmentation, features,
  training, loading, prediction, and equal feature lengths.

### Dashboard pages

1. **Home Dashboard** – intro, live counts, model status, accuracy, pipeline.
2. **Disease Detection** – upload, detect, plant/disease/status, confidence,
   top-3, info, prevention, download report.
3. **Image Processing** – original / resized / denoised / enhanced /
   HSV-segmented / final (side-by-side), properties, feature table.
4. **Dataset Explorer** – totals, images-per-class, plant-wise & disease-wise
   Plotly bar + pie, sample images.
5. **Model Performance** – accuracy/precision/recall/F1, confusion-matrix
   heatmap, classification report, model info (or instructions if untrained).
6. **About Project** – objective, problem, solution, tech, workflow, techniques,
   future scope.

## Technologies

Python · Streamlit · OpenCV · NumPy · Pandas · Scikit-learn · Scikit-image ·
Matplotlib · Plotly · Joblib · Pillow (+ pytest for tests). No unnecessary
extra dependencies.

## Project structure

```
plant_disease_detection/
├── app.py                 # Streamlit application (6-page dashboard)
├── train_model.py         # Random-Forest training + evaluation + persistence
├── image_processing.py    # loading, enhancement, HSV segmentation pipeline
├── feature_extraction.py  # colour + GLCM texture + shape -> fixed vector
├── prediction.py          # load model, predict, top-k, reports
├── dataset_utils.py       # PlantVillage scanning + validation + label parsing
├── disease_info.py        # non-chemical disease info & prevention
├── verify_model.py        # re-evaluate the saved model via the prediction path
├── requirements.txt
├── README.md
├── data/
│   └── PlantVillage/      # <-- put dataset here (class folders)
├── models/                # plant_disease_model.pkl, label_encoder.pkl, metadata
├── artifacts/             # metrics.json, classification_report.csv, confusion_matrix.png
├── reports/               # optional generated reports
├── assets/
│   └── style.css          # agricultural green/white theme
└── tests/
    ├── conftest.py
    └── test_project.py
```

## Dataset download & setup

Uses the **PlantVillage** dataset. Supported image extensions:
`.jpg .jpeg .png .bmp .webp .tif .tiff .ppm .pgm .gif`.

**Standard layout** — every immediate subfolder of `data/PlantVillage/` that
contains images is treated as a class (all classes discovered automatically):

```
data/PlantVillage/
    Apple___Apple_scab/
    Apple___Black_rot/
    Apple___healthy/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___healthy/
    Potato___Early_blight/
    Potato___Late_blight/
    Potato___healthy/
    ... (any additional classes work too)
```

**Download** (choose one) and extract so images land in class folders under
`data/PlantVillage/`:

- Kaggle (color): <https://www.kaggle.com/datasets/emmarex/plantvillage>
- Kaggle (new plant diseases): <https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset>
- GitHub mirror: <https://github.com/spMohanty/PlantVillage-Dataset>

If the dataset is missing, the app shows clear download instructions and no
predictions are produced. Dataset size (images + classes) is shown in the app.

## Installation

```bash
# 1. Clone / open the project, then cd into it
cd plant_disease_detection

# 2. Create + activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Windows note:** use `python` (not `python3`) on Windows. If `opencv-python`
> has trouble, install `opencv-python-headless` instead. No internet download
> of datasets happens automatically; you add PlantVillage yourself.

## Model training

```bash
python train_model.py
```

Common options:

```bash
python train_model.py \
    --data-dir data/PlantVillage \
    --max-images-per-class 500 \
    --test-size 0.2 \
    --n-estimators 200 \
    --max-depth none \
    --random-state 42 \
    --n-jobs -1
```

`--max-images-per-class` caps images per class (memory/time); `0` = no limit.
Training prints progress, splits **80/20** with **stratified** splitting where
possible, evaluates on the held-out test set, and writes:

- `models/plant_disease_model.pkl` – trained `RandomForestClassifier`
- `models/label_encoder.pkl` – fitted `LabelEncoder`
- `models/model_metadata.json` – classes, feature names, hyperparameters, metrics
- `artifacts/metrics.json`
- `artifacts/classification_report.csv`
- `artifacts/confusion_matrix.png`
- `artifacts/confusion_matrix.csv`

## Run the application

```bash
streamlit run app.py
```

Then open the URL printed (typically <http://localhost:8501>). On Windows:
`python -m streamlit run app.py` also works. Until `models/plant_disease_model.pkl`
+ `models/label_encoder.pkl` exist, **Disease Detection is disabled** with a
helpful message (no fake output).

## Image processing explanation

Every image (training or inference) goes through `process_image()`:

1. **Load + RGB** – decode any source to 3-channel `uint8`; handle corrupted
   files; validate extensions.
2. **Resize** – to **256×256** (`IMG_SIZE`).
3. **Denoise** – **Gaussian blur**.
4. **Contrast enhancement** – **CLAHE** on the LAB luminance channel
   (`clipLimit=2.0`, `tileGridSize=8×8`).
5. **Sharpen** – unsharp masking.
6. **HSV conversion** + **green-leaf segmentation** (HSV mask).
7. **Background suppression** – leaf mask; safe fallback to full frame.

Returns six images: `original`, `resized`, `denoised`, `enhanced`,
`hsv_segmented`, `final`. `final` is what features are extracted from.

## Feature extraction

Fixed-length **45**-feature numeric vector (`FEATURE_NAMES` order), all finite
(NaN/Inf → 0):

**Colour (38)**
- mean R, mean G, mean B (3)
- normalised **HSV histogram**: 16 hue + 8 saturation + 8 value bins (32)
- **green / yellow / brown pixel percentage** (3)

**Texture – GLCM (4)** on 32-level grayscale, distances=[1], angles
0/45/90/135°, averaged: `contrast`, `homogeneity`, `energy`, `correlation`.

**Shape (3)** from largest contour of the leaf mask: `contour_area`,
`contour_perimeter`, `aspect_ratio`. Zeros when no contour is found.

The identical `process_image` + `extract_feature_vector` path is used in
training and prediction; `model.n_features_in_` is checked at inference. A test
asserts **training and prediction vectors have exactly the same length**.

## Machine-learning workflow

1. Scan + validate PlantVillage; discover all class folders.
2. Extract features per image (robust; skip + log corrupted images).
3. Encode labels with `sklearn.preprocessing.LabelEncoder`.
4. **Stratified 80/20** `train_test_split` (fallback when a class has <2 samples).
5. Train `sklearn.ensemble.RandomForestClassifier`
   (`n_estimators=200`, `max_features='sqrt'`, `class_weight='balanced'`,
   `random_state=42`, `n_jobs=-1`, tunable).
6. Evaluate on held-out test data.
7. Persist model + encoder + metadata; expose inference.

## Evaluation metrics

Computed on the **held-out 20% test set** (never faked):

- **Accuracy**
- **Precision**, **Recall**, **F1-score** (weighted + macro; per-class in
  `classification_report.csv`)
- **Confusion matrix** (`confusion_matrix.png` + `confusion_matrix.csv`)
- **Classification report**

See `artifacts/metrics.json`. The app shows **actual** values or instructions
if untrained. No fixed accuracy is claimed.

## Testing

```bash
python -m pytest tests -q
# or
python tests/test_project.py

# verify the saved model through the real app prediction path
python verify_model.py                 # 30 images per class
python verify_model.py --sample-per-class 0   # every image (slow)
```

Verifies: image loading (path/bytes/PIL/NumPy; corrupted; unsupported),
resizing, CLAHE + sharpening, HSV segmentation, six-stage pipeline, feature
extraction length + finiteness, no-contour handling, dataset scanning, label
parsing, **model training**, **model loading**, **prediction output**, missing
model error, `max_images_per_class`, and **training & prediction produce feature
vectors of exactly the same length**. Tests use a tiny synthetic temp dataset
(test fixtures only; never used to fake app results).

## Disease information & safety

Short, factual disease notes + **basic non-chemical prevention** only. **No
chemical, pesticide or fungicide treatment is recommended.** Always consult a
qualified agricultural extension officer / plant pathologist. This is automated
visual screening, **not** a substitute for professional diagnosis.

## Limitations

- Accuracy depends on dataset size/quality; synthetic tests are not accuracy
  benchmarks.
- Trained on PlantVillage leaf images; real-world field photos (lighting,
  angle, background, other species) may differ.
- Detects patterns associated with classes present in training; it cannot
  identify novel diseases, and it is **not** a treatment recommendation engine.
- Confidence is model probability, not a guarantee.
- Compute time grows with dataset size; use `--max-images-per-class`.

## Future scope

- Larger / multi-source datasets; transfer-learning CNNs; severity grading.
- Lesion localisation / segmentation output.
- Real-time mobile/edge deployment; multilingual UI.
- Model versioning + continuous retraining pipeline.
- Integration with agricultural advisory services.

## Windows compatibility

- Uses `pathlib` + `os`-safe paths; relative project-rooted paths.
- `matplotlib` uses the non-interactive **Agg** backend.
- No shell-only syntax; commands above work in PowerShell and CMD.
- UTF-8 file I/O. Use `python` on Windows.
