"""Dataset discovery and validation for the PlantVillage dataset.

Standard PlantVillage layout::

    data/PlantVillage/
        Apple___Apple_scab/        image files...
        Apple___Black_rot/         image files...
        Apple___healthy/           image files...
        Tomato___Early_blight/     ...
        ...

The dataset directory (``data/PlantVillage`` by default) is the canonical
location.  It is checked **first**; if it contains no class folders the
project is searched automatically for a PlantVillage-style dataset that is
already on disk (e.g. an extra wrapper folder such as
``PlantVillage/PlantVillage/...`` or images uploaded under another folder
inside the project).  **Nothing is ever moved, renamed, copied or deleted** -
images are read in place.

Every sub-folder that contains at least one supported image file is treated as
a **class**.  All classes are discovered automatically; nothing is hardcoded.
A class folder nested one (or a few) levels deep inside a wrapper folder is
found too, and duplicate class folders are de-duplicated by name.  Nothing in
this module downloads data - if the dataset is missing, callers receive a
clear, actionable message.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from image_processing import SUPPORTED_EXTENSIONS

PROJECT_ROOT = Path(__file__).resolve().parent

#: Canonical dataset directory.  ``data/PlantVillage/<class>/*.jpg`` etc.
#: Always checked first; images placed here are used directly.
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "PlantVillage"

#: Folder names that are pruned when auto-searching the project for a dataset.
_JUNK_DIR_NAMES = frozenset(
    {
        ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".idea", ".vscode", "node_modules", "venv", ".venv",
        "env", ".env", "dist", "build", "models", "artifacts", "reports",
        "tests", "test", "assets", ".cache", "site-packages", "__MACOSX",
    }
)

#: Conventional dataset roots checked first during auto-discovery (relative to
#: the project root).  ``data/PlantVillage`` itself is checked beforehand.
_KNOWN_DATASET_ROOTS = (
    "data/PlantVillage",
    "data/plantvillage",
    "data/Plantvillage",
    "PlantVillage",
    "plantvillage",
    "image/Root/PlantVillage",
    "image/Root/plantvillage",
    "image/PlantVillage",
    "image/plantvillage",
    "image/Root",
    "image",
    "data",
    "datasets",
    "dataset",
)

#: Maximum directory depth searched for a wrapped dataset layout.
_NESTED_MAX_DEPTH = 4

#: Clear instructions shown when the dataset is missing / empty.
DATASET_MISSING_MESSAGE = (
    "PlantVillage dataset not found.\n\n"
    "To use this project you must download the **PlantVillage** dataset and "
    "extract it so that images live in class folders under:\n\n"
    f"    {DEFAULT_DATA_DIR}\n\n"
    "Example structure:\n"
    "    data/PlantVillage/Apple___Apple_scab/*.jpg\n"
    "    data/PlantVillage/Apple___Black_rot/*.jpg\n"
    "    data/PlantVillage/Apple___healthy/*.jpg\n"
    "    data/PlantVillage/Tomato___Early_blight/*.jpg\n"
    "    data/PlantVillage/Tomato___healthy/*.jpg\n"
    "    ...\n\n"
    "Download PlantVillage from one of:\n"
    "  - Kaggle: https://www.kaggle.com/datasets/emmarex/plantvillage\n"
    "  - Kaggle (color): https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset\n"
    "  - GitHub mirror: https://github.com/spMohanty/PlantVillage-Dataset\n\n"
    "Supported image extensions: " + ", ".join(sorted(SUPPORTED_EXTENSIONS)) + "\n"
    "After extracting, re-run `python train_model.py`."
)


@dataclass
class ClassInfo:
    """Information about a single dataset class folder."""

    name: str
    folder: Path
    image_paths: list[Path] = field(default_factory=list)

    @property
    def num_images(self) -> int:
        return len(self.image_paths)

    @property
    def plant(self) -> str:
        return parse_class_label(self.name)[0]

    @property
    def disease(self) -> str:
        return parse_class_label(self.name)[1]

    @property
    def is_healthy(self) -> bool:
        return parse_class_label(self.name)[2]


@dataclass
class DatasetInfo:
    """Validated summary of a dataset directory."""

    data_dir: Path
    classes: list[ClassInfo] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def total_images(self) -> int:
        return sum(c.num_images for c in self.classes)

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def images_per_class(self) -> dict[str, int]:
        return {c.name: c.num_images for c in self.classes}

    @property
    def exists(self) -> bool:
        return self.data_dir.exists()

    @property
    def is_valid(self) -> bool:
        """A usable dataset has >=1 class and >=1 image."""
        return self.num_classes >= 1 and self.total_images >= 1


def list_images(folder: Union[str, Path]) -> list[Path]:
    """Return sorted supported image files directly inside *folder*.

    Never raises: unreadable directories / broken links yield an empty list.
    Both lower- and upper-case extensions (e.g. ``.jpg`` / ``.JPG``) match.
    """
    folder = Path(folder)
    try:
        if not folder.is_dir():
            return []
        children = list(folder.iterdir())
    except OSError:
        return []
    images: list[Path] = []
    for p in children:
        try:
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                images.append(p)
        except OSError:
            continue
    return sorted(images, key=lambda p: p.name.lower())


def _is_class_dir(path: Path) -> bool:
    return bool(list_images(path))


def _sorted_subdirs(root: Path) -> list[Path]:
    try:
        children = list(root.iterdir())
    except OSError:
        return []
    out: list[Path] = []
    for c in children:
        try:
            if c.is_dir() and c.name not in _JUNK_DIR_NAMES:
                out.append(c)
        except OSError:
            continue
    return sorted(out, key=lambda p: p.name.lower())


def _scan_immediate(root: Path) -> list[ClassInfo]:
    """Class folders that are *immediate* children of *root* containing images."""
    classes: list[ClassInfo] = []
    for child in _sorted_subdirs(root):
        images = list_images(child)
        if images:
            classes.append(ClassInfo(name=child.name, folder=child, image_paths=images))
    return classes


def _scan_nested(root: Path, max_depth: int = _NESTED_MAX_DEPTH) -> list[ClassInfo]:
    """Find class folders nested inside wrapper folder(s) under *root*.

    Breadth-first; shallowest match wins for duplicate class names; a folder
    is not descended into once it is recognised as a class folder; results are
    de-duplicated by (lower-cased) class name.
    """
    found: dict[str, ClassInfo] = {}
    queue: list[tuple[Path, int]] = [(Path(root), 0)]
    while queue:
        current, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        for child in _sorted_subdirs(current):
            images = list_images(child)
            key = child.name.lower()
            if images:
                if key not in found:
                    found[key] = ClassInfo(name=child.name, folder=child, image_paths=images)
                # don't descend into a class folder
                continue
            queue.append((child, depth + 1))
    return sorted(found.values(), key=lambda c: c.name.lower())


def _scan_dataset_pure(data_dir: Union[str, Path]) -> DatasetInfo:
    """Scan *data_dir* (no auto-location) for class folders."""
    data_dir = _resolve_path(data_dir)
    info = DatasetInfo(data_dir=data_dir)
    try:
        if not data_dir.is_dir():
            return info
    except OSError:
        return info
    classes = _scan_immediate(data_dir)
    if not classes:
        # tolerate wrapper folder(s), e.g. data/PlantVillage/PlantVillage/<class>
        classes = _scan_nested(data_dir)
    info.classes = classes
    return info


def _resolve_path(data_dir: Union[str, Path]) -> Path:
    """Resolve *data_dir* to a concrete path.

    Absolute paths pass through; relative paths are tried against the current
    working directory first, then against the project root.  Non-existent
    paths are returned unchanged (callers then report a missing dataset).
    """
    p = Path(data_dir).expanduser()
    if p.is_absolute():
        return p
    try:
        cwd_candidate = Path.cwd() / p
        if cwd_candidate.exists():
            return cwd_candidate
    except OSError:
        pass
    root_candidate = PROJECT_ROOT / p
    try:
        if root_candidate.exists():
            return root_candidate
    except OSError:
        pass
    return p


def _norm(path: Union[str, Path]) -> str:
    """Normalised absolute string for path comparison (Windows-safe)."""
    return os.path.normcase(os.path.abspath(os.fspath(_resolve_path(path))))


def _is_canonical(data_dir: Union[str, Path]) -> bool:
    """True if *data_dir* is the canonical ``data/PlantVillage`` directory."""
    return _norm(data_dir) == _norm(DEFAULT_DATA_DIR)


def _auto_locate_dataset(search_root: Union[str, Path]) -> Optional[Path]:
    """Find a PlantVillage-style dataset already on disk under *search_root*.

    Nothing is moved/copied; returns the directory that *contains* class
    folders.  Conventional roots are checked first; then a bounded recursive
    search picks the candidate with the most images (shallowest on ties).
    """
    search_root = Path(search_root).expanduser()
    canonical = _norm(DEFAULT_DATA_DIR)

    def _consider(candidate: Path) -> Optional[Path]:
        try:
            if not candidate.is_dir():
                return None
        except OSError:
            return None
        if _norm(candidate) == canonical:
            return None
        if _scan_dataset_pure(candidate).is_valid:
            return candidate
        return None

    # 1) conventional locations
    for rel in _KNOWN_DATASET_ROOTS:
        hit = _consider(search_root / rel)
        if hit is not None:
            return hit

    # 2) bounded recursive search
    candidates: list[tuple[int, int, str, Path]] = []
    try:
        walker = os.walk(search_root)
    except OSError:
        return None
    for root, dirs, _files in walker:
        dirs[:] = sorted(
            d for d in dirs
            if d not in _JUNK_DIR_NAMES and not d.startswith(".")
        )
        root_path = Path(root)
        imm = _scan_immediate(root_path)
        if imm:
            total = sum(c.num_images for c in imm)
            depth = len(root_path.resolve().parts) if root_path.exists() else len(root_path.parts)
            candidates.append((total, -depth, str(root_path).lower(), root_path))
            # don't recurse below a dataset root
            dirs[:] = [d for d in dirs if not _is_class_dir(root_path / d)]
    if not candidates:
        return None
    candidates.sort(key=lambda t: (-t[0], -t[1], t[2]))
    best = candidates[0][3]
    if _norm(best) == canonical:
        return None
    return best


def resolve_data_dir(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    search_root: Union[str, Path] = PROJECT_ROOT,
) -> Path:
    """Return the directory that actually contains class folders.

    Order:
      1. *data_dir* itself (e.g. canonical ``data/PlantVillage``) if it has
         any class folders / images;
      2. if *data_dir* is the canonical ``data/PlantVillage`` (or otherwise
         empty/invalid), auto-locate a PlantVillage-style dataset already
         inside *search_root* **without moving anything**;
      3. otherwise return *data_dir* unchanged (so error messages point at it).
    """
    requested = Path(data_dir).expanduser()

    if _scan_dataset_pure(requested).is_valid:
        return requested

    if _is_canonical(requested):
        found = _auto_locate_dataset(search_root)
        if found is not None:
            return found

    return requested


def scan_dataset(data_dir: Union[str, Path] = DEFAULT_DATA_DIR) -> DatasetInfo:
    """Scan *data_dir* for class folders; discover every class automatically.

    ``data/PlantVillage`` (canonical) is checked first; an empty canonical
    directory triggers auto-location of a dataset already inside the project.
    Class folders nested inside wrapper folder(s) are found; duplicate class
    names are merged/de-duplicated; image ordering is stable.  Nothing on disk
    is modified.  Explicit, non-canonical paths are scanned as-is.
    """
    target = resolve_data_dir(data_dir)
    return _scan_dataset_pure(target)


def validate_dataset(data_dir: Union[str, Path] = DEFAULT_DATA_DIR) -> tuple[bool, str]:
    """Return ``(is_valid, message)`` for *data_dir*.

    Canonical ``data/PlantVillage`` is checked first; an empty canonical
    directory falls back to auto-locating a dataset already inside the project
    (nothing is moved).  Explicit non-canonical paths are validated as-is.
    """
    requested = Path(data_dir).expanduser()
    info = scan_dataset(requested)
    target = info.data_dir

    if not target.exists():
        return False, DATASET_MISSING_MESSAGE
    if not target.is_dir():
        return False, f"Dataset path is not a directory: {target}"

    if info.num_classes == 0:
        return False, (
            f"No class folders with supported images were found in: {requested}\n\n"
            + DATASET_MISSING_MESSAGE
        )
    if info.total_images == 0:
        return False, f"No supported image files were found in any class folder under {target}."

    summary = (
        f"Dataset OK: {info.total_images} images across {info.num_classes} classes "
        f"in {target}."
    )
    return True, summary


#: Canonical plant names keyed by a normalised (lowercase, separator-free) alias.
_PLANT_ALIASES: dict[str, str] = {
    "apple": "Apple",
    "blueberry": "Blueberry",
    "cherry": "Cherry",
    "corn": "Corn",
    "grape": "Grape",
    "orange": "Orange",
    "peach": "Peach",
    "pepper bell": "Pepper, bell",
    "potato": "Potato",
    "raspberry": "Raspberry",
    "soybean": "Soybean",
    "squash": "Squash",
    "strawberry": "Strawberry",
    "tomato": "Tomato",
}

#: Aliases ordered longest-first so ``pepper bell`` wins over ``peach`` etc.
_PLANT_ALIASES_BY_LENGTH: tuple[tuple[str, str], ...] = tuple(
    sorted(_PLANT_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
)


def _split_plant_and_disease(label: str) -> tuple[str, str]:
    """Split a raw class label into ``(plant, disease_part)``.

    Tolerates the separator variants found in different PlantVillage copies:
    ``Tomato___Early_blight``, ``Tomato_Early_blight``, ``Tomato__Target_Spot``,
    ``Tomato_healthy`` and ``Pepper,_bell___healthy`` all split correctly.
    """
    raw = (label or "").strip()
    if not raw:
        return "", ""

    # Separator-agnostic view used for matching the plant prefix only.
    text = " ".join(raw.replace(",", " ").replace("_", " ").split())
    lower = text.lower()
    for alias, canonical in _PLANT_ALIASES_BY_LENGTH:
        if lower == alias:
            return canonical, ""
        if lower.startswith(alias + " "):
            return canonical, text[len(alias):].strip()

    # Unknown plant: fall back to the longest underscore run as separator.
    match = re.search(r"_{2,}", raw)
    if match is not None:
        plant_part, disease_part = raw[: match.start()], raw[match.end() :]
    elif "_" in raw:
        plant_part, disease_part = raw.split("_", 1)
    else:
        plant_part, disease_part = raw, ""
    return _prettify(plant_part), disease_part.strip()


def parse_class_label(label: str) -> tuple[str, str, bool]:
    """Parse a PlantVillage class label.

    Returns ``(plant, disease, is_healthy)`` for every separator convention used
    by the dataset copies (``___``, ``__`` or a single ``_``), for example:

    - ``Apple___Apple_scab``            -> ("Apple", "Apple scab", False)
    - ``Apple___healthy``               -> ("Apple", "Healthy", True)
    - ``Tomato_healthy``                -> ("Tomato", "Healthy", True)
    - ``Tomato__Target_Spot``           -> ("Tomato", "Target Spot", False)
    - ``Tomato__Tomato_YellowLeaf__Curl_Virus``
      -> ("Tomato", "Tomato Yellow Leaf Curl Virus", False)
    - ``Pepper,_bell___healthy``        -> ("Pepper, bell", "Healthy", True)

    Falls back gracefully when the label does not match a known plant.
    """
    raw = (label or "").strip()
    plant_part, disease_raw = _split_plant_and_disease(raw)

    plant = _prettify(plant_part)
    disease_tokens = " ".join(
        disease_raw.replace("_", " ").replace(",", " ").split()
    ).lower()
    is_healthy = disease_tokens == "healthy"

    if not disease_tokens:
        disease = "Unknown"
    elif is_healthy:
        disease = "Healthy"
    else:
        disease = _prettify(disease_raw)

    return plant or "Unknown", disease, is_healthy


def _prettify(text: str) -> str:
    """Turn ``Early_blight`` -> ``Early blight`` and ``YellowLeaf`` -> ``Yellow Leaf``."""
    text = str(text or "").replace("_", " ")
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return " ".join(text.split())
