"""Short, non-chemical disease information for UI display.

Information is intentionally limited to **identification context** and
**basic, non-chemical prevention / cultural practices**.  No unsupported
chemical, pesticide or fungicide treatment recommendations are ever provided.
For treatment, users are advised to consult a qualified agricultural expert.
"""

from __future__ import annotations

from dataset_utils import parse_class_label

DISCLAIMER = (
    "This tool provides automated visual screening only and is not a substitute "
    "for professional diagnosis. No chemical, pesticide or fungicide treatment "
    "is recommended here. Consult a qualified agricultural extension officer "
    "or plant pathologist before applying any treatment."
)

# Keyed by normalised disease name (lowercase, spaces).  Basic prevention only.
_DISEASE_DB: dict[str, dict[str, object]] = {
    "apple scab": {
        "info": "Apple scab is a fungal disease causing dark, scabby lesions on leaves and fruit.",
        "prevention": [
            "Remove and destroy fallen infected leaves in autumn.",
            "Improve air circulation by pruning.",
            "Avoid overhead watering; water at the base in the morning.",
            "Use scab-resistant apple varieties where possible.",
        ],
    },
    "black rot": {
        "info": "Black rot is a fungal disease producing brown lesions on leaves and blackened fruit.",
        "prevention": [
            "Prune out and destroy infected branches and mummified fruit.",
            "Clear fallen debris from under the tree.",
            "Keep foliage dry; avoid watering late in the day.",
        ],
    },
    "cedar apple rust": {
        "info": "Cedar apple rust causes orange-yellow spots on apple leaves, linked to nearby cedar/juniper hosts.",
        "prevention": [
            "Remove nearby cedar/juniper hosts where feasible.",
            "Rake and destroy infected leaves.",
            "Choose rust-resistant apple varieties.",
        ],
    },
    "early blight": {
        "info": "Early blight is a fungal disease with concentric-ring (target) spots, usually starting on older leaves.",
        "prevention": [
            "Remove and destroy infected lower leaves.",
            "Rotate crops; avoid planting in the same spot yearly.",
            "Mulch to prevent soil splash onto leaves.",
            "Water at the base; keep foliage dry.",
            "Space plants for good airflow.",
        ],
    },
    "late blight": {
        "info": "Late blight is a destructive water-mold disease causing rapidly spreading dark, wet-looking lesions.",
        "prevention": [
            "Remove and destroy infected plants promptly.",
            "Avoid overhead irrigation; improve airflow.",
            "Use certified disease-free seed/transplants.",
            "Rotate crops and clear infected debris.",
        ],
    },
    "bacterial spot": {
        "info": "Bacterial spot causes small dark, water-soaked spots on leaves and fruit.",
        "prevention": [
            "Use disease-free seed and transplants.",
            "Avoid working with wet plants.",
            "Rotate crops and remove infected debris.",
            "Avoid overhead watering.",
        ],
    },
    "target spot": {
        "info": "Target spot is a fungal disease with concentric lesions resembling a target.",
        "prevention": ["Improve airflow.", "Remove infected leaves.", "Avoid overhead watering.", "Rotate crops."],
    },
    "septoria leaf spot": {
        "info": "Septoria leaf spot is a fungal disease with many small circular spots with dark borders.",
        "prevention": [
            "Remove infected lower leaves.",
            "Mulch and avoid overhead watering.",
            "Rotate crops; clear debris.",
        ],
    },
    "leaf mold": {
        "info": "Leaf mold is a fungal disease common in humid conditions, causing pale spots and mold growth.",
        "prevention": ["Reduce humidity.", "Improve ventilation/airflow.", "Avoid wetting foliage.", "Space plants."],
    },
    "powdery mildew": {
        "info": "Powdery mildew is a fungal disease forming a white powdery coating on leaves.",
        "prevention": ["Improve airflow.", "Avoid overcrowding.", "Water at the base.", "Remove severely infected leaves."],
    },
    "mosaic virus": {
        "info": "Mosaic virus causes mottled light/dark green patterns on leaves; it is spread by insects and contact.",
        "prevention": [
            "Remove infected plants.",
            "Control insect vectors.",
            "Use virus-free seed/transplants.",
            "Disinfect tools.",
        ],
    },
    "yellow leaf curl virus": {
        "info": "Yellow leaf curl virus causes yellowing and upward curling of leaves; spread by whiteflies.",
        "prevention": ["Remove infected plants.", "Control whiteflies.", "Use resistant varieties.", "Use clean transplants."],
    },
    "tomato yellow leaf curl virus": {
        "info": "Tomato yellow leaf curl virus causes yellowing and curling of tomato leaves; spread by whiteflies.",
        "prevention": ["Remove infected plants.", "Control whiteflies.", "Use resistant varieties.", "Use clean transplants."],
    },
    "spider mites two spotted spider mite": {
        "info": "Spider mites cause fine stippling and webbing, especially in hot, dry conditions.",
        "prevention": ["Increase humidity.", "Avoid water stress.", "Spray foliage to dislodge mites.", "Introduce beneficial predators."],
    },
    "common rust": {
        "info": "Common rust produces small orange-brown pustules on leaves.",
        "prevention": ["Remove infected leaves.", "Improve airflow.", "Use resistant varieties.", "Avoid overhead watering."],
    },
    "northern leaf blight": {
        "info": "Northern leaf blight causes long cigar-shaped gray-green lesions on leaves.",
        "prevention": ["Rotate crops.", "Remove infected debris.", "Use resistant varieties.", "Improve airflow."],
    },
    "cercospora leaf spot gray leaf spot": {
        "info": "Cercospora / gray leaf spot produces rectangular gray lesions bounded by leaf veins.",
        "prevention": ["Rotate crops.", "Remove infected debris.", "Improve airflow.", "Avoid overhead watering."],
    },
    "leaf scorch": {
        "info": "Leaf scorch causes browning of leaf edges and tips, often from stress or pathogens.",
        "prevention": ["Water consistently.", "Avoid root damage.", "Remove severely affected leaves.", "Improve soil drainage."],
    },
    "leaf spot": {
        "info": "Leaf spot diseases produce discrete spots on leaves; many are fungal.",
        "prevention": ["Remove infected leaves.", "Avoid overhead watering.", "Improve airflow.", "Clear debris."],
    },
    "rust": {
        "info": "Rust diseases produce orange/brown pustules on leaves.",
        "prevention": ["Remove infected leaves.", "Improve airflow.", "Use resistant varieties.", "Avoid overhead watering."],
    },
    "scab": {
        "info": "Scab causes dark scabby lesions on leaves and fruit.",
        "prevention": ["Clear fallen leaves.", "Improve airflow.", "Avoid overhead watering.", "Use resistant varieties."],
    },
    "black spot": {
        "info": "Black spot is a fungal disease producing dark spots on leaves.",
        "prevention": ["Remove infected leaves.", "Clear debris.", "Improve airflow.", "Avoid overhead watering."],
    },
    "healthy": {
        "info": "No disease symptoms were detected; the leaf appears healthy.",
        "prevention": [
            "Maintain good watering and nutrition.",
            "Monitor regularly for early symptoms.",
            "Keep good airflow and sanitation.",
        ],
    },
}

_GENERIC_INFO = "A plant disease symptom pattern was detected on the leaf."
_GENERIC_PREVENTION = [
    "Remove and destroy visibly infected plant material.",
    "Improve airflow and avoid overhead watering.",
    "Practice crop rotation and good field sanitation.",
    "Monitor plants regularly for early symptoms.",
    "Consult a qualified agricultural expert for confirmation.",
]


def _normalise_disease_key(disease: str) -> str:
    key = disease.lower().replace("_", " ").replace(",", " ")
    return " ".join(key.split())


def get_disease_info(class_label: str) -> dict[str, object]:
    """Return ``{'plant','disease','is_healthy','info','prevention','disclaimer'}``.

    Falls back to a safe generic entry for unknown diseases.  Never returns
    chemical treatment advice.
    """
    plant, disease, is_healthy = parse_class_label(class_label)

    if is_healthy:
        entry = _DISEASE_DB["healthy"]
    else:
        key = _normalise_disease_key(disease)
        entry = _DISEASE_DB.get(key)
        if entry is None:
            # Try a loose substring match for compound labels.
            entry = next((v for k, v in _DISEASE_DB.items() if k != "healthy" and k in key), None)
        if entry is None:
            entry = {"info": _GENERIC_INFO, "prevention": _GENERIC_PREVENTION}

    return {
        "plant": plant,
        "disease": disease,
        "is_healthy": is_healthy,
        "info": entry["info"],
        "prevention": list(entry["prevention"]),  # type: ignore[arg-type]
        "disclaimer": DISCLAIMER,
    }
