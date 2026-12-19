"""
Common Six-Class Emotion Taxonomy and Label Mapping Module.

Defines the unified 6-class emotion taxonomy:
    0: neutral
    1: happy
    2: sad
    3: angry
    4: fear
    5: disgust

Provides deterministic parsing and mapping for RAVDESS, EMOVO, and EMO-DB.
Guarantees that excluded classes (calm, surprise, boredom) are never falsely
mapped to valid classes.
"""

from typing import Dict, Optional, Tuple

LABELS_6 = ["neutral", "happy", "sad", "angry", "fear", "disgust"]
LABEL_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(LABELS_6)}
ID_TO_LABEL: Dict[int, str] = {idx: label for label, idx in LABEL_TO_ID.items()}

# RAVDESS emotion codes:
# 01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised
RAVDESS_RAW_MAP = {
    1: ("neutral", "neutral"),
    2: ("calm", None),          # Excluded
    3: ("happy", "happy"),
    4: ("sad", "sad"),
    5: ("angry", "angry"),
    6: ("fearful", "fear"),
    7: ("disgust", "disgust"),
    8: ("surprised", None),     # Excluded
}

# EMOVO emotion codes:
# neu = neutral, gio = joy, tri = sadness, rab = anger, pau = fear, dis = disgust, sor = surprise
EMOVO_RAW_MAP = {
    "neu": ("neutral", "neutral"),
    "gio": ("joy", "happy"),
    "tri": ("sadness", "sad"),
    "rab": ("anger", "angry"),
    "pau": ("fear", "fear"),
    "dis": ("disgust", "disgust"),
    "sor": ("surprise", None),  # Excluded
}

# EMO-DB emotion codes:
# N = neutral, F = Freude (happy), T = Trauer (sad), W = Ärger (angry), A = Angst (fear), E = Ekel (disgust), L = Langeweile (boredom)
EMODB_RAW_MAP = {
    "N": ("neutral", "neutral"),
    "F": ("happiness", "happy"),
    "T": ("sadness", "sad"),
    "W": ("anger", "angry"),
    "A": ("fear", "fear"),
    "E": ("disgust", "disgust"),
    "L": ("boredom", None),     # Excluded
}


def map_ravdess_emotion(emotion_id: int) -> Tuple[str, Optional[str], Optional[int]]:
    """Map raw RAVDESS emotion integer ID to (raw_name, mapped_label, label_id)."""
    raw_name, mapped = RAVDESS_RAW_MAP.get(emotion_id, (f"unknown_{emotion_id}", None))
    label_id = LABEL_TO_ID[mapped] if mapped is not None else None
    return raw_name, mapped, label_id


def map_emovo_emotion(emotion_code: str) -> Tuple[str, Optional[str], Optional[int]]:
    """Map raw EMOVO 3-letter emotion code to (raw_name, mapped_label, label_id)."""
    code = emotion_code.lower()
    raw_name, mapped = EMOVO_RAW_MAP.get(code, (f"unknown_{code}", None))
    label_id = LABEL_TO_ID[mapped] if mapped is not None else None
    return raw_name, mapped, label_id


def map_emodb_emotion(emotion_char: str) -> Tuple[str, Optional[str], Optional[int]]:
    """Map raw EMO-DB 1-letter emotion character to (raw_name, mapped_label, label_id)."""
    char = emotion_char.upper()
    raw_name, mapped = EMODB_RAW_MAP.get(char, (f"unknown_{char}", None))
    label_id = LABEL_TO_ID[mapped] if mapped is not None else None
    return raw_name, mapped, label_id
