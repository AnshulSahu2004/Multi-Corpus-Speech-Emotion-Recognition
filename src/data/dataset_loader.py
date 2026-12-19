"""
Dataset Loader Module for RAVDESS, EMOVO, and EMO-DB.

Scans the datasets, extracts speaker, gender, language, and emotion metadata,
applies the common 6-class emotion mapping, records exclusions, and prevents
duplicate files.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.data.label_mapping import (
    map_emodb_emotion,
    map_emovo_emotion,
    map_ravdess_emotion,
)


def parse_ravdess_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """
    Parse a single RAVDESS audio filename.
    Format: 03-01-06-01-02-01-12.wav
    Parts:
      0: Modality (01 = full-AV, 02 = video-only, 03 = audio-only)
      1: Vocal channel (01 = speech, 02 = song)
      2: Emotion (01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised)
      3: Emotional intensity (01 = normal, 02 = strong)
      4: Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door")
      5: Repetition (01 = 1st repetition, 02 = 2nd repetition)
      6: Actor (01 to 24. Odd = male, Even = female)
    """
    parts = file_path.stem.split("-")
    if len(parts) != 7:
        return None

    try:
        modality = int(parts[0])
        vocal_channel = int(parts[1])
        emotion_id = int(parts[2])
        intensity = int(parts[3])
        statement = int(parts[4])
        repetition = int(parts[5])
        actor_id = int(parts[6])
    except ValueError:
        return None

    is_speech = (modality == 3 and vocal_channel == 1)
    raw_name, mapped_label, label_id = map_ravdess_emotion(emotion_id)

    is_retained = is_speech and (mapped_label is not None)
    exclusion_reason = None
    if not is_speech:
        exclusion_reason = "non_speech_modality_or_song"
    elif mapped_label is None:
        exclusion_reason = f"excluded_emotion_{raw_name}"

    gender = "male" if actor_id % 2 == 1 else "female"
    speaker_id = f"{actor_id:02d}"

    return {
        "dataset": "RAVDESS",
        "file_path": str(file_path.resolve()),
        "filename": file_path.name,
        "speaker_id": speaker_id,
        "speaker_global": f"RAVDESS_{speaker_id}",
        "gender": gender,
        "language": "English",
        "modality": modality,
        "vocal_channel": vocal_channel,
        "intensity": intensity,
        "statement": statement,
        "repetition": repetition,
        "emotion_raw": raw_name,
        "emotion_mapped": mapped_label,
        "label_id": label_id,
        "is_retained": is_retained,
        "exclusion_reason": exclusion_reason,
    }


def parse_emovo_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """
    Parse a single EMOVO audio filename.
    Format: dis-f1-b1.wav
    Parts:
      emotion (dis, pau, rab, gio, sor, tri, neu)
      speaker (f1, f2, f3, m1, m2, m3)
      sentence (b1, b2, b3, etc.)
    """
    parts = file_path.stem.split("-")
    if len(parts) < 3:
        return None

    emotion_code = parts[0].lower()
    speaker_raw = parts[1].lower()
    sentence_code = parts[2].lower()

    raw_name, mapped_label, label_id = map_emovo_emotion(emotion_code)
    is_retained = mapped_label is not None
    exclusion_reason = None if is_retained else f"excluded_emotion_{raw_name}"

    gender = "female" if speaker_raw.startswith("f") else "male"
    speaker_id = speaker_raw

    return {
        "dataset": "EMOVO",
        "file_path": str(file_path.resolve()),
        "filename": file_path.name,
        "speaker_id": speaker_id,
        "speaker_global": f"EMOVO_{speaker_id}",
        "gender": gender,
        "language": "Italian",
        "modality": 3,
        "vocal_channel": 1,
        "intensity": 1,
        "statement": sentence_code,
        "repetition": 1,
        "emotion_raw": raw_name,
        "emotion_mapped": mapped_label,
        "label_id": label_id,
        "is_retained": is_retained,
        "exclusion_reason": exclusion_reason,
    }


def parse_emodb_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """
    Parse a single EMO-DB audio filename.
    Format: 03a01Fa.wav
    Characters:
      0-1: Speaker ID (03, 08, 09, 10, 11, 12, 13, 14, 15, 16)
      2-4: Sentence code (a01, a02, a04, a05, b01, b02, b03, b09, b10)
      5: Emotion (W: anger, L: boredom, E: disgust, A: fear, F: happiness, T: sadness, N: neutral)
      6: Version (a, b)
    """
    stem = file_path.stem
    if len(stem) < 6:
        return None

    speaker_raw = stem[0:2]
    sentence_code = stem[2:5]
    emotion_char = stem[5].upper()

    # EMO-DB speaker genders:
    # Male: 03, 10, 11, 12, 15
    # Female: 08, 09, 13, 14, 16
    male_speakers = {"03", "10", "11", "12", "15"}
    gender = "male" if speaker_raw in male_speakers else "female"

    raw_name, mapped_label, label_id = map_emodb_emotion(emotion_char)
    is_retained = mapped_label is not None
    exclusion_reason = None if is_retained else f"excluded_emotion_{raw_name}"

    return {
        "dataset": "EMO_DB",
        "file_path": str(file_path.resolve()),
        "filename": file_path.name,
        "speaker_id": speaker_raw,
        "speaker_global": f"EMO_DB_{speaker_raw}",
        "gender": gender,
        "language": "German",
        "modality": 3,
        "vocal_channel": 1,
        "intensity": 1,
        "statement": sentence_code,
        "repetition": 1,
        "emotion_raw": raw_name,
        "emotion_mapped": mapped_label,
        "label_id": label_id,
        "is_retained": is_retained,
        "exclusion_reason": exclusion_reason,
    }


def load_dataset_metadata(
    dataset_name: str,
    raw_dir: Union[str, Path],
) -> pd.DataFrame:
    """
    Scan the raw directory for the dataset, parse filenames, deduplicate,
    and return a clean metadata DataFrame.
    """
    path_obj = Path(raw_dir)
    if not path_obj.exists():
        raise FileNotFoundError(f"Raw directory not found: {path_obj}")

    all_files = sorted(path_obj.rglob("*.wav"))
    if not all_files:
        all_files = sorted(path_obj.rglob("*.WAV"))

    # Deduplicate identical paths (not basenames: distinct datasets may reuse names).
    seen_paths = set()
    unique_files = []
    for f in all_files:
        resolved = str(f.resolve()).casefold()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            unique_files.append(f)

    records = []
    for f in unique_files:
        if dataset_name == "RAVDESS":
            rec = parse_ravdess_file(f)
        elif dataset_name == "EMOVO":
            rec = parse_emovo_file(f)
        elif dataset_name in ("EMO_DB", "EMODB"):
            rec = parse_emodb_file(f)
        else:
            raise ValueError(f"Unknown dataset name: {dataset_name}")

        if rec is not None:
            records.append(rec)

    df = pd.DataFrame(records)
    return df


def load_all_corpora(
    ravdess_dir: Union[str, Path] = "data/raw/RAVDESS",
    emovo_dir: Union[str, Path] = "data/raw/EMOVO",
    emodb_dir: Union[str, Path] = "data/raw/EMO_DB",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all three corpora, assign global sample IDs, and return:
      (all_samples_df, retained_samples_df)
    """
    df_ravdess = load_dataset_metadata("RAVDESS", ravdess_dir)
    df_emovo = load_dataset_metadata("EMOVO", emovo_dir)
    df_emodb = load_dataset_metadata("EMO_DB", emodb_dir)

    all_df = pd.concat([df_ravdess, df_emovo, df_emodb], ignore_index=True)
    all_df.insert(0, "sample_id", [f"S{i+1:06d}" for i in range(len(all_df))])

    retained_df = all_df[all_df["is_retained"]].copy().reset_index(drop=True)
    retained_df["label_id"] = retained_df["label_id"].astype(int)

    return all_df, retained_df
