"""
SWELL(-KW) dataset loader -- ADAPT ME TEMPLATE.

Follows the preprocessing your ICASSP draft specifies (Sec. 7): ECG-derived
HRV + skin conductance (+ optional behavior/keystroke features), windowed
covariance, neutral vs stress (time-pressure/interruption) label ->
Riemannian tangent space.

I don't have your working SWELL notebook, so verify column/file names with
    from src.datasets.base import tree, preview_csvs
    tree(SWELL_DIR); preview_csvs(SWELL_DIR)
before trusting this, same as the SEED/WESAD templates.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import encode_labels, covariances_to_tangent


LABEL_COL_CANDIDATES = ["label", "class_label", "condition", "stress_label", "y"]


def _find_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f"None of {LABEL_COL_CANDIDATES} found in SWELL dataframe -- "
        f"available columns: {list(df.columns)[:20]}... "
        "update LABEL_COL_CANDIDATES in swell.py."
    )


def _load_precomputed(swell_file: Path) -> dict:
    df = pd.read_csv(swell_file)
    label_col = _find_label_col(df)

    drop_cols = [c for c in df.columns
                 if c == label_col or "Unnamed" in c or "subject" in c.lower()
                 or "participant" in c.lower()]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    tangent = feature_df.values.astype(np.float32)
    classes, y = encode_labels(df[label_col].values)
    print(f"SWELL {label_col} -> {len(classes)} classes: {classes}")

    subj_col = next((c for c in df.columns if "subject" in c.lower()
                      or "participant" in c.lower()), None)
    subject = df[subj_col].values if subj_col else np.zeros(len(tangent))

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def _load_raw_covariances(swell_dir: Path) -> dict:
    """ADAPT ME: point this at wherever your SWELL export stores per-window
    HRV/skin-conductance covariance matrices. Placeholder file names below."""
    covs = np.load(swell_dir / "swell_covariances.npy")
    labels_raw = np.load(swell_dir / "swell_labels.npy", allow_pickle=True)

    tangent = covariances_to_tangent(covs)
    classes, y = encode_labels(labels_raw)
    print(f"SWELL label -> {len(classes)} classes: {classes}")

    subject_file = swell_dir / "swell_subjects.npy"
    subject = np.load(subject_file) if subject_file.exists() else np.zeros(len(tangent))

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def load_swell(swell_dir: Path, precomputed: bool = True,
               filename: str = "swell.csv") -> dict:
    swell_dir = Path(swell_dir)
    if precomputed:
        return _load_precomputed(swell_dir / filename)
    return _load_raw_covariances(swell_dir)
