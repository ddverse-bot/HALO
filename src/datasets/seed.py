"""
SEED dataset loader 
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import encode_labels, covariances_to_tangent


LABEL_COL_CANDIDATES = ["label", "class_label", "y", "emotion"]


def _find_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f"None of {LABEL_COL_CANDIDATES} found in SEED dataframe -- "
        f"available columns: {list(df.columns)[:20]}... "
        "update LABEL_COL_CANDIDATES in seed.py."
    )


def _load_precomputed(seed_file: Path) -> dict:
    df = pd.read_csv(seed_file)
    label_col = _find_label_col(df)

    drop_cols = [c for c in df.columns
                 if c == label_col or "Unnamed" in c or "subject" in c.lower()]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    tangent = feature_df.values.astype(np.float32)
    classes, y = encode_labels(df[label_col].values)
    print(f"SEED {label_col} -> {len(classes)} classes: {classes}")

    subject = (df["subject"].values if "subject" in df.columns
               else np.zeros(len(tangent)))

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def _load_raw_covariances(seed_dir: Path) -> dict:
    """ADAPT ME: point this at wherever your SEED export stores per-trial
    covariance matrices (commonly a .npy of shape [n_trials, 62, 62] plus a
    separate labels file). Placeholder file names below -- fix to match."""
    covs = np.load(seed_dir / "seed_covariances.npy")     # [n_trials, 62, 62]
    labels_raw = np.load(seed_dir / "seed_labels.npy", allow_pickle=True)

    tangent = covariances_to_tangent(covs)
    classes, y = encode_labels(labels_raw)
    print(f"SEED label -> {len(classes)} classes: {classes}")

    subject_file = seed_dir / "seed_subjects.npy"
    subject = np.load(subject_file) if subject_file.exists() else np.zeros(len(tangent))

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def load_seed(seed_dir: Path, precomputed: bool = True,
              filename: str = "seed.csv") -> dict:
    seed_dir = Path(seed_dir)
    if precomputed:
        return _load_precomputed(seed_dir / filename)
    return _load_raw_covariances(seed_dir)
