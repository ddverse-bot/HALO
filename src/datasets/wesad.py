"""
WESAD dataset loader -- ADAPT ME TEMPLATE.

Follows the preprocessing your ICASSP draft specifies (Sec. 7): chest
RespiBAN (700 Hz) + wrist E4 (BVP 64Hz, EDA/TEMP 4Hz, ACC 32Hz), 60s windows,
binary stress label (or baseline/stress/amusement 3-class), windowed
multi-channel covariance -> Riemannian tangent space.

I don't have your working WESAD notebook, so verify column/file names with
    from src.datasets.base import tree, preview_csvs
    tree(WESAD_DIR); preview_csvs(WESAD_DIR)
before trusting this, same as the SEED template.

WESAD ships per-subject pickle files (S2.pkl, S3.pkl, ...) in the official
release, not a single flat CSV -- `_load_raw_pickles()` is the realistic path
for the official format. If you're working from a pre-flattened CSV export
instead, `_load_precomputed()` mirrors the CASE loader.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import encode_labels, covariances_to_tangent


LABEL_COL_CANDIDATES = ["label", "class_label", "stress_label", "y"]


def _find_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f"None of {LABEL_COL_CANDIDATES} found in WESAD dataframe -- "
        f"available columns: {list(df.columns)[:20]}... "
        "update LABEL_COL_CANDIDATES in wesad.py."
    )


def _load_precomputed(wesad_file: Path) -> dict:
    df = pd.read_csv(wesad_file)
    label_col = _find_label_col(df)

    drop_cols = [c for c in df.columns
                 if c == label_col or "Unnamed" in c or "subject" in c.lower()]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    tangent = feature_df.values.astype(np.float32)
    classes, y = encode_labels(df[label_col].values)
    print(f"WESAD {label_col} -> {len(classes)} classes: {classes}")

    subject = (df["subject"].values if "subject" in df.columns
               else np.zeros(len(tangent)))

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def _windows_to_covariances(signal_windows: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """signal_windows: (n_windows, n_channels, n_samples) stacked
    chest+wrist channels per 60s window. -> (n_windows, n_channels, n_channels)."""
    n_windows, n_ch, n_t = signal_windows.shape
    covs = np.empty((n_windows, n_ch, n_ch))
    for i in range(n_windows):
        c = np.cov(signal_windows[i])
        c += reg * np.eye(n_ch)
        covs[i] = c
    return covs


def _load_raw_pickles(wesad_dir: Path, window_sec: int = 60) -> dict:
    """ADAPT ME: official WESAD format is one pickle per subject
    (S2.pkl, S3.pkl, ...) each containing a dict with 'signal' (chest/wrist
    channels) and 'label' (per-sample condition code). This stub shows the
    intended shape; fill in windowing + resampling logic for your copy."""
    import pickle

    all_covs, all_labels, all_subjects = [], [], []
    for subj_file in sorted(wesad_dir.glob("S*.pkl")):
        with open(subj_file, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        # ADAPT ME: pull chest + wrist channels, resample to a common rate,
        # window into `window_sec`-second segments, majority-vote the label
        # per window. Placeholder below assumes you've already produced
        # `windows` [n_windows, n_channels, n_samples] and `labels` [n_windows].
        raise NotImplementedError(
            "Fill in WESAD per-subject windowing for your copy of the pickle "
            "format (see WESAD README for 'signal'/'label' dict layout), "
            "then remove this raise."
        )

    covs = np.concatenate(all_covs, axis=0)
    tangent = covariances_to_tangent(covs)
    classes, y = encode_labels(np.concatenate(all_labels, axis=0))
    subject = np.concatenate(all_subjects, axis=0)

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,
        "arousal": None,
        "subject": subject,
    }


def load_wesad(wesad_dir: Path, precomputed: bool = True,
               filename: str = "wesad.csv") -> dict:
    wesad_dir = Path(wesad_dir)
    if precomputed:
        return _load_precomputed(wesad_dir / filename)
    return _load_raw_pickles(wesad_dir)
