"""
EEG Brainwave Dataset: Feeling Emotions (Kaggle: birdy654) loader — ported
directly from halo_emotions_emotions_metrics.ipynb.

Loads emotions.csv and uses its `label` column (NEGATIVE / NEUTRAL /
POSITIVE) as the classification target. The dataset ships pre-extracted
per-trial statistical/FFT features directly (mean_0_a, fft_0_b, ...), so
unlike SEED/WESAD/SWELL there's no raw-epoch/covariance step here -- every
non-label column is loaded straight into the flat feature matrix.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import encode_labels


def load_brainwave_eeg(emotions_dir: Path) -> dict:
    emotions_dir = Path(emotions_dir)
    emo_file = emotions_dir / "emotions.csv"
    df = pd.read_csv(emo_file)

    if "label" not in df.columns:
        raise KeyError(
            "Expected a 'label' column in emotions.csv to use as the "
            "classification target -- run base.preview_csvs(emotions_dir) and "
            "update this loader if your copy names it differently."
        )

    # Exclude non-feature columns: the label itself and any stray index columns.
    drop_cols = [c for c in df.columns if c in ["label"] or "Unnamed" in c]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    tangent = feature_df.values.astype(np.float32)
    y_raw = df["label"].values

    classes, y = encode_labels(y_raw)
    print(f"Emotions label -> {len(classes)} classes: {classes}")

    return {
        "tangent": tangent,
        "y": y,
        "valence": None,   # no continuous valence/arousal columns in this dataset
        "arousal": None,
        "subject": np.zeros(len(tangent)),  # placeholder -- no subject column provided
    }
