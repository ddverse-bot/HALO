"""
CASE dataset loader — ported directly from halo_case_case_metrics.ipynb.

Loads case.csv and uses its `class_label` column as the classification
target. `valence` / `arousal` are loaded for reference but are not used as
the training target here (kept for parity with the standard dict shape).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import encode_labels


def load_case(case_dir: Path) -> dict:
    case_dir = Path(case_dir)
    case_file = case_dir / "case.csv"
    df = pd.read_csv(case_file)

    if "class_label" not in df.columns:
        raise KeyError(
            "Expected a 'class_label' column in case.csv to use as the "
            "classification target -- run base.preview_csvs(case_dir) and "
            "update this loader if your copy names it differently."
        )

    # Exclude non-feature columns: labels/targets and any class_/video_/Unnamed column.
    drop_cols = [c for c in df.columns if c in ["valence", "arousal", "class_label"]
                 or "class_" in c or "video_" in c or "Unnamed" in c]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    tangent = feature_df.values.astype(np.float32)
    y_raw = df["class_label"].values

    classes, y = encode_labels(y_raw)
    print(f"CASE class_label -> {len(classes)} classes: {classes}")

    valence = df["valence"].values.astype(np.float32) if "valence" in df.columns else None
    arousal = df["arousal"].values.astype(np.float32) if "arousal" in df.columns else None

    return {
        "tangent": tangent,
        "y": y,
        "valence": valence,
        "arousal": arousal,
        "subject": np.zeros(len(tangent)),  # placeholder if a subject column isn't present
    }
