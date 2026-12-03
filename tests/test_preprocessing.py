"""Tests for prepared-data validation and the real-file preprocessing adapter."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from halo.data import make_corpus, split_by_subject
from scripts.prepare_data import prep_brainwave


def _cfg():
    return {
        "common": {"gamma": 0.01, "win_s": 2.0, "stride_s": 2.0, "max_windows_per_trial": 4}
    }


def test_make_corpus_validates_and_factorizes_ids():
    C = np.stack([np.eye(3, dtype=np.float32) * (1 + i * 0.1) for i in range(8)])
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    c = make_corpus("seed", C, y, ["s1"] * 4 + ["s2"] * 4, ["t1", "t1", "t2", "t2"] * 2)
    assert c.p == 3
    assert len(np.unique(c.subject)) == 2
    assert len(np.unique(c.group)) == 4


def test_make_corpus_rejects_non_spd():
    C = np.stack([np.eye(3), np.diag([1.0, 1.0, -0.1])])
    with pytest.raises(ValueError, match="positive definite"):
        make_corpus("seed", C, np.array([0, 1]), [1, 2], [1, 1])


def test_split_rejects_single_subject():
    with pytest.raises(ValueError, match="Requested 3 non-empty"):
        split_by_subject(np.zeros(10, dtype=int), (0.7, 0.1, 0.2), 0)


def test_brainwave_csv_preparation(tmp_path):
    rng = np.random.RandomState(7)
    n = 150 * 8
    frame = pd.DataFrame({
        "RAW_TP9": rng.randn(n), "RAW_AF7": rng.randn(n),
        "RAW_AF8": rng.randn(n), "RAW_TP10": rng.randn(n),
    })
    frame.to_csv(tmp_path / "subject1_positive.csv", index=False)
    d = {
        "glob": "**/*.csv",
        "filename_regex": r"(?P<label>negative|neutral|positive)",
        "subject_regex": r"(?P<subject>subject\d+)",
        "channels": ["RAW_TP9", "RAW_AF7", "RAW_AF8", "RAW_TP10"],
        "fs": 150, "band": [1, 40],
        "label_map": {"negative": 0, "neutral": 1, "positive": 2},
    }
    c = prep_brainwave(_cfg(), d, str(tmp_path))
    assert len(c.C) == 4
    assert c.C[0].shape == (4, 4)
    assert set(c.y) == {2}
    assert len(set(c.subj)) == 1


def test_split_rejects_too_few_subjects_for_three_way_split():
    with pytest.raises(ValueError, match="Requested 3 non-empty"):
        split_by_subject(np.repeat([0, 1], 5), (0.7, 0.1, 0.2), 0)


def test_long_table_csv_mode_multiple_files(tmp_path):
    rng = np.random.RandomState(11)
    for part in ("a", "b"):
        n = 150 * 4
        pd.DataFrame({
            "participant": [part] * n,
            "trial": ["trial1"] * n,
            "emotion": ["neutral"] * n,
            "e1": rng.randn(n), "e2": rng.randn(n), "e3": rng.randn(n),
        }).to_csv(tmp_path / f"{part}.csv", index=False)
    d = {
        "glob": "*.csv", "table_mode": True,
        "subject_column": "participant", "trial_column": "trial",
        "label_column": "emotion", "channels": ["e1", "e2", "e3"],
        "fs": 150, "band": None, "label_map": {"neutral": 1},
    }
    c = prep_brainwave(_cfg(), d, str(tmp_path))
    assert len(c.C) == 4
    assert len(np.unique(c.subj)) == 2
