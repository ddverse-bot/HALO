"""Prepared corpus containers and leakage-aware splitting utilities.

Prepared .npz schema:
  C: (n, p, p) float32 SPD covariance matrices
  y: (n,) integer labels, or (n, 2) continuous valence/arousal
  subject: (n,) subject identifiers
  trial: (n,) trial/recording identifiers (unique only within a subject)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .affect import get_task


@dataclass
class Corpus:
    name: str
    task: object
    C: torch.Tensor
    y: torch.Tensor
    subject: np.ndarray
    group: np.ndarray

    @property
    def p(self):
        return int(self.C.shape[-1])

    def __len__(self):
        return int(self.C.shape[0])


def _factorize(values):
    """Stable factorization that also supports string IDs without pickle."""
    mapping, encoded = {}, np.empty(len(values), dtype=np.int64)
    for i, value in enumerate(np.asarray(values).tolist()):
        key = value.item() if isinstance(value, np.generic) else value
        if key not in mapping:
            mapping[key] = len(mapping)
        encoded[i] = mapping[key]
    return encoded


def make_corpus(name, C, y, subject, trial):
    task = get_task(name)
    C = torch.as_tensor(np.asarray(C), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y))
    subject, trial = np.asarray(subject), np.asarray(trial)

    if C.ndim != 3 or C.shape[1] != C.shape[2]:
        raise ValueError(f"{name}: C must have shape (n, p, p), got {tuple(C.shape)}")
    n, p, _ = C.shape
    if n == 0 or p < 2:
        raise ValueError(f"{name}: corpus must contain windows and at least two channels")
    if not torch.isfinite(C).all():
        raise ValueError(f"{name}: covariance matrices contain NaN or infinity")
    if len(y) != n or len(subject) != n or len(trial) != n:
        raise ValueError("C, y, subject and trial must have the same number of windows")

    # Numerical symmetrisation is safe; materially non-SPD inputs are rejected.
    C = 0.5 * (C + C.transpose(-1, -2))
    eig_min = torch.linalg.eigvalsh(C).min().item()
    if eig_min <= 0:
        raise ValueError(f"{name}: covariance matrices must be positive definite (min eigenvalue={eig_min:.3g})")

    if task.kind == "regression":
        y = y.float()
        if y.shape != (n, 2):
            raise ValueError(f"{name}: regression labels must have shape (n, 2), got {tuple(y.shape)}")
        if not torch.isfinite(y).all():
            raise ValueError(f"{name}: regression labels contain NaN or infinity")
    else:
        y = y.long().reshape(-1)
        if y.shape != (n,):
            raise ValueError(f"{name}: classification labels must have shape (n,)")
        allowed = set(range(task.out_dim if task.kind == "discrete" else 2))
        observed = set(y.unique().tolist())
        if not observed.issubset(allowed):
            raise ValueError(f"{name}: labels {sorted(observed)} outside expected set {sorted(allowed)}")

    subj = _factorize(subject)
    trial_codes = _factorize(trial)
    pairs = np.stack([subj, trial_codes], axis=1)
    _, groups = np.unique(pairs, axis=0, return_inverse=True)
    return Corpus(name, task, C.contiguous(), y.contiguous(), subj, groups.astype(np.int64))


def load_corpus(name, path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared corpus not found: {path}. Run scripts/prepare_data.py first; "
            "raw datasets are not downloaded automatically."
        )
    with np.load(path, allow_pickle=False) as d:
        required = {"C", "y", "subject", "trial"}
        missing = required.difference(d.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        return make_corpus(name, d["C"], d["y"], d["subject"], d["trial"])


def split_by_subject(subject, fracs, seed):
    """Return subject-disjoint train/val/test indices.

    A minimum of three distinct subjects is required when all three splits are
    requested. The function never silently puts the same subject in two splits.
    """
    fracs = tuple(float(x) for x in fracs)
    if len(fracs) != 3 or any(x < 0 for x in fracs):
        raise ValueError("fracs must be three non-negative values (train, val, test)")
    if not np.isclose(sum(fracs), 1.0):
        raise ValueError(f"split fractions must sum to 1, got {fracs}")
    subs = np.unique(np.asarray(subject))
    n = len(subs)
    required_splits = sum(x > 0 for x in fracs)
    if n < required_splits:
        raise ValueError(
            f"Requested {required_splits} non-empty subject-disjoint splits but found only {n} "
            "subjects. Use more participants or define and justify a different protocol."
        )
    rng = np.random.RandomState(seed)
    subs = rng.permutation(subs)
    n_te = max(1, int(round(fracs[2] * n))) if fracs[2] > 0 else 0
    n_va = max(1, int(round(fracs[1] * n))) if fracs[1] > 0 else 0
    # Ensure every requested split has at least one subject.
    if fracs[1] > 0:
        n_va = max(1, n_va)
    if fracs[2] > 0:
        n_te = max(1, n_te)
    while n_te + n_va >= n:
        if fracs[1] > 0 and n_va > 1:
            n_va -= 1
        elif fracs[2] > 0 and n_te > 1:
            n_te -= 1
        else:
            raise ValueError(f"Not enough subjects ({n}) for requested split {fracs}")
    n_tr = n - n_te - n_va
    if n_tr < 1:
        raise ValueError(f"Not enough subjects ({n}) for requested split {fracs}")
    parts = {
        "train": subs[:n_tr],
        "val": subs[n_tr:n_tr + n_va],
        "test": subs[n_tr + n_va:],
    }
    return {k: np.flatnonzero(np.isin(subject, v)) for k, v in parts.items()}


def sample_label_subset(y_tr, task, frac, seed):
    """Select a labelled subset from the target training pool only."""
    if not 0 < frac <= 1:
        raise ValueError(f"label fraction must be in (0, 1], got {frac}")
    rng = np.random.RandomState(seed)
    n = len(y_tr)
    if n == 0:
        raise ValueError("Cannot sample labels from an empty training pool")
    n_lab = min(n, max(2, int(np.ceil(frac * n))))
    if task.kind == "regression":
        return np.sort(rng.choice(n, n_lab, replace=False))
    y = y_tr.detach().cpu().numpy() if torch.is_tensor(y_tr) else np.asarray(y_tr)
    chosen = []
    classes = np.unique(y)
    for c in classes:
        idx = np.flatnonzero(y == c)
        k = max(1, int(round(n_lab * len(idx) / n)))
        chosen.append(rng.choice(idx, min(k, len(idx)), replace=False))
    selected = np.unique(np.concatenate(chosen))
    return np.sort(selected)
