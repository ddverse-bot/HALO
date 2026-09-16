"""
Shared, dataset-agnostic utilities used by every loader in this package.

Every dataset loader (seed.py, case.py, wesad.py, swell.py, brainwave_eeg.py)
returns a dict of this shape:

    {
        "tangent":  np.ndarray [N, D]   # flat feature matrix
        "y":        np.ndarray [N]      # integer class labels, 0..K-1
        "valence":  np.ndarray [N] | None
        "arousal":  np.ndarray [N] | None
        "subject":  np.ndarray [N]      # subject/session id, or zeros if unavailable
    }

Everything below operates on that dict shape only, so it's the same code
across all five datasets.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Inspection helpers (run these first when writing/adapting a new loader)
# ---------------------------------------------------------------------------
def tree(path, max_depth: int = 3, max_files: int = 25):
    """Print a shallow directory tree — use this before writing a loader so
    you can see the real file layout instead of guessing."""
    path = Path(path)
    print(f"--- {path} ---")
    n = 0
    for p in sorted(path.rglob("*")):
        depth = len(p.relative_to(path).parts)
        if depth > max_depth:
            continue
        n += 1
        if n > max_files:
            print("... (truncated)")
            break
        marker = "/" if p.is_dir() else ""
        print("  " * (depth - 1) + p.name + marker)


def preview_csvs(path, n: int = 5, nrows: int = 5):
    """Peek at the first few CSVs under `path` so you can see real column
    names before writing the loader's drop_cols / target-column logic."""
    for f in sorted(Path(path).rglob("*.csv"))[:n]:
        print("====", f, "====")
        try:
            preview = pd.read_csv(f, nrows=nrows)
            print(preview.iloc[:, :10])
            print("... total columns:", preview.shape[1])
        except Exception as e:
            print("  (could not preview:", e, ")")
        print()


# ---------------------------------------------------------------------------
# SPD covariance -> Riemannian tangent-space features
# (used by SEED / WESAD / SWELL when starting from raw epochs or covariances;
#  CASE and Emotions skip this since they ship precomputed flat features)
# ---------------------------------------------------------------------------
def raw_epochs_to_covariances(epochs: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """epochs: (n_trials, n_channels, n_times) raw signal windows.
    Returns per-trial channel-covariance matrices (regularized for SPD-ness)."""
    n_trials, n_ch, n_t = epochs.shape
    covs = np.empty((n_trials, n_ch, n_ch))
    for i in range(n_trials):
        x = epochs[i]
        c = np.cov(x)
        c += reg * np.eye(n_ch)
        covs[i] = c
    return covs


def covariances_to_tangent(covs: np.ndarray) -> np.ndarray:
    """covs: (n_trials, n_channels, n_channels) SPD covariance matrices.
    Returns: (n_trials, n_channels*(n_channels+1)/2) tangent-space vectors,
    computed relative to this dataset's own Riemannian (Frechet/Karcher) mean:
    z = Log_{Cbar}(C)."""
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.tangentspace import tangent_space

    Cbar = mean_riemann(covs)
    z = tangent_space(covs, Cbar)
    return z


# ---------------------------------------------------------------------------
# Split + label-budget sampling (identical logic across all datasets)
# ---------------------------------------------------------------------------
def split_dataset(data: dict, val_size: float = 0.15, test_size: float = 0.15,
                   seed: int = 42):
    """Stratified train/val/test split on `data["y"]`. Test is carved out
    once, up front, and never touched again by any label-budget run."""
    n = len(data["y"])
    idx = np.arange(n)
    strat = data["y"]

    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=strat
    )
    strat_trainval = strat[idx_trainval]
    val_frac_of_trainval = val_size / (1 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_frac_of_trainval, random_state=seed,
        stratify=strat_trainval
    )

    def subset(indices):
        out = {}
        for k, v in data.items():
            out[k] = v[indices] if v is not None else None
        return out

    return subset(idx_train), subset(idx_val), subset(idx_test)


def sample_label_budget(data_train: dict, frac: float, seed: int):
    """Return (labeled_idx, unlabeled_idx) into data_train, stratified by y.

    Guards against frac * n rounding below the number of classes (which
    train_test_split's stratify would otherwise raise on) by falling back to
    exactly one labeled sample per class in that edge case."""
    n = len(data_train["y"])
    if frac >= 1.0:
        return np.arange(n), np.array([], dtype=int)
    strat = data_train["y"]
    n_classes = len(np.unique(strat))

    if int(frac * n) < n_classes:
        rng = np.random.RandomState(seed)
        labeled_idx = np.concatenate([
            rng.choice(np.where(strat == c)[0], size=1, replace=False)
            for c in np.unique(strat)
        ])
        unlabeled_idx = np.setdiff1d(np.arange(n), labeled_idx)
        return labeled_idx, unlabeled_idx

    labeled_idx, unlabeled_idx = train_test_split(
        np.arange(n), train_size=frac, random_state=seed, stratify=strat
    )
    return labeled_idx, unlabeled_idx


# ---------------------------------------------------------------------------
# torch Dataset / DataLoader
# ---------------------------------------------------------------------------
class TangentDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def make_loader(data_train: dict, labeled_idx, batch_size: int = 64) -> DataLoader:
    X = data_train["tangent"][labeled_idx]
    y = data_train["y"][labeled_idx]
    ds = TangentDataset(X, y)
    return DataLoader(ds, batch_size=min(batch_size, max(len(ds), 1)),
                       shuffle=True, drop_last=False)


# ---------------------------------------------------------------------------
# Common column-cleanup used by every ADAPT ME loader
# ---------------------------------------------------------------------------
def encode_labels(y_raw: np.ndarray):
    """Map arbitrary label values (strings or ints) to contiguous 0..K-1 ints."""
    classes, y = np.unique(y_raw, return_inverse=True)
    return classes, y
