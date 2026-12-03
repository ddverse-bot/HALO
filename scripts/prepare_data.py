"""Convert permitted raw dataset files to HALO covariance corpora.

The readers intentionally do not download or redistribute datasets. Inspect the downloaded
file layout and edit configs/datasets.yaml when column names, sampling rates or naming differ.

Examples:
  python scripts/prepare_data.py --dataset seed --root /path/to/SEED
  python scripts/prepare_data.py --dataset seediv --root /path/to/SEED-IV
  python scripts/prepare_data.py --dataset swell --root /path/to/SWELL
  python scripts/prepare_data.py --dataset all
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from halo.geometry import shrinkage_cov


def bandpass(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    nyquist = fs / 2.0
    high = min(float(hi), nyquist * 0.95)
    low = float(lo)
    if not 0 < low < high:
        raise ValueError(f"Invalid band [{lo}, {hi}] for sampling rate {fs} Hz")
    sos = butter(4, [low, high], btype="band", fs=fs, output="sos")
    if x.shape[-1] <= 3 * (2 * len(sos) + 1):
        raise ValueError("Recording too short for zero-phase band-pass filtering")
    return sosfiltfilt(sos, x, axis=-1)


def zscore(sig):
    mean = sig.mean(axis=1, keepdims=True)
    std = sig.std(axis=1, keepdims=True)
    return (sig - mean) / np.maximum(std, 1e-8)


class Collector:
    def __init__(self, cfg):
        c = cfg["common"]
        self.gamma = float(c["gamma"])
        self.win = float(c["win_s"])
        self.stride = float(c["stride_s"])
        self.max_win = int(c["max_windows_per_trial"])
        self.C, self.y, self.subj, self.trial = [], [], [], []

    def starts(self, n_samples, fs):
        width, stride = int(round(self.win * fs)), int(round(self.stride * fs))
        if width <= 1 or stride <= 0:
            raise ValueError("win_s and stride_s must produce positive sample counts")
        if n_samples < width:
            return np.empty(0, dtype=int), width
        starts = np.arange(0, n_samples - width + 1, stride, dtype=int)
        if len(starts) > self.max_win:
            starts = starts[np.linspace(0, len(starts) - 1, self.max_win).astype(int)]
        return starts, width

    def add_trial(self, sig, fs, y, subj, trial):
        sig = np.asarray(sig, dtype=np.float64)
        if sig.ndim != 2:
            raise ValueError(f"Expected channels x samples, got {sig.shape}")
        starts, width = self.starts(sig.shape[1], fs)
        for start in starts:
            window = sig[:, start:start + width]
            if not np.isfinite(window).all():
                continue
            cov = shrinkage_cov(window, self.gamma).float().numpy()
            self.C.append(cov)
            self.y.append(y)
            self.subj.append(str(subj))
            self.trial.append(str(trial))

    def save(self, out):
        if not self.C:
            raise RuntimeError(
                "No windows were produced. Check raw_root, file patterns, channel names, "
                "labels, sampling rate and window length."
            )
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        y = np.asarray(self.y)
        np.savez_compressed(
            out, C=np.stack(self.C).astype(np.float32), y=y,
            subject=np.asarray(self.subj, dtype=str), trial=np.asarray(self.trial, dtype=str)
        )
        print(f"saved {out}: {len(self.C)} windows, p={self.C[0].shape[0]}, "
              f"{len(set(self.subj))} subjects")


def _eeg_trial_keys(mat):
    keys = [k for k in mat if not k.startswith("__") and re.search(r"eeg(\d+)$", k)]
    return sorted(keys, key=lambda k: int(re.search(r"eeg(\d+)$", k).group(1)))


def _prep_eeg_recording(mat, keys, fs, band):
    if not keys:
        raise ValueError("MAT file contains no variables matching *_eeg<number>")
    trials = []
    for key in keys:
        x = np.asarray(mat[key], dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"{key}: expected 2-D channels x samples array, got {x.shape}")
        # SEED/SEED-IV matrices are expected as channels x time.
        if x.shape[0] > x.shape[1]:
            x = x.T
        if band:
            x = bandpass(x, fs, *band)
        trials.append(x)
    p = {x.shape[0] for x in trials}
    if len(p) != 1:
        raise ValueError(f"EEG trial channel counts differ: {sorted(p)}")
    joined = np.concatenate(trials, axis=1)
    mu, sd = joined.mean(1, keepdims=True), joined.std(1, keepdims=True)
    return [(x - mu) / np.maximum(sd, 1e-8) for x in trials]


def prep_seed(cfg, d, root):
    from scipy.io import loadmat
    label_path = os.path.join(root, "label.mat")
    if not os.path.isfile(label_path):
        raise FileNotFoundError(f"SEED label file not found: {label_path}")
    labels = loadmat(label_path)["label"].ravel()
    label_map = {int(k): int(v) for k, v in d["labels"].items()}
    col, session_count = Collector(cfg), {}
    files = sorted(glob.glob(os.path.join(root, "*.mat")))
    for f in files:
        if "label" in os.path.basename(f).lower():
            continue
        match = re.match(r"(\d+)_", os.path.basename(f))
        if not match:
            raise ValueError(f"Cannot infer SEED subject ID from filename: {f}")
        subject = match.group(1)
        session = session_count.get(subject, 0)
        session_count[subject] = session + 1
        mat = loadmat(f)
        trials = _prep_eeg_recording(mat, _eeg_trial_keys(mat), d["fs"], d.get("band"))
        if len(trials) != len(labels):
            raise ValueError(f"{f}: found {len(trials)} trials but label.mat has {len(labels)} labels")
        for t, signal in enumerate(trials):
            raw_label = int(labels[t])
            if raw_label not in label_map:
                raise ValueError(f"Unexpected SEED label {raw_label}")
            col.add_trial(signal, d["fs"], label_map[raw_label], subject, f"s{session}_t{t}")
        print("processed", os.path.basename(f))
    return col


SEEDIV_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,2,1,0,2,3,3,0,2,3,0,0,2,0,1,0],
}


def prep_seediv(cfg, d, root):
    from scipy.io import loadmat
    col = Collector(cfg)
    base = os.path.join(root, "eeg_raw_data")
    for session in (1, 2, 3):
        files = sorted(glob.glob(os.path.join(base, str(session), "*.mat")))
        if not files:
            raise FileNotFoundError(f"No SEED-IV MAT files found under {os.path.join(base, str(session))}")
        for f in files:
            match = re.match(r"(\d+)_", os.path.basename(f))
            if not match:
                raise ValueError(f"Cannot infer SEED-IV subject ID from filename: {f}")
            subject = match.group(1)
            mat = loadmat(f)
            trials = _prep_eeg_recording(mat, _eeg_trial_keys(mat), d["fs"], d.get("band"))
            labels = SEEDIV_LABELS[session]
            if len(trials) != len(labels):
                raise ValueError(f"{f}: expected 24 EEG trials, found {len(trials)}")
            for t, signal in enumerate(trials):
                col.add_trial(signal, d["fs"], labels[t], subject, f"s{session}_t{t}")
            print("processed", session, os.path.basename(f))
    return col


def prep_case(cfg, d, root):
    import pandas as pd
    col = Collector(cfg)
    lo, hi = map(float, d["rating_range"])
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    pattern = os.path.join(root, "data", "interpolated", "physiological", "sub_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CASE physiological CSV files found: {pattern}")
    for f in files:
        sid_match = re.search(r"sub_(\d+)", os.path.basename(f))
        if not sid_match:
            continue
        sid = sid_match.group(1)
        ann_path = f.replace(os.sep + "physiological" + os.sep, os.sep + "annotations" + os.sep)
        if not os.path.isfile(ann_path):
            raise FileNotFoundError(f"Missing CASE annotation file: {ann_path}")
        ph, ann = pd.read_csv(f), pd.read_csv(ann_path)
        required = list(d["channels"]) + ["video"]
        missing = [c for c in required if c not in ph.columns]
        if missing:
            raise ValueError(f"{f}: missing physiological columns {missing}")
        if not {"valence", "arousal"}.issubset(ann.columns):
            raise ValueError(f"{ann_path}: expected valence and arousal columns")
        sig = zscore(ph[d["channels"]].to_numpy(dtype=np.float64).T)
        va = ((ann[["valence", "arousal"]].to_numpy(dtype=np.float64) - mid) / half).clip(-1, 1)
        n = min(sig.shape[1], len(va))
        videos = ph["video"].to_numpy()[:n]
        for video in d["keep_videos"]:
            idx = np.flatnonzero(videos == video)
            if len(idx) < int(d["fs"] * col.win):
                continue
            # CASE exports are expected to have contiguous video segments.
            if not np.all(np.diff(idx) == 1):
                raise ValueError(f"{f}: video {video} samples are not contiguous; inspect alignment")
            segment = sig[:, idx[0]:idx[-1] + 1]
            ratings = va[idx]
            starts, width = col.starts(segment.shape[1], d["fs"])
            for start in starts:
                col.add_trial(segment[:, start:start + width], d["fs"],
                              ratings[start:start + width].mean(0), sid, f"video{video}")
        print("processed CASE subject", sid)
    return col


def _prep_csv_recordings(cfg, d, root):
    """Read per-recording CSV files or a configured long-form time-series table."""
    import pandas as pd
    if not d.get("channels"):
        raise ValueError(
            f"{d.get('access_url', 'Dataset')}: set datasets.<name>.channels in "
            "configs/datasets.yaml to numeric time-series columns from your local files. "
            "Aggregate feature tables are not automatically interchangeable with raw signals."
        )
    label_map = {str(k).lower(): int(v) for k, v in d["label_map"].items()}
    col = Collector(cfg)
    files = sorted(glob.glob(os.path.join(root, d.get("glob", "**/*.csv")), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root}")

    if d.get("table_mode", False):
        label_col = d.get("label_column")
        if not label_col:
            raise ValueError("table_mode requires label_column in configs/datasets.yaml")
        subject_col, trial_col = d.get("subject_column"), d.get("trial_column")
        for f in files:
            df = pd.read_csv(f)
            required = list(d["channels"]) + [label_col]
            required += [x for x in (subject_col, trial_col) if x]
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(f"{f}: configured table columns missing: {missing}")
            df = df.copy()
            df[label_col] = df[label_col].astype(str).str.lower()
            df = df[df[label_col].isin(label_map)]
            if df.empty:
                continue
            subject_key, trial_key = subject_col or "__subject", trial_col or "__trial"
            if subject_col is None:
                df[subject_key] = os.path.relpath(f, root)
            if trial_col is None:
                df[trial_key] = os.path.splitext(os.path.relpath(f, root))[0]
            for (subject, trial, label), part in df.groupby(
                [subject_key, trial_key, label_col], sort=True
            ):
                sig = part[d["channels"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T
                if d.get("band"):
                    sig = bandpass(sig, float(d["fs"]), *d["band"])
                col.add_trial(zscore(sig), float(d["fs"]), label_map[str(label).lower()], subject, trial)
        if not col.C:
            raise RuntimeError("No rows matched configured label_column/label_map in table_mode")
        return col

    label_re = re.compile(d["filename_regex"], re.I) if d.get("filename_regex") else None
    subject_re = re.compile(d["subject_regex"], re.I) if d.get("subject_regex") else None
    for f in files:
        rel = os.path.relpath(f, root)
        label_match = label_re.search(rel) if label_re else None
        subject_match = subject_re.search(rel) if subject_re else None
        if not label_match or not label_match.groupdict().get("label"):
            continue
        raw_label = label_match.group("label").lower()
        if raw_label not in label_map:
            continue
        raw_subject = subject_match.groupdict().get("subject") if subject_match else None
        if not raw_subject:
            raw_subject = os.path.basename(os.path.dirname(f))
        df = pd.read_csv(f)
        missing = [c for c in d["channels"] if c not in df.columns]
        if missing:
            raise ValueError(f"{f}: configured channel columns missing: {missing}")
        sig = df[d["channels"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T
        if d.get("band"):
            sig = bandpass(sig, float(d["fs"]), *d["band"])
        col.add_trial(zscore(sig), float(d["fs"]), label_map[raw_label], raw_subject,
                      os.path.splitext(rel)[0])
    if not col.C:
        raise RuntimeError(
            f"No CSV recordings matched filename_regex/label_map under {root}. "
            "Check the Kaggle file layout and update configs/datasets.yaml."
        )
    return col

def prep_brainwave(cfg, d, root):
    return _prep_csv_recordings(cfg, d, root)


def prep_swell(cfg, d, root):
    return _prep_csv_recordings(cfg, d, root)


PREP = {
    "seed": prep_seed, "seediv": prep_seediv, "brainwave": prep_brainwave,
    "case": prep_case, "swell": prep_swell,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(PREP) + ["all"])
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--root", help="local raw-data directory; overrides raw_root")
    parser.add_argument("--out", help="override output path (only valid for one dataset)")
    parser.add_argument("--gamma", type=float, help="absolute shrinkage gamma")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if args.gamma is not None:
        if args.gamma <= 0:
            parser.error("--gamma must be positive")
        cfg["common"]["gamma"] = args.gamma
    names = list(PREP) if args.dataset == "all" else [args.dataset]
    if args.out and len(names) != 1:
        parser.error("--out can only be used with a single --dataset")
    for name in names:
        d = cfg["datasets"][name]
        root_path = args.root or d.get("raw_root", "")
        if not root_path:
            print(f"[skip] {name}: set raw_root or pass --root")
            continue
        if not os.path.isdir(root_path):
            raise NotADirectoryError(f"{name}: raw data directory does not exist: {root_path}")
        print(f"Preparing {name} from {root_path}")
        PREP[name](cfg, d, root_path).save(args.out or d["prepared"])
