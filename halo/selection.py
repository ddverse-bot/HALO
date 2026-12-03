"""Hyper-parameter selection on the SOURCE validation fold (paper, Sec. 3).

For each configuration in a grid we train HALO on (source train, target train + the labelled
subset) and score the source-head on held-out SOURCE subjects (macro-F1, or CCC for CASE).
Target validation / test data are never used. Selection seeds are separate from evaluation seeds."""
import itertools
from dataclasses import replace
import numpy as np
from .trainer import HALO


def source_score(res, task):
    return res["ccc"] if task.kind == "regression" else res["macro_f1"]


def select_hparams(src, tgt, base_cfg, grid, label_frac, seeds, device=None, log=print):
    keys = list(grid)
    table = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        over = dict(zip(keys, combo))
        cfg = replace(base_cfg, **over)
        scores = []
        for sd in seeds:
            h = HALO(src, tgt, cfg, device=device).fit(label_frac, seed=sd, verbose=False)
            scores.append(source_score(h.evaluate_source("val"), src.task))
        table.append((over, float(np.mean(scores))))
        log(f"  select {over} -> source-val {np.mean(scores):.4f}")
    best = max(table, key=lambda r: r[1])
    return best[0], table
