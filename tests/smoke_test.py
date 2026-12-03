"""python tests/smoke_test.py  -- runs HALO on synthetic data (no real corpora needed)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from halo import HALO, HaloConfig
from halo.synthetic import make_synthetic

torch.set_num_threads(4)
cfg = HaloConfig(rounds=8, steps_per_round=40, hidden=64)
for s, sp_, t, tp in [("seed", 10, "case", 6), ("seed", 10, "swell", 5), ("seed", 10, "seediv", 7)]:
    src, tgt = make_synthetic(s, sp_, seed=0), make_synthetic(t, tp, seed=1)
    h = HALO(src, tgt, cfg, device="cpu").fit(label_frac=0.05, seed=0, verbose=False)
    print(f"{s}({sp_}ch) -> {t}({tp}ch):", h.evaluate("test"))
