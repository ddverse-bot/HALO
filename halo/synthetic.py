"""Synthetic corpora sharing one latent valence/arousal structure but with different
channel counts and label types. For smoke tests only."""
import numpy as np
from .data import make_corpus
from .affect import get_task


def _rand_orth(p, rng):
    q, _ = np.linalg.qr(rng.randn(p, p))
    return q


def make_synthetic(name, p, n_subj=8, n_trial=8, n_win=8, seed=0, strength=0.9):
    rng = np.random.RandomState(seed + 17 * p)
    task = get_task(name)
    uv, ua = rng.randn(p), rng.randn(p)
    uv, ua = uv / np.linalg.norm(uv), ua / np.linalg.norm(ua)
    Q = _rand_orth(p, rng)
    base = rng.randn(p) * 0.3
    Cs, ys, subs, trials = [], [], [], []
    for s in range(n_subj):
        jit = rng.randn(p) * 0.2
        for t in range(n_trial):
            # latent affect of the trial
            if task.kind == "discrete":
                k = rng.randint(len(task.classes)); lat = task.protos[k].numpy(); y = k
            elif task.kind == "regression":
                lat = rng.uniform(-0.8, 0.8, 2); y = lat
            else:
                k = rng.randint(2); lat = np.array([-0.6, 0.6]) if k else np.array([0.4, -0.3]); y = k
            for _ in range(n_win):
                l = lat + 0.12 * rng.randn(2)
                logeig = base + jit + strength * (l[0] * uv + l[1] * ua) * 2 + 0.15 * rng.randn(p)
                C = (Q * np.exp(logeig)) @ Q.T
                Cs.append(0.5 * (C + C.T) + 1e-4 * np.eye(p)); ys.append(y); subs.append(s); trials.append(t)
    return make_corpus(name, np.stack(Cs), np.array(ys), subs, trials)
