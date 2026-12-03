import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score
from .affect import ccc


def three_class_from_valence(v, lo=-1 / 3, hi=1 / 3):
    v = np.asarray(v)
    return np.digitize(v, [lo, hi])          # 0 low, 1 mid, 2 high


def evaluate_predictions(task, plane, m, y):
    """m: encoder outputs on M after g (n,2); y: ground truth in task format."""
    out = {}
    if task.kind in ("discrete", "stress"):
        pred = plane.decide(task, m).cpu().numpy()
        yt = y.cpu().numpy()
        out["macro_f1"] = float(f1_score(yt, pred, average="macro"))
        out["acc"] = float(accuracy_score(yt, pred))
    else:
        c = ccc(m.cpu(), y.float().cpu())
        out["ccc"] = float(c.mean())
        out["ccc_valence"], out["ccc_arousal"] = float(c[0]), float(c[1])
        yt3 = three_class_from_valence(y[:, 0].cpu().numpy())
        pr3 = three_class_from_valence(m[:, 0].cpu().numpy())
        out["macro_f1"] = float(f1_score(yt3, pr3, average="macro"))   # 3-class read-out
    return out
