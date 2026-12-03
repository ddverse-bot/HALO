"""One valence/arousal plane M for every label type (Sec. 2.2).
Coordinates of M: m = (valence, arousal), both roughly in [-1, 1]."""
from dataclasses import dataclass
from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TaskSpec:
    name: str
    kind: str                       # 'discrete' | 'regression' | 'stress'
    classes: Sequence[str] = ()
    protos: Optional[torch.Tensor] = None   # (K, 2) sector prototypes on M

    @property
    def out_dim(self):
        return {"discrete": len(self.classes), "regression": 2, "stress": 1}[self.kind]


def _t(x):
    return torch.tensor(x, dtype=torch.float32)


# Circumplex prototypes (valence, arousal). Class order = integer label order.
_SEED3 = _t([[-0.7, 0.3], [0.0, -0.3], [0.7, 0.3]])                      # neg, neu, pos
_SEED4 = _t([[0.0, -0.3], [-0.7, -0.5], [-0.7, 0.7], [0.8, 0.5]])        # neutral, sad, fear, happy

TASKS = {
    "seed":      TaskSpec("seed", "discrete", ("negative", "neutral", "positive"), _SEED3),
    "seediv":    TaskSpec("seediv", "discrete", ("neutral", "sad", "fear", "happy"), _SEED4),
    "brainwave": TaskSpec("brainwave", "discrete", ("negative", "neutral", "positive"), _SEED3),
    "case":      TaskSpec("case", "regression"),   # y = (valence, arousal) scaled to [-1, 1]
    "swell":     TaskSpec("swell", "stress"),      # y in {0 (no stress), 1 (stress)}
}


def get_task(name):
    return TASKS[name.lower().replace("-", "")]


STRESS_POS = _t([-0.6, 0.6])    # where a "stressed" label sits on M
CALM_POS = _t([0.4, -0.3])      # where a "not stressed" label sits on M


def ccc(x, y, eps=1e-8):
    """Lin's concordance correlation coefficient along dim 0, per column."""
    mx, my = x.mean(0), y.mean(0)
    vx, vy = x.var(0, unbiased=False), y.var(0, unbiased=False)
    cov = ((x - mx) * (y - my)).mean(0)
    return 2 * cov / (vx + vy + (mx - my) ** 2 + eps)


class Plane(nn.Module):
    """Shared head g (linear on M) plus label readouts that are functions on M."""

    def __init__(self, tau_sector=0.25, tau0=0.2):
        super().__init__()
        self.g = nn.Linear(2, 2)
        with torch.no_grad():
            self.g.weight.copy_(torch.eye(2))
            self.g.bias.zero_()
        self.tau_sector, self.tau0 = tau_sector, tau0
        self.register_buffer("v0", torch.zeros(()))
        self.register_buffer("a0", torch.zeros(()))

    def forward(self, z):
        return self.g(z)

    @torch.no_grad()
    def update_region(self, m):
        """R_stress = {a > a0, v < v0}; a0, v0 = medians of mapped source points."""
        self.v0.copy_(m[:, 0].median())
        self.a0.copy_(m[:, 1].median())

    # ---- readouts -------------------------------------------------------
    def sector_logits(self, task, m):
        protos = task.protos.to(m.device)
        return -((m[:, None, :] - protos[None]) ** 2).sum(-1) / self.tau_sector

    def p_stress(self, m):
        return (torch.sigmoid((m[:, 1] - self.a0) / self.tau0) *
                torch.sigmoid((self.v0 - m[:, 0]) / self.tau0))

    def pred(self, task, m):
        """Prediction in label space: probs (K), (v,a), or P(stress) as (n,1)."""
        if task.kind == "discrete":
            return F.softmax(self.sector_logits(task, m), dim=-1)
        if task.kind == "regression":
            return m
        return self.p_stress(m)[:, None]

    def decide(self, task, m):
        if task.kind == "discrete":
            return self.sector_logits(task, m).argmax(-1)
        if task.kind == "regression":
            return m
        return (self.p_stress(m) > 0.25).long()      # corner of the product of two 0.5 sigmoids

    # ---- labels <-> M -----------------------------------------------------
    def label_to_M(self, task, y):
        """Position on M of a ground-truth label."""
        if task.kind == "discrete":
            return task.protos.to(y.device)[y]
        if task.kind == "regression":
            return y.float()
        return torch.where((y == 1)[:, None], STRESS_POS.to(y.device), CALM_POS.to(y.device))

    def label_space(self, task, y):
        """Ground-truth label as a vector in the prediction space (for propagation)."""
        if task.kind == "discrete":
            return F.one_hot(y, task.out_dim).float()
        if task.kind == "regression":
            return y.float()
        return y.float()[:, None]

    # ---- losses (Eq. 5) ------------------------------------------------------
    def hard_loss(self, task, m, y):
        if task.kind == "discrete":
            return F.cross_entropy(self.sector_logits(task, m), y)
        if task.kind == "regression":
            if m.shape[0] < 4:
                return F.mse_loss(m, y.float())
            return (1 - ccc(m, y.float())).mean()          # CCC loss
        p = self.p_stress(m).clamp(1e-5, 1 - 1e-5)
        return F.binary_cross_entropy(p, y.float())        # smooth region loss

    def soft_loss(self, task, m, target):
        """Fit predictions to propagated labels F*."""
        if task.kind == "discrete":
            return -(target * F.log_softmax(self.sector_logits(task, m), -1)).sum(-1).mean()
        if task.kind == "regression":
            return F.mse_loss(m, target)
        p = self.p_stress(m).clamp(1e-5, 1 - 1e-5)
        return F.binary_cross_entropy(p, target[:, 0].clamp(0, 1))
