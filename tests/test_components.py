"""Unit checks of the pieces against the paper's equations.  python -m pytest tests  (or python tests/test_components.py)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from halo.geometry import (shrinkage_cov, airm_pairwise, frechet_mean, tangent_features, logm, inv_sqrtm, sym)
from halo.ot import fused_gw, fgw_objective, gw_term, gw_grad
from halo.affect import Plane, get_task, ccc, STRESS_POS, CALM_POS
from halo.data import split_by_subject, sample_label_subset
from halo.synthetic import make_synthetic

torch.manual_seed(0)


def rand_spd(n, p):
    A = torch.randn(n, p, p, dtype=torch.float64)
    return A @ A.transpose(-1, -2) / p + 0.5 * torch.eye(p, dtype=torch.float64)


# ---------------- geometry: Eqs. (1)-(3) ----------------
def test_shrinkage_eq1():
    X = torch.randn(5, 400, dtype=torch.float64)
    C = shrinkage_cov(X, gamma=0.01)
    Xc = X - X.mean(1, keepdim=True)
    assert torch.allclose(C, Xc @ Xc.T / 400 + 0.01 * torch.eye(5, dtype=torch.float64))
    assert torch.linalg.eigvalsh(C).min() > 0


def test_airm_properties():
    C = rand_spd(6, 5)
    D = airm_pairwise(C.float())
    assert torch.allclose(D, D.T) and D.diagonal().abs().max() < 1e-6
    # Eq. (2) directly
    l = torch.linalg.eigvals(torch.linalg.inv(C[0]) @ C[1]).real
    assert abs(D[0, 1].item() - torch.log(l).pow(2).sum().sqrt().item()) < 1e-3
    # congruence invariance  C -> A C A^T
    A = torch.randn(5, 5, dtype=torch.float64) + 3 * torch.eye(5, dtype=torch.float64)
    D2 = airm_pairwise((A @ C @ A.T).float())
    assert torch.allclose(D, D2, rtol=2e-3, atol=2e-3)


def test_tangent_map_eq3():
    C = rand_spd(20, 4)
    Cbar = frechet_mean(C)
    s = tangent_features(C.float(), Cbar.float())
    # ||vec(log(Cbar^-1/2 C Cbar^-1/2))||_2 == delta_R(Cbar, C)
    d = airm_pairwise(Cbar[None].float(), C.float())[0]
    assert torch.allclose(s.norm(dim=1), d, rtol=1e-3, atol=1e-3)
    # Frechet mean has (near) zero mean tangent vector
    assert s.mean(0).norm() < 1e-2


# ---------------- OT: Eq. (4) ----------------
def _toy(n=7, m=5):
    Ds = airm_pairwise(rand_spd(n, 4).float()); Dt = airm_pairwise(rand_spd(m, 3).float())
    return (Ds / Ds.mean()).double(), (Dt / Dt.mean()).double(), torch.rand(n, m, dtype=torch.float64)


def test_gw_gradient_matches_autograd():
    Ds, Dt, _ = _toy()
    pi = torch.rand(7, 5, dtype=torch.float64, requires_grad=True)
    gw_term(Ds, Dt, pi).backward()
    assert torch.allclose(pi.grad, gw_grad(Ds, Dt, pi.detach()), rtol=1e-8)
    # and gw_term equals the brute-force quadruple sum
    p = pi.detach()
    brute = sum((Ds[i, k] - Dt[j, l]) ** 2 * p[i, j] * p[k, l]
                for i in range(7) for j in range(5) for k in range(7) for l in range(5))
    assert abs(brute - gw_term(Ds, Dt, p)) < 1e-9


def test_solvers_decrease_objective():
    Ds, Dt, cost = _toy()
    for solver, eps in [("entropic", 0.1), ("cg", 0.0)]:
        pi, tr = fused_gw(Ds, Dt, cost, alpha=0.5, eps=eps, tau=1.0, solver=solver, outer=12,
                          return_objective=True)
        assert tr[-1] < tr[0], (solver, tr)
        assert (pi >= 0).all()


def test_unbalanced_vs_balanced_marginals():
    Ds, Dt, cost = _toy()
    pb = fused_gw(Ds, Dt, cost, eps=0.1, unbalanced=False)
    assert abs(pb.sum(1).sum().item() - 1) < 1e-4 and torch.allclose(pb.sum(1), torch.full((7,), 1 / 7), atol=1e-3)
    pu = fused_gw(Ds, Dt, cost, eps=0.1, tau=0.1, unbalanced=True)
    assert not torch.allclose(pu.sum(1), torch.full((7,), 1 / 7), atol=1e-3)   # marginals are free to move


# ---------------- affect plane (Sec. 2.2) ----------------
def test_stress_region_and_labels():
    pl = Plane(); pl.a0.fill_(0.0); pl.v0.fill_(0.0)
    assert pl.p_stress(STRESS_POS[None])[0] > 0.9 and pl.p_stress(CALM_POS[None])[0] < 0.1
    sw, se, case = get_task("swell"), get_task("seed"), get_task("case")
    assert torch.allclose(pl.label_to_M(se, torch.tensor([0, 1, 2])), se.protos)
    y = torch.tensor([[0.3, -0.2]]); assert torch.allclose(pl.label_to_M(case, y), y)
    # negative emotion sector -> stress-leaning reading; positive -> calm reading
    neg, pos = se.protos[0:1], se.protos[2:3]
    assert pl.p_stress(neg)[0] > pl.p_stress(pos)[0]
    x = torch.randn(50, 2); assert abs(ccc(x, x).mean().item() - 1) < 1e-4


# ---------------- data protocol ----------------
def test_splits_and_label_sampling():
    c = make_synthetic("seed", 6, n_subj=10, n_trial=4, n_win=5)
    sp = split_by_subject(c.subject, (0.7, 0.1, 0.2), seed=3)
    sets = {k: set(c.subject[v]) for k, v in sp.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    grp = {k: set(c.group[v]) for k, v in sp.items()}          # trials are disjoint too
    assert not (grp["train"] & grp["test"]) and not (grp["train"] & grp["val"])
    assert sum(len(v) for v in sp.values()) == len(c)
    ytr = c.y[sp["train"]]
    for frac in (0.01, 0.05, 0.2):
        idx = sample_label_subset(ytr, c.task, frac, seed=0)
        assert len(set(idx)) == len(idx) and len(idx) >= int(np.ceil(frac * len(ytr))) - 1
        assert len(np.unique(ytr[idx].numpy())) == len(np.unique(ytr.numpy()))     # >=1 per class


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
