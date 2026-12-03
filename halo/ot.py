"""Fused Gromov-Wasserstein with KL marginal penalties (Eq. 4).

    F(pi) = (1-a) <c,pi> + a * sum_{ijkl} |Ds_ik - Dt_jl|^2 pi_ij pi_kl
            - eps H(pi) + tau [ KL(pi 1 | mu_s) + KL(pi^T 1 | mu_t) ]
    H(pi) = -sum pi (log pi - 1),   KL(p|mu) = sum p log(p/mu) - p + mu   (generalised KL)

Two solver paths, both for the UNBALANCED objective:
  * 'entropic' (eps > 0): entropic mirror descent [16,17]. The quadratic term is linearised at
    the current plan; the linearised sub-problem (with -eps H and the KL penalties) is solved
    exactly by log-domain unbalanced Sinkhorn scaling.
  * 'cg' (eps = 0): Frank-Wolfe / conditional gradient [12]. The linear sub-problem (unbalanced
    OT, no entropy) is solved to high accuracy with unbalanced Sinkhorn at a tiny
    eps_sub relative to the gradient range, followed by an exact line search on F.
    With unbalanced=False it calls POT's balanced fused_gromov_wasserstein instead.
"""
import torch


def kl_gen(p, mu):
    return (p * torch.log(p.clamp_min(1e-30) / mu) - p + mu).sum()


def gw_term(Ds, Dt, pi):
    p, q = pi.sum(1), pi.sum(0)
    return (p @ (Ds ** 2) @ p) + (q @ (Dt ** 2) @ q) - 2.0 * ((Ds @ pi @ Dt.T) * pi).sum()


def gw_grad(Ds, Dt, pi):
    """d/dpi of the quadratic GW term (symmetric Ds, Dt)."""
    p, q = pi.sum(1), pi.sum(0)
    return 2.0 * ((Ds ** 2 @ p)[:, None] + (Dt ** 2 @ q)[None, :] - 2.0 * Ds @ pi @ Dt.T)


def fgw_objective(pi, Ds, Dt, cost, alpha, eps, tau, mu_s, mu_t, unbalanced=True):
    ent = -(pi * (torch.log(pi.clamp_min(1e-30)) - 1)).sum()
    obj = (1 - alpha) * (cost * pi).sum() + alpha * gw_term(Ds, Dt, pi) - eps * ent
    if unbalanced:
        obj = obj + tau * (kl_gen(pi.sum(1), mu_s) + kl_gen(pi.sum(0), mu_t))
    return obj


def _unbalanced_sinkhorn(G, eps, tau, mu_s, mu_t, iters, unbalanced=True):
    """argmin <G,pi> - eps H(pi) + tau[KL(pi1|mu_s)+KL(pi^T1|mu_t)]  (log domain)."""
    f = tau / (tau + eps) if unbalanced else 1.0
    logK = -G / eps
    lu = torch.zeros_like(mu_s)
    lv = torch.zeros_like(mu_t)
    for _ in range(iters):
        lu = f * (mu_s.log() - torch.logsumexp(logK + lv[None, :], dim=1))
        lv = f * (mu_t.log() - torch.logsumexp(logK + lu[:, None], dim=0))
    pi = torch.exp(lu[:, None] + logK + lv[None, :])
    return pi if unbalanced else pi / pi.sum()


@torch.no_grad()
def fused_gw(Ds, Dt, cost, alpha=0.5, eps=0.05, tau=1.0, unbalanced=True,
             outer=15, inner=30, solver="entropic", mu_s=None, mu_t=None, return_objective=False):
    dev = cost.device
    Ds, Dt, cost = Ds.double().to(dev), Dt.double().to(dev), cost.double()
    n, m = cost.shape
    mu_s = torch.full((n,), 1.0 / n, dtype=torch.float64, device=dev) if mu_s is None else mu_s.double().to(dev)
    mu_t = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev) if mu_t is None else mu_t.double().to(dev)
    pi = mu_s[:, None] * mu_t[None, :]
    obj_eps = eps if solver == "entropic" else 0.0
    trace = [fgw_objective(pi, Ds, Dt, cost, alpha, obj_eps, tau, mu_s, mu_t, unbalanced).item()]

    if solver == "cg" and not unbalanced:
        import ot
        pi = torch.as_tensor(ot.gromov.fused_gromov_wasserstein(
            cost.cpu().numpy(), Ds.cpu().numpy(), Dt.cpu().numpy(), mu_s.cpu().numpy(), mu_t.cpu().numpy(),
            loss_fun="square_loss", alpha=alpha), dtype=torch.float64, device=dev)
    elif solver == "cg":
        for _ in range(outer):
            G = (1 - alpha) * cost + alpha * gw_grad(Ds, Dt, pi)
            eps_sub = 1e-2 * (G.max() - G.min()).clamp_min(1e-6)
            S = _unbalanced_sinkhorn(G, eps_sub, tau, mu_s, mu_t, inner * 4)
            best, best_t = None, 0.0
            for t in torch.linspace(0, 1, 21, dtype=torch.float64):
                cand = (1 - t) * pi + t * S
                o = fgw_objective(cand, Ds, Dt, cost, alpha, 0.0, tau, mu_s, mu_t).item()
                if best is None or o < best:
                    best, best_t = o, t
            pi = (1 - best_t) * pi + best_t * S
            trace.append(best)
    else:
        for _ in range(outer):
            p, q = pi.sum(1), pi.sum(0)
            G = (1 - alpha) * cost + alpha * gw_grad(Ds, Dt, pi)
            pi = _unbalanced_sinkhorn(G, eps, tau, mu_s, mu_t, inner, unbalanced)
            trace.append(fgw_objective(pi, Ds, Dt, cost, alpha, eps, tau, mu_s, mu_t, unbalanced).item())
    pi = pi.float()
    return (pi, trace) if return_objective else pi
