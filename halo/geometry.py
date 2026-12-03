"""SPD geometry: shrinkage covariance, affine-invariant (Fisher-Rao) metric,
Frechet mean, tangent-space features. (Sec. 2.1, Eqs. 1-3)"""
import math
import torch

EPS = 1e-10


def sym(A):
    return 0.5 * (A + A.transpose(-1, -2))


def _apply(C, fn):
    w, V = torch.linalg.eigh(sym(C))
    return (V * fn(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def logm(C):      return _apply(C, lambda w: torch.log(w.clamp_min(EPS)))
def expm(S):      return _apply(S, torch.exp)
def sqrtm(C):     return _apply(C, lambda w: w.clamp_min(EPS).sqrt())
def inv_sqrtm(C): return _apply(C, lambda w: w.clamp_min(EPS).rsqrt())


def shrinkage_cov(X, gamma=1e-2):
    """Eq. (1): C = (1/T) X X^T + gamma I, with an ABSOLUTE gamma > 0.
    X: (p, T) window. Channels are z-scored per recording in preprocessing, so gamma has a
    fixed scale across corpora. The window mean is removed first (preprocessing)."""
    X = torch.as_tensor(X, dtype=torch.float64)
    X = X - X.mean(1, keepdim=True)
    p = X.shape[0]
    return X @ X.T / X.shape[1] + gamma * torch.eye(p, dtype=torch.float64)


@torch.no_grad()
def airm_pairwise(A, B=None):
    """Eq. (2). All-pairs affine-invariant distance. A:(n,p,p), B:(m,p,p) -> (n,m)."""
    symmetric = B is None
    A64 = A.double()
    B64 = A64 if symmetric else B.double()
    W = inv_sqrtm(A64)
    n, m = A64.shape[0], B64.shape[0]
    out = torch.zeros(n, m, dtype=torch.float64)
    for i in range(n):
        j0 = i + 1 if symmetric else 0
        if j0 >= m:
            continue
        M = W[i] @ B64[j0:] @ W[i]
        lam = torch.linalg.eigvalsh(sym(M)).clamp_min(EPS)
        out[i, j0:] = torch.log(lam).pow(2).sum(-1).sqrt()
    if symmetric:
        out = out + out.T
    return out.float()


@torch.no_grad()
def airm_pairs_idx(C, rows, cols, chunk=1024):
    """AIRM distance for explicit index pairs (C[rows[k]], C[cols[k]])."""
    out = []
    for s in range(0, len(rows), chunk):
        a = C[rows[s:s + chunk]].double()
        b = C[cols[s:s + chunk]].double()
        W = inv_sqrtm(a)
        lam = torch.linalg.eigvalsh(sym(W @ b @ W)).clamp_min(EPS)
        out.append(torch.log(lam).pow(2).sum(-1).sqrt().float())
    return torch.cat(out)


@torch.no_grad()
def frechet_mean(C, iters=10, tol=1e-6, max_n=1500, seed=0):
    """Karcher mean under the AIRM."""
    if C.shape[0] > max_n:
        g = torch.Generator().manual_seed(seed)
        C = C[torch.randperm(C.shape[0], generator=g)[:max_n]]
    C = C.double()
    M = C.mean(0)
    for _ in range(iters):
        Mh, Mi = sqrtm(M), inv_sqrtm(M)
        T = logm(sym(Mi @ C @ Mi)).mean(0)
        M = sym(Mh @ expm(T) @ Mh)
        if T.norm() < tol:
            break
    return M


def _vec_idx(p):
    iu = torch.triu_indices(p, p)
    w = torch.where(iu[0] == iu[1], torch.tensor(1.0), torch.tensor(math.sqrt(2.0)))
    return iu, w


@torch.no_grad()
def tangent_features(C, Cbar, chunk=512):
    """Eq. (3): s_i = vec(log(Cbar^{-1/2} C_i Cbar^{-1/2})), norm-preserving vec."""
    Mi = inv_sqrtm(Cbar.double())
    iu, w = _vec_idx(C.shape[-1])
    out = []
    for s in range(0, C.shape[0], chunk):
        S = logm(sym(Mi @ C[s:s + chunk].double() @ Mi))
        out.append((S[:, iu[0], iu[1]] * w.double()).float())
    return torch.cat(out)


@torch.no_grad()
def raw_features(C):
    """Ablation: vectorised covariance without the log map."""
    iu, w = _vec_idx(C.shape[-1])
    return C[:, iu[0], iu[1]] * w
