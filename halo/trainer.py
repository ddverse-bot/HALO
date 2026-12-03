"""HALO training (Algorithm 1): alternate between the FGW plan, propagated labels
and encoder updates."""
from dataclasses import dataclass, asdict
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn

from .affect import Plane
from .data import Corpus, split_by_subject, sample_label_subset
from .geometry import (frechet_mean, tangent_features, raw_features, airm_pairwise,
                       airm_pairs_idx)
from .metrics import evaluate_predictions
from .ot import fused_gw


@dataclass
class HaloConfig:
    # alignment (Eq. 4)
    alpha: float = 0.5          # shape (GW) vs feature/label cost; 0 = no shape, 1 = no labels
    eps: float = 0.05           # entropy; use solver="cg" for eps = 0
    tau: float = 1.0            # KL marginal weight (unbalanced plan)
    unbalanced: bool = True
    solver: str = "entropic"    # 'entropic' | 'cg'
    outer_iters: int = 15
    inner_iters: int = 30
    label_w: float = 1.0        # weight of the label-agreement part of c on labelled target anchors
    # propagation
    rho: float = 0.5
    knn: int = 10
    knn_cand: int = 20
    propagate: bool = True
    # loss weights (Eq. 5)
    lam_ss: float = 1.0
    lam_gw: float = 0.2
    lam_lp: float = 0.05
    lam_pl: float = 0.5
    # model / optimisation
    hidden: int = 256
    dropout: float = 0.2
    lr: float = 1e-3
    wd: float = 1e-4
    rounds: int = 20
    steps_per_round: int = 40
    batch: int = 128
    # ablation switches
    distance: str = "airm"      # 'airm' | 'euclid'  (cost between windows/anchors)
    features: str = "tangent"   # 'tangent' | 'raw'
    # anchors: 'subject' = per-subject Frechet-mean anchors (paper, Sec. 2.3);
    #          'subject_trial' = finer anchors per (subject, trial)
    anchor_by: str = "subject"
    # splits (subject-disjoint)
    src_split: tuple = (0.8, 0.2, 0.0)
    tgt_split: tuple = (0.7, 0.1, 0.2)


class Encoder(nn.Module):
    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4), nn.GELU(),
            nn.Linear(hidden // 4, 2), nn.Tanh())

    def forward(self, x):
        return self.net(x)


def _encode(enc, X, bs=4096):
    return torch.cat([enc(X[i:i + bs]) for i in range(0, len(X), bs)])


def _scatter_mean(v, idx, n):
    out = torch.zeros(n, v.shape[1], device=v.device, dtype=v.dtype)
    cnt = torch.zeros(n, device=v.device, dtype=v.dtype)
    out.index_add_(0, idx, v)
    cnt.index_add_(0, idx, torch.ones(len(idx), device=v.device, dtype=v.dtype))
    return out / cnt.clamp_min(1)[:, None], cnt


def _sqdist(a, b):
    return torch.cdist(a, b).pow(2)


class _Side:
    """Everything HALO needs about one corpus (geometry, features, anchors)."""

    def __init__(self, corp: Corpus, split, cfg: HaloConfig, seed, device):
        self.corp, self.task, self.device = corp, corp.task, device
        sp_ = split_by_subject(corp.subject, split, seed)
        self.idx_tr, self.idx_va, self.idx_te = sp_["train"], sp_["val"], sp_["test"]
        C = corp.C
        Ctr = C[self.idx_tr]
        self.Cbar = frechet_mean(Ctr, seed=seed)
        tang = tangent_features(C, self.Cbar)                         # always used for graph / anchors
        feats = tang if cfg.features == "tangent" else raw_features(C)
        mu, sd = feats[self.idx_tr].mean(0), feats[self.idx_tr].std(0).clamp_min(1e-6)
        self.X = ((feats - mu) / sd).to(device)
        self.tang_tr = tang[self.idx_tr]
        self.y = corp.y.to(device)
        self.y_tr = corp.y[self.idx_tr].to(device)
        self.Xtr = self.X[self.idx_tr]
        self.n_tr = len(self.idx_tr)

        # anchors: Frechet mean of the train windows of each subject (or subject-trial) group
        g = (corp.subject if cfg.anchor_by == "subject" else corp.group)[self.idx_tr]
        uniq, inv = np.unique(g, return_inverse=True)
        self.n_anchor = len(uniq)
        self.anchor_of = torch.as_tensor(inv, dtype=torch.long, device=device)
        members = [np.where(inv == a)[0] for a in range(self.n_anchor)]
        Ca = torch.stack([frechet_mean(Ctr[m], iters=5).float() for m in members])
        if cfg.distance == "airm":
            D = airm_pairwise(Ca)
        else:
            ta = torch.stack([self.tang_tr[m].mean(0) for m in members])
            D = torch.cdist(ta, ta)
        self.D = (D / D.mean().clamp_min(1e-8)).to(device)            # divide by mean entry
        self.Ctr = Ctr

    def build_graph(self, cfg: HaloConfig):
        """kNN graph on train windows; candidates from tangent space, refined with exact AIRM."""
        n = self.n_tr
        k = min(cfg.knn, n - 1)
        cand = min(max(cfg.knn_cand, k), n - 1)
        T = self.tang_tr
        idx = []
        for s in range(0, n, 2048):
            d = torch.cdist(T[s:s + 2048], T)
            d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
            idx.append(d.topk(cand, largest=False).indices)
        idx = torch.cat(idx)
        rows = torch.arange(n).repeat_interleave(cand)
        cols = idx.reshape(-1)
        if cfg.distance == "airm":
            dist = airm_pairs_idx(self.Ctr, rows, cols)
        else:
            dist = (T[rows] - T[cols]).norm(dim=-1)
        dist = dist.view(n, cand)
        vals, order = dist.topk(k, largest=False)
        cols = idx.gather(1, order)
        sigma2 = (vals ** 2).median().clamp_min(1e-8)
        w = torch.exp(-vals ** 2 / (2 * sigma2))
        r = torch.arange(n).repeat_interleave(k).numpy()
        W = sp.csr_matrix((w.reshape(-1).numpy(), (r, cols.reshape(-1).numpy())), shape=(n, n))
        W = W.maximum(W.T).tocsr()
        deg = np.asarray(W.sum(1)).ravel()
        dis = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        S = sp.diags(dis) @ W @ sp.diags(dis)
        self.L = (sp.identity(n) - S).tocsc()
        coo = W.tocoo()
        self.edge_r = torch.as_tensor(coo.row, dtype=torch.long, device=self.device)
        self.edge_c = torch.as_tensor(coo.col, dtype=torch.long, device=self.device)
        self.edge_w = torch.as_tensor(coo.data, dtype=torch.float32, device=self.device)
        self.inv_sqrt_deg = torch.as_tensor(dis, dtype=torch.float32, device=self.device)


class HALO:
    def __init__(self, source: Corpus, target: Corpus, cfg: HaloConfig = None, device=None):
        self.src, self.tgt = source, target
        self.cfg = cfg or HaloConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ------------------------------------------------------------------ fit
    def fit(self, label_frac, seed=0, verbose=True):
        cfg, dev = self.cfg, self.device
        torch.manual_seed(seed); np.random.seed(seed)
        S = _Side(self.src, cfg.src_split, cfg, seed, dev)
        T = _Side(self.tgt, cfg.tgt_split, cfg, seed, dev)
        T.build_graph(cfg)
        self.S, self.T = S, T

        self.encS = Encoder(S.X.shape[1], cfg.hidden, cfg.dropout).to(dev)
        self.encT = Encoder(T.X.shape[1], cfg.hidden, cfg.dropout).to(dev)
        self.plane = Plane().to(dev)
        params = list(self.encS.parameters()) + list(self.encT.parameters()) + list(self.plane.parameters())
        opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.wd)
        plane, sk, tk = self.plane, S.task, T.task

        # labelled target subset T_l (indices into the target train pool)
        lab_idx = sample_label_subset(T.y_tr.cpu(), tk, label_frac, seed)
        lab = torch.as_tensor(lab_idx, device=dev)
        is_lab = torch.zeros(T.n_tr, dtype=torch.bool, device=dev); is_lab[lab] = True
        unl = torch.where(~is_lab)[0]
        posT_win = torch.zeros(T.n_tr, 2, device=dev)
        posT_win[lab] = plane.label_to_M(tk, T.y_tr[lab])
        Ytrue = plane.label_space(tk, T.y_tr[lab])
        # target anchor label positions (mean over labelled members)
        a_pos_T, a_cnt_T = _scatter_mean(posT_win * is_lab[:, None], T.anchor_of, T.n_anchor)
        a_lab_cnt = torch.zeros(T.n_anchor, device=dev).index_add_(0, T.anchor_of, is_lab.float())
        a_pos_T = a_pos_T * a_cnt_T[:, None] / a_lab_cnt.clamp_min(1)[:, None]
        a_has_lab = a_lab_cnt > 0

        self.history = []
        for r in range(cfg.rounds):
            # ---- (a) plan with encoders fixed ---------------------------------
            self.encS.eval(); self.encT.eval()
            with torch.no_grad():
                mS = plane(_encode(self.encS, S.Xtr))
                mT = plane(_encode(self.encT, T.Xtr))
                plane.update_region(mS)
                aS, _ = _scatter_mean(mS, S.anchor_of, S.n_anchor)
                aT, _ = _scatter_mean(mT, T.anchor_of, T.n_anchor)
                posS_win = plane.label_to_M(sk, S.y_tr)
                posS_a, _ = _scatter_mean(posS_win, S.anchor_of, S.n_anchor)
                cost = _sqdist(aS, aT)
                cscale = cost.mean().clamp_min(1e-8)
                cost = cost / cscale
                if a_has_lab.any():
                    lc = _sqdist(posS_a, a_pos_T[a_has_lab])
                    cost[:, a_has_lab] += cfg.label_w * lc / lc.mean().clamp_min(1e-8)
                plan = fused_gw(S.D, T.D, cost, alpha=cfg.alpha, eps=cfg.eps, tau=cfg.tau,
                                unbalanced=cfg.unbalanced, outer=cfg.outer_iters,
                                inner=cfg.inner_iters, solver=cfg.solver)
                plan = plan.to(dev)

                # ---- (b) carry source labels along the plan, read in target task --
                # each source window's label is read in the target task, then averaged per anchor
                # (an anchor therefore carries a label *distribution*, not a collapsed mean)
                readS, _ = _scatter_mean(plane.pred(tk, posS_win), S.anchor_of, S.n_anchor)
                mass = plan.sum(0)
                Rt = (plan.T @ readS) / mass.clamp_min(1e-12)[:, None]
                Rt[mass < 1e-10] = readS.mean(0)
                Yhat = Rt[T.anchor_of].clone()
                Yhat[lab] = Ytrue
                # ---- (c) propagate along the target geometry -----------------------
                if cfg.propagate:
                    lu = spla.splu((T.L + cfg.rho * sp.identity(T.n_tr)).tocsc())
                    F = cfg.rho * lu.solve(Yhat.cpu().numpy().astype(np.float64))
                    Fstar = torch.as_tensor(F, dtype=torch.float32, device=dev)
                else:
                    Fstar = Yhat
                if tk.kind == "discrete":
                    Fstar = Fstar.clamp_min(0); Fstar = Fstar / Fstar.sum(1, keepdim=True).clamp_min(1e-8)
                elif tk.kind == "stress":
                    Fstar = Fstar.clamp(0, 1)
                else:
                    Fstar = Fstar.clamp(-1.2, 1.2)

            # ---- (d) encoder steps on L (Eq. 5) ------------------------------------
            self.encS.train(); self.encT.train(); plane.train()
            logs = np.zeros(5)
            for _ in range(cfg.steps_per_round):
                B = cfg.batch
                is_ = torch.randint(0, S.n_tr, (B,), device=dev)
                mb = plane(self.encS(S.Xtr[is_]))
                l_src = plane.hard_loss(sk, mb, S.y_tr[is_])

                l_ss = torch.zeros((), device=dev)
                if len(lab) > 0 and cfg.lam_ss > 0:
                    il = lab[torch.randint(0, len(lab), (min(B, len(lab)),), device=dev)]
                    l_ss = plane.hard_loss(tk, plane(self.encT(T.Xtr[il])), T.y_tr[il])

                iu = unl[torch.randint(0, len(unl), (B,), device=dev)] if len(unl) else is_[:0]
                jt = torch.cat([iu, lab[torch.randint(0, len(lab), (min(B // 4, len(lab)),), device=dev)]]) \
                    if len(lab) else iu
                mt = plane(self.encT(T.Xtr[jt]))
                # fused alignment term <c, pi*>, window-level stochastic estimate
                P = plan[S.anchor_of[is_]][:, T.anchor_of[jt]]
                c = _sqdist(mb, mt) / cscale
                if is_lab[jt].any():
                    lp = _sqdist(posS_win[is_], posT_win[jt]) * is_lab[jt][None, :].float()
                    c = c + cfg.label_w * lp / lp.mean().clamp_min(1e-8)
                l_gw = (1 - cfg.alpha) * (P * c).sum() / P.sum().clamp_min(1e-12)

                l_pl = plane.soft_loss(tk, mt[:len(iu)], Fstar[iu]) if len(iu) else torch.zeros((), device=dev)

                l_lp = torch.zeros((), device=dev)
                if cfg.propagate and cfg.lam_lp > 0:
                    e = torch.randint(0, len(T.edge_r), (B,), device=dev)
                    ei, ej, ew = T.edge_r[e], T.edge_c[e], T.edge_w[e]
                    Pi = plane.pred(tk, plane(self.encT(T.Xtr[ei]))) * T.inv_sqrt_deg[ei][:, None]
                    Pj = plane.pred(tk, plane(self.encT(T.Xtr[ej]))) * T.inv_sqrt_deg[ej][:, None]
                    l_lp = (ew * (Pi - Pj).pow(2).sum(1)).mean()

                loss = (l_src + cfg.lam_ss * l_ss + cfg.lam_gw * l_gw
                        + cfg.lam_lp * l_lp + cfg.lam_pl * l_pl)
                opt.zero_grad(); loss.backward(); opt.step()
                logs += np.array([l_src.item(), l_ss.item(), l_gw.item(), l_lp.item(), l_pl.item()])
            logs /= cfg.steps_per_round
            rec = dict(round=r, src=logs[0], ss=logs[1], gw=logs[2], lp=logs[3], pl=logs[4])
            if verbose and (r % 5 == 0 or r == cfg.rounds - 1):
                val = self.evaluate("val")
                rec["tgt_val"] = val
                print(f"[round {r:02d}] " + " ".join(f"{k}={v:.3f}" for k, v in rec.items()
                      if isinstance(v, float)) + f" | tgt_val={val}")
            self.history.append(rec)
        return self

    # ------------------------------------------------------------- evaluate
    @torch.no_grad()
    def evaluate(self, split="test"):
        self.encT.eval()
        T = self.T
        idx = {"train": T.idx_tr, "val": T.idx_va, "test": T.idx_te}[split]
        if len(idx) == 0:
            return {}
        m = self.plane(_encode(self.encT, T.X[idx]))
        return evaluate_predictions(T.task, self.plane, m, T.y[idx])

    @torch.no_grad()
    def evaluate_source(self, split="val"):
        self.encS.eval()
        S = self.S
        idx = {"train": S.idx_tr, "val": S.idx_va, "test": S.idx_te}[split]
        m = self.plane(_encode(self.encS, S.X[idx]))
        return evaluate_predictions(S.task, self.plane, m, S.y[idx])

    def config_dict(self):
        return asdict(self.cfg)
