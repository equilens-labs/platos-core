#!/usr/bin/env python3
"""Math primitives for Plato's Key residual-stream alignment:
- Closed-form rigid Procrustes + spread-matching scale (supports d_A != d_B)
  with optional CUDA float64 Gram-eigh acceleration (~100x faster than CPU SVD)
- PCA rank-truncated Procrustes (fit strictly on train split)
- Chained map composition (A -> B -> C)
- Mutual k-Nearest Neighbors (mKNN)
- Exact Haar-random orthogonal control matrix (Mezzadri 2007 QR with sign fix)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    _HAS_CUDA = False


@dataclass
class ProcrustesMap:
    mu_a: np.ndarray       # (d_a,) float64
    mu_b: np.ndarray       # (d_b,) float64
    R: np.ndarray          # (d_b, d_a) float64 semi-orthogonal (or polar factor)
    scale_norm: float      # ||X_b||_F / ||X_a||_F  (spread-matching)
    scale_opt: float       # tr(S) / ||X_a||_F^2    (least-squares optimal)
    singular_values: np.ndarray  # (min(d_a, d_b),)
    mu_b_opt: np.ndarray | None = None  # optional distinct offset for scale_opt composition

    def transform(self, x_a: np.ndarray, use_opt_scale: bool = False) -> np.ndarray:
        """Map (..., d_a) -> (..., d_b) in float64."""
        s = self.scale_opt if use_opt_scale else self.scale_norm
        offset = self.mu_b_opt if (use_opt_scale and self.mu_b_opt is not None) else self.mu_b
        centered = np.asarray(x_a, dtype=np.float64) - self.mu_a
        if _HAS_CUDA and self.R.size >= 512 * 512 and centered.ndim == 2 and centered.shape[0] >= 32:
            tc = torch.tensor(centered, dtype=torch.float64, device="cuda:0")
            tR = torch.tensor(self.R, dtype=torch.float64, device="cuda:0")
            proj = (tc @ tR.T).cpu().numpy()
            del tc, tR
            return offset + s * proj
        return offset + s * (centered @ self.R.T)


@dataclass
class PCATruncatedMap:
    k: int
    mu_a: np.ndarray       # (d_a,)
    mu_b: np.ndarray       # (d_b,)
    P_a: np.ndarray        # (d_a, k) top-k right singular vectors of centered X_a
    P_b: np.ndarray        # (d_b, k) top-k right singular vectors of centered X_b
    R_k: np.ndarray        # (k, k) orthogonal
    scale_k: float         # ||Z_b||_F / ||Z_a||_F (spread match inside top-k)
    var_explained_a: float
    var_explained_b: float

    def transform(self, x_a: np.ndarray) -> np.ndarray:
        """Map (..., d_a) -> (..., d_b) through k-dim PCA bottleneck."""
        centered = np.asarray(x_a, dtype=np.float64) - self.mu_a
        z_a = centered @ self.P_a          # (..., k)
        z_b = self.scale_k * (z_a @ self.R_k.T)  # (..., k)
        return self.mu_b + (z_b @ self.P_b.T)


def filter_norm_outliers(x_a: np.ndarray, x_b: np.ndarray, max_med_ratio: float = 5.0) -> np.ndarray:
    """Return boolean mask keeping rows whose L2 norm is within max_med_ratio * median in both spaces.
    Strictly used on training splits to prevent BOS-less attention-sink spikes (e.g. Qwen2.5 ||x||~15,000)
    from corrupting global Frobenius scale and cross-covariance SVD.
    """
    na = np.linalg.norm(np.asarray(x_a, dtype=np.float64), axis=1)
    nb = np.linalg.norm(np.asarray(x_b, dtype=np.float64), axis=1)
    med_a = float(np.median(na[na > 0])) if np.any(na > 0) else 1.0
    med_b = float(np.median(nb[nb > 0])) if np.any(nb > 0) else 1.0
    return (na > 0) & (nb > 0) & (na <= max_med_ratio * med_a) & (nb <= max_med_ratio * med_b)


def _polar_svd_gpu_or_cpu(M: np.ndarray, use_gpu: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Compute polar factor R = U @ Vt (on non-zero singular subspace) and singular values S of M (d_b, d_a).

    Uses true float64 on both GPU (CUDA Gram eigh with >1e-6 * s[0] floor) and CPU (SVD) so
    rank-deficient N < d matrices preserve exact semi-orthogonality without float32 Gram squaring.
    """
    if use_gpu and _HAS_CUDA and min(M.shape) >= 512:
        tM = torch.tensor(M, dtype=torch.float64, device="cuda:0")
        if tM.shape[0] >= tM.shape[1]:
            evals, V = torch.linalg.eigh(tM.T @ tM)
            evals = evals.flip(0)
            V = V.flip(1)
            s = evals.clamp_min(0).sqrt()
            keep = s > (1e-6 * s[0].clamp_min(1e-12))
            U = (tM @ V[:, keep]) / s[keep].unsqueeze(0)
            R = (U @ V[:, keep].T).cpu().numpy().astype(np.float64)
        else:
            evals, U = torch.linalg.eigh(tM @ tM.T)
            evals = evals.flip(0)
            U = U.flip(1)
            s = evals.clamp_min(0).sqrt()
            keep = s > (1e-6 * s[0].clamp_min(1e-12))
            V = (tM.T @ U[:, keep]) / s[keep].unsqueeze(0)
            R = (U[:, keep] @ V.T).cpu().numpy().astype(np.float64)
        S = s.cpu().numpy().astype(np.float64)
        return R, S

    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    keep = S > (1e-10 * max(float(S[0]), 1e-12))
    R = U[:, keep] @ Vt[keep, :]
    return R, S


def fit_procrustes(x_a: np.ndarray, x_b: np.ndarray, use_gpu: bool = True) -> ProcrustesMap:
    """Fit closed-form rigid Procrustes map z_B = mu_B + s * R @ (z_A - mu_A).

    x_a: (N, d_a), x_b: (N, d_b).
    """
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    if xa.shape[0] != xb.shape[0] or xa.ndim != 2 or xb.ndim != 2:
        raise ValueError(f"Shape mismatch: xa={xa.shape}, xb={xb.shape}")
    mu_a = xa.mean(axis=0)
    mu_b = xb.mean(axis=0)
    ca = xa - mu_a
    cb = xb - mu_b

    # Fast exact thin-QR polar SVD when N << min(d_a, d_b):
    # C_A^T = Q_A R_A, C_B^T = Q_B R_B => M = C_B^T C_A = Q_B (R_B R_A^T) Q_A^T.
    # Exact float64 SVD on (N x N) K = R_B R_A^T is identical to d_b x d_a SVD and ~100x faster!
    N_rows, d_a = ca.shape
    d_b = cb.shape[1]
    if N_rows < min(d_a, d_b) // 2:
        if use_gpu and _HAS_CUDA and min(d_a, d_b) >= 512:
            tca = torch.tensor(ca, dtype=torch.float64, device="cuda:0")
            tcb = torch.tensor(cb, dtype=torch.float64, device="cuda:0")
            Qa, Ra = torch.linalg.qr(tca.T, mode="reduced")  # (d_a, N), (N, N)
            Qb, Rb = torch.linalg.qr(tcb.T, mode="reduced")  # (d_b, N), (N, N)
            Uk, Sk, Vkt = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            keep = Sk > (1e-10 * Sk[0].clamp_min(1e-12))
            R = ((Qb @ Uk[:, keep]) @ (Vkt[keep, :] @ Qa.T)).cpu().numpy().astype(np.float64)
            S = Sk.cpu().numpy().astype(np.float64)
        else:
            Qa, Ra = np.linalg.qr(ca.T, mode="reduced")
            Qb, Rb = np.linalg.qr(cb.T, mode="reduced")
            Uk, Sk, Vkt = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
            keep = Sk > (1e-10 * max(float(Sk[0]), 1e-12))
            R = (Qb @ Uk[:, keep]) @ (Vkt[keep, :] @ Qa.T)
            S = Sk
    else:
        # M = C_B^T C_A in R^{d_b x d_a}
        if use_gpu and _HAS_CUDA and min(d_a, d_b) >= 512:
            tca = torch.tensor(ca, dtype=torch.float64, device="cuda:0")
            tcb = torch.tensor(cb, dtype=torch.float64, device="cuda:0")
            M = (tcb.T @ tca).cpu().numpy().astype(np.float64)
        else:
            M = cb.T @ ca

        R, S = _polar_svd_gpu_or_cpu(M, use_gpu=use_gpu)

    norm_a_sq = float(np.sum(ca * ca))
    norm_b_sq = float(np.sum(cb * cb))
    scale_norm = float(np.sqrt(norm_b_sq / max(norm_a_sq, 1e-12)))
    scale_opt = float(np.sum(S) / max(norm_a_sq, 1e-12))

    return ProcrustesMap(
        mu_a=mu_a,
        mu_b=mu_b,
        R=R,
        scale_norm=scale_norm,
        scale_opt=scale_opt,
        singular_values=S,
    )


def _pca_basis(centered: np.ndarray, use_gpu: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (singular_values, Vt) of centered (N, d) sorted descending in float64."""
    if use_gpu and _HAS_CUDA and min(centered.shape) >= 512:
        tc = torch.tensor(centered, dtype=torch.float64, device="cuda:0")
        N, d = tc.shape
        if N <= d:
            evals, U = torch.linalg.eigh(tc @ tc.T)
            evals = evals.flip(0)
            U = U.flip(1)
            s = evals.clamp_min(0).sqrt()
            keep = s > (1e-7 * s[0].clamp_min(1e-12))
            Vt = (U[:, keep].T @ tc) / s[keep].unsqueeze(1)
            return s[keep].cpu().numpy().astype(np.float64), Vt.cpu().numpy().astype(np.float64)
        else:
            evals, V = torch.linalg.eigh(tc.T @ tc)
            evals = evals.flip(0)
            V = V.flip(1)
            s = evals.clamp_min(0).sqrt()
            return s.cpu().numpy().astype(np.float64), V.T.cpu().numpy().astype(np.float64)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    return s, vt


def fit_pca_procrustes(x_a: np.ndarray, x_b: np.ndarray, ks: list[int], use_gpu: bool = True) -> dict[int, PCATruncatedMap]:
    """Fit PCA bases strictly on train split, then fit k x k Procrustes for each k."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    mu_a = xa.mean(axis=0)
    mu_b = xb.mean(axis=0)
    ca = xa - mu_a
    cb = xb - mu_b

    s_a, vt_a = _pca_basis(ca, use_gpu=use_gpu)
    s_b, vt_b = _pca_basis(cb, use_gpu=use_gpu)
    tot_a = float(np.sum(ca * ca))
    tot_b = float(np.sum(cb * cb))

    out: dict[int, PCATruncatedMap] = {}
    max_rank = min(vt_a.shape[0], vt_b.shape[0])
    valid_ks = [k for k in ks if k <= max_rank]
    if not valid_ks:
        return out
    k_max = max(valid_ks)
    P_a_max = vt_a[:k_max].T  # (d_a, k_max)
    P_b_max = vt_b[:k_max].T  # (d_b, k_max)
    if use_gpu and _HAS_CUDA and max(ca.shape[0], ca.shape[1], cb.shape[1]) >= 512:
        t_za = torch.tensor(ca, dtype=torch.float64, device="cuda:0") @ torch.tensor(P_a_max, dtype=torch.float64, device="cuda:0")
        t_zb = torch.tensor(cb, dtype=torch.float64, device="cuda:0") @ torch.tensor(P_b_max, dtype=torch.float64, device="cuda:0")
        M_max = (t_zb.T @ t_za).cpu().numpy()
        za_col_sq = (t_za * t_za).sum(dim=0).cpu().numpy()
        zb_col_sq = (t_zb * t_zb).sum(dim=0).cpu().numpy()
        del t_za, t_zb
    else:
        za_max = ca @ P_a_max
        zb_max = cb @ P_b_max
        M_max = zb_max.T @ za_max
        za_col_sq = np.sum(za_max * za_max, axis=0)
        zb_col_sq = np.sum(zb_max * zb_max, axis=0)

    for k in valid_ks:
        P_a = P_a_max[:, :k].copy()
        P_b = P_b_max[:, :k].copy()
        M_k = M_max[:k, :k]
        if use_gpu and _HAS_CUDA and k >= 512:
            U_t, _, Vt_t = torch.linalg.svd(torch.tensor(M_k, dtype=torch.float64, device="cuda:0"), full_matrices=False)
            R_k = (U_t @ Vt_t).cpu().numpy()
            del U_t, Vt_t
        else:
            U_k, _, Vt_k = np.linalg.svd(M_k, full_matrices=False)
            R_k = U_k @ Vt_k
        norm_za = float(np.sum(za_col_sq[:k]))
        norm_zb = float(np.sum(zb_col_sq[:k]))
        scale_k = float(np.sqrt(norm_zb / max(norm_za, 1e-12)))
        out[k] = PCATruncatedMap(
            k=k,
            mu_a=mu_a,
            mu_b=mu_b,
            P_a=P_a,
            P_b=P_b,
            R_k=R_k,
            scale_k=scale_k,
            var_explained_a=float(np.sum(s_a[:k] ** 2) / max(tot_a, 1e-12)),
            var_explained_b=float(np.sum(s_b[:k] ** 2) / max(tot_b, 1e-12)),
        )
    return out


def compose_procrustes(map_ab: ProcrustesMap, map_bc: ProcrustesMap) -> ProcrustesMap:
    """Compose A -> B -> C rigidly:
    z_C = mu_C + s_BC * R_BC @ (mu_B^(AB) - mu_B^(BC)) + (s_BC * s_AB) (R_BC @ R_AB) (z_A - mu_A).
    Preserves exact algebraic equality comp.transform(x) == map_bc.transform(map_ab.transform(x))
    even when map_ab and map_bc are fitted on different training subsets.
    """
    R_ac = map_bc.R @ map_ab.R
    delta_norm = map_ab.mu_b - map_bc.mu_a
    mu_b_ab_opt = map_ab.mu_b_opt if map_ab.mu_b_opt is not None else map_ab.mu_b
    delta_opt = mu_b_ab_opt - map_bc.mu_a
    base_bc_opt = map_bc.mu_b_opt if map_bc.mu_b_opt is not None else map_bc.mu_b
    eff_mu_b = map_bc.mu_b + map_bc.scale_norm * (map_bc.R @ delta_norm)
    eff_mu_b_opt = base_bc_opt + map_bc.scale_opt * (map_bc.R @ delta_opt)
    return ProcrustesMap(
        mu_a=map_ab.mu_a.copy(),
        mu_b=eff_mu_b,
        R=R_ac,
        scale_norm=map_bc.scale_norm * map_ab.scale_norm,
        scale_opt=map_bc.scale_opt * map_ab.scale_opt,
        singular_values=np.array([], dtype=np.float64),
        mu_b_opt=eff_mu_b_opt,
    )


def random_orthogonal_map(ref: ProcrustesMap, seed: int = 20261202) -> ProcrustesMap:
    """Exact Haar-random semi-orthogonal control (Mezzadri 2007 QR sign-corrected)."""
    rng = np.random.default_rng(seed)
    d_b, d_a = ref.R.shape
    dim = max(d_a, d_b)
    if _HAS_CUDA and dim >= 512:
        g = torch.Generator(device="cuda:0").manual_seed(seed)
        Z = torch.randn((dim, dim), generator=g, device="cuda:0", dtype=torch.float32)
        Q, R_qr = torch.linalg.qr(Z)
        d_sign = torch.sign(torch.diagonal(R_qr))
        d_sign[d_sign == 0] = 1.0
        Q = Q * d_sign.unsqueeze(0)
        R_rand = Q[:d_b, :d_a].cpu().numpy().astype(np.float64)
    else:
        Z = rng.standard_normal((dim, dim))
        Q, R_qr = np.linalg.qr(Z)
        d_sign = np.sign(np.diag(R_qr))
        d_sign[d_sign == 0] = 1.0
        Q = Q * d_sign[None, :]
        R_rand = Q[:d_b, :d_a].astype(np.float64)
    return ProcrustesMap(
        mu_a=ref.mu_a.copy(),
        mu_b=ref.mu_b.copy(),
        R=R_rand,
        scale_norm=ref.scale_norm,
        scale_opt=ref.scale_opt,
        singular_values=np.ones(min(d_a, d_b), dtype=np.float64),
    )


def compute_mknn(x_a: np.ndarray, x_b: np.ndarray, k: int = 10) -> float:
    """Mutual k-Nearest Neighbor similarity (cosine distance) in [0, 1]."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    n = xa.shape[0]
    if n <= k:
        raise ValueError(f"Need n > k for mKNN, got n={n}, k={k}")
    if _HAS_CUDA and max(xa.shape[1], xb.shape[1]) >= 512 and n >= 32:
        txa = torch.tensor(xa, dtype=torch.float64, device="cuda:0")
        txb = torch.tensor(xb, dtype=torch.float64, device="cuda:0")
        txa = txa / torch.linalg.norm(txa, dim=1, keepdim=True).clamp_min(1e-12)
        txb = txb / torch.linalg.norm(txb, dim=1, keepdim=True).clamp_min(1e-12)
        sim_a = (txa @ txa.T).cpu().numpy()
        sim_b = (txb @ txb.T).cpu().numpy()
        del txa, txb
    else:
        xa_n = xa / np.maximum(np.linalg.norm(xa, axis=1, keepdims=True), 1e-12)
        xb_n = xb / np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
        sim_a = xa_n @ xa_n.T
        sim_b = xb_n @ xb_n.T
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)
    nn_a = np.argpartition(-sim_a, kth=k, axis=1)[:, :k]
    nn_b = np.argpartition(-sim_b, kth=k, axis=1)[:, :k]
    overlap = 0
    for i in range(n):
        overlap += len(set(nn_a[i].tolist()).intersection(nn_b[i].tolist()))
    return float(overlap / (n * k))


def filter_norm_outliers_multi(xs: dict[str, np.ndarray], max_med_ratio: float = 5.0) -> np.ndarray:
    """Joint train-only norm outlier mask across M spaces (drops rows > max_med_ratio * median in ANY space)."""
    mask = None
    for arr in xs.values():
        nrm = np.linalg.norm(np.asarray(arr, dtype=np.float64), axis=1)
        med = float(np.median(nrm[nrm > 0])) if np.any(nrm > 0) else 1.0
        m = (nrm > 0) & (nrm <= max_med_ratio * med)
        mask = m if mask is None else (mask & m)
    return mask


@dataclass
class CanonicalNode:
    name: str
    k: int
    mu: np.ndarray          # (d,)
    P: np.ndarray           # (d, k) top-k PCA basis
    R: np.ndarray           # (k, k) orthogonal encoder into canonical basis (u = z @ R.T)
    scale: float            # RMS norm inside top-k PCA subspace
    var_explained: float

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Map (..., d) -> (..., k) into the shared canonical coordinate frame."""
        c = np.asarray(x, dtype=np.float64) - self.mu
        z = (c @ self.P) / max(self.scale, 1e-12)
        return z @ self.R.T

    def decode(self, u: np.ndarray) -> np.ndarray:
        """Map (..., k) from the shared canonical frame -> (..., d)."""
        z = (np.asarray(u, dtype=np.float64) @ self.R) * self.scale
        return self.mu + (z @ self.P.T)


@dataclass
class CanonicalCore:
    k: int
    nodes: dict[str, CanonicalNode]
    consensus: np.ndarray   # (N, k) canonical training coordinates
    iterations: int
    final_delta: float
    mean_r2_to_consensus: dict[str, float]

    def translate(self, src: str, dst: str, x_src: np.ndarray) -> np.ndarray:
        """Rigidly translate x_src through the single k-dim canonical core: src -> Core_k -> dst."""
        return self.nodes[dst].decode(self.nodes[src].encode(x_src))

    def attach_encoder(self, name: str, x_train: np.ndarray, use_gpu: bool = True) -> CanonicalNode:
        """Attach a new encoder (e.g., separate donor layer) rigidly to the frozen canonical consensus G."""
        xa = np.asarray(x_train, dtype=np.float64)
        mu = xa.mean(axis=0)
        ca = xa - mu
        s, vt = _pca_basis(ca, use_gpu=use_gpu)
        tot = float(np.sum(ca * ca))
        P = vt[:self.k].T
        z = ca @ P
        scale = float(np.sqrt(np.sum(z * z) / max(xa.shape[0], 1)))
        u_raw = z / max(scale, 1e-12)
        M = self.consensus.T @ u_raw
        U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
        R = U_s @ Vt_s
        return CanonicalNode(
            name=name,
            k=self.k,
            mu=mu,
            P=P,
            R=R,
            scale=scale,
            var_explained=float(np.sum(s[:self.k] ** 2) / max(tot, 1e-12)),
        )


def fit_generalized_procrustes(
    xs: dict[str, np.ndarray],
    k: int,
    n_iter: int = 30,
    tol: float = 1e-10,
    use_gpu: bool = True,
) -> CanonicalCore:
    """Fit ONE single k-dim canonical coordinate basis across M model spaces via Generalized Orthogonal Procrustes.

    All PCA bases, means, scales, and orthogonal rotations are fitted strictly on the supplied training arrays.
    """
    names = list(xs.keys())
    if len(names) < 2:
        raise ValueError("Need at least 2 spaces for Generalized Procrustes")

    N = next(iter(xs.values())).shape[0]
    mus, Ps, scales, vars_exp, u_raws = {}, {}, {}, {}, {}
    for name in names:
        xa = np.asarray(xs[name], dtype=np.float64)
        if xa.shape[0] != N:
            raise ValueError(f"Row count mismatch for {name}: {xa.shape[0]} vs {N}")
        mu = xa.mean(axis=0)
        ca = xa - mu
        s, vt = _pca_basis(ca, use_gpu=use_gpu)
        if k > vt.shape[0]:
            raise ValueError(f"Requested k={k} exceeds available rank {vt.shape[0]} for {name}")
        tot = float(np.sum(ca * ca))
        P = vt[:k].T
        z = ca @ P
        scale = float(np.sqrt(np.sum(z * z) / max(N, 1)))
        mus[name] = mu
        Ps[name] = P
        scales[name] = scale
        vars_exp[name] = float(np.sum(s[:k] ** 2) / max(tot, 1e-12))
        u_raws[name] = z / max(scale, 1e-12)

    # Alternating GPA (Gower 1975): initialize consensus to first space
    use_cuda_gpa = bool(use_gpu and _HAS_CUDA and k >= 512)
    G = u_raws[names[0]].copy()
    G /= max(float(np.sqrt(np.sum(G * G) / max(N, 1))), 1e-12)
    Rs = {name: np.eye(k, dtype=np.float64) for name in names}
    delta = float("inf")
    it_done = 0
    if use_cuda_gpa:
        t_u = {name: torch.tensor(u_raws[name], dtype=torch.float64, device="cuda:0") for name in names}
        t_G = torch.tensor(G, dtype=torch.float64, device="cuda:0")
        t_Rs = {}
        for it in range(1, n_iter + 1):
            it_done = it
            t_acc = torch.zeros_like(t_G)
            for name in names:
                M_t = t_G.T @ t_u[name]
                U_t, _, Vt_t = torch.linalg.svd(M_t, full_matrices=False)
                R_t = U_t @ Vt_t
                t_Rs[name] = R_t
                t_acc = t_acc + (t_u[name] @ R_t.T)
            t_G_new = t_acc / float(len(names))
            t_G_new = t_G_new / max(float(torch.sqrt(torch.sum(t_G_new * t_G_new) / max(N, 1)).item()), 1e-12)
            delta = float((torch.linalg.norm(t_G_new - t_G) / max(float(torch.linalg.norm(t_G).item()), 1e-12)).item())
            t_G = t_G_new
            if delta < tol:
                break
        for name in names:
            M_t = t_G.T @ t_u[name]
            U_t, _, Vt_t = torch.linalg.svd(M_t, full_matrices=False)
            Rs[name] = (U_t @ Vt_t).cpu().numpy()
        G = t_G.cpu().numpy()
        del t_u, t_G, t_Rs
    else:
        for it in range(1, n_iter + 1):
            it_done = it
            aligned = []
            for name in names:
                M = G.T @ u_raws[name]
                U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
                R = U_s @ Vt_s
                Rs[name] = R
                aligned.append(u_raws[name] @ R.T)
            G_new = np.mean(aligned, axis=0)
            G_new /= max(float(np.sqrt(np.sum(G_new * G_new) / max(N, 1))), 1e-12)
            delta = float(np.linalg.norm(G_new - G) / max(np.linalg.norm(G), 1e-12))
            G = G_new
            if delta < tol:
                break
        # Final exact alignment of every node against the converged consensus G (fixes 1-iter staleness)
        for name in names:
            M = G.T @ u_raws[name]
            U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
            Rs[name] = U_s @ Vt_s

    nodes: dict[str, CanonicalNode] = {}
    r2s: dict[str, float] = {}
    g_var = float(np.sum(G * G))
    for name in names:
        nodes[name] = CanonicalNode(
            name=name,
            k=k,
            mu=mus[name],
            P=Ps[name],
            R=Rs[name],
            scale=scales[name],
            var_explained=vars_exp[name],
        )
        pred = u_raws[name] @ Rs[name].T
        r2s[name] = float(1.0 - np.sum((pred - G) ** 2) / max(g_var, 1e-12))

    return CanonicalCore(
        k=k,
        nodes=nodes,
        consensus=G,
        iterations=it_done,
        final_delta=delta,
        mean_r2_to_consensus=r2s,
    )


@dataclass
class AffineMap:
    mu_a: np.ndarray        # (d_a,)
    mu_b: np.ndarray        # (d_b,)
    W: np.ndarray           # (d_b, d_a)
    lam: float
    scale_match: float      # optional spread-matching factor on train predictions

    def transform(self, x_a: np.ndarray, match_spread: bool = False) -> np.ndarray:
        c = np.asarray(x_a, dtype=np.float64) - self.mu_a
        if _HAS_CUDA and self.W.size >= 512 * 512 and c.ndim == 2 and c.shape[0] >= 32:
            tc = torch.tensor(c, dtype=torch.float64, device="cuda:0")
            tW = torch.tensor(self.W, dtype=torch.float64, device="cuda:0")
            out = (tc @ tW.T).cpu().numpy()
            del tc, tW
        else:
            out = c @ self.W.T
        if match_spread:
            out = out * self.scale_match
        return self.mu_b + out

    def transform_delta(self, delta_a: np.ndarray, match_spread: bool = False) -> np.ndarray:
        """Transform a pure difference/steering vector (no mean shift)."""
        out = np.asarray(delta_a, dtype=np.float64) @ self.W.T
        if match_spread:
            out = out * self.scale_match
        return out


def fit_ridge_affine_sweep(
    x_a: np.ndarray,
    x_b: np.ndarray,
    lambdas: list[float],
    use_gpu: bool = True,
) -> dict[float, AffineMap]:
    """Fit regularized linear/affine maps W = argmin ||C_A W^T - C_B||_F^2 + lam ||W||_F^2
    via exact float64 Gram eigendecomposition (fast & exact for all lam > 0, no tall N x d SVD).
    """
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    mu_a = xa.mean(axis=0)
    mu_b = xb.mean(axis=0)
    ca = xa - mu_a
    cb = xb - mu_b
    N, d_a = ca.shape
    norm_cb = float(np.linalg.norm(cb))

    out: dict[float, AffineMap] = {}
    if N <= d_a:
        # Dual Gram K = C_A C_A^T (N x N) is smaller when N <= d_a
        if use_gpu and _HAS_CUDA and N >= 512:
            tca = torch.tensor(ca, dtype=torch.float64, device="cuda:0")
            tcb = torch.tensor(cb, dtype=torch.float64, device="cuda:0")
            evals_t, U_t = torch.linalg.eigh(tca @ tca.T)
            evals_t = evals_t.clamp_min(0)
            Ut_cb_t = U_t.T @ tcb
            for lam in lambdas:
                scaled_t = Ut_cb_t / (evals_t[:, None] + float(lam))
                alpha_t = U_t @ scaled_t
                W_T = (tca.T @ alpha_t).cpu().numpy()
                pred_norm = float(torch.sqrt(torch.sum((evals_t[:, None] * scaled_t) ** 2)).item())
                scale_match = float(norm_cb / max(pred_norm, 1e-12))
                out[float(lam)] = AffineMap(
                    mu_a=mu_a, mu_b=mu_b, W=W_T.T, lam=float(lam), scale_match=scale_match
                )
            del tca, tcb, evals_t, U_t, Ut_cb_t
            torch.cuda.empty_cache()
        else:
            evals, U = np.linalg.eigh(ca @ ca.T)
            evals = np.maximum(evals, 0.0)
            Ut_cb = U.T @ cb
            for lam in lambdas:
                scaled = Ut_cb / (evals[:, None] + float(lam))
                alpha = U @ scaled                                   # (N, d_b)
                W_T = ca.T @ alpha                                   # (d_a, d_b)
                pred_norm = float(np.sqrt(np.sum((evals[:, None] * scaled) ** 2)))
                scale_match = float(norm_cb / max(pred_norm, 1e-12))
                out[float(lam)] = AffineMap(
                    mu_a=mu_a, mu_b=mu_b, W=W_T.T, lam=float(lam), scale_match=scale_match
                )
    else:
        # Primal Gram G = C_A^T C_A (d_a x d_a)
        if use_gpu and _HAS_CUDA and d_a >= 512:
            tca = torch.tensor(ca, dtype=torch.float64, device="cuda:0")
            tcb = torch.tensor(cb, dtype=torch.float64, device="cuda:0")
            evals_t, V_t = torch.linalg.eigh(tca.T @ tca)
            evals_t = evals_t.clamp_min(0)
            rhs_t = tca.T @ tcb
            Vt_rhs_t = V_t.T @ rhs_t
            for lam in lambdas:
                Vt_WT_t = Vt_rhs_t / (evals_t[:, None] + float(lam))
                W_T = (V_t @ Vt_WT_t).cpu().numpy()
                pred_norm = float(torch.sqrt(torch.sum(evals_t[:, None] * (Vt_WT_t ** 2))).item())
                scale_match = float(norm_cb / max(pred_norm, 1e-12))
                out[float(lam)] = AffineMap(
                    mu_a=mu_a, mu_b=mu_b, W=W_T.T, lam=float(lam), scale_match=scale_match
                )
            del tca, tcb, evals_t, V_t, rhs_t, Vt_rhs_t
            torch.cuda.empty_cache()
        else:
            evals, V = np.linalg.eigh(ca.T @ ca)
            evals = np.maximum(evals, 0.0)
            Vt_rhs = V.T @ (ca.T @ cb)
            for lam in lambdas:
                Vt_WT = Vt_rhs / (evals[:, None] + float(lam))
                W_T = V @ Vt_WT                                      # (d_a, d_b)
                pred_norm = float(np.sqrt(np.sum(evals[:, None] * (Vt_WT ** 2))))
                scale_match = float(norm_cb / max(pred_norm, 1e-12))
                out[float(lam)] = AffineMap(
                    mu_a=mu_a, mu_b=mu_b, W=W_T.T, lam=float(lam), scale_match=scale_match
                )
    return out


def mcnemar_and_bootstrap(
    hits_a: list[bool] | np.ndarray,
    hits_b: list[bool] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, float | int]:
    """Exact two-sided paired McNemar test (overflow-safe) + paired bootstrap 95% CI for rate(A) - rate(B)."""
    from math import lgamma, log, exp

    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    n = len(a)
    b_disc = int(np.sum(a & (~b)))  # A right, B wrong
    c_disc = int(np.sum((~a) & b))  # A wrong, B right
    m = b_disc + c_disc
    if m == 0:
        p_val = 1.0
    else:
        k = min(b_disc, c_disc)
        log2 = log(2.0)
        lg_m1 = lgamma(m + 1)
        tail = sum(exp(lg_m1 - lgamma(i + 1) - lgamma(m - i + 1) - m * log2) for i in range(k + 1))
        p_val = float(min(1.0, 2.0 * tail))

    diff = a.astype(np.float64) - b.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n": int(n),
        "rate_a": float(a.mean()),
        "rate_b": float(b.mean()),
        "diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "a_only": b_disc,
        "b_only": c_disc,
        "mcnemar_p": p_val,
    }


def paired_margin_stats(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, float | int]:
    """Paired bootstrap 95% CI + Wilcoxon signed-rank p-value for continuous per-item scores (A - B)."""
    from scipy.stats import wilcoxon

    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        p_wil = 1.0
    else:
        p_wil = float(wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "wilcoxon_p": p_wil,
    }


def _haar_orthogonal(dim: int, seed: int) -> np.ndarray:
    """Exact Mezzadri (2007) QR sign-corrected Haar-random orthogonal matrix in the orthogonal group O(dim)
    (computational cost O(dim^3); note CPU NumPy and CUDA PyTorch PRNG streams differ for the same seed).
    """
    rng = np.random.default_rng(seed)
    if _HAS_CUDA and dim >= 512:
        g = torch.Generator(device="cuda:0").manual_seed(seed)
        Z = torch.randn((dim, dim), generator=g, device="cuda:0", dtype=torch.float64)
        Q, R_qr = torch.linalg.qr(Z)
        d_sign = torch.sign(torch.diagonal(R_qr))
        d_sign[d_sign == 0] = 1.0
        Q = Q * d_sign.unsqueeze(0)
        return Q.cpu().numpy().astype(np.float64)
    Z = rng.standard_normal((dim, dim))
    Q, R_qr = np.linalg.qr(Z)
    d_sign = np.sign(np.diag(R_qr))
    d_sign[d_sign == 0] = 1.0
    return (Q * d_sign[None, :]).astype(np.float64)


def random_span_preserving_map(
    ref: ProcrustesMap,
    y_train: np.ndarray,
    seed: int = 20261205,
    use_gpu: bool = True,
) -> ProcrustesMap:
    """Span-preserving Haar null for N < d regimes:
    Composes ref.R with a Haar-random rotation acting strictly inside B's centered training span Q_B
    (rank r <= min(N-1, d_b)) and identity on Q_B^perp.
    Preserves total norm, projection norm inside Q_B, and orthogonal-complement component identically.
    """
    yb = np.asarray(y_train, dtype=np.float64)
    cb = yb - yb.mean(axis=0)
    s, vt = _pca_basis(cb, use_gpu=use_gpu)
    if s.size == 0 or s[0] <= 0.0:
        return random_orthogonal_map(ref, seed=seed)
    r = int(np.sum(s > 1e-10 * s[0]))
    r = max(1, min(r, vt.shape[0]))
    Q_B = vt[:r].T  # (d_b, r)
    Q_r = _haar_orthogonal(r, seed=seed)
    d_b = ref.R.shape[0]
    # R_null = (I + Q_B (Q_r - I) Q_B^T) @ ref.R  -- offload large float64 matmul to CUDA when available
    if use_gpu and _HAS_CUDA and max(r, d_b, ref.R.shape[1]) >= 512:
        t_QB = torch.tensor(Q_B, dtype=torch.float64, device="cuda:0")
        t_Qr = torch.tensor(Q_r, dtype=torch.float64, device="cuda:0")
        t_R = torch.tensor(ref.R, dtype=torch.float64, device="cuda:0")
        t_proj = t_QB.T @ t_R
        R_null = (t_R + t_QB @ ((t_Qr @ t_proj) - t_proj)).cpu().numpy().astype(np.float64)
        del t_QB, t_Qr, t_R, t_proj
        torch.cuda.empty_cache()
    else:
        proj = Q_B.T @ ref.R  # (r, d_a)
        R_null = ref.R + Q_B @ ((Q_r @ proj) - proj)
    return ProcrustesMap(
        mu_a=ref.mu_a.copy(),
        mu_b=ref.mu_b.copy(),
        R=R_null,
        scale_norm=ref.scale_norm,
        scale_opt=ref.scale_opt,
        singular_values=ref.singular_values.copy(),
        mu_b_opt=None if ref.mu_b_opt is None else ref.mu_b_opt.copy(),
    )


def random_pca_span_map(ref_pca: PCATruncatedMap, seed: int = 20261205) -> PCATruncatedMap:
    """Span-preserving Haar null inside the exact k-dimensional PCA subspace of ref_pca."""
    Q_k = _haar_orthogonal(ref_pca.k, seed=seed)
    return PCATruncatedMap(
        k=ref_pca.k,
        mu_a=ref_pca.mu_a.copy(),
        mu_b=ref_pca.mu_b.copy(),
        P_a=ref_pca.P_a.copy(),
        P_b=ref_pca.P_b.copy(),
        R_k=Q_k @ ref_pca.R_k,
        scale_k=ref_pca.scale_k,
        var_explained_a=ref_pca.var_explained_a,
        var_explained_b=ref_pca.var_explained_b,
    )


def recenter_procrustes_map(
    base_map: ProcrustesMap,
    x_task_train: np.ndarray,
    y_task_train: np.ndarray,
) -> ProcrustesMap:
    """Keep frozen orthogonal rotation base_map.R untouched; replace only per-model task means & RMS scale
    using unlabeled task-train activations (eliminates cross-domain token-type mean shift).
    """
    xa = np.asarray(x_task_train, dtype=np.float64)
    xb = np.asarray(y_task_train, dtype=np.float64)
    mu_a = xa.mean(axis=0)
    mu_b = xb.mean(axis=0)
    ca = xa - mu_a
    cb = xb - mu_b
    na = float(np.linalg.norm(ca))
    nb = float(np.linalg.norm(cb))
    scale_norm = float(nb / max(na, 1e-12))
    return ProcrustesMap(
        mu_a=mu_a,
        mu_b=mu_b,
        R=base_map.R.copy(),
        scale_norm=scale_norm,
        scale_opt=scale_norm,
        singular_values=base_map.singular_values.copy(),
    )


def recenter_pca_procrustes_map(
    base_pca: PCATruncatedMap,
    x_task_train: np.ndarray,
    y_task_train: np.ndarray,
) -> PCATruncatedMap:
    """Keep frozen P_a, P_b, R_k untouched; replace only task means and subspace RMS scale."""
    xa = np.asarray(x_task_train, dtype=np.float64)
    xb = np.asarray(y_task_train, dtype=np.float64)
    mu_a = xa.mean(axis=0)
    mu_b = xb.mean(axis=0)
    za = (xa - mu_a) @ base_pca.P_a
    zb = (xb - mu_b) @ base_pca.P_b
    scale_k = float(np.linalg.norm(zb) / max(float(np.linalg.norm(za)), 1e-12))
    return PCATruncatedMap(
        k=base_pca.k,
        mu_a=mu_a,
        mu_b=mu_b,
        P_a=base_pca.P_a.copy(),
        P_b=base_pca.P_b.copy(),
        R_k=base_pca.R_k.copy(),
        scale_k=scale_k,
        var_explained_a=base_pca.var_explained_a,
        var_explained_b=base_pca.var_explained_b,
    )


def cluster_bootstrap_diff(
    vals_a: list[float] | list[bool] | np.ndarray,
    vals_b: list[float] | list[bool] | np.ndarray,
    clusters: list | np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, float | int]:
    """One-way cluster bootstrap 95% CI + exact/MC paired cluster sign-flip permutation p-value (A - B)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    cl = np.asarray(clusters)
    if a.shape != b.shape or a.shape != cl.shape or a.ndim != 1:
        raise ValueError(f"Shape mismatch: {a.shape}, {b.shape}, {cl.shape}")
    diff = a - b
    uniq = np.unique(cl)
    C = len(uniq)
    c_sums = np.array([diff[cl == u].sum() for u in uniq], dtype=np.float64)
    c_cnts = np.array([(cl == u).sum() for u in uniq], dtype=np.float64)
    c_means = c_sums / np.maximum(c_cnts, 1.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(n_boot, C))
    boot_diffs = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])

    # Paired cluster sign-flip permutation test on cluster sums (exact for C <= 16)
    obs_stat = float(c_sums.sum())
    if C == 0 or np.allclose(c_sums, 0.0):
        p_perm_two = 1.0
        p_perm_gt0 = 1.0
    elif C <= 16:
        n_all = 1 << C
        bits = ((np.arange(n_all, dtype=np.uint32)[:, None] >> np.arange(C, dtype=np.uint32)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        perm_stats = signs @ c_sums
        p_perm_two = float(np.mean(np.abs(perm_stats) >= abs(obs_stat) - 1e-12))
        p_perm_gt0 = float(np.mean(perm_stats >= obs_stat - 1e-12))
    else:
        n_mc = 10000
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, C))
        perm_stats = signs @ c_sums
        p_perm_two = float((1 + np.sum(np.abs(perm_stats) >= abs(obs_stat) - 1e-12)) / (n_mc + 1))
        p_perm_gt0 = float((1 + np.sum(perm_stats >= obs_stat - 1e-12)) / (n_mc + 1))

    return {
        "n": int(len(diff)),
        "n_clusters": int(C),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(diff.mean()),
        "cluster_mean_diff": float(c_means.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_perm_two_sided": p_perm_two,
        "p_perm_one_sided_gt0": p_perm_gt0,
    }


def two_way_cluster_bootstrap_diff(
    vals_a: list[float] | list[bool] | np.ndarray,
    vals_b: list[float] | list[bool] | np.ndarray,
    clusters_1: list | np.ndarray,
    clusters_2: list | np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, float | int]:
    """Two-way (pigeonhole / Owen 2007) cluster bootstrap 95% CI & bootstrap p-value for paired diffs (A - B)
    when observations share both donor clusters (clusters_1) and recipient clusters (clusters_2).
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    c1 = np.asarray(clusters_1)
    c2 = np.asarray(clusters_2)
    if not (a.shape == b.shape == c1.shape == c2.shape and a.ndim == 1):
        raise ValueError("Shape mismatch in two_way_cluster_bootstrap_diff")
    diff = a - b
    u1, inv1 = np.unique(c1, return_inverse=True)
    u2, inv2 = np.unique(c2, return_inverse=True)
    C1, C2 = len(u1), len(u2)
    rng = np.random.default_rng(seed)

    # Pigeonhole weights: independently sample C1 clusters and C2 clusters with replacement
    w1 = rng.multinomial(C1, np.full(C1, 1.0 / C1), size=n_boot).astype(np.float64)  # (B, C1)
    w2 = rng.multinomial(C2, np.full(C2, 1.0 / C2), size=n_boot).astype(np.float64)  # (B, C2)
    w_pair = w1[:, inv1] * w2[:, inv2]  # (B, n)
    w_sum = w_pair.sum(axis=1)
    valid = w_sum > 0
    boot_diffs = (w_pair[valid] @ diff) / w_sum[valid]
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    # Conservative bootstrap p-value (adds 1/(B+1) floor so never reports 0.0)
    B_eff = len(boot_diffs)
    p_le0 = float((1 + np.sum(boot_diffs <= 0.0)) / (B_eff + 1))
    p_ge0 = float((1 + np.sum(boot_diffs >= 0.0)) / (B_eff + 1))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "n": int(len(diff)),
        "n_clusters_1": int(C1),
        "n_clusters_2": int(C2),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_boot_one_sided_gt0": p_le0,
        "p_boot_two_sided": p_two,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values preserving dictionary keys."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return {k: adj[k] for k in p_values}
