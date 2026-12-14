#!/usr/bin/env python3
"""Pure-CPU mathematical theory diagnostics across cached Phases 1, 5, 6, 9 activations.

Computes all 5 theoretical diagnostics on strictly subject-disjoint CounterFact splits
(ZERO GPU usage; runs cleanly alongside GPU jobs with OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1):
  1. Span-Limited Identifiability (Partial-Isometry Lemma): out-of-span test energy & in-span vs
     out-of-span R^2 across training sample sizes N in {50..N_full}.
  2. Random Matrix Theory Spiked Cross-Covariance (k_RMT): empirical row-permutation bulk edge
     + analytic BBP reference + spectral effective rank across 0.5B -> 32B + Gemma-2 + Falcon-Mamba + Qwen3-30B-MoE.
  3. Davis-Kahan / Wedin sin(Theta) vs. Li's Polar-Factor Perturbation Bound on Core_256 covariances
     (quantifying tightness vs. vacuity of single-gap eigengaps on real power-law LLM spectra).
  4. In-Span Polar Decomposition of Val-Tuned Ridge Affine (W_lambda = R_lambda * S_lambda):
     cond(S_256), s_p90/s_p10, relative non-rigid anisotropy, and tr(R_lambda^T R_proc)/256.
  5. Distributional Goodness-of-Fit (Energy Distance & multi-bandwidth RBF-MMD^2 in Core_256):
     Procrustes vs. Unaligned vs. Haar-Null vs. Matched-2nd-Moment Gaussian N(mu_B, Sigma_B) vs. Split-Half Ceiling.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(2)

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from platos_core.platos_key_math import filter_norm_outliers, fit_procrustes, fit_ridge_affine_sweep

ROOT = Path(os.environ.get("PLATOS_DATA_ROOT", "."))
CF_PATH = ROOT / "datasets" / "counterfact_prepared.jsonl"
OUT_PATH = ROOT / "reports" / "math_theory_diagnostics.json"

MODEL_CACHE = {
    "llama31-8b":          (ROOT / "activations/llama31-8b",                7,  4096, "8B",     "dense"),
    "mistral-7b-v03":      (ROOT / "activations/mistral-7b-v03",            9,  4096, "7B",     "dense"),
    "qwen25-7b":           (ROOT / "activations/qwen25-7b",                12,  3584, "7B",     "dense"),
    "qwen25-05b":          (ROOT / "activations_pc05/qwen25-05b",           7,   896, "0.5B",   "dense"),
    "qwen25-15b":          (ROOT / "activations_pc05/qwen25-15b",          12,  1536, "1.5B",   "dense"),
    "qwen25-3b":           (ROOT / "activations_pc05/qwen25-3b",           15,  2048, "3B",     "dense"),
    "gemma2-9b":           (ROOT / "activations_pc06/gemma2-9b",           22,  3584, "9B",     "geglu"),
    "falcon-mamba-7b":     (ROOT / "activations_pc06/falcon-mamba-7b",     20,  4096, "7B",     "ssm"),
    "qwen25-14b":          (ROOT / "activations_pc09/qwen25-14b",          16,  5120, "14B",    "dense"),
    "qwen3-30b-a3b-base":  (ROOT / "activations_pc09/qwen3-30b-a3b-base",  16,  2048, "30B-A3B","moe128"),
    "qwen25-32b":          (ROOT / "activations_pc09/qwen25-32b",          20,  5120, "32B",    "dense"),
}


def load_cf_splits():
    rows = [json.loads(l) for l in CF_PATH.read_text().splitlines() if l.strip()]
    splits = {"train": [], "val": [], "test": []}
    for i, r in enumerate(rows):
        sp = r.get("split")
        if sp in splits:
            splits[sp].append(i)
    return rows, splits


def load_model_layer(key: str):
    cdir, layer, d, size_tag, arch = MODEL_CACHE[key]
    meta = json.loads((cdir / "meta.json").read_text())
    acts = torch.load(cdir / f"layer_{layer}.pt", map_location="cpu").numpy().astype(np.float32)
    valid = np.asarray(meta["valid_span"], dtype=bool)
    return acts, valid, {"layer": layer, "d": d, "size": size_tag, "arch": arch}


def paired_clean_splits(acts_a, val_a, acts_b, val_b, splits, max_train=None, seed=20261207):
    both_valid = val_a & val_b
    tr = np.array([i for i in splits["train"] if both_valid[i]], dtype=np.int64)
    va = np.array([i for i in splits["val"] if both_valid[i]], dtype=np.int64)
    te = np.array([i for i in splits["test"] if both_valid[i]], dtype=np.int64)
    Xa_tr, Xb_tr = acts_a[tr].astype(np.float64), acts_b[tr].astype(np.float64)
    keep = filter_norm_outliers(Xa_tr, Xb_tr, max_med_ratio=5.0)
    tr = tr[keep]
    if max_train is not None and len(tr) > max_train:
        rng = np.random.default_rng(seed)
        tr = np.sort(rng.choice(tr, size=max_train, replace=False))
    # Train-only norm threshold applied to val/test to guard BOS-less sinks without peeking
    med_a = np.median(np.linalg.norm(acts_a[tr], axis=1))
    med_b = np.median(np.linalg.norm(acts_b[tr], axis=1))
    ok_va = (np.linalg.norm(acts_a[va], axis=1) <= 5.0 * med_a) & (np.linalg.norm(acts_b[va], axis=1) <= 5.0 * med_b)
    ok_te = (np.linalg.norm(acts_a[te], axis=1) <= 5.0 * med_a) & (np.linalg.norm(acts_b[te], axis=1) <= 5.0 * med_b)
    return (
        acts_a[tr].astype(np.float64), acts_b[tr].astype(np.float64),
        acts_a[va[ok_va]].astype(np.float64), acts_b[va[ok_va]].astype(np.float64),
        acts_a[te[ok_te]].astype(np.float64), acts_b[te[ok_te]].astype(np.float64),
    )


def pca_basis(X_tr: np.ndarray, k: int):
    mu = X_tr.mean(axis=0)
    Xc = X_tr - mu
    # Exact Gram eigendecomposition (20x faster than tall N x d SVD on 1-thread CPU, identical to 1e-12)
    N, d = Xc.shape
    if N >= d:
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        order = np.argsort(evals)[::-1]
        s = np.sqrt(np.maximum(evals[order], 0.0))
        P = evecs[:, order[:k]]
    else:
        evals, U = np.linalg.eigh(Xc @ Xc.T)
        order = np.argsort(evals)[::-1]
        s_all = np.sqrt(np.maximum(evals[order], 0.0))
        keep = min(k, N)
        s = s_all[:keep]
        P = (Xc.T @ U[:, order[:keep]]) / np.maximum(s, 1e-12)
    return mu, P, s


def span_basis(Xc: np.ndarray):
    """Exact orthonormal basis of row(Xc) via Gram eigh (10-40x faster than tall SVD)."""
    N, d = Xc.shape
    if N >= d:
        evals, V = np.linalg.eigh(Xc.T @ Xc)
        tol = 1e-12 * max(float(evals.max()), 1e-12)
        keep = evals > tol
        return V[:, keep], int(np.sum(keep))
    evals, U = np.linalg.eigh(Xc @ Xc.T)
    order = np.argsort(evals)[::-1]
    ev = evals[order]
    tol = 1e-12 * max(float(ev[0]), 1e-12)
    r = int(np.sum(ev > tol))
    s = np.sqrt(np.maximum(ev[:r], 1e-24))
    V = (Xc.T @ U[:, order[:r]]) / s
    # Re-orthonormalize for numerical exactness
    V, _ = np.linalg.qr(V)
    return V, r


def r2_score(Y_pred: np.ndarray, Y_true: np.ndarray) -> float:
    ss_res = float(np.sum((Y_true - Y_pred) ** 2))
    ss_tot = float(np.sum((Y_true - Y_true.mean(axis=0)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


# ---- 1. Span-Limited Identifiability (Partial-Isometry Lemma) ----
def run_diag1_span_identifiability(cache, splits):
    out = {}
    Xb_all, vb_all, _ = cache["llama31-8b"]
    for src in ("mistral-7b-v03", "qwen25-7b", "falcon-mamba-7b"):
        Xa_all, va_all, _ = cache[src]
        Xa_tr_full, Xb_tr_full, _, _, Xa_te, Xb_te = paired_clean_splits(
            Xa_all, va_all, Xb_all, vb_all, splits, max_train=None
        )
        rows_res = []
        for N in (50, 200, 1000, 2000, min(4500, len(Xa_tr_full))):
            if N > len(Xa_tr_full):
                continue
            rng = np.random.default_rng(20261207 + N)
            idx = np.sort(rng.choice(len(Xa_tr_full), size=N, replace=False)) if N < len(Xa_tr_full) else np.arange(len(Xa_tr_full))
            Xa, Xb = Xa_tr_full[idx], Xb_tr_full[idx]
            mu_a, mu_b = Xa.mean(axis=0), Xb.mean(axis=0)
            Xa_c, Xb_c = Xa - mu_a, Xb - mu_b
            # Identified source span = row space of Xa_c (rank <= min(N-1, d_a))
            U_span, r = span_basis(Xa_c)  # (d_a, r) orthonormal basis of training span
            # Fit Procrustes on (Xa, Xb)
            pmap = fit_procrustes(Xa, Xb, use_gpu=False)
            Xa_te_c = Xa_te - mu_a
            Xb_te_c = Xb_te - mu_b
            # Decompose test source activations into in-span + out-of-span
            proj_in = (Xa_te_c @ U_span) @ U_span.T
            proj_out = Xa_te_c - proj_in
            tot_e = float(np.sum(Xa_te_c ** 2))
            out_frac = float(np.sum(proj_out ** 2) / max(tot_e, 1e-12))
            # Predictions from total, in-span only, out-of-span only.
            # NOTE: fit_procrustes returns the minimum-norm partial isometry R_min (Q_perp = 0),
            # so R_min @ proj_out == 0 identically up to IEEE-754 roundoff (~1e-15). Do NOT divide
            # Y_out by ||Y_out|| (that normalizes floating-point roundoff); instead report the
            # relative mapped norm ||Y_out||_F / ||Y_tot||_F and exact R^2 invariance.
            scale = float(pmap.scale_norm)
            Y_tot = scale * (Xa_te_c @ pmap.R.T)
            Y_in = scale * (proj_in @ pmap.R.T)
            Y_out = scale * (proj_out @ pmap.R.T)
            r2_tot = r2_score(Y_tot, Xb_te_c)
            r2_in = r2_score(Y_in, Xb_te_c)
            y_out_rel = float(np.linalg.norm(Y_out) / max(np.linalg.norm(Y_tot), 1e-12))
            rows_res.append({
                "N": int(N),
                "d_a": int(Xa.shape[1]),
                "d_b": int(Xb.shape[1]),
                "identified_rank": r,
                "out_of_span_energy_frac": round(out_frac, 4),
                "r2_total": round(r2_tot, 4),
                "r2_in_span_only": round(r2_in, 4),
                "r2_abs_diff": float(f"{abs(r2_tot - r2_in):.3e}"),
                "out_of_span_mapped_norm_rel": float(f"{y_out_rel:.3e}"),
            })
        out[f"{src}->llama31-8b"] = rows_res
    return out


# ---- 2. RMT Spiked Cross-Covariance (Permutation Bulk Edge + BBP) ----
def run_diag2_rmt_rank_law(cache, splits):
    out = {}
    Xb_all, vb_all, _ = cache["llama31-8b"]
    donors = [
        "qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-7b",
        "mistral-7b-v03", "gemma2-9b", "falcon-mamba-7b",
        "qwen25-14b", "qwen3-30b-a3b-base", "qwen25-32b",
    ]
    for N_tag, N_cap in (("N2000_underdetermined", 2000), ("N10000_all_train", 10000)):
        out[N_tag] = {}
        for src in donors:
            Xa_all, va_all, info = cache[src]
            Xa_tr, Xb_tr, _, _, _, _ = paired_clean_splits(
                Xa_all, va_all, Xb_all, vb_all, splits, max_train=N_cap, seed=20261207
            )
            N = len(Xa_tr)
            d_a, d_b = Xa_tr.shape[1], Xb_tr.shape[1]
            # RMS-normalize per matrix so cross-covariance scale is comparable across widths
            Xa_c = Xa_tr - Xa_tr.mean(axis=0)
            Xb_c = Xb_tr - Xb_tr.mean(axis=0)
            Xa_n = Xa_c / max(np.sqrt(np.mean(np.sum(Xa_c ** 2, axis=1))), 1e-12)
            Xb_n = Xb_c / max(np.sqrt(np.mean(np.sum(Xb_c ** 2, axis=1))), 1e-12)

            C = (Xa_n.T @ Xb_n) / N  # (d_a, d_b)
            # Singular values of C via symmetric eigh(C.T @ C) / eigh(C @ C.T) (5x faster on 1-thread CPU)
            if d_a <= d_b:
                sv = np.sqrt(np.maximum(np.linalg.eigvalsh(C @ C.T)[::-1], 0.0))
            else:
                sv = np.sqrt(np.maximum(np.linalg.eigvalsh(C.T @ C)[::-1], 0.0))

            # Empirical row-permutation bulk edge (10 permutations — exact finite-sample RMT null!)
            rng = np.random.default_rng(20261207)
            perm_smax = []
            for _ in range(10):
                pi = rng.permutation(N)
                C_null = (Xa_n.T @ Xb_n[pi]) / N
                # Top singular value via 15 power iterations (fast & exact to 1e-4)
                v = rng.standard_normal(d_b)
                v /= np.linalg.norm(v)
                for _ in range(15):
                    u = C_null @ v
                    u_n = np.linalg.norm(u)
                    if u_n < 1e-12:
                        break
                    u /= u_n
                    v = C_null.T @ u
                    v_n = np.linalg.norm(v)
                    if v_n < 1e-12:
                        break
                    v /= v_n
                perm_smax.append(float(np.linalg.norm(C_null @ v)))

            edge_max = float(max(perm_smax))
            edge_mean = float(np.mean(perm_smax))
            # Analytic isotropic BBP reference: sigma_eff_a * sigma_eff_b * (sqrt(d_a/N) + sqrt(d_b/N)) / sqrt(d_a*d_b)
            # For unit-total-variance vectors (E||x||^2=1 => per-coord var = 1/d), isotropic null edge = (1/sqrt(d_a*d_b)) * (sqrt(d_a) + sqrt(d_b)) / sqrt(N)
            bbp_iso = float((np.sqrt(d_a) + np.sqrt(d_b)) / np.sqrt(d_a * d_b * N))

            k_rmt_emp = int(np.sum(sv > edge_max))
            k_rmt_bbp_iso = int(np.sum(sv > bbp_iso))
            cum_frob = np.cumsum(sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
            k85_frob = int(np.searchsorted(cum_frob, 0.85) + 1)
            k95_frob = int(np.searchsorted(cum_frob, 0.95) + 1)
            eff_rank = float((np.sum(sv) ** 2) / max(np.sum(sv ** 2), 1e-12))

            out[N_tag][f"{src}->llama31-8b"] = {
                "size": info["size"],
                "arch": info["arch"],
                "d_a": d_a,
                "d_b": d_b,
                "N": N,
                "sv_top5": [round(float(x), 5) for x in sv[:5]],
                "sv_256": round(float(sv[255]), 6) if len(sv) >= 256 else None,
                "emp_perm_edge_mean": round(edge_mean, 6),
                "emp_perm_edge_max": round(edge_max, 6),
                "bbp_iso_ref": round(bbp_iso, 6),
                "k_rmt_emp": k_rmt_emp,
                "k_rmt_bbp_iso": k_rmt_bbp_iso,
                "k85_frob_energy": k85_frob,
                "k95_frob_energy": k95_frob,
                "effective_rank_pr": round(eff_rank, 1),
            }
    return out


# ---- 3. Davis-Kahan / Wedin sin(Theta) vs. Li's Polar-Factor Perturbation Bound ----
def run_diag3_perturbation_bounds(cache, splits):
    out = {}
    rng = np.random.default_rng(20261207)
    for m in ("llama31-8b", "mistral-7b-v03", "qwen25-7b"):
        X_all, valid, info = cache[m]
        tr = np.array([i for i in splits["train"] if valid[i]], dtype=np.int64)
        X = X_all[tr].astype(np.float64)
        norms = np.linalg.norm(X, axis=1)
        X = X[norms <= 5.0 * np.median(norms)]
        if len(X) > 4000:
            X = X[np.sort(rng.choice(len(X), size=4000, replace=False))]
        Xc = X - X.mean(axis=0)
        N = len(Xc)
        # Singular values of H = Xc / sqrt(N) via fast Gram eigh
        H = Xc / np.sqrt(N)
        evals_h, V_h = np.linalg.eigh(H.T @ H)
        ord_h = np.argsort(evals_h)[::-1]
        sv = np.sqrt(np.maximum(evals_h[ord_h], 0.0))
        P256 = V_h[:, ord_h[:256]]  # (d, 256)
        Z256 = H @ P256    # (N, 256)
        s1, s256, s257 = float(sv[0]), float(sv[255]), float(sv[256])
        gap_256_257 = s256 - s257
        cov_gap = s256 ** 2 - s257 ** 2

        # Controlled perturbation ladder: H_q = H + eps * E (E isotropic unit-RMS matching H Frobenius norm)
        H_frob = float(np.linalg.norm(H, "fro"))
        E_unit = rng.standard_normal(H.shape)
        E_unit *= H_frob / np.linalg.norm(E_unit, "fro")
        sweep = []
        for eps in (0.02, 0.05, 0.15, 0.30):
            E = eps * E_unit
            Hq = H + E
            # Measured Procrustes Core_256 rotation drift: align Hq@P256 -> H@P256
            Zq = Hq @ P256
            C_core = Zq.T @ Z256
            U, _, Wt = np.linalg.svd(C_core)
            R256 = Wt.T @ U.T
            mri_drift = float(1.0 - np.trace(R256) / 256.0)
            rot_frob = float(np.linalg.norm(R256 - np.eye(256), "fro"))

            # Li's polar-factor bound on C_core = Z256^T Z256 + (E@P256)^T Z256:
            # ||R - I||_F <= sqrt(2) * ||E_core^T Z256||_F / (sigma_min(Z256^T Z256))
            # and since 1 - tr(R)/k = ||R - I||_F^2 / (2k), gives direct non-vacuous MRI upper bound!
            E_core = E @ P256
            dC_frob = float(np.linalg.norm(E_core.T @ Z256, "fro"))
            s_min_C = float(s256 ** 2)
            li_rot_bound = float(np.sqrt(2.0) * dC_frob / max(s_min_C, 1e-12))
            li_mri_bound = float((li_rot_bound ** 2) / (2.0 * 256.0))

            # Naive Wedin sin(Theta) bound for top-256 subspace rotation using single adjacent gap delta_256
            ev_q, V_q = np.linalg.eigh(Hq.T @ Hq)
            ord_q = np.argsort(ev_q)[::-1]
            sv_q = np.sqrt(np.maximum(ev_q[ord_q], 0.0))
            Pq = V_q[:, ord_q[:256]]
            # Exact principal angles sin(Theta)
            sv_ang = np.clip(np.linalg.svd(P256.T @ Pq, compute_uv=False), 0.0, 1.0)
            sin_theta_frob = float(np.sqrt(np.sum(1.0 - sv_ang ** 2)))
            wedin_denom = max(s256 - float(sv_q[256]), 1e-12)
            wedin_bound_frob = float(np.sqrt(2.0) * np.linalg.norm(E, "fro") / wedin_denom)
            sweep.append({
                "rel_pert_eps": eps,
                "measured_1_minus_tr256": round(mri_drift, 6),
                "measured_rot_frob": round(rot_frob, 5),
                "li_polar_rot_bound": round(li_rot_bound, 5),
                "li_polar_mri_bound": round(li_mri_bound, 6),
                "li_bound_non_vacuous": bool(li_mri_bound < 1.0),
                "measured_sin_theta_frob": round(sin_theta_frob, 4),
                "wedin_single_gap_bound": round(wedin_bound_frob, 2),
                "wedin_vacuous": bool(wedin_bound_frob > np.sqrt(256.0)),
            })

        out[m] = {
            "layer": info["layer"],
            "d": info["d"],
            "N": N,
            "s1": round(s1, 4),
            "s256": round(s256, 4),
            "s257": round(s257, 4),
            "single_gap_s256_minus_s257": round(gap_256_257, 6),
            "rel_single_gap": round(gap_256_257 / max(s256, 1e-12), 5),
            "cov_floor_s256_sq": round(s256 ** 2, 4),
            "cov_single_gap": round(cov_gap, 6),
            "perturbation_sweep": sweep,
        }
    return out


# ---- 4. Polar Decomposition of Val-Tuned Ridge Affine Inside the Identified Span ----
def run_diag4_affine_polar(cache, splits):
    out = {}
    Xb_all, vb_all, _ = cache["llama31-8b"]
    donors = [
        "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "falcon-mamba-7b",
        "qwen25-14b", "qwen3-30b-a3b-base", "qwen25-32b",
    ]
    lam_grid = (10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
    for src in donors:
        Xa_all, va_all, info = cache[src]
        Xa_tr, Xb_tr, Xa_va, Xb_va, Xa_te, Xb_te = paired_clean_splits(
            Xa_all, va_all, Xb_all, vb_all, splits, max_train=4000, seed=20261207
        )
        # Val-select best lambda by R^2 on held-out val
        aff_map = fit_ridge_affine_sweep(Xa_tr, Xb_tr, list(lam_grid), use_gpu=False)
        best_lam, best_r2, best_aff = None, -1e9, None
        for lam in lam_grid:
            aff = aff_map[lam]
            pred_va = (Xa_va - aff.mu_a) @ aff.W.T + aff.mu_b
            r2 = r2_score(pred_va, Xb_va)
            if r2 > best_r2:
                best_r2, best_lam, best_aff = r2, lam, aff

        pmap = fit_procrustes(Xa_tr, Xb_tr, use_gpu=False)
        # Restrict polar decomposition W = R_aff S_aff to top-256 source PCA span (avoids N<d nullspace cond=inf)
        _, P_a, _ = pca_basis(Xa_tr, 256)
        W_sub = best_aff.W @ P_a  # (d_b, 256)
        U_w, s_w, Vt_w = np.linalg.svd(W_sub, full_matrices=False)
        # S_256 = V_w diag(s_w) V_w^T -> eigenvalues are s_w
        s_mean = float(np.mean(s_w))
        s_rel = s_w / max(s_mean, 1e-12)
        anisotropy_rms = float(np.sqrt(np.mean((s_rel - 1.0) ** 2)))
        # Angular alignment between R_aff|_span = U_w V_w^T and R_proc|_span = R_proc @ P_a
        R_aff_sub = U_w @ Vt_w          # (d_b, 256)
        R_proc_sub = pmap.R @ P_a       # (d_b, 256)
        rot_agree = float(np.sum(R_aff_sub * R_proc_sub) / 256.0)

        pred_te_aff = (Xa_te - best_aff.mu_a) @ best_aff.W.T + best_aff.mu_b
        pred_te_rig = float(pmap.scale_norm) * ((Xa_te - pmap.mu_a) @ pmap.R.T) + pmap.mu_b
        out[f"{src}->llama31-8b"] = {
            "size": info["size"],
            "arch": info["arch"],
            "best_lambda_val": best_lam,
            "r2_test_rigid": round(r2_score(pred_te_rig, Xb_te), 4),
            "r2_test_affine": round(r2_score(pred_te_aff, Xb_te), 4),
            "cond_S256": round(float(s_w[0] / max(s_w[-1], 1e-12)), 3),
            "s_p90_over_p10": round(float(np.percentile(s_w, 90) / max(np.percentile(s_w, 10), 1e-12)), 3),
            "s_p75_over_p25": round(float(np.percentile(s_w, 75) / max(np.percentile(s_w, 25), 1e-12)), 3),
            "s_mean": round(s_mean, 4),
            "relative_anisotropy_rms": round(anisotropy_rms, 4),
            "rot_factor_agreement_tr_over_256": round(rot_agree, 4),
        }
    return out


# ---- 5. Distributional Goodness-of-Fit (Energy Distance & RBF-MMD^2 in Core_256) ----
def energy_and_mmd(X: np.ndarray, Y: np.ndarray, sigma_med: float):
    # Pairwise squared Euclidean distances
    x2 = np.sum(X ** 2, axis=1, keepdims=True)
    y2 = np.sum(Y ** 2, axis=1, keepdims=True)
    d2_xy = np.maximum(x2 + y2.T - 2.0 * (X @ Y.T), 0.0)
    d2_xx = np.maximum(x2 + x2.T - 2.0 * (X @ X.T), 0.0)
    d2_yy = np.maximum(y2 + y2.T - 2.0 * (Y @ Y.T), 0.0)
    n, m = len(X), len(Y)
    # Unbiased Energy Distance = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||
    d_xy = np.sqrt(d2_xy)
    d_xx = np.sqrt(d2_xx)
    d_yy = np.sqrt(d2_yy)
    ed = float(
        2.0 * np.mean(d_xy)
        - (np.sum(d_xx) / max(n * (n - 1), 1))
        - (np.sum(d_yy) / max(m * (m - 1), 1))
    )
    # Unbiased multi-bandwidth RBF-MMD^2
    mmds = []
    for mult in (0.5, 1.0, 2.0):
        g = 1.0 / max(2.0 * (mult * sigma_med) ** 2, 1e-12)
        k_xy = np.exp(-g * d2_xy)
        k_xx = np.exp(-g * d2_xx)
        k_yy = np.exp(-g * d2_yy)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        mmd2 = float(
            np.sum(k_xx) / max(n * (n - 1), 1)
            + np.sum(k_yy) / max(m * (m - 1), 1)
            - 2.0 * np.mean(k_xy)
        )
        mmds.append(mmd2)
    return ed, float(np.mean(mmds))


def run_diag5_distributional_gof(cache, splits):
    out = {}
    Xb_all, vb_all, _ = cache["llama31-8b"]
    donors = [
        "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "falcon-mamba-7b",
        "qwen25-14b", "qwen3-30b-a3b-base", "qwen25-32b",
    ]
    rng = np.random.default_rng(20261207)
    for src in donors:
        Xa_all, va_all, info = cache[src]
        Xa_tr, Xb_tr, _, _, Xa_te, Xb_te = paired_clean_splits(
            Xa_all, va_all, Xb_all, vb_all, splits, max_train=4000, seed=20261207
        )
        # Fit top-256 PCA strictly on train, RMS-normalize into Core_256
        mu_a, Pa, _ = pca_basis(Xa_tr, 256)
        mu_b, Pb, _ = pca_basis(Xb_tr, 256)
        Za_tr = (Xa_tr - mu_a) @ Pa
        Zb_tr = (Xb_tr - mu_b) @ Pb
        sa = float(np.sqrt(np.mean(np.sum(Za_tr ** 2, axis=1))))
        sb = float(np.sqrt(np.mean(np.sum(Zb_tr ** 2, axis=1))))
        Za_tr /= sa
        Zb_tr /= sb
        # Orthogonal Procrustes in Core_256
        U, _, Vt = np.linalg.svd(Za_tr.T @ Zb_tr)
        R256 = Vt.T @ U.T  # maps Za -> Zb via Za @ R256.T

        # Evaluate on held-out test subsample n=1200 (fast O(n^2) exact, unpaired split for clean GOF!)
        n_eval = min(1200, len(Xa_te))
        idx = np.sort(rng.choice(len(Xa_te), size=n_eval, replace=False))
        Za_te = ((Xa_te[idx] - mu_a) @ Pa) / sa
        Zb_te = ((Xb_te[idx] - mu_b) @ Pb) / sb
        Za_rot = Za_te @ R256.T

        # Reference median pairwise distance on target Zb_te
        b2 = np.sum(Zb_te ** 2, axis=1, keepdims=True)
        d_bb = np.sqrt(np.maximum(b2 + b2.T - 2.0 * (Zb_te @ Zb_te.T), 0.0))
        sigma_med = float(np.median(d_bb[np.triu_indices(n_eval, k=1)]))

        ed_proc, mmd_proc = energy_and_mmd(Za_rot, Zb_te, sigma_med)
        ed_unal, mmd_unal = energy_and_mmd(Za_te, Zb_te, sigma_med)

        # 5-seed Haar-random orthogonal rotation in Core_256
        ed_haars, mmd_haars = [], []
        for _ in range(5):
            Q, Rq = np.linalg.qr(rng.standard_normal((256, 256)))
            Q *= np.sign(np.diag(Rq))
            e_h, m_h = energy_and_mmd(Za_te @ Q.T, Zb_te, sigma_med)
            ed_haars.append(e_h)
            mmd_haars.append(m_h)

        # Matched-2nd-moment Gaussian surrogate N(mu_Zb, Sigma_Zb) — exact same mean & cov as target Zb_te!
        mu_zb = Zb_te.mean(axis=0)
        cov_zb = np.cov(Zb_te, rowvar=False)
        evals, evecs = np.linalg.eigh(cov_zb)
        evals = np.maximum(evals, 0.0)
        Z_gauss = mu_zb + (rng.standard_normal((n_eval, 256)) * np.sqrt(evals)) @ evecs.T
        ed_gauss, mmd_gauss = energy_and_mmd(Z_gauss, Zb_te, sigma_med)

        # Target split-half self-ceiling (finite-sample noise floor)
        half = n_eval // 2
        ed_ceil, mmd_ceil = energy_and_mmd(Zb_te[:half], Zb_te[half:2 * half], sigma_med)

        # Excess kurtosis / skewness alignment check (higher-moment cosine)
        kurt_a = np.mean(((Za_rot - Za_rot.mean(0)) / (Za_rot.std(0) + 1e-9)) ** 4, axis=0) - 3.0
        kurt_b = np.mean(((Zb_te - Zb_te.mean(0)) / (Zb_te.std(0) + 1e-9)) ** 4, axis=0) - 3.0
        kurt_corr = float(np.corrcoef(kurt_a, kurt_b)[0, 1])

        out[f"{src}->llama31-8b"] = {
            "size": info["size"],
            "arch": info["arch"],
            "n_test": n_eval,
            "ed_procrustes": round(ed_proc, 5),
            "ed_unaligned": round(ed_unal, 5),
            "ed_haar5_mean": round(float(np.mean(ed_haars)), 5),
            "ed_gaussian_2nd_moment": round(ed_gauss, 5),
            "ed_split_half_floor": round(ed_ceil, 5),
            "mmd2_procrustes": round(mmd_proc, 6),
            "mmd2_unaligned": round(mmd_unal, 6),
            "mmd2_haar5_mean": round(float(np.mean(mmd_haars)), 6),
            "mmd2_gaussian_2nd_moment": round(mmd_gauss, 6),
            "mmd2_split_half_floor": round(mmd_ceil, 6),
            "ed_reduction_vs_haar_pct": round(100.0 * (1.0 - ed_proc / max(float(np.mean(ed_haars)), 1e-12)), 1),
            "beats_gaussian_2nd_moment_ed": bool(ed_proc < ed_gauss),
            "beats_gaussian_2nd_moment_mmd": bool(mmd_proc < mmd_gauss),
            "excess_kurtosis_corr": round(kurt_corr, 4),
        }
    return out


def main():
    t0 = time.time()
    print("[math-diag] Loading CounterFact splits and 11 cached model layers on CPU ...", flush=True)
    _, splits = load_cf_splits()
    cache = {k: load_model_layer(k) for k in MODEL_CACHE}
    print(f"[math-diag] Loaded 11 models in {time.time() - t0:.1f}s", flush=True)

    d1 = run_diag1_span_identifiability(cache, splits)
    print(f"[math-diag] Diag 1 (Span Identifiability) done in {time.time() - t0:.1f}s", flush=True)
    d2 = run_diag2_rmt_rank_law(cache, splits)
    print(f"[math-diag] Diag 2 (RMT Spiked Cross-Covariance) done in {time.time() - t0:.1f}s", flush=True)
    d3 = run_diag3_perturbation_bounds(cache, splits)
    print(f"[math-diag] Diag 3 (Davis-Kahan vs Li Polar Bound) done in {time.time() - t0:.1f}s", flush=True)
    d4 = run_diag4_affine_polar(cache, splits)
    print(f"[math-diag] Diag 4 (Ridge Affine Polar S_256) done in {time.time() - t0:.1f}s", flush=True)
    d5 = run_diag5_distributional_gof(cache, splits)
    print(f"[math-diag] Diag 5 (Energy Distance & MMD^2) done in {time.time() - t0:.1f}s", flush=True)

    payload = {
        "schema_version": "pc_math_theory_diagnostics_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": 20261207,
        "wall_seconds": round(time.time() - t0, 1),
        "diag1_span_identifiability": d1,
        "diag2_rmt_rank_law": d2,
        "diag3_perturbation_bounds": d3,
        "diag4_affine_polar_decomposition": d4,
        "diag5_distributional_gof": d5,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[math-diag] WROTE {OUT_PATH} in {payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
