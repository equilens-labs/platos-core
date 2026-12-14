#!/usr/bin/env python3
"""Diagnostic 6 (Pure-CPU): Discrete Orthogonal Cellular Sheaf — Cycle Holonomy
& Connection Laplacian Spectral Synchronization across cached PlatosCore models.

Computes on strictly subject-disjoint CounterFact splits (ZERO GPU usage;
runs in ~15-30s on CPU with OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1):
  Part A — Discrete Cycle Holonomy H_{ABC} = R_{CA} R_{BC} R_{AB} in O(k):
    - Relative Frobenius holonomy ||H - I_k||_F / sqrt(2k) (0 = flat, ~1.0 = Haar O(k))
    - Exact mean & median principal rotation angle (degrees, 0° = flat, ~90° = Haar O(k))
    - Held-out TEST round-trip relative L2 distortion & cosine similarity
    - Swept over k in {64, 128, 256, 512} to separate curvature from PCA truncation
    - Benchmarked against exact Haar-random O(k) null + Llama split-half noise floor
    - Includes PC-09 late-donor curvature check (L16/L20 vs L36/L46) where affine lift fired
  Part B — Block Connection Laplacian L_F = I_{Mk} - (1/(M-1)) A_R:
    - Spectral gap between k approximate global sections (lambda_1..lambda_k << 1)
      and non-section bulk (lambda_{k+1} ~ 1) across 3-way, 5-way cross-arch, and 11-model graphs
    - 1-shot Spectral Synchronization + Polar projection vs iterative GPA on held-out TEST R^2
    - Sheaf-mode ordering (smallest lambda_m = most "Platonic") vs PCA-variance ordering
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from platos_core.platos_key_math import filter_norm_outliers_multi, fit_generalized_procrustes, _haar_orthogonal

ROOT = Path(os.environ.get("PLATOS_DATA_ROOT", "."))
CF_PATH = ROOT / "datasets" / "counterfact_prepared.jsonl"
OUT_PATH = ROOT / "reports" / "sheaf_holonomy_diagnostics.json"

# Standard early-mid recipient/canonical layers (matching pc_math_theory_diagnostics.py)
MODEL_CACHE = {
    "llama31-8b":          (ROOT / "activations/llama31-8b",                7,  4096, "8B",      "dense"),
    "mistral-7b-v03":      (ROOT / "activations/mistral-7b-v03",            9,  4096, "7B",      "dense"),
    "qwen25-7b":           (ROOT / "activations/qwen25-7b",                12,  3584, "7B",      "dense"),
    "qwen25-05b":          (ROOT / "activations_pc05/qwen25-05b",           7,   896, "0.5B",    "dense"),
    "qwen25-15b":          (ROOT / "activations_pc05/qwen25-15b",          12,  1536, "1.5B",    "dense"),
    "qwen25-3b":           (ROOT / "activations_pc05/qwen25-3b",           15,  2048, "3B",      "dense"),
    "gemma2-9b":           (ROOT / "activations_pc06/gemma2-9b",           22,  3584, "9B",      "geglu"),
    "falcon-mamba-7b":     (ROOT / "activations_pc06/falcon-mamba-7b",     20,  4096, "7B",      "ssm"),
    "qwen25-14b":          (ROOT / "activations_pc09/qwen25-14b",          16,  5120, "14B",     "dense"),
    "qwen3-30b-a3b-base":  (ROOT / "activations_pc09/qwen3-30b-a3b-base",  16,  2048, "30B-A3B", "moe128"),
    "qwen25-32b":          (ROOT / "activations_pc09/qwen25-32b",          20,  5120, "32B",     "dense"),
}

# Late donor layers from PC-09 where significant affine lift (+5.8 / +7.6 pp) fired
LATE_LAYER_OVERRIDES = {
    "qwen25-14b@L36":         (ROOT / "activations_pc09/qwen25-14b",         36),
    "qwen3-30b-a3b-base@L36": (ROOT / "activations_pc09/qwen3-30b-a3b-base", 36),
    "qwen25-32b@L46":         (ROOT / "activations_pc09/qwen25-32b",         46),
}

HOLONOMY_TRIPLES = [
    ("core_triad",          ("llama31-8b", "mistral-7b-v03", "qwen25-7b")),
    ("cross_arch_ssm",      ("llama31-8b", "gemma2-9b",      "falcon-mamba-7b")),
    ("triad_plus_ssm",      ("mistral-7b-v03", "qwen25-7b",  "falcon-mamba-7b")),
    ("scale_05b_7b_32b",    ("qwen25-05b", "qwen25-7b",      "qwen25-32b")),
    ("scale_3b_14b_32b",    ("qwen25-3b",  "qwen25-14b",     "qwen25-32b")),
    ("dense_14b_moe",       ("llama31-8b", "qwen25-14b",     "qwen3-30b-a3b-base")),
    ("dense_32b_moe",       ("llama31-8b", "qwen25-32b",     "qwen3-30b-a3b-base")),
    ("late_14b_curvature",  ("llama31-8b", "mistral-7b-v03", "qwen25-14b@L36")),
    ("late_moe_curvature",  ("llama31-8b", "mistral-7b-v03", "qwen3-30b-a3b-base@L36")),
    ("late_32b_curvature",  ("llama31-8b", "mistral-7b-v03", "qwen25-32b@L46")),
]


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Core (torch-free, unit-testable)
# ---------------------------------------------------------------------------

def fit_pca_coords(
    X_tr: np.ndarray, X_te: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit top-k PCA strictly on X_tr, normalize by train RMS scale, project X_tr and X_te.
    Returns (Z_tr, Z_te, mu, P, scale, sing_vals)."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    mu = X_tr.mean(axis=0)
    Xc = X_tr - mu
    N, d = Xc.shape
    if k > min(N, d):
        raise ValueError(f"k={k} exceeds min(N={N}, d={d})")
    if N >= d:
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        order = np.argsort(evals)[::-1]
        s = np.sqrt(np.maximum(evals[order[:k]], 0.0))
        P = evecs[:, order[:k]]
    else:
        evals, U = np.linalg.eigh(Xc @ Xc.T)
        order = np.argsort(evals)[::-1]
        s = np.sqrt(np.maximum(evals[order[:k]], 0.0))
        P = (Xc.T @ U[:, order[:k]]) / np.maximum(s, 1e-12)
        P, _ = np.linalg.qr(P)
    Z_tr_raw = Xc @ P
    scale = float(np.sqrt(np.mean(np.sum(Z_tr_raw * Z_tr_raw, axis=1))))
    scale = max(scale, 1e-12)
    Z_tr = Z_tr_raw / scale
    Z_te = ((X_te - mu) @ P) / scale
    return Z_tr, Z_te, mu, P, scale, s


def pairwise_orthogonal_procrustes(Za: np.ndarray, Zb: np.ndarray) -> np.ndarray:
    """Solve argmin_{R in O(k)} ||Za @ R.T - Zb||_F -> R = U @ Vt where U S Vt = Zb.T @ Za."""
    M = Zb.T @ Za
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def holonomy_metrics(
    R_ab: np.ndarray,
    R_bc: np.ndarray,
    R_ca: np.ndarray,
    Za_te: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute discrete triangle holonomy H = R_ca @ R_bc @ R_ab in O(k).

    Convention: Za @ R_ab.T approximates Zb, so applying A->B->C->A maps
    Za -> Za @ R_ab.T @ R_bc.T @ R_ca.T = Za @ (R_ca @ R_bc @ R_ab).T = Za @ H.T.
    """
    k = int(R_ab.shape[0])
    H = R_ca @ R_bc @ R_ab
    I_k = np.eye(k, dtype=np.float64)
    frob = float(np.linalg.norm(H - I_k, ord="fro"))
    # For Haar-random U in O(k), E[||U - I||_F^2] = 2k, so frob / sqrt(2k) ~ 1.0
    rel_frob = frob / math.sqrt(2.0 * k)
    trace_norm = float(np.trace(H)) / float(k)  # 1.0 = flat, 0.0 = Haar random

    # Exact principal rotation angles from eigenvalues of orthogonal matrix H
    eigvals = np.linalg.eigvals(H)
    angles_rad = np.abs(np.angle(eigvals))  # in [0, pi]
    angles_deg = np.degrees(angles_rad)

    out: dict[str, float] = {
        "k": int(k),
        "frob_norm": round(frob, 6),
        "rel_frob_vs_haar": round(rel_frob, 6),
        "trace_over_k": round(trace_norm, 6),
        "mean_angle_deg": round(float(np.mean(angles_deg)), 4),
        "median_angle_deg": round(float(np.median(angles_deg)), 4),
        "p90_angle_deg": round(float(np.percentile(angles_deg, 90)), 4),
        "max_angle_deg": round(float(np.max(angles_deg)), 4),
    }

    if Za_te is not None and len(Za_te) > 0:
        Za_rt = Za_te @ H.T
        rel_l2 = float(np.linalg.norm(Za_rt - Za_te, ord="fro") / max(np.linalg.norm(Za_te, ord="fro"), 1e-12))
        num = np.sum(Za_te * Za_rt, axis=1)
        den = np.maximum(np.linalg.norm(Za_te, axis=1) * np.linalg.norm(Za_rt, axis=1), 1e-12)
        mean_cos = float(np.mean(num / den))
        out["test_roundtrip_rel_l2"] = round(rel_l2, 6)
        out["test_roundtrip_cos"] = round(mean_cos, 6)
    return out


def haar_holonomy_null(k: int, n_seeds: int = 20, seed_base: int = 20261209) -> dict[str, float]:
    """Exact Haar-random O(k) baseline for cycle holonomy."""
    rel_frobs, mean_angs, trs = [], [], []
    for s in range(n_seeds):
        H = _haar_orthogonal(k, seed=seed_base + 1009 * s)
        I_k = np.eye(k, dtype=np.float64)
        rel_frobs.append(float(np.linalg.norm(H - I_k, ord="fro")) / math.sqrt(2.0 * k))
        trs.append(float(np.trace(H)) / float(k))
        angs = np.degrees(np.abs(np.angle(np.linalg.eigvals(H))))
        mean_angs.append(float(np.mean(angs)))
    return {
        "k": int(k),
        "n_seeds": int(n_seeds),
        "rel_frob_mean": round(float(np.mean(rel_frobs)), 6),
        "rel_frob_sd": round(float(np.std(rel_frobs)), 6),
        "mean_angle_deg": round(float(np.mean(mean_angs)), 4),
        "trace_over_k_mean": round(float(np.mean(trs)), 6),
    }


def build_connection_laplacian(
    model_names: list[str],
    pairwise_R: dict[tuple[str, str], np.ndarray],
) -> np.ndarray:
    """Build normalized block Connection Laplacian L_F = I_{Mk} - (1/(M-1)) A_R.

    For edge (i, j) with i != j, block (i, j) of A_R is R_{j->i} = R_{i->j}.T so that
    if R_{i->j} = G_j @ G_i.T (exact flat bundle), then
      (A_R @ G)_i = sum_{j != i} R_{j->i} G_j = sum_{j != i} G_i G_j.T G_j = (M - 1) G_i
    giving L_F @ G = 0 identically (k exact zero eigenvalues = global sections)!
    """
    M = len(model_names)
    if M < 2:
        raise ValueError("Need at least 2 models for Connection Laplacian")
    first_R = next(iter(pairwise_R.values()))
    k = int(first_R.shape[0])
    A = np.zeros((M * k, M * k), dtype=np.float64)
    for i, mi in enumerate(model_names):
        for j, mj in enumerate(model_names):
            if i == j:
                continue
            if (mj, mi) in pairwise_R:
                R_j_to_i = pairwise_R[(mj, mi)]
            else:
                R_j_to_i = pairwise_R[(mi, mj)].T
            A[i * k : (i + 1) * k, j * k : (j + 1) * k] = R_j_to_i
    # Symmetrize defensively against 1e-16 roundoff
    A = 0.5 * (A + A.T)
    L_F = np.eye(M * k, dtype=np.float64) - A / float(M - 1)
    return 0.5 * (L_F + L_F.T)


def spectral_sync_and_spectrum(
    model_names: list[str],
    Z_tr_map: dict[str, np.ndarray],
    Z_te_map: dict[str, np.ndarray],
    k_sub_list: tuple[int, ...] = (32, 64, 128, 256),
) -> dict[str, Any]:
    """Compute Connection Laplacian eigenspectrum, 1-shot Spectral Sync + Polar
    vs iterative GPA, and sheaf-eigenvalue mode ordering vs PCA-variance ordering."""
    M = len(model_names)
    k = int(Z_tr_map[model_names[0]].shape[1])

    # Fit all pairwise R_{i->j} strictly on train
    pairwise_R: dict[tuple[str, str], np.ndarray] = {}
    for i, mi in enumerate(model_names):
        for j in range(i + 1, M):
            mj = model_names[j]
            R_ij = pairwise_orthogonal_procrustes(Z_tr_map[mi], Z_tr_map[mj])
            pairwise_R[(mi, mj)] = R_ij
            pairwise_R[(mj, mi)] = R_ij.T

    L_F = build_connection_laplacian(model_names, pairwise_R)
    evals, evecs = np.linalg.eigh(L_F)
    evals = np.maximum(evals, 0.0)

    # Bottom-k eigenvectors -> per-model k x k blocks -> polar projection to O(k)
    # Note: In our convention, row-vector Z_i maps to consensus via Z_i @ G_i
    # Since L_F @ G = 0 means G_i = R_{j->i} G_j => G_i.T R_{j->i} = G_j.T => Z_i @ G_i = Z_j @ G_j
    V_bot = evecs[:, :k]  # (M*k, k)
    G_spec: dict[str, np.ndarray] = {}
    block_sv_ratios: list[float] = []
    for i, m in enumerate(model_names):
        blk = V_bot[i * k : (i + 1) * k, :] * math.sqrt(float(M))
        U_b, s_b, Vt_b = np.linalg.svd(blk, full_matrices=False)
        G_spec[m] = U_b @ Vt_b  # orthogonal: maps Z_m -> Z_m @ G_spec[m]
        block_sv_ratios.append(float(s_b[-1] / max(s_b[0], 1e-12)))

    # Evaluate 1-shot Spectral Sync on held-out TEST: mean pairwise R^2 across all ordered pairs
    def eval_frames_r2(frames: dict[str, np.ndarray], dims: np.ndarray | None = None) -> dict[str, float]:
        pair_r2s: list[float] = []
        for mi in model_names:
            Zi_te = Z_te_map[mi]
            for mj in model_names:
                if mi == mj:
                    continue
                Zj_te = Z_te_map[mj]
                if dims is None:
                    # Zi -> consensus -> Zj: Zi @ G_i @ G_j.T
                    pred = (Zi_te @ frames[mi]) @ frames[mj].T
                    target = Zj_te
                else:
                    # Project consensus onto subset `dims`
                    Gi_sub = frames[mi][:, dims]
                    Gj_sub = frames[mj][:, dims]
                    pred = (Zi_te @ Gi_sub) @ Gj_sub.T
                    target = Zj_te
                ss_res = float(np.sum((target - pred) ** 2))
                ss_tot = float(np.sum((target - target.mean(axis=0)) ** 2))
                pair_r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
        return {
            "mean_pair_test_r2": round(float(np.mean(pair_r2s)), 6),
            "min_pair_test_r2": round(float(np.min(pair_r2s)), 6),
            "max_pair_test_r2": round(float(np.max(pair_r2s)), 6),
        }

    spec_r2 = eval_frames_r2(G_spec)

    # Compare against iterative GPA on exact same Z_tr_map
    # Note: GPA runs on raw ambient acts normally; here we run GPA directly on Z_tr_map (same k)
    gpa_core = fit_generalized_procrustes(Z_tr_map, k=k, n_iter=30, use_gpu=False)
    # CanonicalNode.encode computes (Z @ P) @ R.T (orthogonal projection into consensus), so frame = P @ R.T
    G_gpa = {m: gpa_core.nodes[m].P @ gpa_core.nodes[m].R.T for m in model_names}
    gpa_r2 = eval_frames_r2(G_gpa)

    # Compare Sheaf-eigenvalue ordering (columns 0..k-1 of V_bot ordered by ascending lambda_m)
    # vs Consensus-variance ordering (PCs of train consensus Z_cons_tr = mean_i Z_tr_i @ G_spec[i])
    Z_cons_tr = np.mean([Z_tr_map[m] @ G_spec[m] for m in model_names], axis=0)
    # Consensus variance of each sheaf mode (diagonal) vs exact PCA of Z_cons_tr
    cons_evals, cons_evecs = np.linalg.eigh(Z_cons_tr.T @ Z_cons_tr)
    cons_order = np.argsort(cons_evals)[::-1]
    Q_var = cons_evecs[:, cons_order]  # rotates consensus into descending PCA-variance order
    G_var = {m: G_spec[m] @ Q_var for m in model_names}

    # Mode-by-mode frustration: Rayleigh quotient of each consensus-PCA direction in L_F
    # vs direct sheaf eigenvalue ordering (already sorted ascending 0..k-1)
    mode_ordering_cmp: dict[str, Any] = {}
    rng_rand = np.random.default_rng(20261209 + M * 100 + k)
    Q_rand = _haar_orthogonal(k, seed=20261209 + M * 100 + k)
    G_rand = {m: G_spec[m] @ Q_rand for m in model_names}
    for ks in k_sub_list:
        if ks > k:
            continue
        dims = np.arange(ks)
        # Sheaf-ordered: columns 0..ks-1 of V_bot (lowest lambda_m), re-orthogonalized per model via polar?
        # Wait: polar projection mixes columns slightly if we only project full k x k;
        # we test BOTH (a) top-ks columns of G_spec (ordered by ascending lambda_m) and
        # (b) direct sub-block polar of V_bot[:, :ks] (strictly lowest-ks sheaf modes!)
        G_sheaf_sub: dict[str, np.ndarray] = {}
        for i, m in enumerate(model_names):
            blk_sub = V_bot[i * k : (i + 1) * k, :ks] * math.sqrt(float(M))
            U_s, _, Vt_s = np.linalg.svd(blk_sub, full_matrices=False)
            G_sheaf_sub[m] = U_s @ Vt_s  # (k, ks) orthonormal columns
        r2_sheaf_direct = eval_frames_r2(G_sheaf_sub, dims=dims)
        r2_pca_var = eval_frames_r2(G_var, dims=dims)
        r2_rand_rot = eval_frames_r2(G_rand, dims=dims)
        # Also compare against standard per-model top-ks PCA truncation (fitting pairwise R_ij inside each model's top-ks PCs)
        per_model_r2s: list[float] = []
        for mi in model_names:
            Zi_tr_s, Zi_te_s = Z_tr_map[mi][:, :ks], Z_te_map[mi][:, :ks]
            for mj in model_names:
                if mi == mj:
                    continue
                Zj_tr_s, Zj_te_s = Z_tr_map[mj][:, :ks], Z_te_map[mj][:, :ks]
                R_s = pairwise_orthogonal_procrustes(Zi_tr_s, Zj_tr_s)
                # Evaluate reconstructed ks-subspace against full Z_te_map[mj] (apples-to-apples with sheaf/consensus!)
                pred_full = np.zeros_like(Z_te_map[mj])
                pred_full[:, :ks] = Zi_te_s @ R_s.T
                ss_res = float(np.sum((Z_te_map[mj] - pred_full) ** 2))
                ss_tot = float(np.sum((Z_te_map[mj] - Z_te_map[mj].mean(axis=0)) ** 2))
                per_model_r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))

        mode_ordering_cmp[str(ks)] = {
            "sheaf_lowest_lambda_test_r2": r2_sheaf_direct["mean_pair_test_r2"],
            "consensus_pca_var_test_r2": r2_pca_var["mean_pair_test_r2"],
            "per_model_pca_var_test_r2": round(float(np.mean(per_model_r2s)), 6),
            "random_core_subspace_test_r2": r2_rand_rot["mean_pair_test_r2"],
            "lambda_max_in_sub": round(float(evals[ks - 1]), 6),
        }

    lam_core = evals[:k]
    lam_bulk = evals[k:]
    return {
        "n_models": int(M),
        "models": list(model_names),
        "k": int(k),
        "spectrum": {
            "lambda_min": round(float(lam_core[0]), 6),
            "lambda_p10_core": round(float(np.percentile(lam_core, 10)), 6),
            "lambda_median_core": round(float(np.median(lam_core)), 6),
            "lambda_p90_core": round(float(np.percentile(lam_core, 90)), 6),
            "lambda_k_core_max": round(float(lam_core[-1]), 6),
            "lambda_k_plus_1_bulk_min": round(float(lam_bulk[0]), 6) if len(lam_bulk) > 0 else None,
            "lambda_bulk_median": round(float(np.median(lam_bulk)), 6) if len(lam_bulk) > 0 else None,
            "spectral_gap_k1_minus_k": round(float(lam_bulk[0] - lam_core[-1]), 6) if len(lam_bulk) > 0 else None,
            "spectral_gap_ratio": round(float(lam_bulk[0] / max(lam_core[-1], 1e-12)), 4) if len(lam_bulk) > 0 else None,
            "n_core_below_0_25": int(np.sum(lam_core < 0.25)),
            "n_core_below_0_50": int(np.sum(lam_core < 0.50)),
            "first_16_lambdas": [round(float(x), 5) for x in lam_core[:16]],
            "around_k_lambdas": [round(float(x), 5) for x in evals[max(0, k - 4) : min(len(evals), k + 4)]],
            "min_block_sv_ratio": round(float(min(block_sv_ratios)), 6),
        },
        "spectral_sync_vs_gpa": {
            "spectral_sync_polar": spec_r2,
            "iterative_gpa": gpa_r2,
            "delta_r2_spec_minus_gpa": round(spec_r2["mean_pair_test_r2"] - gpa_r2["mean_pair_test_r2"], 6),
        },
        "sheaf_vs_pca_mode_ordering": mode_ordering_cmp,
    }


# ---------------------------------------------------------------------------
# CLI Runner (lazy torch import)
# ---------------------------------------------------------------------------

def load_cf_splits() -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    rows = [json.loads(l) for l in CF_PATH.read_text().splitlines() if l.strip()]
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, r in enumerate(rows):
        sp = r.get("split")
        if sp in splits:
            splits[sp].append(i)
    return rows, splits


def load_cached_layer(key: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    torch.set_num_threads(2)
    if key in LATE_LAYER_OVERRIDES:
        cdir, layer = LATE_LAYER_OVERRIDES[key]
    else:
        cdir, layer, _, _, _ = MODEL_CACHE[key]
    meta = json.loads((cdir / "meta.json").read_text())
    acts = torch.load(cdir / f"layer_{layer}.pt", map_location="cpu", weights_only=True).float().numpy()
    valid = np.asarray(meta["valid_span"], dtype=bool)
    return acts, valid


def clean_shared_splits(
    keys: list[str],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    splits: dict[str, list[int]],
    max_train: int = 8000,
    seed: int = 20261209,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
    """Return train/test clean activation dicts strictly subject-disjoint & train-only 5x filtered."""
    n_total = len(cache[keys[0]][1])
    shared_valid = np.ones(n_total, dtype=bool)
    for k in keys:
        shared_valid &= cache[k][1]
    tr_idx = np.array([i for i in splits["train"] if shared_valid[i]], dtype=np.int64)
    te_idx = np.array([i for i in splits["test"] if shared_valid[i]], dtype=np.int64)

    tr_map = {k: cache[k][0][tr_idx].astype(np.float64) for k in keys}
    keep = filter_norm_outliers_multi(tr_map, max_med_ratio=5.0)
    tr_idx = tr_idx[keep]
    if len(tr_idx) > max_train:
        rng = np.random.default_rng(seed)
        tr_idx = np.sort(rng.choice(tr_idx, size=max_train, replace=False))

    # Apply train-only 5x median threshold to test (zero peeking)
    ok_te = np.ones(len(te_idx), dtype=bool)
    for k in keys:
        med = float(np.median(np.linalg.norm(cache[k][0][tr_idx], axis=1)))
        ok_te &= np.linalg.norm(cache[k][0][te_idx], axis=1) <= 5.0 * med
    te_idx = te_idx[ok_te]

    X_tr = {k: cache[k][0][tr_idx].astype(np.float64) for k in keys}
    X_te = {k: cache[k][0][te_idx].astype(np.float64) for k in keys}
    return X_tr, X_te, int(len(tr_idx)), int(len(te_idx))


def main() -> None:
    t0 = time.time()
    print("[SheafDiag] Loading CounterFact splits & 11+3 cached model layers...")
    _, splits = load_cf_splits()
    all_keys = list(MODEL_CACHE.keys()) + list(LATE_LAYER_OVERRIDES.keys())
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in all_keys:
        cache[k] = load_cached_layer(k)
    print(f"[SheafDiag] Loaded {len(cache)} cached layers in {time.time() - t0:.1f}s")

    # Part A: Cycle Holonomy across triples & k in {64, 128, 256, 512}
    ks_sweep = (64, 128, 256, 512)
    haar_nulls = {str(k): haar_holonomy_null(k, n_seeds=20) for k in ks_sweep}

    # Split-half finite-sample noise floor on Llama-3.1-8B
    # Fit R_ab on train half 1, R_bc on train half 2, R_ca on full train (different resamples)
    # Wait: even cleaner — compare two independent train halves of (Llama, Mistral, Qwen)
    # to separate finite-sample noise from true cross-family curvature!
    triples_out: dict[str, Any] = {}
    for label, (ma, mb, mc) in HOLONOMY_TRIPLES:
        X_tr, X_te, n_tr, n_te = clean_shared_splits([ma, mb, mc], cache, splits, max_train=8000)
        by_k: dict[str, Any] = {}
        for k in ks_sweep:
            if k > min(X_tr[ma].shape[1], X_tr[mb].shape[1], X_tr[mc].shape[1]):
                continue
            Za_tr, Za_te, *_ = fit_pca_coords(X_tr[ma], X_te[ma], k)
            Zb_tr, Zb_te, *_ = fit_pca_coords(X_tr[mb], X_te[mb], k)
            Zc_tr, Zc_te, *_ = fit_pca_coords(X_tr[mc], X_te[mc], k)
            R_ab = pairwise_orthogonal_procrustes(Za_tr, Zb_tr)
            R_bc = pairwise_orthogonal_procrustes(Zb_tr, Zc_tr)
            R_ca = pairwise_orthogonal_procrustes(Zc_tr, Za_tr)
            by_k[str(k)] = holonomy_metrics(R_ab, R_bc, R_ca, Za_te=Za_te)
        triples_out[label] = {
            "triple": [ma, mb, mc],
            "n_train": n_tr,
            "n_test": n_te,
            "by_k": by_k,
        }
        m256 = by_k.get("256", {})
        print(
            f"[Holonomy k=256] {label:22s}: rel_frob={m256.get('rel_frob_vs_haar'):.4f} "
            f"mean_ang={m256.get('mean_angle_deg'):5.1f}deg "
            f"tr/k={m256.get('trace_over_k'):.4f} "
            f"test_cos={m256.get('test_roundtrip_cos'):.4f}"
        )

    # Finite-sample noise floor: 3 random rotations of Llama-3.1-8B evaluated on disjoint train sub-halves
    X_tr_ll, X_te_ll, n_tr_ll, _ = clean_shared_splits(["llama31-8b"], cache, splits, max_train=8000)
    rng_sh = np.random.default_rng(20261209)
    perm_ll = rng_sh.permutation(n_tr_ll)
    half = n_tr_ll // 2
    idx1, idx2 = perm_ll[:half], perm_ll[half : 2 * half]
    split_half_floor: dict[str, Any] = {}
    for k in ks_sweep:
        Z1_tr, Z_te_1, *_ = fit_pca_coords(X_tr_ll["llama31-8b"][idx1], X_te_ll["llama31-8b"], k)
        Z2_tr, _, *_ = fit_pca_coords(X_tr_ll["llama31-8b"][idx2], X_te_ll["llama31-8b"], k)
        # Project same shared train rows through 3 independent bootstrap bases of the SAME model
        idx3 = rng_sh.choice(n_tr_ll, size=half, replace=False)
        _, P1, *_ = fit_pca_coords(X_tr_ll["llama31-8b"][idx1], X_te_ll["llama31-8b"], k)[2:4]
        _, P2, *_ = fit_pca_coords(X_tr_ll["llama31-8b"][idx2], X_te_ll["llama31-8b"], k)[2:4]
        _, P3, *_ = fit_pca_coords(X_tr_ll["llama31-8b"][idx3], X_te_ll["llama31-8b"], k)[2:4]
        mu_f = X_tr_ll["llama31-8b"].mean(axis=0)
        Xc_f = X_tr_ll["llama31-8b"] - mu_f
        Zc1, Zc2, Zc3 = Xc_f @ P1, Xc_f @ P2, Xc_f @ P3
        R12 = pairwise_orthogonal_procrustes(Zc1, Zc2)
        R23 = pairwise_orthogonal_procrustes(Zc2, Zc3)
        R31 = pairwise_orthogonal_procrustes(Zc3, Zc1)
        split_half_floor[str(k)] = holonomy_metrics(R12, R23, R31, Za_te=(X_te_ll["llama31-8b"] - mu_f) @ P1)

    # Part B: Connection Laplacian Spectral Synchronization across 3 graphs at k=256
    graphs = {
        "core_3way": ["llama31-8b", "mistral-7b-v03", "qwen25-7b"],
        "cross_arch_5way": ["llama31-8b", "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "falcon-mamba-7b"],
        "all_11_models": list(MODEL_CACHE.keys()),
    }
    laplacian_out: dict[str, Any] = {}
    for gname, gmodels in graphs.items():
        X_tr, X_te, n_tr, n_te = clean_shared_splits(gmodels, cache, splits, max_train=6000)
        Z_tr_map, Z_te_map = {}, {}
        for m in gmodels:
            Z_tr_map[m], Z_te_map[m], *_ = fit_pca_coords(X_tr[m], X_te[m], 256)
        res = spectral_sync_and_spectrum(gmodels, Z_tr_map, Z_te_map, k_sub_list=(32, 64, 128, 256))
        res["n_train"] = n_tr
        res["n_test"] = n_te
        laplacian_out[gname] = res
        sp = res["spectrum"]
        sg = res["spectral_sync_vs_gpa"]
        print(
            f"[Laplacian {gname:16s}] M={len(gmodels):2d} "
            f"lam_core=[{sp['lambda_min']:.4f}..med {sp['lambda_median_core']:.4f}..max {sp['lambda_k_core_max']:.4f}] "
            f"lam_bulk_min={sp['lambda_k_plus_1_bulk_min']:.4f} gap={sp['spectral_gap_k1_minus_k']:.4f} "
            f"R2(spec={sg['spectral_sync_polar']['mean_pair_test_r2']:.4f} vs gpa={sg['iterative_gpa']['mean_pair_test_r2']:.4f})"
        )

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "haar_holonomy_nulls": haar_nulls,
        "llama_split_half_noise_floor": split_half_floor,
        "cycle_holonomy": triples_out,
        "connection_laplacian": laplacian_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"[SheafDiag] Wrote {OUT_PATH} in {report['wall_seconds']}s")


if __name__ == "__main__":
    main()
