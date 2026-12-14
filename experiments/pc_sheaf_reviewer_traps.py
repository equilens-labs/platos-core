#!/usr/bin/env python3
"""Diagnostic 6b: Closing the Two Geometric-DL Reviewer Traps on Sheaf Core_128.

Runs in ~3 minutes total on a single GPU (OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1,
computing each model's top-512 PCA ONCE):
  Trap 1A (CPU, ~20s): Fine-grained held-out test entity retrieval (CSLS R@1, R@5, MRR
      + within-relation R@1) comparing Sheaf-128 vs Consensus-PCA-128 vs Per-Model-PCA-128
      vs Full Core_256 across core_3way, cross_arch_5way, and all_11_models.
  Trap 1B (GPU, ~2 min): Actual held-out CounterFact causal entity-swap flip rates (n=500)
      on warm Llama-3.1-8B (L7) with Mistral-7B-v03 (L9) and Qwen2.5-7B (L12) donors:
      Sheaf-128 vs Consensus-PCA-128 vs Per-Model-PCA-128 vs Full Core_256 vs Haar-128,
      with exact paired McNemar p-values.
  Trap 2 (CPU, ~25s): Is r_core ~ 128 caused by the 0.5B tiny-model bottleneck or by
      k=256 fiber truncation? Sweeps full L_F eigenvalue curves for:
        - core_3way (M=3) at k=256 AND k=512
        - large_6_dense (Llama, Mistral, Qwen-7B, Gemma-2-9B, Qwen-14B, Qwen-32B; d>=3584) at k=256 AND k=512
        - large_8_no_tiny (M=8: drops 0.5B, 1.5B, 3B) at k=256
        - all_11_models (M=11: includes 0.5B, 1.5B, 3B) at k=256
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

_USE_CUDA = torch.cuda.is_available()


def _fit_pca_cuda_or_cpu(
    X_tr: np.ndarray, X_te: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    if _USE_CUDA and Xtr.shape[0] >= Xtr.shape[1] and Xtr.shape[1] >= 256:
        with torch.inference_mode():
            t_tr = torch.from_numpy(Xtr).to(device="cuda:0", dtype=torch.float64)
            mu_t = t_tr.mean(dim=0)
            xc = t_tr - mu_t
            ev, evec = torch.linalg.eigh(xc.T @ xc)
            order = torch.argsort(ev, descending=True)
            P_t = evec[:, order[:k]]
            z_raw = xc @ P_t
            sc = max(float(torch.sqrt((z_raw * z_raw).sum(dim=1).mean()).item()), 1e-12)
            Ztr = (z_raw / sc).cpu().numpy().astype(np.float64)
            t_te = torch.from_numpy(Xte).to(device="cuda:0", dtype=torch.float64)
            Zte = (((t_te - mu_t) @ P_t) / sc).cpu().numpy().astype(np.float64)
            mu = mu_t.cpu().numpy().astype(np.float64)
            P = P_t.cpu().numpy().astype(np.float64)
            del t_tr, mu_t, xc, ev, evec, order, P_t, z_raw, t_te
            torch.cuda.empty_cache()
        return Ztr, Zte, mu, P, sc
    Ztr, Zte, mu, P, sc, _ = fit_pca_coords(Xtr, Xte, k)
    return Ztr, Zte, mu, P, sc

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_sheaf_holonomy_diagnostic import (
    CF_PATH,
    MODEL_CACHE,
    ROOT,
    build_connection_laplacian,
    clean_shared_splits,
    fit_pca_coords,
    load_cached_layer,
    load_cf_splits,
    pairwise_orthogonal_procrustes,
)
from platos_core.platos_key_math import _haar_orthogonal, mcnemar_and_bootstrap

OUT_PATH = ROOT / "reports" / "sheaf_reviewer_traps.json"


def compute_csls_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    rel_ids: list[str] | None = None,
    k_csls: int = 10,
) -> dict[str, float]:
    """Exact CSLS R@1, R@5, MRR (and within-relation R@1) on held-out test entities."""
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    tn = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-12)
    n = pn.shape[0]
    kk = min(k_csls, max(1, n - 1))
    if _USE_CUDA and n >= 512:
        with torch.inference_mode():
            tp = torch.from_numpy(pn).to(device="cuda:0", dtype=torch.float64)
            tt = torch.from_numpy(tn).to(device="cuda:0", dtype=torch.float64)
            sim_t = tp @ tt.T
            r_p = torch.topk(sim_t, k=kk, dim=1, largest=True, sorted=False).values.mean(dim=1, keepdim=True)
            r_t = torch.topk(sim_t, k=kk, dim=0, largest=True, sorted=False).values.mean(dim=0, keepdim=True)
            csls_t = 2.0 * sim_t - r_p - r_t
            diag_t = torch.diagonal(csls_t)[:, None]
            gt_t = (csls_t > diag_t).sum(dim=1).to(torch.float64)
            eq_t = ((csls_t == diag_t).sum(dim=1) - 1).clamp_min(0).to(torch.float64)
            ranks_t = 1.0 + gt_t + 0.5 * eq_t
            out = {
                "csls_r1": float((ranks_t <= 1.0).to(torch.float64).mean().item()),
                "csls_r5": float((ranks_t <= 5.0).to(torch.float64).mean().item()),
                "csls_mrr": float((1.0 / ranks_t).mean().item()),
            }
            if rel_ids is not None:
                wrel_hits: list[float] = []
                by_rel: dict[str, list[int]] = {}
                for i, r in enumerate(rel_ids):
                    by_rel.setdefault(r, []).append(i)
                for idxs in by_rel.values():
                    if len(idxs) < 5:
                        continue
                    idx_t = torch.tensor(idxs, dtype=torch.long, device="cuda:0")
                    sub = csls_t.index_select(0, idx_t).index_select(1, idx_t)
                    sd = torch.diagonal(sub)[:, None]
                    sgt = (sub > sd).sum(dim=1).to(torch.float64)
                    seq = ((sub == sd).sum(dim=1) - 1).clamp_min(0).to(torch.float64)
                    sr = 1.0 + sgt + 0.5 * seq
                    wrel_hits.extend((sr <= 1.0).to(torch.float64).cpu().tolist())
                out["within_rel_csls_r1"] = float(np.mean(wrel_hits)) if wrel_hits else float("nan")
            del tp, tt, sim_t, r_p, r_t, csls_t, diag_t, gt_t, eq_t, ranks_t
        return out
    sim = pn @ tn.T  # (N, N)
    # Mean top-kk cosine per query and per key
    r_p = np.mean(np.partition(sim, -kk, axis=1)[:, -kk:], axis=1, keepdims=True)
    r_t = np.mean(np.partition(sim, -kk, axis=0)[-kk:, :], axis=0, keepdims=True)
    csls = 2.0 * sim - r_p - r_t
    diag = np.diag(csls)[:, None]
    gt = np.sum(csls > diag, axis=1)
    eq = np.sum(csls == diag, axis=1) - 1
    ranks = 1.0 + gt + 0.5 * eq
    out = {
        "csls_r1": float(np.mean(ranks <= 1.0)),
        "csls_r5": float(np.mean(ranks <= 5.0)),
        "csls_mrr": float(np.mean(1.0 / ranks)),
    }
    if rel_ids is not None:
        wrel_hits = []
        by_rel = {}
        for i, r in enumerate(rel_ids):
            by_rel.setdefault(r, []).append(i)
        for idxs in by_rel.values():
            if len(idxs) < 5:
                continue
            sub = csls[np.ix_(idxs, idxs)]
            sd = np.diag(sub)[:, None]
            sgt = np.sum(sub > sd, axis=1)
            seq = np.sum(sub == sd, axis=1) - 1
            sr = 1.0 + sgt + 0.5 * seq
            wrel_hits.extend((sr <= 1.0).astype(float).tolist())
        out["within_rel_csls_r1"] = float(np.mean(wrel_hits)) if wrel_hits else float("nan")
    return out


def solve_sheaf_and_frames(
    models: list[str],
    Z_tr_map: dict[str, np.ndarray],
    k: int,
    k_sub: int = 128,
) -> dict[str, Any]:
    """Build L_F at fiber dim k, extract spectrum + Sheaf-k_sub, ConsPCA-k_sub, Full-k frames."""
    M = len(models)
    pairwise_R: dict[tuple[str, str], np.ndarray] = {}
    for i, mi in enumerate(models):
        for j in range(i + 1, M):
            mj = models[j]
            R_ij = pairwise_orthogonal_procrustes(Z_tr_map[mi][:, :k], Z_tr_map[mj][:, :k])
            pairwise_R[(mi, mj)] = R_ij
            pairwise_R[(mj, mi)] = R_ij.T

    L_F = build_connection_laplacian(models, pairwise_R)
    if _USE_CUDA and L_F.shape[0] >= 512:
        with torch.inference_mode():
            tL = torch.from_numpy(L_F).to(device="cuda:0", dtype=torch.float64)
            ev_t, evec_t = torch.linalg.eigh(tL)
            evals = ev_t.cpu().numpy().astype(np.float64)
            evecs = evec_t.cpu().numpy().astype(np.float64)
            del tL, ev_t, evec_t
            torch.cuda.empty_cache()
    else:
        evals, evecs = np.linalg.eigh(L_F)
    evals = np.maximum(evals, 0.0)

    V_bot = evecs[:, :k]
    G_full: dict[str, np.ndarray] = {}
    G_sheaf_sub: dict[str, np.ndarray] = {}
    for i, m in enumerate(models):
        blk = V_bot[i * k : (i + 1) * k, :] * math.sqrt(float(M))
        U_b, _, Vt_b = np.linalg.svd(blk, full_matrices=False)
        G_full[m] = U_b @ Vt_b  # (k, k)
        blk_s = V_bot[i * k : (i + 1) * k, :k_sub] * math.sqrt(float(M))
        U_s, _, Vt_s = np.linalg.svd(blk_s, full_matrices=False)
        G_sheaf_sub[m] = U_s @ Vt_s  # (k, k_sub)

    Z_cons_tr = np.mean([Z_tr_map[m][:, :k] @ G_full[m] for m in models], axis=0)
    ce, cv = np.linalg.eigh(Z_cons_tr.T @ Z_cons_tr)
    Q_var = cv[:, np.argsort(ce)[::-1]]
    G_cons_sub = {m: (G_full[m] @ Q_var)[:, :k_sub] for m in models}

    lam_core = evals[:k]
    return {
        "evals_core": lam_core,
        "lambda_bulk_min": float(evals[k]) if len(evals) > k else None,
        "G_full": G_full,
        "G_sheaf_sub": G_sheaf_sub,
        "G_cons_sub": G_cons_sub,
        "pairwise_R": pairwise_R,
    }


def eval_retrieval_trap1a(
    models: list[str],
    Z_tr_map: dict[str, np.ndarray],
    Z_te_map: dict[str, np.ndarray],
    rel_te: list[str],
    solved: dict[str, Any],
    k: int = 256,
    k_sub: int = 128,
) -> dict[str, Any]:
    """Compare Sheaf-128 vs Cons-PCA-128 vs Per-Model-PCA-128 vs Full Core_256 on held-out test CSLS."""
    G_full = solved["G_full"]
    G_sheaf = solved["G_sheaf_sub"]
    G_cons = solved["G_cons_sub"]
    # Also compute pairwise per-model PCA-128 maps on train
    R_pm128: dict[tuple[str, str], np.ndarray] = {}
    for mi in models:
        for mj in models:
            if mi != mj:
                R_pm128[(mi, mj)] = pairwise_orthogonal_procrustes(
                    Z_tr_map[mi][:, :k_sub], Z_tr_map[mj][:, :k_sub]
                )

    agg: dict[str, dict[str, list[float]]] = {
        name: {"csls_r1": [], "csls_r5": [], "csls_mrr": [], "within_rel_csls_r1": [], "test_r2": []}
        for name in ("sheaf_128", "cons_pca_128", "per_model_pca_128", "full_core_256")
    }
    for mi in models:
        Zi = Z_te_map[mi][:, :k]
        for mj in models:
            if mi == mj:
                continue
            Zj = Z_te_map[mj][:, :k]
            ss_tot = float(np.sum((Zj - Zj.mean(axis=0)) ** 2))
            preds = {
                "sheaf_128": (Zi @ G_sheaf[mi]) @ G_sheaf[mj].T,
                "cons_pca_128": (Zi @ G_cons[mi]) @ G_cons[mj].T,
                "full_core_256": (Zi @ G_full[mi]) @ G_full[mj].T,
            }
            pm_pred = np.zeros_like(Zj)
            pm_pred[:, :k_sub] = Zi[:, :k_sub] @ R_pm128[(mi, mj)].T
            preds["per_model_pca_128"] = pm_pred

            for name, pr in preds.items():
                m = compute_csls_metrics(pr, Zj, rel_ids=rel_te, k_csls=10)
                r2 = 1.0 - float(np.sum((Zj - pr) ** 2)) / max(ss_tot, 1e-12)
                for mk, mv in m.items():
                    agg[name][mk].append(mv)
                agg[name]["test_r2"].append(r2)

    return {
        name: {mk: round(float(np.mean(vals)), 5) for mk, vals in d.items()}
        for name, d in agg.items()
    }


def run_causal_trap1b(
    rows: list[dict[str, Any]],
    splits: dict[str, list[int]],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    core3_pca: dict[str, tuple[np.ndarray, np.ndarray, float]],
    core3_solved: dict[str, Any],
) -> dict[str, Any]:
    """GPU check (~2 min): actual CounterFact causal swap flips on warm Llama-3.1-8B L7
    comparing Sheaf-128 vs Cons-PCA-128 vs Per-Model-PCA-128 vs Full Core_256 vs Haar-128."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_common import run_patched_swap_eval, tokenize_cf_rows
    from wf24_platos_key_phase1 import build_swap_pairs

    torch.set_num_threads(2)
    recip = "llama31-8b"
    layer_b = 7
    model_dir = str(ROOT / "models" / recip)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    tok_ids, subj_idxs, valid_tok = tokenize_cf_rows(tok, rows)
    meta_r = json.loads((ROOT / "activations" / recip / "meta.json").read_text())
    rec_r = np.asarray(meta_r["recalled"], dtype=bool)
    val_r = np.asarray(meta_r["valid_span"], dtype=bool)

    mu_b, P_b256, sc_b = core3_pca[recip]
    G_full = core3_solved["G_full"]
    G_sheaf = core3_solved["G_sheaf_sub"]
    G_cons = core3_solved["G_cons_sub"]
    # Also train-only per-model PCA-128 maps
    out_pairs: dict[str, Any] = {}

    for donor in ("mistral-7b-v03", "qwen25-7b"):
        meta_d = json.loads((ROOT / "activations" / donor / "meta.json").read_text())
        rec_d = np.asarray(meta_d["recalled"], dtype=bool)
        val_d = np.asarray(meta_d["valid_span"], dtype=bool)
        elig_test = [
            i for i in splits["test"]
            if valid_tok[i] and val_r[i] and val_d[i] and rec_r[i] and rec_d[i]
        ]
        pairs = build_swap_pairs(rows, elig_test, max_pairs=500, seed=20261209)
        don_rows = [p[0] for p in pairs]
        rec_rows = [p[1] for p in pairs]

        mu_a, P_a256, sc_a = core3_pca[donor]
        Xa_don = cache[donor][0][don_rows].astype(np.float64)
        Za_don = ((Xa_don - mu_a) @ P_a256) / sc_a  # (N, 256)

        # Fit per-model PCA-128 Procrustes strictly on shared clean train
        X_tr_pair, _, _, _ = clean_shared_splits([donor, recip], cache, splits, max_train=6000)
        Za_tr128 = ((X_tr_pair[donor] - mu_a) @ P_a256[:, :128]) / sc_a
        Zb_tr128 = ((X_tr_pair[recip] - mu_b) @ P_b256[:, :128]) / sc_b
        R_pm128 = pairwise_orthogonal_procrustes(Za_tr128, Zb_tr128)

        # Haar-128 control inside Core_256
        H_rand = _haar_orthogonal(256, seed=20261209)[:, :128]

        # All patches use exact same ambient reconstruction: mu_b + sc_b * (Z_hat @ P_b256.T)
        # (matching PC-01b Core_256 full-replacement hub swap semantics!)
        z_hats = {
            "sheaf_128": (Za_don @ G_sheaf[donor]) @ G_sheaf[recip].T,
            "cons_pca_128": (Za_don @ G_cons[donor]) @ G_cons[recip].T,
            "full_core_256": (Za_don @ G_full[donor]) @ G_full[recip].T,
            "haar_128_ctrl": (Za_don @ G_sheaf[donor]) @ H_rand.T,
        }
        pm_z = np.zeros_like(Za_don)
        pm_z[:, :128] = Za_don[:, :128] @ R_pm128.T
        z_hats["per_model_pca_128"] = pm_z

        arm_res: dict[str, Any] = {}
        arm_bits: dict[str, np.ndarray] = {}
        for aname, zh in z_hats.items():
            pvecs = (mu_b + sc_b * (zh @ P_b256.T)).astype(np.float32)
            with torch.inference_mode():
                summ, f_arr, r_arr, c_arr = run_patched_swap_eval(
                    model, tok, rows, tok_ids, subj_idxs, pairs, layer_b, pvecs, batch_size=32
                )
            arm_bits[aname] = np.asarray(f_arr, dtype=bool)
            arm_res[aname] = {
                "donor_flip_rate": round(float(summ["donor_flip_rate"]), 5),
                "recipient_retain_rate": round(float(summ["recipient_retain_rate"]), 5),
                "collapse_rate": round(float(summ["collapse_rate"]), 5),
                "n_pairs": len(pairs),
            }
            print(f"[Trap1B Causal {donor}->{recip}] {aname:18s}: flip={summ['donor_flip_rate']*100:5.2f}% col={summ['collapse_rate']*100:4.2f}%")

        # Paired McNemar contrasts
        arm_res["stats"] = {
            "sheaf128_vs_pm_pca128": mcnemar_and_bootstrap(arm_bits["sheaf_128"], arm_bits["per_model_pca_128"], seed=42),
            "sheaf128_vs_full256": mcnemar_and_bootstrap(arm_bits["sheaf_128"], arm_bits["full_core_256"], seed=43),
            "sheaf128_vs_cons128": mcnemar_and_bootstrap(arm_bits["sheaf_128"], arm_bits["cons_pca_128"], seed=44),
        }
        out_pairs[f"{donor}->{recip}"] = arm_res

    del model
    torch.cuda.empty_cache()
    return out_pairs


def main() -> None:
    t0 = time.time()
    print("[TrapDiag] Loading CounterFact & 11 cached models...")
    rows, splits = load_cf_splits()
    all_models = list(MODEL_CACHE.keys())
    cache = {m: load_cached_layer(m) for m in all_models}

    # Build clean shared splits per graph family & compute top-k_max PCA ONCE per model per graph!
    graph_specs = [
        ("core_3way",       ["llama31-8b", "mistral-7b-v03", "qwen25-7b"], [256, 512]),
        ("large_6_dense",   ["llama31-8b", "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "qwen25-14b", "qwen25-32b"], [256, 512]),
        ("cross_arch_5way", ["llama31-8b", "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "falcon-mamba-7b"], [256, 512]),
        ("large_8_no_tiny", ["llama31-8b", "mistral-7b-v03", "qwen25-7b", "gemma2-9b", "falcon-mamba-7b", "qwen25-14b", "qwen3-30b-a3b-base", "qwen25-32b"], [256]),
        ("all_11_models",   all_models, [256]),
    ]

    trap1a_out: dict[str, Any] = {}
    trap2_out: dict[str, Any] = {}
    core3_pca_saved: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    core3_solved_256: dict[str, Any] = {}

    for gname, gmodels, k_list in graph_specs:
        k_max = max(k_list)
        # Get shared valid indices so we also keep exact rel_te!
        n_total = len(cache[gmodels[0]][1])
        shared_valid = np.ones(n_total, dtype=bool)
        for m in gmodels:
            shared_valid &= cache[m][1]
        tr_idx = np.array([i for i in splits["train"] if shared_valid[i]], dtype=np.int64)
        te_idx = np.array([i for i in splits["test"] if shared_valid[i]], dtype=np.int64)
        from platos_core.platos_key_math import filter_norm_outliers_multi
        keep = filter_norm_outliers_multi({m: cache[m][0][tr_idx].astype(np.float64) for m in gmodels}, max_med_ratio=5.0)
        tr_idx = tr_idx[keep]
        if len(tr_idx) > 6000:
            rng = np.random.default_rng(20261209)
            tr_idx = np.sort(rng.choice(tr_idx, size=6000, replace=False))
        ok_te = np.ones(len(te_idx), dtype=bool)
        for m in gmodels:
            med = float(np.median(np.linalg.norm(cache[m][0][tr_idx], axis=1)))
            ok_te &= np.linalg.norm(cache[m][0][te_idx], axis=1) <= 5.0 * med
        te_idx = te_idx[ok_te]
        rel_te = [str(rows[int(i)].get("relation_id", "")) for i in te_idx]

        # Fit PCA ONCE at k_max per model (CUDA float64 accelerated!)
        Z_tr_max, Z_te_max = {}, {}
        for m in gmodels:
            Ztr, Zte, mu, P, sc = _fit_pca_cuda_or_cpu(
                cache[m][0][tr_idx].astype(np.float64),
                cache[m][0][te_idx].astype(np.float64),
                k_max,
            )
            Z_tr_max[m] = Ztr
            Z_te_max[m] = Zte
            if gname == "core_3way":
                # Re-normalize at exact k=256 for causal patching parity
                _, _, mu2, P2, sc2 = _fit_pca_cuda_or_cpu(
                    cache[m][0][tr_idx].astype(np.float64),
                    cache[m][0][te_idx].astype(np.float64),
                    256,
                )
                core3_pca_saved[m] = (mu2, P2, sc2)

        for k in k_list:
            # Renormalize slice to unit RMS at dim k
            Z_tr_k, Z_te_k = {}, {}
            for m in gmodels:
                s_k = float(np.sqrt(np.mean(np.sum(Z_tr_max[m][:, :k] ** 2, axis=1))))
                Z_tr_k[m] = Z_tr_max[m][:, :k] / max(s_k, 1e-12)
                Z_te_k[m] = Z_te_max[m][:, :k] / max(s_k, 1e-12)
            solved = solve_sheaf_and_frames(gmodels, Z_tr_k, k=k, k_sub=128)
            ev = solved["evals_core"]
            key = f"{gname}__k{k}"
            trap2_out[key] = {
                "n_models": len(gmodels),
                "k": k,
                "n_below_0_01": int(np.sum(ev < 0.01)),
                "n_below_0_05": int(np.sum(ev < 0.05)),
                "n_below_0_10": int(np.sum(ev < 0.10)),
                "n_below_0_25": int(np.sum(ev < 0.25)),
                "lambda_at_64": round(float(ev[63]), 5),
                "lambda_at_128": round(float(ev[127]), 5),
                "lambda_at_192": round(float(ev[191]), 5),
                "lambda_at_256": round(float(ev[255]), 5),
                "lambda_at_384": round(float(ev[383]), 5) if k >= 384 else None,
                "lambda_at_512": round(float(ev[511]), 5) if k >= 512 else None,
                "lambda_bulk_min": round(float(solved["lambda_bulk_min"]), 5) if solved["lambda_bulk_min"] is not None else None,
            }
            print(
                f"[Trap2 {key:24s}] <0.05:{trap2_out[key]['n_below_0_05']:3d} <0.10:{trap2_out[key]['n_below_0_10']:3d} "
                f"<0.25:{trap2_out[key]['n_below_0_25']:3d} | l64={trap2_out[key]['lambda_at_64']:.4f} "
                f"l128={trap2_out[key]['lambda_at_128']:.4f} l192={trap2_out[key]['lambda_at_192']:.4f} "
                f"l256={trap2_out[key]['lambda_at_256']:.4f}"
                + (f" l384={trap2_out[key]['lambda_at_384']:.4f}" if k >= 512 else "")
            )
            if k == 256 and gname in ("core_3way", "cross_arch_5way", "all_11_models"):
                r_res = eval_retrieval_trap1a(gmodels, Z_tr_k, Z_te_k, rel_te, solved, k=256, k_sub=128)
                trap1a_out[gname] = r_res
                print(
                    f"[Trap1A {gname:16s}] CSLS R@1: sheaf128={r_res['sheaf_128']['csls_r1']:.4f} "
                    f"cons128={r_res['cons_pca_128']['csls_r1']:.4f} "
                    f"pm128={r_res['per_model_pca_128']['csls_r1']:.4f} "
                    f"full256={r_res['full_core_256']['csls_r1']:.4f} | "
                    f"wrel_R@1: sheaf128={r_res['sheaf_128']['within_rel_csls_r1']:.4f} "
                    f"pm128={r_res['per_model_pca_128']['within_rel_csls_r1']:.4f} "
                    f"full256={r_res['full_core_256']['within_rel_csls_r1']:.4f}"
                )
            if gname == "core_3way" and k == 256:
                core3_solved_256 = solved

    print("[Trap1B] Running GPU causal swap test on warm Llama-3.1-8B L7...")
    trap1b_out = run_causal_trap1b(rows, splits, cache, core3_pca_saved, core3_solved_256)

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "trap1a_retrieval": trap1a_out,
        "trap1b_causal_flips": trap1b_out,
        "trap2_bottleneck_and_k512": trap2_out,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"[TrapDiag] Wrote {OUT_PATH} in {report['wall_seconds']}s")


if __name__ == "__main__":
    main()
