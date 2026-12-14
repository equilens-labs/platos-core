#!/usr/bin/env python3
"""Phase 17b Addendum (PC-17b): Two targeted post-hoc mechanistic follow-ups to PC-17.

Strictly additive — never modifies `pc17_symbolic_kg_report.json`.
Writes `./reports/pc17b_addendum_report.json`:
  Check A: Sheaf-ordered vs. PCA-ordered rank curve on Llama-3.1-8B (L7) across
           r in {21, 64, 128, 192, 256} for both S_RotatE and S_Spec (n=500 blind test).
  Check B: Zero-Text Symbolic KG -> Zero-Attention Pure SSM (`falcon-mamba-7b` L20,
           `ssm_uncached=True`) blind-test causal patching (n=500 matched pairs):
           Arm 0 Unpatched, Arm 1 Neural Ceiling (Llama-3.1-8B L7 -> Falcon-Mamba L20),
           Arm 2a S_RotatE Rigid O(256), Arm 2s S_Spec Zero-SGD Rigid O(256),
           Arm 2c Regime B (0% CF rels), Arm 4b C_perm_strat, Arm 5 Mean Ablation,
           with val-locked alpha and paired McNemar + two-way cluster bootstrap CIs.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from pc06_alien_architectures import (
    get_transformer_or_ssm_layers,
    load_model_and_tokenizer as load_pc06_model_and_tokenizer,
    run_patched_eval,
)
from eval_common import load_model_and_tokenizer, run_patched_swap_eval, tokenize_cf_rows
from pc17_symbolic_kg_node import (
    ALPHA_GRID,
    CORE_NEURAL_MODELS,
    CORE_SYM_LAYERS,
    MODEL_CACHE,
    TEST_SWAP_PAIRS_N,
    VAL_SWAP_PAIRS_N,
    _build_matched_swap_pairs,
    _build_unique_entity_perm_maps,
    _fit_pca_coords_fast,
    _load_cached_neural_layer,
    apply_centered_subspace_patch,
    atomic_write_json,
    check_thermal_abort,
    connection_laplacian_with_participation,
    det_seed,
    extract_sheaf_stiefel_frames,
    load_cf_rows,
    stratified_entity_permutation,
)
from pc_sheaf_holonomy_diagnostic import pairwise_orthogonal_procrustes
from platos_core.platos_key_math import (
    filter_norm_outliers_multi,
    mcnemar_and_bootstrap,
    two_way_cluster_bootstrap_diff,
)

ROOT = Path(os.environ.get("PLATOS_DATA_ROOT", "."))
OUT_DIR = ROOT / "pc17_symbolic"
REPORT_PATH = ROOT / "reports" / "pc17b_addendum_report.json"
MODELS_ROOT = ROOT / "models"
DATASET_PATH = ROOT / "datasets" / "counterfact_prepared.jsonl"
RANK_SWEEP = (21, 64, 128, 192, 256)


def _decode_bits(res_dict: dict[str, Any]) -> np.ndarray:
    if "flip_bits" in res_dict and isinstance(res_dict["flip_bits"], list):
        return np.asarray(res_dict["flip_bits"], dtype=np.int64)
    if "hits" in res_dict and isinstance(res_dict["hits"], list):
        return np.asarray(res_dict["hits"], dtype=np.int64)
    raise KeyError(f"Could not find flip_bits/hits in {list(res_dict.keys())}")


def _prep_train_aligned(
    anchors: list[dict[str, Any]],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    models: list[str],
    s_rot_a: np.ndarray,
    s_spec_a: np.ndarray,
    s_rot_b: np.ndarray,
    k_max: int = 256,
    seed0: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray, float]]]:
    tr_rows, tr_eids, tr_rels, tr_degs = [], [], [], []
    seen_e: set[int] = set()
    for a in anchors:
        ri, eid = int(a["row_idx"]), int(a["entity_int_id"])
        if a["split"] != "train" or eid in seen_e:
            continue
        if not all(bool(cache[m][1][ri]) for m in models):
            continue
        seen_e.add(eid)
        tr_rows.append(ri)
        tr_eids.append(eid)
        tr_rels.append(str(a["relation_id"]))
        tr_degs.append(int(a["kg_degree_a"]))

    tr_ridx = np.array(tr_rows, dtype=np.int64)
    tr_eidx = np.array(tr_eids, dtype=np.int64)
    tr_n_map = {m: cache[m][0][tr_ridx].astype(np.float64) for m in models}
    keep_tr = filter_norm_outliers_multi(tr_n_map, max_med_ratio=5.0)
    tr_ridx = tr_ridx[keep_tr]
    tr_eidx = tr_eidx[keep_tr]
    tr_rels = [r for r, k in zip(tr_rels, keep_tr) if k]
    tr_degs_arr = np.array([d for d, k in zip(tr_degs, keep_tr) if k], dtype=np.int32)

    Z_tr: dict[str, np.ndarray] = {}
    pca_params: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for m in models:
        ztr, mu, P, sc = _fit_pca_coords_fast(cache[m][0][tr_ridx].astype(np.float64), k_max)
        Z_tr[m] = ztr
        pca_params[m] = (mu, P, sc)

    c_strat_tr_idx, perm_audit = stratified_entity_permutation(
        tr_rels, degrees=tr_degs_arr, seed=det_seed(seed0, "causal_c_strat_tr")
    )
    # m1 (phase17b review): enforce the zero-fixed-point derangement invariant on the
    # train-split permutation too, not just the logged test-split audit.
    assert perm_audit["n_fixed_points"] == 0, (
        f"train C_perm_strat permutation has {perm_audit['n_fixed_points']} fixed points"
    )
    sym_arrays = {
        "S_RotatE": s_rot_a[tr_eidx],
        "S_Spec": s_spec_a[tr_eidx],
        "S_RotatE_no_cf_rel": s_rot_b[tr_eidx],
        "C_perm_strat": s_rot_a[tr_eidx][c_strat_tr_idx],
    }
    for sk, arr in sym_arrays.items():
        ztr, mu, P, sc = _fit_pca_coords_fast(arr, k_max)
        Z_tr[sk] = ztr
        pca_params[sk] = (mu, P, sc)

    return Z_tr, pca_params


def run_check_a_rank_curve(
    rows: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    row_to_eid: dict[int, int],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    s_rot_a: np.ndarray,
    s_spec_a: np.ndarray,
    s_rot_b: np.ndarray,
    seed0: int = 42,
) -> dict[str, Any]:
    """Check A: Sheaf-ordered vs. PCA-ordered prefix sweep r in {21, 64, 128, 192, 256}
    on warm Llama-3.1-8B L7 (exact same n=500 matched test pairs and locked_alpha=1.2)."""
    t0 = time.time()
    model_key = "llama31-8b"
    sym_layer = int(CORE_SYM_LAYERS[model_key])
    donor_model = "mistral-7b-v03"
    locked_alpha = 1.2  # Exact locked val alpha from PC-17 Phase 4 llama31-8b!

    Z_tr, pca_params = _prep_train_aligned(
        anchors, cache, list(CORE_NEURAL_MODELS), s_rot_a, s_spec_a, s_rot_b, k_max=256, seed0=seed0
    )
    mu_rec, U_rec_full, sigma_rec_256 = pca_params[model_key]

    # Build 4-way L_F for both S_RotatE and S_Spec (ascending lambda over participating modes)
    sheaf_modes: dict[str, dict[str, Any]] = {}
    for sk in ("S_RotatE", "S_Spec"):
        nodes_lf = list(CORE_NEURAL_MODELS) + [sk]
        R_graph = {}
        for i, mi in enumerate(nodes_lf):
            for j in range(i + 1, len(nodes_lf)):
                mj = nodes_lf[j]
                Rij = pairwise_orthogonal_procrustes(Z_tr[mi], Z_tr[mj])
                R_graph[(mi, mj)] = Rij
                R_graph[(mj, mi)] = Rij.T
        lf = connection_laplacian_with_participation(nodes_lf, R_graph, symbolic_node=sk)
        part_idx = list(lf["all_part_indices"])
        # If fewer than 256 modes pass p_sym >= 0.125, pad remainder by ascending lambda
        seen = set(part_idx)
        full_order = part_idx + [idx for idx in range(len(lf["evals"])) if idx not in seen]
        sheaf_modes[sk] = {
            "nodes": nodes_lf,
            "evecs": lf["evecs"],
            "evals": lf["evals"],
            "n_participating": len(part_idx),
            "order": full_order,
        }

    check_thermal_abort("pre-checkA-llama", abort_temp_c=85.0)
    model, tok = load_model_and_tokenizer(MODELS_ROOT / model_key)
    tok_ids_list, subj_tok_idx_list, valid_tok = tokenize_cf_rows(tok, rows)

    meta_rec = json.loads((MODEL_CACHE[model_key][0] / "meta.json").read_text(encoding="utf-8"))
    recalled_rec = np.asarray(meta_rec.get("recalled", meta_rec["valid_span"]), dtype=bool)
    test_elig = [
        i for i, r in enumerate(rows)
        if r["split"] == "test" and i in row_to_eid
        and valid_tok[i] and bool(cache[model_key][1][i]) and bool(cache[donor_model][1][i]) and bool(recalled_rec[i])
    ]
    test_pairs = _build_matched_swap_pairs(rows, test_elig, n_pairs=TEST_SWAP_PAIRS_N, seed=det_seed(seed0, "test_pairs", model_key))
    rec_idx = np.array([r_i for _, r_i in test_pairs], dtype=np.int64)
    don_idx = np.array([d_i for d_i, _ in test_pairs], dtype=np.int64)
    h_rec = cache[model_key][0][rec_idx].astype(np.float64)
    don_eids = np.array([row_to_eid[int(d_i)] for d_i in don_idx], dtype=np.int64)

    _, test_perm_strat_map, _ = _build_unique_entity_perm_maps(
        anchors, split="test", seed=det_seed(seed0, "causal_test_perm", model_key)
    )

    def _eval_vec(pv: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        summ, f_arr, _, _ = run_patched_swap_eval(
            model, tok, rows, tok_ids_list, subj_tok_idx_list, test_pairs,
            sym_layer, pv.astype(np.float32), batch_size=64, max_new_tokens=6,
        )
        bits = np.asarray(f_arr, dtype=np.int64)
        return {
            "donor_flip_rate": round(float(summ["donor_flip_rate"]), 6),
            "recipient_retain_rate": round(float(summ["recipient_retain_rate"]), 6),
            "collapse_rate": round(float(summ["collapse_rate"]), 6),
            "n_pairs": len(test_pairs),
        }, bits

    # Reference C_perm_strat at k=256 for paired McNemar
    R_strat = pairwise_orthogonal_procrustes(Z_tr["C_perm_strat"], Z_tr[model_key])
    mu_st, P_st, sc_st = pca_params["C_perm_strat"]
    perm_eids = np.array([test_perm_strat_map[int(e)] for e in don_eids], dtype=np.int64)
    z_st = ((s_rot_a[perm_eids].astype(np.float64) - mu_st) @ P_st) / sc_st
    pv_strat = apply_centered_subspace_patch(h_rec, mu_rec, U_rec_full, sigma_rec_256, z_st @ R_strat.T, alpha=locked_alpha)
    res_strat, bits_strat = _eval_vec(pv_strat)
    print(f"[Check A] C_perm_strat ref: flip={100*res_strat['donor_flip_rate']:.1f}%", flush=True)

    results: dict[str, Any] = {
        "model": model_key,
        "layer": sym_layer,
        "locked_alpha": locked_alpha,
        "n_pairs": len(test_pairs),
        "c_perm_strat_ref": res_strat,
        "by_symbolic": {},
    }

    for sk, raw_mat in (("S_RotatE", s_rot_a), ("S_Spec", s_spec_a)):
        mu_s, P_s_full, sc_s_256 = pca_params[sk]
        z_s_256 = ((raw_mat[don_eids].astype(np.float64) - mu_s) @ P_s_full) / sc_s_256
        sm = sheaf_modes[sk]
        sk_out: dict[str, Any] = {"n_participating_total": sm["n_participating"], "by_r": {}}

        for r in RANK_SWEEP:
            # 1) Sheaf-ordered prefix of r modes inside the 256D fiber
            sel_modes = sm["order"][:r]
            G_frames = extract_sheaf_stiefel_frames(sm["nodes"], sm["evecs"], 256, sel_modes)
            U_rec_bus = U_rec_full @ G_frames[model_key]  # (d, r) orthonormal columns
            z_bus = z_s_256 @ G_frames[sk]                # (N, r)
            # Match exact RMS scale inside the r-dim sheaf subspace on train
            z_rec_tr_bus = Z_tr[model_key] @ G_frames[model_key]
            z_sym_tr_bus = Z_tr[sk] @ G_frames[sk]
            rms_rec_r = max(float(np.sqrt(np.mean(np.sum(z_rec_tr_bus ** 2, axis=1)))), 1e-12)
            rms_sym_r = max(float(np.sqrt(np.mean(np.sum(z_sym_tr_bus ** 2, axis=1)))), 1e-12)
            z_bus_matched = z_bus * (rms_rec_r / rms_sym_r)
            pv_sheaf = apply_centered_subspace_patch(h_rec, mu_rec, U_rec_bus, sigma_rec_256, z_bus_matched, alpha=locked_alpha)
            res_sheaf, bits_sheaf = _eval_vec(pv_sheaf)

            # 2) PCA-ordered prefix of exact same size r (top-r PCA of sym & rec + O(r) Procrustes)
            z_rec_tr_raw_r = (Z_tr[model_key][:, :r]) * sigma_rec_256
            sigma_rec_r = max(float(np.sqrt(np.mean(np.sum(z_rec_tr_raw_r ** 2, axis=1)))), 1e-12)
            z_rec_tr_r = z_rec_tr_raw_r / sigma_rec_r
            z_sym_tr_raw_r = (Z_tr[sk][:, :r]) * sc_s_256
            sigma_sym_r = max(float(np.sqrt(np.mean(np.sum(z_sym_tr_raw_r ** 2, axis=1)))), 1e-12)
            z_sym_tr_r = z_sym_tr_raw_r / sigma_sym_r
            R_pca_r = pairwise_orthogonal_procrustes(z_sym_tr_r, z_rec_tr_r)
            z_sym_te_r = ((raw_mat[don_eids].astype(np.float64) - mu_s) @ P_s_full[:, :r]) / sigma_sym_r
            z_hat_pca_r = z_sym_te_r @ R_pca_r.T
            pv_pca = apply_centered_subspace_patch(h_rec, mu_rec, U_rec_full[:, :r], sigma_rec_r, z_hat_pca_r, alpha=locked_alpha)
            res_pca, bits_pca = _eval_vec(pv_pca)

            mc_sh_vs_pca = mcnemar_and_bootstrap(bits_sheaf, bits_pca, n_boot=1000, seed=det_seed(seed0, "sh_pca", sk, r))
            mc_sh_vs_st = mcnemar_and_bootstrap(bits_sheaf, bits_strat, n_boot=1000, seed=det_seed(seed0, "sh_st", sk, r))
            mc_pca_vs_st = mcnemar_and_bootstrap(bits_pca, bits_strat, n_boot=1000, seed=det_seed(seed0, "pca_st", sk, r))

            sk_out["by_r"][str(r)] = {
                "r": int(r),
                "sheaf_max_lambda": round(float(sm["evals"][sel_modes[-1]]), 6),
                "sheaf_ordered": res_sheaf,
                "pca_ordered": res_pca,
                "sheaf_minus_pca_pp": round(100.0 * (res_sheaf["donor_flip_rate"] - res_pca["donor_flip_rate"]), 3),
                "mcnemar_sheaf_vs_pca_p": mc_sh_vs_pca["mcnemar_p"],
                "mcnemar_sheaf_vs_strat_p": mc_sh_vs_st["mcnemar_p"],
                "mcnemar_pca_vs_strat_p": mc_pca_vs_st["mcnemar_p"],
            }
            print(
                f"[Check A {sk:8s} r={r:3d}] Sheaf={100*res_sheaf['donor_flip_rate']:5.1f}% "
                f"vs PCA={100*res_pca['donor_flip_rate']:5.1f}% "
                f"(delta={100*(res_sheaf['donor_flip_rate']-res_pca['donor_flip_rate']):+5.1f} pp, "
                f"p={mc_sh_vs_pca['mcnemar_p']:.3g})",
                flush=True,
            )
        results["by_symbolic"][sk] = sk_out

    del model
    gc.collect()
    torch.cuda.empty_cache()
    results["wall_seconds"] = round(time.time() - t0, 2)
    return results


def run_check_b_falcon_mamba(
    rows: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    row_to_eid: dict[int, int],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    s_rot_a: np.ndarray,
    s_spec_a: np.ndarray,
    s_rot_b: np.ndarray,
    seed0: int = 42,
) -> dict[str, Any]:
    """Check B: Zero-Text Symbolic KG -> Zero-Attention Pure SSM (Falcon-Mamba-7B L20,
    ssm_uncached=True) blind-test causal patching (n=500 matched pairs)."""
    t0 = time.time()
    model_key = "falcon-mamba-7b"
    donor_model = "llama31-8b"
    sym_layer = int(CORE_SYM_LAYERS[model_key])  # L20
    k_sel = 256

    models_pair = [model_key, donor_model]
    Z_tr, pca_params = _prep_train_aligned(
        anchors, cache, models_pair, s_rot_a, s_spec_a, s_rot_b, k_max=k_sel, seed0=seed0
    )
    R_to_rec = {
        src: pairwise_orthogonal_procrustes(Z_tr[src], Z_tr[model_key])
        for src in (donor_model, "S_RotatE", "S_Spec", "S_RotatE_no_cf_rel", "C_perm_strat")
    }
    mu_rec, U_rec, sigma_rec = pca_params[model_key]

    check_thermal_abort("pre-checkB-mamba", abort_temp_c=85.0)
    model_dir = MODELS_ROOT / model_key
    model, tok = load_pc06_model_and_tokenizer(model_key, str(model_dir))
    layers, layer_container_name = get_transformer_or_ssm_layers(model, 64, model_key)
    print(f"[Check B] Loaded {model_key} -> container={layer_container_name} (64 Mamba SSM layers, ssm_uncached=True)", flush=True)
    tok_ids_list, subj_tok_idx_list, valid_tok = tokenize_cf_rows(tok, rows)

    meta_rec = json.loads((MODEL_CACHE[model_key][0] / "meta.json").read_text(encoding="utf-8"))
    recalled_rec = np.asarray(meta_rec.get("recalled", meta_rec["valid_span"]), dtype=bool)

    def elig_split(sp: str) -> list[int]:
        return [
            i for i, r in enumerate(rows)
            if r["split"] == sp and i in row_to_eid
            and valid_tok[i] and bool(cache[model_key][1][i]) and bool(cache[donor_model][1][i]) and bool(recalled_rec[i])
        ]

    val_pairs = _build_matched_swap_pairs(rows, elig_split("val"), n_pairs=VAL_SWAP_PAIRS_N, seed=det_seed(seed0, "val_pairs", model_key))
    test_pairs = _build_matched_swap_pairs(rows, elig_split("test"), n_pairs=TEST_SWAP_PAIRS_N, seed=det_seed(seed0, "test_pairs", model_key))
    _, test_perm_strat_map, test_strat_audit = _build_unique_entity_perm_maps(
        anchors, split="test", seed=det_seed(seed0, "causal_test_perm", model_key)
    )

    def encode_sym(sk: str, eids: np.ndarray, raw_mat: np.ndarray) -> np.ndarray:
        mu_s, P_s, sc_s = pca_params[sk]
        return ((raw_mat[eids].astype(np.float64) - mu_s) @ P_s) / sc_s

    def make_pv(pairs: list[tuple[int, int]], arm: str, alpha: float) -> np.ndarray | None:
        rec_idx = np.array([r_i for _, r_i in pairs], dtype=np.int64)
        don_idx = np.array([d_i for d_i, _ in pairs], dtype=np.int64)
        h_rec = cache[model_key][0][rec_idx].astype(np.float64)
        don_eids = np.array([row_to_eid[int(d_i)] for d_i in don_idx], dtype=np.int64)

        if arm == "arm0_unpatched":
            return None
        if arm == "arm5_mean_ablation":
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, None, alpha=1.0).astype(np.float32)
        if arm == "arm1_neural_ceiling":
            mu_d, P_d, sc_d = pca_params[donor_model]
            h_don = cache[donor_model][0][don_idx].astype(np.float64)
            z_d = ((h_don - mu_d) @ P_d) / sc_d
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_d @ R_to_rec[donor_model].T, alpha=1.0).astype(np.float32)
        if arm == "arm2a_s_rotate_rigid":
            z_s = encode_sym("S_RotatE", don_eids, s_rot_a)
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_s @ R_to_rec["S_RotatE"].T, alpha=alpha).astype(np.float32)
        if arm == "arm2s_s_spec_rigid":
            z_s = encode_sym("S_Spec", don_eids, s_spec_a)
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_s @ R_to_rec["S_Spec"].T, alpha=alpha).astype(np.float32)
        if arm == "arm2c_s_rotate_no_cf_rel":
            z_s = encode_sym("S_RotatE_no_cf_rel", don_eids, s_rot_b)
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_s @ R_to_rec["S_RotatE_no_cf_rel"].T, alpha=alpha).astype(np.float32)
        if arm == "arm4b_c_perm_strat":
            perm_eids = np.array([test_perm_strat_map[int(e)] for e in don_eids], dtype=np.int64)
            z_s = encode_sym("C_perm_strat", perm_eids, s_rot_a)
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_s @ R_to_rec["C_perm_strat"].T, alpha=alpha).astype(np.float32)
        raise ValueError(arm)

    # Lock alpha strictly on VAL (n=150) using S_RotatE rigid
    best_alpha = 1.0
    best_val_flip = -1.0
    val_alpha_sweep = {}
    for a in ALPHA_GRID:
        pv_v = make_pv(val_pairs, "arm2a_s_rotate_rigid", alpha=float(a))
        vres, _ = run_patched_eval(
            model, tok, rows, tok_ids_list, subj_tok_idx_list, val_pairs,
            layers, sym_layer, pv_v, batch_size=32, max_new_tokens=6, ssm_uncached=True, max_samples=0,
        )
        vf = float(vres["flip_rate"])
        vc = float(vres["collapse_rate"])
        val_alpha_sweep[str(a)] = {"flip": round(vf, 6), "collapse": round(vc, 6)}
        if vc <= 0.05 and vf > best_val_flip:
            best_val_flip = vf
            best_alpha = float(a)
    print(f"[Check B] Falcon-Mamba locked_alpha={best_alpha} (val_sweep={val_alpha_sweep})", flush=True)

    arms_order = [
        "arm0_unpatched",
        "arm1_neural_ceiling",
        "arm2a_s_rotate_rigid",
        "arm2s_s_spec_rigid",
        "arm2c_s_rotate_no_cf_rel",
        "arm4b_c_perm_strat",
        "arm5_mean_ablation",
    ]
    arms_out: dict[str, Any] = {}
    bits_map: dict[str, np.ndarray] = {}
    for arm in arms_order:
        pv = make_pv(test_pairs, arm, alpha=best_alpha)
        res, hits = run_patched_eval(
            model, tok, rows, tok_ids_list, subj_tok_idx_list, test_pairs,
            layers, sym_layer if pv is not None else None, pv,
            batch_size=32, max_new_tokens=6, ssm_uncached=True, max_samples=12,
        )
        bits_map[arm] = np.asarray(hits, dtype=np.int64)
        arms_out[arm] = {
            "donor_flip_rate": round(float(res["flip_rate"]), 6),
            "recipient_retain_rate": round(float(res["retain_rate"]), 6),
            "collapse_rate": round(float(res["collapse_rate"]), 6),
            "n_pairs": len(test_pairs),
            "samples": res.get("samples", []),
        }
        print(
            f"[Check B falcon-mamba-7b] {arm:28s} flip={100*res['flip_rate']:5.1f}% "
            f"retain={100*res['retain_rate']:5.1f}% collapse={100*res['collapse_rate']:4.1f}%",
            flush=True,
        )

    d_cl = np.array([d_i for d_i, _ in test_pairs], dtype=np.int64)
    r_cl = np.array([r_i for _, r_i in test_pairs], dtype=np.int64)
    f4b = bits_map["arm4b_c_perm_strat"]
    f5 = bits_map["arm5_mean_ablation"]
    paired_stats: dict[str, Any] = {}
    for idx_a, aname in enumerate(("arm2a_s_rotate_rigid", "arm2s_s_spec_rigid", "arm2c_s_rotate_no_cf_rel")):
        fa = bits_map[aname]
        sd_b = 20261300 + idx_a * 17
        paired_stats[f"{aname}_vs_c_perm_strat"] = mcnemar_and_bootstrap(fa, f4b, n_boot=1000, seed=sd_b)
        paired_stats[f"{aname}_vs_mean_ablation"] = mcnemar_and_bootstrap(fa, f5, n_boot=1000, seed=sd_b + 1)
        paired_stats[f"{aname}_vs_c_perm_strat_two_way"] = two_way_cluster_bootstrap_diff(fa, f4b, d_cl, r_cl, n_boot=1000, seed=sd_b + 2)
        paired_stats[f"{aname}_vs_mean_ablation_two_way"] = two_way_cluster_bootstrap_diff(fa, f5, d_cl, r_cl, n_boot=1000, seed=sd_b + 3)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_key,
        "architecture": "Pure State-Space Model (64 Mamba layers, ZERO self-attention)",
        "layer": sym_layer,
        "donor_ceiling_model": donor_model,
        "ssm_uncached": True,
        "k": k_sel,
        "locked_alpha": best_alpha,
        "val_alpha_sweep": val_alpha_sweep,
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "test_c_perm_strat_audit": test_strat_audit,
        "arms": arms_out,
        "paired_stats": paired_stats,
        "wall_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    rows = load_cf_rows(DATASET_PATH)
    anchors = json.loads((OUT_DIR / "anchors.json").read_text(encoding="utf-8"))["anchors"]
    row_to_eid = {int(a["row_idx"]): int(a["entity_int_id"]) for a in anchors}
    emb_dir = OUT_DIR / "embeddings"
    s_rot_a = np.load(emb_dir / "s_rotate_regime_a_seed42.npy")
    s_spec_a = np.load(emb_dir / "s_spec_regime_a.npy")
    s_rot_b = np.load(emb_dir / "s_rotate_regime_b_seed42.npy")

    need_models = list(CORE_NEURAL_MODELS) + ["falcon-mamba-7b"]
    cache = {m: _load_cached_neural_layer(m) for m in need_models}

    check_a_ckpt = OUT_DIR / "pc17b_check_a.json"
    if check_a_ckpt.exists():
        print(f"[PC-17b] Resuming cached Check A from {check_a_ckpt}", flush=True)
        check_a = json.loads(check_a_ckpt.read_text(encoding="utf-8"))
    else:
        print("[PC-17b] === Running Check A: Sheaf vs PCA rank curve on Llama-3.1-8B L7 ===", flush=True)
        check_a = run_check_a_rank_curve(rows, anchors, row_to_eid, cache, s_rot_a, s_spec_a, s_rot_b)
        atomic_write_json(check_a_ckpt, check_a)
        time.sleep(15.0)

    print("[PC-17b] === Running Check B: Zero-Text Symbolic KG -> Falcon-Mamba-7B L20 (Pure SSM) ===", flush=True)
    check_b = run_check_b_falcon_mamba(rows, anchors, row_to_eid, cache, s_rot_a, s_spec_a, s_rot_b)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "PC-17b Addendum",
        "wall_seconds": round(time.time() - t0, 2),
        "check_a_sheaf_vs_pca_rank_curve": check_a,
        "check_b_falcon_mamba_ssm": check_b,
    }
    atomic_write_json(REPORT_PATH, report)
    print(f"[PC-17b] COMPLETE in {report['wall_seconds']}s -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
