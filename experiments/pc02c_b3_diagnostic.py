#!/usr/bin/env python3
"""Track 2C B3 Diagnostic & Apples-to-Apples Kinship Verification.

Runs on cached activations (activations/ and activations_2c/) with a SINGLE load of Llama-3.1-8B base:
  1. Verifies exact subj_tok_idx / valid_span / norm / outlier parity for R1-Distill & Instruct vs Llama-3.1-8B.
  2. Computes raw L7 activation cosine mean(cos(x_a, x_b)) AND top-256 signal-subspace tr(R_256)/256 vs full tr(R)/4096.
  3. Evaluates same-depth L7 -> L7 Identity, Rigid, k=256, and Val-Tuned Ridge Affine on BOTH R1-Distill and Instruct
     (decoupling weight warping from the L17 -> L7 10-layer depth gap).
  4. Evaluates ALL 5 donors (Instruct, Llama-3.2-3B, Mistral-7B, R1-Distill, Qwen2.5-7B) on the EXACT SAME
     common shared held-out test intersection (identical pairs across all 5 rungs!) for apples-to-apples comparison.
  5. Exports slimmed meta summaries for all 6 models for local provenance mirroring (Review L1).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pc01b_canonical_core import build_deranged_donors, run_patched_eval_with_hits
from platos_core.platos_key_math import (
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    mcnemar_and_bootstrap,
    random_orthogonal_map,
)
from wf24_platos_key_phase1 import build_swap_pairs, find_subject_final_token


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cf-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--p1-act", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--p2c-act", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_2c"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02c_b3_diagnostic.json"))
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    rows = [json.loads(ln) for ln in Path(args.cf_dataset).read_text().splitlines()]
    p1_root = Path(args.p1_act)
    p2c_root = Path(args.p2c_act)

    all_models = {
        "llama31-8b": p1_root / "llama31-8b",
        "mistral-7b-v03": p1_root / "mistral-7b-v03",
        "qwen25-7b": p1_root / "qwen25-7b",
        "llama31-8b-instruct": p2c_root / "llama31-8b-instruct",
        "r1-distill-llama-8b": p2c_root / "r1-distill-llama-8b",
        "llama32-3b": p2c_root / "llama32-3b",
    }
    metas = {m: json.loads((d / "meta.json").read_text()) for m, d in all_models.items()}

    # 1) Slimmed meta summaries (for L1 provenance) + Tokenizer/subj_tok_idx/norm forensic check vs llama31-8b
    meta_summaries = {}
    parity_checks = {}
    meta_base = metas["llama31-8b"]
    xb_L7 = torch.load(all_models["llama31-8b"] / "layer_7.pt", map_location="cpu").numpy()

    for m, d in all_models.items():
        mt = metas[m]
        meta_summaries[m] = {
            k: mt[k] for k in ("model", "hf_id", "d_model", "num_layers", "extracted_layers",
                               "num_rows", "num_valid_spans", "num_recalled", "recall_rate_valid",
                               "recalled_by_split", "valid_by_split", "peak_vram_mib", "wall_seconds")
            if k in mt
        }
        if m in ("llama31-8b-instruct", "r1-distill-llama-8b", "llama32-3b"):
            both_v = [i for i in range(len(rows)) if meta_base["valid_span"][i] and mt["valid_span"][i]]
            same_idx = sum(1 for i in both_v if meta_base["subj_tok_idx"][i] == mt["subj_tok_idx"][i])
            diff_idx = [
                (i, meta_base["subj_tok_idx"][i], mt["subj_tok_idx"][i], rows[i]["prompt"][:60])
                for i in both_v if meta_base["subj_tok_idx"][i] != mt["subj_tok_idx"][i]
            ]
            # Check L7/L6 norms & outlier drops on all_train
            L_chk = 7 if mt["d_model"] == 4096 else 6
            xa_chk = torch.load(d / f"layer_{L_chk}.pt", map_location="cpu").numpy()
            tr_v = [i for i in both_v if rows[i]["split"] == "train"]
            na = np.linalg.norm(xa_chk[tr_v].astype(np.float64), axis=1)
            nb = np.linalg.norm(xb_L7[tr_v].astype(np.float64), axis=1)
            mask = filter_norm_outliers(xa_chk[tr_v], xb_L7[tr_v], max_med_ratio=5.0)
            entry = {
                "both_valid_spans": len(both_v),
                "subj_tok_idx_exact_match_count": same_idx,
                "subj_tok_idx_exact_match_rate": round(same_idx / max(len(both_v), 1), 6),
                "subj_tok_idx_mismatch_samples": diff_idx[:5],
                "layer_checked": L_chk,
                "train_n": len(tr_v),
                "train_outliers_dropped": int((~mask).sum()),
                "norm_a_median": round(float(np.median(na)), 3),
                "norm_a_max": round(float(np.max(na)), 3),
                "norm_b_median": round(float(np.median(nb)), 3),
                "norm_b_max": round(float(np.max(nb)), 3),
            }
            if mt["d_model"] == 4096:
                # Raw L7 cosine between activations (same token position, no rotation!)
                xa_c = xa_chk[tr_v][mask].astype(np.float64)
                xb_c = xb_L7[tr_v][mask].astype(np.float64)
                raw_cos = np.sum(xa_c * xb_c, axis=1) / np.maximum(np.linalg.norm(xa_c, axis=1) * np.linalg.norm(xb_c, axis=1), 1e-12)
                # Centered cosine (subtracting global mean shift!)
                ca = xa_c - xa_c.mean(0)
                cb = xb_c - xb_c.mean(0)
                cen_cos = np.sum(ca * cb, axis=1) / np.maximum(np.linalg.norm(ca, axis=1) * np.linalg.norm(cb, axis=1), 1e-12)
                # Subspace-restricted drift in top-256 PCA of Llama-3.1-8B L7!
                _, _, vt_b = np.linalg.svd(cb[:min(len(cb), 4000)], full_matrices=False)
                P256 = vt_b[:256].T  # (4096, 256)
                za256 = ca @ P256
                zb256 = cb @ P256
                pm_256 = fit_procrustes(za256, zb256, use_gpu=False)
                pm_full = fit_procrustes(xa_c, xb_c, use_gpu=True)
                # Diagonal of P256^T R_full P256 (rotation inside Llama's top-256 factual subspace)
                R_in_256 = P256.T @ pm_full.R @ P256
                entry.update({
                    "raw_L7_cosine_mean": round(float(np.mean(raw_cos)), 5),
                    "raw_L7_cosine_median": round(float(np.median(raw_cos)), 5),
                    "centered_L7_cosine_mean": round(float(np.mean(cen_cos)), 5),
                    "centered_L7_cosine_median": round(float(np.median(cen_cos)), 5),
                    "full_4096_tr_R_over_d": round(float(np.trace(pm_full.R) / 4096.0), 5),
                    "subspace_256_tr_R_over_256_direct": round(float(np.trace(pm_256.R) / 256.0), 5),
                    "subspace_256_tr_PRfullP_over_256": round(float(np.trace(R_in_256) / 256.0), 5),
                    "var_captured_a_in_base_top256": round(float(np.sum(za256 ** 2) / max(np.sum(ca ** 2), 1e-12)), 4),
                    "var_captured_b_in_base_top256": round(float(np.sum(zb256 ** 2) / max(np.sum(cb ** 2), 1e-12)), 4),
                })
            parity_checks[m] = entry
            print(f"[B3 PARITY {m}] {json.dumps({k: v for k, v in entry.items() if k != 'subj_tok_idx_mismatch_samples'})}", flush=True)

    # 2) Load Llama-3.1-8B base ONCE for same-depth L7->L7 and common-intersection evaluation!
    mdir = Path(args.models_root) / "llama31-8b"
    tok_b = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
    if tok_b.pad_token_id is None:
        tok_b.pad_token = tok_b.eos_token
    tok_b.padding_side = "left"
    tok_ids_b, subj_idx_b = [], []
    for r in rows:
        ids, s_idx, _ = find_subject_final_token(tok_b, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids_b.append(ids)
        subj_idx_b.append(s_idx)

    torch.cuda.reset_peak_memory_stats()
    model_b = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model_b.eval()

    # Helper to evaluate (donor, layer_a) -> llama31-8b L7 on given (val_pairs, test_pairs)
    def eval_donor_on_pairs(donor: str, la: int, val_pairs, test_pairs, include_identity: bool = False):
        xa_full = torch.load(all_models[donor] / f"layer_{la}.pt", map_location="cpu").numpy()
        all_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and metas[donor]["valid_span"][i] and meta_base["valid_span"][i]]
        xa_tr = xa_full[all_tr]
        xb_tr = xb_L7[all_tr]
        m_ok = filter_norm_outliers(xa_tr, xb_tr, max_med_ratio=5.0)
        pm_all = fit_procrustes(xa_tr[m_ok], xb_tr[m_ok], use_gpu=True)
        pm_256 = fit_pca_procrustes(xa_tr[m_ok], xb_tr[m_ok], [256], use_gpu=True)[256]

        lambdas = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
        aff_maps = fit_ridge_affine_sweep(xa_tr[m_ok], xb_tr[m_ok], lambdas, use_gpu=True)
        d_val = [d_i for d_i, _ in val_pairs]
        d_te = [d_i for d_i, _ in test_pairs]
        best_lam, best_ms, best_av = 1000.0, False, -1.0
        for lam in lambdas:
            for ms in (False, True):
                rv, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, val_pairs, 7, aff_maps[lam].transform(xa_full[d_val], match_spread=ms))
                if rv["donor_flip_rate"] > best_av:
                    best_lam, best_ms, best_av = lam, ms, rv["donor_flip_rate"]

        r_self, h_self = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, xb_L7[d_te])
        r_rig, h_rig = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, pm_all.transform(xa_full[d_te]))
        r_256, h_256 = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, pm_256.transform(xa_full[d_te]))
        r_aff, h_aff = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, aff_maps[best_lam].transform(xa_full[d_te], match_spread=best_ms))
        rmap = random_orthogonal_map(pm_all, seed=args.seed + 700)
        r_haar, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, rmap.transform(xa_full[d_te]))
        shuf_d = build_deranged_donors(rows, test_pairs, seed=args.seed + 800)
        r_shuf, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, pm_all.transform(xa_full[shuf_d]))

        r_id = None
        h_id = None
        if include_identity:
            r_id, h_id = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, 7, xa_full[d_te])

        return {
            "donor": donor,
            "layer_a": la,
            "n_test": len(test_pairs),
            "self_swap": r_self["donor_flip_rate"],
            "identity": r_id["donor_flip_rate"] if r_id else None,
            "rigid_all": r_rig["donor_flip_rate"],
            "k256": r_256["donor_flip_rate"],
            "affine": r_aff["donor_flip_rate"],
            "affine_lam": best_lam,
            "affine_ms": best_ms,
            "haar": r_haar["donor_flip_rate"],
            "shuf": r_shuf["donor_flip_rate"],
            "rigid_vs_self": round(r_rig["donor_flip_rate"] / max(r_self["donor_flip_rate"], 1e-9), 4),
            "affine_vs_self": round(r_aff["donor_flip_rate"] / max(r_self["donor_flip_rate"], 1e-9), 4),
            "identity_vs_self": round(r_id["donor_flip_rate"] / max(r_self["donor_flip_rate"], 1e-9), 4) if r_id else None,
            "affine_minus_rigid_pp": round(100.0 * (r_aff["donor_flip_rate"] - r_rig["donor_flip_rate"]), 2),
            "stats_aff_vs_rigid": mcnemar_and_bootstrap(h_aff, h_rig),
            "stats_rig_vs_id": mcnemar_and_bootstrap(h_rig, h_id) if h_id is not None else None,
            "_h_rig": h_rig,
            "_h_aff": h_aff,
        }

    # 3) Same-depth L7 -> L7 evaluation on Instruct and R1-Distill (their own test splits!)
    same_depth_results = {}
    for donor in ("llama31-8b-instruct", "r1-distill-llama-8b"):
        sh_va = [i for i, r in enumerate(rows) if r["split"] == "val" and metas[donor]["valid_span"][i] and meta_base["valid_span"][i] and metas[donor]["recalled"][i] and meta_base["recalled"][i]]
        sh_te = [i for i, r in enumerate(rows) if r["split"] == "test" and metas[donor]["valid_span"][i] and meta_base["valid_span"][i] and metas[donor]["recalled"][i] and meta_base["recalled"][i]]
        vp = build_swap_pairs(rows, sh_va, max_pairs=150, seed=args.seed + 1)
        tp = build_swap_pairs(rows, sh_te, max_pairs=500, seed=args.seed + 2)
        res = eval_donor_on_pairs(donor, 7, vp, tp, include_identity=True)
        res_clean = {k: v for k, v in res.items() if not k.startswith("_")}
        same_depth_results[donor] = res_clean
        print(
            f"[B3 SAME-DEPTH {donor} L7->L7] n={res['n_test']} Self={100*res['self_swap']:.1f}% | "
            f"Id={100*res['identity']:.1f}% ({100*res['identity_vs_self']:.1f}%/s) | "
            f"Rigid={100*res['rigid_all']:.1f}% ({100*res['rigid_vs_self']:.1f}%/s) | "
            f"k256={100*res['k256']:.1f}% | Affine={100*res['affine']:.1f}% ({res['affine_minus_rigid_pp']:+.2f}pp, p={res['stats_aff_vs_rigid']['mcnemar_p']:.4g})",
            flush=True,
        )

    # 4) Common 6-way shared held-out test intersection across ALL 5 donors + Llama-3.1-8B!
    donors_5 = ["llama31-8b-instruct", "llama32-3b", "mistral-7b-v03", "r1-distill-llama-8b", "qwen25-7b"]
    # Also evaluate common 5-way intersection (excluding R1) AND common 6-way intersection (including R1)
    comm6_va = [i for i, r in enumerate(rows) if r["split"] == "val" and all(metas[m]["valid_span"][i] and metas[m]["recalled"][i] for m in all_models)]
    comm6_te = [i for i, r in enumerate(rows) if r["split"] == "test" and all(metas[m]["valid_span"][i] and metas[m]["recalled"][i] for m in all_models)]
    comm6_vp = build_swap_pairs(rows, comm6_va, max_pairs=150, seed=args.seed + 30)
    comm6_tp = build_swap_pairs(rows, comm6_te, max_pairs=500, seed=args.seed + 31)
    print(f"[B3 COMMON-6 INTERSECTION] val_idx={len(comm6_va)} ({len(comm6_vp)} pairs), test_idx={len(comm6_te)} ({len(comm6_tp)} pairs)", flush=True)

    # Optimal layers for each donor -> Llama L7 (plus same-depth L7 for Instruct & R1-Distill!)
    common_configs = [
        ("llama31-8b-instruct_L7", "llama31-8b-instruct", 7, True),
        ("llama32-3b_L6", "llama32-3b", 6, False),
        ("mistral-7b-v03_L9", "mistral-7b-v03", 9, False),
        ("r1-distill-llama-8b_L7", "r1-distill-llama-8b", 7, True),
        ("r1-distill-llama-8b_L17", "r1-distill-llama-8b", 17, False),
        ("qwen25-7b_L12", "qwen25-7b", 12, False),
    ]
    common_results = {}
    hits_rig_map = {}
    for label, donor, la, inc_id in common_configs:
        res = eval_donor_on_pairs(donor, la, comm6_vp, comm6_tp, include_identity=inc_id)
        hits_rig_map[label] = res["_h_rig"]
        common_results[label] = {k: v for k, v in res.items() if not k.startswith("_")}
        id_s = f"Id={100*res['identity']:.1f}% ({100*res['identity_vs_self']:.1f}%/s) | " if inc_id else ""
        print(
            f"[B3 COMM-6 {label:24s}] n={res['n_test']} Self={100*res['self_swap']:.1f}% | {id_s}"
            f"Rigid={100*res['rigid_all']:.1f}% ({100*res['rigid_vs_self']:.1f}%/s) | "
            f"Affine={100*res['affine']:.1f}% ({res['affine_minus_rigid_pp']:+.2f}pp, p={res['stats_aff_vs_rigid']['mcnemar_p']:.4g})",
            flush=True,
        )

    # Cross-rung paired McNemar tests on IDENTICAL test items!
    cross_rung_mcnemar = {
        "llama32_3b_vs_mistral": mcnemar_and_bootstrap(hits_rig_map["llama32-3b_L6"], hits_rig_map["mistral-7b-v03_L9"]),
        "llama32_3b_vs_r1_L7": mcnemar_and_bootstrap(hits_rig_map["llama32-3b_L6"], hits_rig_map["r1-distill-llama-8b_L7"]),
        "mistral_vs_r1_L7": mcnemar_and_bootstrap(hits_rig_map["mistral-7b-v03_L9"], hits_rig_map["r1-distill-llama-8b_L7"]),
        "instruct_L7_vs_r1_L7": mcnemar_and_bootstrap(hits_rig_map["llama31-8b-instruct_L7"], hits_rig_map["r1-distill-llama-8b_L7"]),
        "r1_L7_vs_r1_L17": mcnemar_and_bootstrap(hits_rig_map["r1-distill-llama-8b_L7"], hits_rig_map["r1-distill-llama-8b_L17"]),
    }

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    out = {
        "experiment": "Track 2C B3 Diagnostic & Common-Intersection Verification",
        "date": "2026-12-05",
        "meta_summaries": meta_summaries,
        "parity_and_subspace_drift": parity_checks,
        "same_depth_L7_to_L7": same_depth_results,
        "common_6way_intersection": {
            "n_val_idx": len(comm6_va),
            "n_test_idx": len(comm6_te),
            "n_test_pairs": len(comm6_tp),
            "results": common_results,
            "cross_rung_mcnemar": cross_rung_mcnemar,
        },
        "peak_vram_gib": peak_gib,
        "wall_seconds": round(time.time() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[B3 DIAG] COMPLETE in {out['wall_seconds']}s | peak_vram={peak_gib} GiB | saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
