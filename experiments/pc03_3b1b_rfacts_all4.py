#!/usr/bin/env python3
"""Targeted post-hoc follow-up (~17 min) for Track 3B-1b': evaluate zero-shot Phase 1 CounterFact R_facts
(full + k=256, raw & task-re-centred, plus 5-seed full-rank Haar & validated shuffled-donor)
across ALL 4 cross-family pairs at P1_OVERLAP_LAYERS (fixing the odd/even self_curve_val lookup
that skipped Llama/Mistral recipients in the main 3B-1 v2 run; donor digits 1..9, C=9 clusters).
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import gc
import json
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

from pc03_python_state import (
    MODELS,
    NUM_LAYERS,
    P1_OVERLAP_LAYERS,
    PAIRS,
    build_datasets_v2,
    build_swap_pairs_v2,
    build_validated_shuf_donors,
    det_seed,
    extract_subtask,
    get_digit_token_ids,
    get_provenance,
    run_patch_eval_v2,
)
from platos_core.platos_key_math import (
    cluster_bootstrap_diff,
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    holm_bonferroni,
    random_orthogonal_map,
    random_pca_span_map,
    recenter_pca_procrustes_map,
    recenter_procrustes_map,
)


def main() -> None:
    t0 = time.time()
    data_root = Path(os.environ.get("PLATOS_DATA_ROOT", "."))
    models_root = str(data_root / "models")
    p1_act_root = data_root / "activations"
    p1_ds_path = data_root / "datasets/counterfact_prepared.jsonl"
    out_path = data_root / "reports/pc03_procedural_v2/pc03_3b1b_rfacts_all4.json"
    seed = 20261205
    haar_seeds = 5

    _, rows_b, _, _ = build_datasets_v2(seed)
    p1_rows = [json.loads(ln) for ln in p1_ds_path.read_text().splitlines()]
    p1_metas = {m: json.loads((p1_act_root / m / "meta.json").read_text()) for m in MODELS}
    p1_acts = {
        m: {L: torch.load(p1_act_root / m / f"layer_{L}.pt", map_location="cpu").numpy() for L in P1_OVERLAP_LAYERS[m]}
        for m in MODELS
    }

    # Extract 3B-1b' activations strictly at P1_OVERLAP_LAYERS for all 3 models
    ext_b_all = {}
    dtoks_all = {}
    peak_vram = 0.0
    for m in MODELS:
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(models_root) / m
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        dtoks = get_digit_token_ids(tok)
        dtoks_all[m] = dtoks
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()
        ext_b_all[m] = extract_subtask(model, tok, dtoks, rows_b, P1_OVERLAP_LAYERS[m], "3b1b")
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    results = {}
    for recip in sorted({b for _, b in PAIRS}):
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(models_root) / recip
        tok_b = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok_b.pad_token_id is None:
            tok_b.pad_token = tok_b.eos_token
        tok_b.padding_side = "left"
        dtoks_b = dtoks_all[recip]
        model_b = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model_b.eval()
        ext_b = ext_b_all[recip]

        # Check within-model self-swap at each P1 overlap layer on val
        va_b = [i for i, r in enumerate(rows_b) if r["pool"] == "val" and ext_b["recalled"][i]]
        vp_self = build_swap_pairs_v2(rows_b, va_b, va_b, "3b1b", max_pairs=100, seed=det_seed(seed, "p1s", recip))
        self_p1_val = {}
        for L in P1_OVERLAP_LAYERS[recip]:
            rv, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], vp_self, L, ext_b["acts"][L][[d for d, _, _ in vp_self]], check_collapse_gen=False)
            self_p1_val[L] = round(rv["flip_rate"], 4)
        print(f"[3B-1b' P1-SELF {recip:15s}] {self_p1_val}", flush=True)

        for donor, b_name in PAIRS:
            if b_name != recip:
                continue
            pkey = f"{donor}_to_{recip}"
            ext_a = ext_b_all[donor]
            tr_all = [i for i, r in enumerate(rows_b) if r["pool"] == "train" and ext_a["recalled"][i] and ext_b["recalled"][i]]
            va_all = [i for i, r in enumerate(rows_b) if r["pool"] == "val" and ext_a["recalled"][i] and ext_b["recalled"][i]]
            te_all = [i for i, r in enumerate(rows_b) if r["pool"] == "test" and ext_a["recalled"][i] and ext_b["recalled"][i]]
            vp_all = build_swap_pairs_v2(rows_b, va_all, va_all, "3b1b", max_pairs=100, seed=det_seed(seed, "p1v", pkey))
            tp_all = build_swap_pairs_v2(rows_b, te_all, te_all, "3b1b", max_pairs=180, seed=det_seed(seed, "p1t", pkey))

            p1_tr = [
                i for i, r in enumerate(p1_rows)
                if r["split"] == "train" and p1_metas[donor]["valid_span"][i] and p1_metas[recip]["valid_span"][i]
                and p1_metas[donor]["recalled"][i] and p1_metas[recip]["recalled"][i]
            ]

            # Select best (fla, flb) on val among P1 overlap layers with self >= 0.30
            best_fla, best_flb, best_vr = P1_OVERLAP_LAYERS[donor][0], P1_OVERLAP_LAYERS[recip][0], -1.0
            best_raw, best_rc, best_k256_rc = None, None, None
            for flb in P1_OVERLAP_LAYERS[recip]:
                if self_p1_val[flb] < 0.30:
                    continue
                for fla in P1_OVERLAP_LAYERS[donor]:
                    if abs(fla / float(NUM_LAYERS[donor]) - flb / float(NUM_LAYERS[recip])) > 0.25:
                        continue
                    xa = p1_acts[donor][fla][p1_tr].astype(np.float64)
                    xb = p1_acts[recip][flb][p1_tr].astype(np.float64)
                    mo = filter_norm_outliers(xa, xb, max_med_ratio=5.0)
                    pm_raw = fit_procrustes(xa[mo], xb[mo])
                    pm_rc = recenter_procrustes_map(pm_raw, ext_a["acts"][fla][tr_all], ext_b["acts"][flb][tr_all])
                    rv, _, _ = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"],
                        vp_all, flb, pm_rc.transform(ext_a["acts"][fla][[d for d, _, _ in vp_all]]),
                        check_collapse_gen=False,
                    )
                    if rv["flip_rate"] > best_vr:
                        best_vr, best_fla, best_flb, best_raw, best_rc = rv["flip_rate"], fla, flb, pm_raw, pm_rc
                        pm_k256 = fit_pca_procrustes(xa[mo], xb[mo], [256])[256]
                        best_k256_rc = recenter_pca_procrustes_map(pm_k256, ext_a["acts"][fla][tr_all], ext_b["acts"][flb][tr_all])

            d_t = [d for d, _, _ in tp_all]
            cl_a = [rows_b[d]["a"] for d, _, _ in tp_all]
            r_self, h_self, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, ext_b["acts"][best_flb][d_t], check_collapse_gen=False)
            r_raw, h_raw, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_raw.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=True)
            r_rc, h_rc, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_rc.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=True)
            r_k256, h_k256, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_k256_rc.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=True)

            # Full-rank 5-seed Haar null (note: R_facts is fitted on ~2.1k-2.9k jointly recalled CF rows,
            # so full-rank Haar is wider than R_facts's ~2.1k-2.9k span; k=256 uses exact rank-matched Haar5)
            h_haar_full, h_haar_k256 = [], []
            for hs in range(haar_seeds):
                rm = random_orthogonal_map(best_rc, seed=det_seed(seed, "hf", pkey, hs))
                _, hh, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, rm.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=False)
                h_haar_full.append(hh)
                rmk = random_pca_span_map(best_k256_rc, seed=det_seed(seed, "hk", pkey, hs))
                _, hhk, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, rmk.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=False)
                h_haar_k256.append(hhk)

            shuf_d = build_validated_shuf_donors(rows_b, tp_all, te_all, "3b1b", seed=det_seed(seed, "shuf", pkey))
            r_shuf, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rows_b, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_rc.transform(ext_a["acts"][best_fla][shuf_d]), check_collapse_gen=False)

            st_rc = cluster_bootstrap_diff(h_rc, np.mean(h_haar_full, axis=0), cl_a, seed=det_seed(seed, "cb_rc", pkey))
            st_k256 = cluster_bootstrap_diff(h_k256, np.mean(h_haar_k256, axis=0), cl_a, seed=det_seed(seed, "cb_k", pkey))

            results[pkey] = {
                "best_fla": best_fla, "best_flb": best_flb, "test_n": len(tp_all),
                "self_at_flb": round(r_self["flip_rate"], 4),
                "raw_full": round(r_raw["flip_rate"], 4),
                "raw_collapse": round(r_raw["collapse_rate"], 4),
                "rc_full": round(r_rc["flip_rate"], 4),
                "rc_collapse": round(r_rc["collapse_rate"], 4),
                "rc_k256": round(r_k256["flip_rate"], 4),
                "rc_k256_collapse": round(r_k256["collapse_rate"], 4),
                "haar5_full": round(float(np.mean(h_haar_full)), 4),
                "haar5_k256": round(float(np.mean(h_haar_k256)), 4),
                "shuf_validated": round(r_shuf["flip_rate"], 4),
                "cluster_stats_rc_vs_haar5": st_rc,
                "cluster_stats_k256_vs_haar5": st_k256,
                "samples_rc": r_rc["samples"],
            }
            print(
                f"[3B-1b' R_facts {pkey:28s}] L{best_fla}->L{best_flb} (n={len(tp_all)}) | "
                f"Self={100*r_self['flip_rate']:.1f}% | RF_rc={100*r_rc['flip_rate']:.1f}% (raw={100*r_raw['flip_rate']:.1f}%) | "
                f"RF_k256={100*r_k256['flip_rate']:.1f}% (H5k={100*np.mean(h_haar_k256):.1f}%) | "
                f"Haar5={100*np.mean(h_haar_full):.1f}% | Shuf={100*r_shuf['flip_rate']:.1f}% | Col={100*r_rc['collapse_rate']:.1f}%",
                flush=True,
            )

        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model_b
        gc.collect()
        torch.cuda.empty_cache()

    p_raw = {pk: results[pk]["cluster_stats_rc_vs_haar5"]["p_perm_one_sided_gt0"] for pk in results}
    p_holm = holm_bonferroni(p_raw)
    rep = {
        "schema_version": "pc03_3b1b_rfacts_all4_v1",
        "seed": seed,
        "peak_vram_gib": round(peak_vram, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": get_provenance(models_root, script_path=__file__),
        "holm_p_rc_vs_haar5": p_holm,
        "pairs": results,
    }
    out_path.write_text(json.dumps(rep, indent=2))
    print(f"[3B-1b' R_facts ALL4] DONE in {time.time()-t0:.1f}s | holm_p={p_holm} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
