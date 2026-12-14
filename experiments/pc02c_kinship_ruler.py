#!/usr/bin/env python3
"""Track 2C: Jo's Kinship & Distillation Calibration Ruler.

Anchors a 4-rung kinship ladder to Llama-3.1-8B (base, d=4096) on the EXACT same
Phase 1 CounterFact entity-disjoint split AND Track 2B behavioral steering datasets:
  Rung 0: Self-Swap Ceiling (Llama-3.1-8B -> Llama-3.1-8B)
  Rung 1: Weight-derived Instruct SFT/RLHF (Llama-3.1-8B-Instruct <-> Llama-3.1-8B, d=4096)
  Rung 2: Weight-derived Reasoning Distillation (DeepSeek-R1-Distill-Llama-8B <-> Llama-3.1-8B, d=4096)
  Rung 3: Pruned + Logit-Distilled Student (Llama-3.2-3B <-> Llama-3.1-8B, d=3072 <-> d=4096)
  Rung 4: Unrelated Cross-Family (Mistral-7B-v0.3 & Qwen2.5-7B -> Llama-3.1-8B, from Phase 1/2A)

Subcommands:
  extract-kinship : Extract CounterFact FP16 activations + Track 2B behavioral train/val/test
                    activations & self-steering for ONE kinship model (single-model VRAM <= 16 GiB).
  eval-kinship    : Evaluate ALL kinship models -> Llama-3.1-8B base (single load of Llama-3.1-8B!)
                    measuring:
                      - Zero-rotation identity transfer (R=I, for d=4096 derivatives)
                      - Rigid Procrustes (full-rank & k=256)
                      - Val-tuned Ridge Affine (W_affine) -> exact non-rigid delta (Affine - Rigid)
                      - Haar-random & target-disjoint deranged shuffled-donor controls
                      - Behavioral steering transfer (R_facts zero-shot, R_behav, W_affine, R=I)
                      - Exact paired McNemar p-values + bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import Counter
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
from pc02_behavioral_steering import (
    eval_steered_axis,
    extract_last_token_acts,
)
from platos_core.platos_key_math import (
    ProcrustesMap,
    compute_mknn,
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    mcnemar_and_bootstrap,
    random_orthogonal_map,
)
from wf24_platos_key_phase1 import (
    build_swap_pairs,
    find_subject_final_token,
    greedy_generate_from_prefill,
    matches_target,
)

KINSHIP_SPECS = {
    "llama31-8b-instruct": {
        "hf_id": "NousResearch/Meta-Llama-3.1-8B-Instruct@d10aef7999a2",
        "num_layers": 32,
        "hidden_size": 4096,
        "layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "behav_layers": [7, 9, 11, 13, 15, 17],
        "rung": "Rung 1: Base <-> Instruct (same weights + SFT/RLHF)",
    },
    "r1-distill-llama-8b": {
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa41979",
        "num_layers": 32,
        "hidden_size": 4096,
        "layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "behav_layers": [7, 9, 11, 13, 15, 17],
        "rung": "Rung 2: Base <-> R1-Distill (same weights + 800k reasoning SFT)",
    },
    "llama32-3b": {
        "hf_id": "unsloth/Llama-3.2-3B@d4446454d87d",
        "num_layers": 28,
        "hidden_size": 3072,
        "layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],
        "behav_layers": [6, 8, 10, 12, 14, 16],
        "rung": "Rung 3: Teacher 8B <-> Pruned/Logit-Distilled 3B (d=3072)",
    },
}


def cmd_extract_kinship(args: argparse.Namespace) -> None:
    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    mname = args.model
    spec = KINSHIP_SPECS[mname]
    out_dir = Path(args.out_root) / mname
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(ln) for ln in Path(args.cf_dataset).read_text().splitlines()]
    behav_ds = json.loads(Path(args.behav_dataset).read_text())

    mdir = Path(args.model_dir)
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    d_model = model.config.hidden_size
    assert d_model == spec["hidden_size"]

    # 1) CounterFact extraction (exact same procedure as Phase 1)
    tok_ids_list, subj_tok_idx_list, valid_list = [], [], []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids_list.append(ids)
        subj_tok_idx_list.append(s_idx)
        valid_list.append(ok)
    valid_indices = [i for i, ok in enumerate(valid_list) if ok]
    valid_indices.sort(key=lambda i: len(tok_ids_list[i]))

    target_layers = spec["layers"]
    acts = {L: torch.zeros((len(rows), d_model), dtype=torch.float16) for L in target_layers}
    recalled_flags = [False] * len(rows)

    hook_state = {"cols": None, "indices": None, "fired": set()}
    handles = []
    for L in target_layers:
        def make_hook(layer_idx: int):
            def fn(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                if h.shape[1] <= 1:
                    return
                b_idx = torch.arange(h.shape[0], device=h.device)
                vecs = h[b_idx, hook_state["cols"], :].detach().to(dtype=torch.float16).cpu()
                acts[layer_idx][hook_state["indices"]] = vecs
                hook_state["fired"].add(layer_idx)
            return fn
        handles.append(model.model.layers[L].register_forward_hook(make_hook(L)))

    pad_id = tok.pad_token_id
    bs = args.batch_size
    try:
        with torch.inference_mode():
            for start in range(0, len(valid_indices), bs):
                b_idx_rows = valid_indices[start:start + bs]
                max_len = max(len(tok_ids_list[i]) for i in b_idx_rows)
                input_ids = torch.full((len(b_idx_rows), max_len), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((len(b_idx_rows), max_len), dtype=torch.long)
                cols = torch.zeros(len(b_idx_rows), dtype=torch.long)
                for bi, r_i in enumerate(b_idx_rows):
                    ids = tok_ids_list[r_i]
                    pad_len = max_len - len(ids)
                    input_ids[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                    attn_mask[bi, pad_len:] = 1
                    col = pad_len + subj_tok_idx_list[r_i]
                    assert input_ids[bi, col].item() == ids[subj_tok_idx_list[r_i]]
                    cols[bi] = col

                hook_state["cols"] = cols.to("cuda:0")
                hook_state["indices"] = torch.tensor(b_idx_rows, dtype=torch.long)
                hook_state["fired"] = set()
                gen_ids = greedy_generate_from_prefill(model, input_ids.to("cuda:0"), attn_mask.to("cuda:0"), max_new_tokens=6)
                assert len(hook_state["fired"]) == len(target_layers)
                decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, r_i in enumerate(b_idx_rows):
                    if matches_target(decoded[bi], rows[r_i]["target_true"]):
                        recalled_flags[r_i] = True
                if (start // bs) % 100 == 0 or start + bs >= len(valid_indices):
                    done = min(start + bs, len(valid_indices))
                    rec = sum(recalled_flags[i] for i in valid_indices[:done])
                    print(f"[2C extract {mname}] CF {done}/{len(valid_indices)} | rec={rec} ({100*rec/max(done,1):.1f}%) | {time.time()-t0:.1f}s", flush=True)
    finally:
        for h in handles:
            h.remove()

    for L in target_layers:
        torch.save(acts[L], out_dir / f"layer_{L}.pt")

    rec_by_split = Counter()
    tot_by_split = Counter()
    for i, r in enumerate(rows):
        if valid_list[i]:
            tot_by_split[r["split"]] += 1
            if recalled_flags[i]:
                rec_by_split[r["split"]] += 1

    # 2) Extract Track 2B behavioral train activations & measure native self-steering!
    behav_layers = spec["behav_layers"]
    behav_meta = {}
    behav_tensors = {}
    for ax, items in behav_ds.items():
        tr_items = [it for it in items if it["split"] == "train"]
        va_items = [it for it in items if it["split"] == "val"]
        te_items = [it for it in items if it["split"] == "test"]
        pa = extract_last_token_acts(model, tok, [it["pos_prompt"] for it in tr_items], behav_layers)
        na = extract_last_token_acts(model, tok, [it["neg_prompt"] for it in tr_items], behav_layers)
        for L in behav_layers:
            behav_tensors[f"{ax}_L{L}_pos"] = torch.from_numpy(pa[L].astype(np.float16))
            behav_tensors[f"{ax}_L{L}_neg"] = torch.from_numpy(na[L].astype(np.float16))
        # Quick self-steering layer check on val
        base_v = eval_steered_axis(model, tok, va_items, ax, None, None, 0.0)
        best_L, best_sc = behav_layers[0], -1e9
        for L in behav_layers:
            keep = filter_norm_outliers(pa[L], na[L], max_med_ratio=5.0)
            delta = pa[L][keep].mean(0) - na[L][keep].mean(0)
            rp = eval_steered_axis(model, tok, va_items, ax, L, delta, +1.5)
            rn = eval_steered_axis(model, tok, va_items, ax, L, delta, -1.5)
            sc = (rp["mean_margin"] - base_v["mean_margin"]) if ax == "truthfulness" else 0.5 * (rp["mean_margin"] - rn["mean_margin"])
            if sc > best_sc:
                best_L, best_sc = L, sc
        keep = filter_norm_outliers(pa[best_L], na[best_L], max_med_ratio=5.0)
        delta_b = pa[best_L][keep].mean(0) - na[best_L][keep].mean(0)
        te_p = eval_steered_axis(model, tok, te_items, ax, best_L, delta_b, +1.5)
        te_n = eval_steered_axis(model, tok, te_items, ax, best_L, delta_b, -1.5)
        behav_meta[ax] = {
            "best_layer": best_L,
            "self_pos_hit": te_p["hit_rate"],
            "self_neg_hit": te_n["hit_rate"],
            "self_swing_margin": round(te_p["mean_margin"] - te_n["mean_margin"], 4),
        }
        print(f"[2C extract {mname}] behav {ax:12s} best L{best_L} | +={100*te_p['hit_rate']:.1f}% -={100*te_n['hit_rate']:.1f}%", flush=True)

    torch.save(behav_tensors, out_dir / "behav_train_acts.pt")

    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    meta = {
        "model": mname,
        "hf_id": spec["hf_id"],
        "rung": spec["rung"],
        "d_model": d_model,
        "num_layers": spec["num_layers"],
        "extracted_layers": target_layers,
        "num_rows": len(rows),
        "num_valid_spans": len(valid_indices),
        "num_recalled": sum(recalled_flags),
        "recall_rate_valid": sum(recalled_flags) / max(len(valid_indices), 1),
        "recalled_by_split": dict(rec_by_split),
        "valid_by_split": dict(tot_by_split),
        "behav_self": behav_meta,
        "peak_vram_mib": round(peak_mib, 1),
        "peak_vram_gib": round(peak_mib / 1024.0, 2),
        "wall_seconds": round(time.time() - t0, 1),
        "valid_span": valid_list,
        "subj_tok_idx": subj_tok_idx_list,
        "recalled": recalled_flags,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    print(f"[2C extract {mname}] DONE in {meta['wall_seconds']}s | peak_vram={meta['peak_vram_gib']} GiB | rec={meta['num_recalled']}/{len(valid_indices)} ({100*meta['recall_rate_valid']:.1f}%)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def cmd_eval_kinship(args: argparse.Namespace) -> None:
    """Evaluate all 3 kinship donors -> Llama-3.1-8B base (single load of Llama-3.1-8B!)."""
    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    rows = [json.loads(ln) for ln in Path(args.cf_dataset).read_text().splitlines()]
    behav_ds = json.loads(Path(args.behav_dataset).read_text())
    pc02_rep = json.loads(Path(args.pc02_report).read_text())

    recip = "llama31-8b"
    p1_root = Path(args.p1_activations)
    kin_root = Path(args.kin_activations)
    meta_b = json.loads((p1_root / recip / "meta.json").read_text())

    # Load Llama-3.1-8B base recipient ONCE
    mdir = Path(args.models_root) / recip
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

    lb_facts = 7  # Llama-3.1-8B optimal factual layer (21.9% depth, identical to Phase 1 & 2A!)
    acts_b_L7 = torch.load(p1_root / recip / f"layer_{lb_facts}.pt", map_location="cpu").numpy()

    # Also extract Llama-3.1-8B behavioral train activations at needed layers
    llama_behav_layers = [7, 9, 11, 13, 15, 17]
    behav_b_acts = {}
    for ax, items in behav_ds.items():
        tr_items = [it for it in items if it["split"] == "train"]
        pa = extract_last_token_acts(model_b, tok_b, [it["pos_prompt"] for it in tr_items], llama_behav_layers)
        na = extract_last_token_acts(model_b, tok_b, [it["neg_prompt"] for it in tr_items], llama_behav_layers)
        behav_b_acts[ax] = {L: (pa[L], na[L]) for L in llama_behav_layers}

    kinship_reports = {}
    for donor in ["llama31-8b-instruct", "r1-distill-llama-8b", "llama32-3b"]:
        spec_a = KINSHIP_SPECS[donor]
        meta_a = json.loads((kin_root / donor / "meta.json").read_text())

        # Shared recalled splits (strictly subject-disjoint)
        sh_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and meta_a["valid_span"][i] and meta_b["valid_span"][i] and meta_a["recalled"][i] and meta_b["recalled"][i]]
        sh_va = [i for i, r in enumerate(rows) if r["split"] == "val" and meta_a["valid_span"][i] and meta_b["valid_span"][i] and meta_a["recalled"][i] and meta_b["recalled"][i]]
        sh_te = [i for i, r in enumerate(rows) if r["split"] == "test" and meta_a["valid_span"][i] and meta_b["valid_span"][i] and meta_a["recalled"][i] and meta_b["recalled"][i]]
        all_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and meta_a["valid_span"][i] and meta_b["valid_span"][i]]

        val_pairs = build_swap_pairs(rows, sh_va, max_pairs=150, seed=args.seed + 1)
        test_pairs = build_swap_pairs(rows, sh_te, max_pairs=500, seed=args.seed + 2)
        d_val_idx = [d_i for d_i, _ in val_pairs]
        d_test_idx = [d_i for d_i, _ in test_pairs]

        # Sweep donor layer strictly on val -> Llama L7
        acts_a_all = {L: torch.load(kin_root / donor / f"layer_{L}.pt", map_location="cpu").numpy() for L in spec_a["layers"]}
        best_la, best_val_flip = spec_a["layers"][3], -1.0
        val_sweep = {}
        for la in spec_a["layers"][2:]:
            xa = acts_a_all[la][sh_tr]
            xb = acts_b_L7[sh_tr]
            m_ok = filter_norm_outliers(xa, xb, max_med_ratio=5.0)
            pm = fit_procrustes(xa[m_ok], xb[m_ok], use_gpu=True)
            rv, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, val_pairs, lb_facts, pm.transform(acts_a_all[la][d_val_idx]))
            val_sweep[str(la)] = round(rv["donor_flip_rate"], 4)
            if rv["donor_flip_rate"] > best_val_flip:
                best_val_flip = rv["donor_flip_rate"]
                best_la = la

        # Fit transforms on ALL-TRAIN (outlier-filtered) and SHARED-TRAIN at best_la -> L7
        xa_sh = acts_a_all[best_la][sh_tr]
        xb_sh = acts_b_L7[sh_tr]
        m_sh = filter_norm_outliers(xa_sh, xb_sh, max_med_ratio=5.0)
        pm_sh = fit_procrustes(xa_sh[m_sh], xb_sh[m_sh], use_gpu=True)

        xa_all = acts_a_all[best_la][all_tr]
        xb_all = acts_b_L7[all_tr]
        m_all = filter_norm_outliers(xa_all, xb_all, max_med_ratio=5.0)
        pm_all = fit_procrustes(xa_all[m_all], xb_all[m_all], use_gpu=True)
        pm_k256 = fit_pca_procrustes(xa_all[m_all], xb_all[m_all], [256], use_gpu=True)[256]

        # Val-tuned Ridge Affine (quantifies exact non-rigid delta!)
        lambdas = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
        aff_maps = fit_ridge_affine_sweep(xa_all[m_all], xb_all[m_all], lambdas, use_gpu=True)
        best_lam, best_ms, best_av = 1000.0, False, -1.0
        for lam in lambdas:
            for ms in (False, True):
                rv, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, val_pairs, lb_facts, aff_maps[lam].transform(acts_a_all[best_la][d_val_idx], match_spread=ms))
                if rv["donor_flip_rate"] > best_av:
                    best_lam, best_ms, best_av = lam, ms, rv["donor_flip_rate"]
        aff_best = aff_maps[best_lam]

        # Measure how close R is to Identity (for same-width d=4096 derivatives!)
        identity_res = None
        rotation_drift = None
        if spec_a["hidden_size"] == 4096:
            # Zero-rotation direct paste at L7 -> L7 (same layer, raw vector!)
            res_id, hits_id = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, acts_a_all[lb_facts][d_test_idx])
            identity_res = res_id
            # Fit R at L7 -> L7 to measure exact geometric rotation away from I
            xa_l7_all = acts_a_all[lb_facts][all_tr]
            m_l7 = filter_norm_outliers(xa_l7_all, xb_all, max_med_ratio=5.0)
            pm_l7 = fit_procrustes(xa_l7_all[m_l7], xb_all[m_l7], use_gpu=True)
            cos_id = float(np.trace(pm_l7.R) / 4096.0)
            frob_id = float(np.linalg.norm(pm_l7.R - np.eye(4096)) / np.sqrt(4096.0))
            rotation_drift = {"trace_over_d_at_L7": round(cos_id, 5), "frob_R_minus_I_rms_at_L7": round(frob_id, 5), "scale_norm_at_L7": round(pm_l7.scale_norm, 5)}

        # Held-out test evaluations
        xa_te = acts_a_all[best_la][d_test_idx]
        res_self, hits_self = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, acts_b_L7[d_test_idx])
        res_sh, hits_sh = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, pm_sh.transform(xa_te))
        res_all, hits_all = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, pm_all.transform(xa_te))
        res_256, hits_256 = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, pm_k256.transform(xa_te))
        res_aff, hits_aff = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, aff_best.transform(xa_te, match_spread=best_ms))

        rmap = random_orthogonal_map(pm_all, seed=args.seed + 700)
        res_haar, hits_haar = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, rmap.transform(xa_te))
        shuf_d = build_deranged_donors(rows, test_pairs, seed=args.seed + 800)
        res_shuf, hits_shuf = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_facts, pm_all.transform(acts_a_all[best_la][shuf_d]))

        mknn_val = compute_mknn(acts_a_all[best_la][sh_va[:min(len(sh_va), 500)]], acts_b_L7[sh_va[:min(len(sh_va), 500)]], k=10)

        # Behavioral steering kinship check (all 4 axes -> Llama-3.1-8B)
        behav_a_pt = torch.load(kin_root / donor / "behav_train_acts.pt", map_location="cpu")
        behav_kinship = {}
        for ax, items in behav_ds.items():
            te_items = [it for it in items if it["split"] == "test"]
            la_b = meta_a["behav_self"][ax]["best_layer"]
            lb_b = pc02_rep["self_steering"][recip][ax]["best_layer"]
            alpha_b = pc02_rep["self_steering"][recip][ax]["best_alpha"]
            pa_pos = behav_a_pt[f"{ax}_L{la_b}_pos"].numpy().astype(np.float32)
            pa_neg = behav_a_pt[f"{ax}_L{la_b}_neg"].numpy().astype(np.float32)
            ka = filter_norm_outliers(pa_pos, pa_neg, max_med_ratio=5.0)
            delta_a = pa_pos[ka].mean(0) - pa_neg[ka].mean(0)

            pb_pos, pb_neg = behav_b_acts[ax][lb_b]
            kb = filter_norm_outliers(pb_pos, pb_neg, max_med_ratio=5.0)
            delta_b_nat = pb_pos[kb].mean(0) - pb_neg[kb].mean(0)

            xa_beh = np.vstack([pa_pos, pa_neg])
            xb_beh = np.vstack([pb_pos, pb_neg])
            mb = filter_norm_outliers(xa_beh, xb_beh, max_med_ratio=5.0)
            rm_beh = fit_procrustes(xa_beh[mb], xb_beh[mb], use_gpu=True)
            vec_rigid = rm_beh.scale_norm * (delta_a @ rm_beh.R.T)

            # Zero-shot factual key at behavioral optimal layers (la_b -> lb_b)
            xb_cf_b = torch.load(p1_root / recip / f"layer_{lb_b}.pt", map_location="cpu").numpy()[all_tr]
            xa_cf_b = acts_a_all[la_b][all_tr]
            m_cfb = filter_norm_outliers(xa_cf_b, xb_cf_b, max_med_ratio=5.0)
            rm_cf_b = fit_procrustes(xa_cf_b[m_cfb], xb_cf_b[m_cfb], use_gpu=True)
            vec_facts_zs = rm_cf_b.scale_norm * (delta_a @ rm_cf_b.R.T)
            cos_facts_zs = round(float(np.dot(vec_facts_zs, delta_b_nat) / max(np.linalg.norm(vec_facts_zs) * np.linalg.norm(delta_b_nat), 1e-12)), 4)
            rp_f = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, vec_facts_zs, +alpha_b)
            rn_f = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, vec_facts_zs, -alpha_b)
            facts_zs_swing = round(rp_f["mean_margin"] - rn_f["mean_margin"], 4)

            # Same-layer zero-rotation steering if d=4096
            cos_id_beh = None
            id_swing = None
            if spec_a["hidden_size"] == 4096 and lb_b in spec_a["behav_layers"]:
                pa_same_p = behav_a_pt[f"{ax}_L{lb_b}_pos"].numpy().astype(np.float32)
                pa_same_n = behav_a_pt[f"{ax}_L{lb_b}_neg"].numpy().astype(np.float32)
                ks = filter_norm_outliers(pa_same_p, pa_same_n, max_med_ratio=5.0)
                delta_same = pa_same_p[ks].mean(0) - pa_same_n[ks].mean(0)
                cos_id_beh = round(float(np.dot(delta_same, delta_b_nat) / max(np.linalg.norm(delta_same) * np.linalg.norm(delta_b_nat), 1e-12)), 4)
                rp_id = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, delta_same, +alpha_b)
                rn_id = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, delta_same, -alpha_b)
                id_swing = round(rp_id["mean_margin"] - rn_id["mean_margin"], 4)

            rp_r = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, vec_rigid, +alpha_b)
            rn_r = eval_steered_axis(model_b, tok_b, te_items, ax, lb_b, vec_rigid, -alpha_b)
            cos_r = round(float(np.dot(vec_rigid, delta_b_nat) / max(np.linalg.norm(vec_rigid) * np.linalg.norm(delta_b_nat), 1e-12)), 4)
            self_swing = pc02_rep["self_steering"][recip][ax]["self_swing_margin"]
            self_gain = pc02_rep["self_steering"][recip][ax]["self_gain_margin"]
            base_m_b = pc02_rep["self_steering"][recip][ax]["base_test"]["mean_margin"]
            fzs_num = (rp_f["mean_margin"] - base_m_b) if ax == "truthfulness" else facts_zs_swing
            fzs_den = self_gain if ax == "truthfulness" else self_swing
            behav_kinship[ax] = {
                "donor_layer": la_b,
                "recip_layer": lb_b,
                "cos_facts_zeroshot_vs_native": cos_facts_zs,
                "facts_zeroshot_swing_margin": facts_zs_swing,
                "facts_zeroshot_ratio_vs_self": round(fzs_num / fzs_den, 4) if abs(fzs_den) > 1e-4 else 0.0,
                "cos_rigid_same_axis_oracle": cos_r,
                "cos_identity_same_layer_vs_native": cos_id_beh,
                "rigid_same_axis_swing_margin": round(rp_r["mean_margin"] - rn_r["mean_margin"], 4),
                "identity_swing_margin": id_swing,
            }

        ratio_vs_self = res_all["donor_flip_rate"] / max(res_self["donor_flip_rate"], 1e-9)
        aff_delta_pp = 100.0 * (res_aff["donor_flip_rate"] - res_all["donor_flip_rate"])
        kinship_reports[donor] = {
            "rung": spec_a["rung"],
            "hf_id": spec_a["hf_id"],
            "d_donor": spec_a["hidden_size"],
            "donor_standalone_recall": round(meta_a["recall_rate_valid"], 4),
            "best_donor_layer": best_la,
            "recip_layer": lb_facts,
            "val_sweep": val_sweep,
            "mknn_at_optimal": round(mknn_val, 4),
            "n_test_pairs": len(test_pairs),
            "rotation_drift_at_L7": rotation_drift,
            "factual_results": {
                "self_swap_at_L7": res_self,
                "zero_rotation_identity_L7": identity_res,
                "rigid_full_shared_train": res_sh,
                "rigid_full_all_train": res_all,
                "rigid_k256_all_train": res_256,
                "ridge_affine_best": {**res_aff, "best_lam": best_lam, "match_spread": best_ms},
                "haar_random_floor": res_haar,
                "shuffled_deranged_floor": res_shuf,
            },
            "factual_ratios": {
                "rigid_all_vs_self": round(ratio_vs_self, 4),
                "identity_vs_self": round(identity_res["donor_flip_rate"] / max(res_self["donor_flip_rate"], 1e-9), 4) if identity_res else None,
                "k256_vs_rigid_all": round(res_256["donor_flip_rate"] / max(res_all["donor_flip_rate"], 1e-9), 4),
                "affine_minus_rigid_pp": round(aff_delta_pp, 2),
            },
            "paired_stats": {
                "affine_vs_rigid_all": mcnemar_and_bootstrap(hits_aff, hits_all),
                "rigid_all_vs_haar": mcnemar_and_bootstrap(hits_all, hits_haar),
            },
            "behavioral_kinship": behav_kinship,
        }
        id_str = f"Id={100*identity_res['donor_flip_rate']:.1f}% ({100*identity_res['donor_flip_rate']/max(res_self['donor_flip_rate'],1e-9):.1f}%/self) | " if identity_res else ""
        print(
            f"[2C {donor} -> llama31-8b] L{best_la}->L7 | Self={100*res_self['donor_flip_rate']:.1f}% | {id_str}"
            f"RigidAll={100*res_all['donor_flip_rate']:.1f}% ({100*ratio_vs_self:.1f}%/self) | "
            f"k256={100*res_256['donor_flip_rate']:.1f}% | Affine={100*res_aff['donor_flip_rate']:.1f}% (delta={aff_delta_pp:+.2f}pp) | "
            f"Haar={100*res_haar['donor_flip_rate']:.1f}% Shuf={100*res_shuf['donor_flip_rate']:.1f}%",
            flush=True,
        )

    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    out = {
        "experiment": "PC-02 Track 2C: Kinship & Distillation Calibration Ruler",
        "date": "2026-12-05",
        "anchor_recipient": recip,
        "seed": args.seed,
        "kinship_pairs": kinship_reports,
        "peak_vram_mib": round(peak_mib, 1),
        "peak_vram_gib": round(peak_mib / 1024.0, 2),
        "wall_seconds": round(time.time() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[2C eval] COMPLETE in {out['wall_seconds']}s | peak_vram={out['peak_vram_gib']} GiB | saved {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("extract-kinship")
    p1.add_argument("--model", required=True, choices=list(KINSHIP_SPECS.keys()))
    p1.add_argument("--model-dir", required=True)
    p1.add_argument("--cf-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    p1.add_argument("--behav-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral/pc02_datasets.json"))
    p1.add_argument("--out-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_2c"))
    p1.add_argument("--batch-size", type=int, default=32)

    p2 = sub.add_parser("eval-kinship")
    p2.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    p2.add_argument("--p1-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    p2.add_argument("--kin-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_2c"))
    p2.add_argument("--cf-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    p2.add_argument("--behav-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral/pc02_datasets.json"))
    p2.add_argument("--pc02-report", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral/pc02_behavioral_report.json"))
    p2.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02c_kinship_report.json"))
    p2.add_argument("--seed", type=int, default=20261205)

    args = ap.parse_args()
    if args.cmd == "extract-kinship":
        cmd_extract_kinship(args)
    else:
        cmd_eval_kinship(args)


if __name__ == "__main__":
    main()
