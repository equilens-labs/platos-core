#!/usr/bin/env python3
"""Track 2A (PC-01b): Single 3-Way Canonical k=256 Core (Generalized Orthogonal Procrustes)
across all 3 families (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3) and all 6 directed pairs.

Uses warm FP16 activations and BF16 models cached under $PLATOS_DATA_ROOT (default: ./).
Sequential single-model GPU execution (< 16 GiB VRAM, 3 model loads total).

Tests:
  1. Strict 1-layer-per-model symmetric 3-way canonical k=256 core (Qwen L12, Llama L7, Mistral L9)
     fitted strictly on train (both 3-way shared-recalled AND all-train outlier-filtered).
  2. Role-aware canonical k=256 core (donor-optimal encoder layers mapped rigidly onto the exact
     same frozen 256-D canonical consensus G).
  3. Direct pairwise k=256 Procrustes, full-rank Procrustes, and val-tuned Ridge Affine (W_affine)
     at the exact same layers to quantify any non-rigid linear delta.
  4. Global best-layer self-swap ceiling (swept across all 9 layers per recipient), at-L_B self-swap,
     Haar-random orthogonal floor, and target-disjoint deranged shuffled-donor floor.
  5. Exact paired McNemar p-values + 2,000-resample bootstrap 95% CIs across all 6 directed pairs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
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
from platos_core.platos_key_math import (
    filter_norm_outliers,
    filter_norm_outliers_multi,
    fit_generalized_procrustes,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    mcnemar_and_bootstrap,
    random_orthogonal_map,
)
from wf24_platos_key_phase1 import (
    MODEL_SPECS,
    build_swap_pairs,
    find_subject_final_token,
    greedy_generate_from_prefill,
    is_collapsed,
    matches_target,
)

# Canonical single-layer-per-model hub (selected from Phase 1 val flip grids)
SYM_LAYERS = {
    "qwen25-7b": 12,        # 42.9% depth (strong both as donor and recipient in Phase 1 val)
    "llama31-8b": 7,        # 21.9% depth (optimal recipient in Phase 1 val)
    "mistral-7b-v03": 9,    # 28.1% depth (simultaneously optimal donor & recipient in Phase 1 val)
}

# Donor-optimal encoder layers (Phase 1 val) mapped onto the EXACT SAME frozen canonical consensus G
ENC_LAYERS = {
    "qwen25-7b": 14,        # 50.0% depth
    "llama31-8b": 17,       # 53.1% depth
    "mistral-7b-v03": 9,    # 28.1% depth
}

MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]


def build_deranged_donors(rows: list[dict], pairs: list[tuple[int, int]], seed: int) -> list[int]:
    """Target-disjoint shuffled-donor derangement: guarantees shuf[i] has a DIFFERENT target_true
    from BOTH the true donor d_i AND the recipient r_i (fixes Phase 1 review finding L4).
    """
    rng = random.Random(seed)
    donors = [d_i for d_i, _ in pairs]
    n = len(pairs)
    shuf = list(donors)
    for i in range(n):
        d_tgt = rows[pairs[i][0]]["target_true"].strip().lower()
        r_tgt = rows[pairs[i][1]]["target_true"].strip().lower()
        # Try random picks from donor pool
        found = None
        for _ in range(50):
            cand = donors[rng.randrange(n)]
            c_tgt = rows[cand]["target_true"].strip().lower()
            if cand != pairs[i][0] and c_tgt != d_tgt and c_tgt != r_tgt:
                found = cand
                break
        if found is None:
            for cand in donors:
                c_tgt = rows[cand]["target_true"].strip().lower()
                if cand != pairs[i][0] and c_tgt != d_tgt and c_tgt != r_tgt:
                    found = cand
                    break
        shuf[i] = found if found is not None else donors[(i + 1) % n]
    return shuf


def run_patched_eval_with_hits(
    model,
    tokenizer,
    rows: list[dict],
    tok_ids_list: list[list[int]],
    subj_tok_idx_list: list[int],
    pairs: list[tuple[int, int]],
    layer_b: int | None,
    patch_vectors: np.ndarray | None,
    batch_size: int = 32,
    max_new_tokens: int = 6,
) -> tuple[dict, list[bool]]:
    """Identical prefill-only residual patching as Phase 1, additionally returning per-item flip booleans."""
    pad_id = tokenizer.pad_token_id
    patch_state = {"cols": None, "vecs": None, "fired": False}
    handle = None

    if layer_b is not None and patch_vectors is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden.shape[1] <= 1:
                return output
            hidden = hidden.clone()
            b_idx = torch.arange(hidden.shape[0], device=hidden.device)
            hidden[b_idx, patch_state["cols"], :] = patch_state["vecs"].to(dtype=hidden.dtype, device=hidden.device)
            patch_state["fired"] = True
            return (hidden,) + output[1:] if is_tuple else hidden

        handle = model.model.layers[layer_b].register_forward_hook(hook_fn)

    donor_flips = 0
    recipient_retains = 0
    collapses = 0
    hits: list[bool] = []
    samples = []

    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                b_pairs = pairs[start:start + batch_size]
                rec_indices = [r_i for _, r_i in b_pairs]
                max_len = max(len(tok_ids_list[r_i]) for r_i in rec_indices)
                input_ids = torch.full((len(b_pairs), max_len), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((len(b_pairs), max_len), dtype=torch.long)
                cols = torch.zeros(len(b_pairs), dtype=torch.long)

                for bi, r_i in enumerate(rec_indices):
                    ids = tok_ids_list[r_i]
                    pad_len = max_len - len(ids)
                    input_ids[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                    attn_mask[bi, pad_len:] = 1
                    col = pad_len + subj_tok_idx_list[r_i]
                    assert input_ids[bi, col].item() == ids[subj_tok_idx_list[r_i]]
                    cols[bi] = col

                input_ids = input_ids.to("cuda:0")
                attn_mask = attn_mask.to("cuda:0")
                if handle is not None:
                    patch_state["cols"] = cols.to("cuda:0")
                    patch_state["vecs"] = torch.from_numpy(patch_vectors[start:start + len(b_pairs)])
                    patch_state["fired"] = False

                gen_ids = greedy_generate_from_prefill(model, input_ids, attn_mask, max_new_tokens=max_new_tokens)
                if handle is not None:
                    assert patch_state["fired"], "Patch hook did not fire during prefill!"

                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, (d_i, r_i) in enumerate(b_pairs):
                    g = decoded[bi]
                    is_flip = matches_target(g, rows[d_i]["target_true"])
                    is_ret = matches_target(g, rows[r_i]["target_true"])
                    is_col = (not is_flip) and (not is_ret) and is_collapsed(g)
                    hits.append(bool(is_flip))
                    if is_flip:
                        donor_flips += 1
                    elif is_ret:
                        recipient_retains += 1
                    elif is_col:
                        collapses += 1
                    if len(samples) < 8:
                        samples.append({
                            "donor_subject": rows[d_i]["subject"],
                            "donor_target": rows[d_i]["target_true"],
                            "recipient_prompt": rows[r_i]["prompt"],
                            "recipient_target": rows[r_i]["target_true"],
                            "generated": g,
                            "outcome": "flip" if is_flip else ("retain" if is_ret else ("collapse" if is_col else "other")),
                        })
    finally:
        if handle is not None:
            handle.remove()

    n = max(len(pairs), 1)
    others = len(pairs) - donor_flips - recipient_retains - collapses
    return {
        "n": len(pairs),
        "donor_flip_count": donor_flips,
        "donor_flip_rate": donor_flips / n,
        "recipient_retain_count": recipient_retains,
        "recipient_retain_rate": recipient_retains / n,
        "other_count": others,
        "other_rate": others / n,
        "collapse_count": collapses,
        "collapse_rate": collapses / n,
        "samples": samples,
    }, hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc01b_canonical_core.json"))
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--test-pairs", type=int, default=500)
    ap.add_argument("--val-pairs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    t_global = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    act_root = Path(args.activations_root)
    metas = {m: json.loads((act_root / m / "meta.json").read_text()) for m in MODELS}

    # Build strictly subject-disjoint 3-way training sets
    train_all3 = [
        i for i, r in enumerate(rows)
        if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in MODELS)
    ]
    train_shared3 = [
        i for i in train_all3 if all(metas[m]["recalled"][i] for m in MODELS)
    ]
    # Assert zero subject overlap across splits globally
    subj_by_split = {sp: {rows[i]["subj_norm"] for i, r in enumerate(rows) if r["split"] == sp} for sp in ("train", "val", "test")}
    assert len(subj_by_split["train"] & subj_by_split["val"]) == 0
    assert len(subj_by_split["train"] & subj_by_split["test"]) == 0
    assert len(subj_by_split["val"] & subj_by_split["test"]) == 0

    print(f"[PC-01b] 3-way train_shared3={len(train_shared3)}, train_all3={len(train_all3)}, k={args.k}", flush=True)

    # Load needed layers into CPU RAM
    needed_layers = {m: sorted({SYM_LAYERS[m], ENC_LAYERS[m]} | set(MODEL_SPECS[m]["layers"])) for m in MODELS}
    acts = {
        m: {L: torch.load(act_root / m / f"layer_{L}.pt", map_location="cpu").numpy() for L in needed_layers[m]}
        for m in MODELS
    }

    # Fit 3-way Canonical k=256 Cores strictly on train (both shared3 and all3)
    def fit_core_suite(idx_list: list[int], tag: str):
        raw_sym = {m: acts[m][SYM_LAYERS[m]][idx_list] for m in MODELS}
        raw_enc = {m: acts[m][ENC_LAYERS[m]][idx_list] for m in MODELS}
        # Joint train-only outlier mask across ALL canonical + encoder layers
        joint_dict = {f"sym_{m}": raw_sym[m] for m in MODELS}
        for m in MODELS:
            joint_dict[f"enc_{m}"] = raw_enc[m]
        mask = filter_norm_outliers_multi(joint_dict, max_med_ratio=5.0)
        n_dropped = int((~mask).sum())
        clean_sym = {m: raw_sym[m][mask] for m in MODELS}
        clean_enc = {m: raw_enc[m][mask] for m in MODELS}
        core = fit_generalized_procrustes(clean_sym, k=args.k, n_iter=40, use_gpu=True)
        enc_nodes = {m: core.attach_encoder(f"enc_{m}", clean_enc[m], use_gpu=True) for m in MODELS}
        print(
            f"[PC-01b] Fitted {tag} core: n_kept={int(mask.sum())}, dropped={n_dropped}, "
            f"iters={core.iterations}, delta={core.final_delta:.2e}, "
            f"R2={ {k: round(v, 4) for k, v in core.mean_r2_to_consensus.items()} }",
            flush=True,
        )
        return core, enc_nodes, int(mask.sum()), n_dropped

    core_all3, enc_all3, n_all3_kept, n_all3_drop = fit_core_suite(train_all3, "all3")
    core_sh3, enc_sh3, n_sh3_kept, n_sh3_drop = fit_core_suite(train_shared3, "shared3")

    # Evaluate all 6 directed pairs sequentially by loading each recipient model ONCE
    pair_reports = {}
    recipient_global_self = {}
    peak_vram_overall = 0.0

    for recip in MODELS:
        t_rec = time.time()
        torch.cuda.reset_peak_memory_stats()
        recip_dir = Path(args.models_root) / recip
        tok_b = AutoTokenizer.from_pretrained(str(recip_dir), local_files_only=True, use_fast=True)
        if tok_b.pad_token_id is None:
            tok_b.pad_token = tok_b.eos_token
        tok_b.padding_side = "left"

        tok_ids_b, subj_idx_b = [], []
        for r in rows:
            ids, s_idx, _ = find_subject_final_token(tok_b, r["prompt"], r["subj_start"], r["subj_end"])
            tok_ids_b.append(ids)
            subj_idx_b.append(s_idx)

        model_b = AutoModelForCausalLM.from_pretrained(
            str(recip_dir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        model_b.eval()
        lb_canon = SYM_LAYERS[recip]

        # Global best-layer self-swap ceiling for this recipient (Review L3!)
        rec_val_idx = [i for i, r in enumerate(rows) if r["split"] == "val" and metas[recip]["valid_span"][i] and metas[recip]["recalled"][i]]
        rec_test_idx = [i for i, r in enumerate(rows) if r["split"] == "test" and metas[recip]["valid_span"][i] and metas[recip]["recalled"][i]]
        self_val_pairs = build_swap_pairs(rows, rec_val_idx, max_pairs=args.val_pairs, seed=args.seed + 10)
        self_test_pairs = build_swap_pairs(rows, rec_test_idx, max_pairs=args.test_pairs, seed=args.seed + 11)
        val_self_by_layer = {}
        best_self_layer, best_self_val = lb_canon, -1.0
        for L in MODEL_SPECS[recip]["layers"]:
            vecs = acts[recip][L][[d_i for d_i, _ in self_val_pairs]]
            res_s, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, self_val_pairs, L, vecs)
            val_self_by_layer[str(L)] = round(res_s["donor_flip_rate"], 4)
            if res_s["donor_flip_rate"] > best_self_val:
                best_self_val = res_s["donor_flip_rate"]
                best_self_layer = L
        vecs_best_self = acts[recip][best_self_layer][[d_i for d_i, _ in self_test_pairs]]
        res_global_self, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, self_test_pairs, best_self_layer, vecs_best_self)
        vecs_canon_self = acts[recip][lb_canon][[d_i for d_i, _ in self_test_pairs]]
        res_canon_self, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, self_test_pairs, lb_canon, vecs_canon_self)
        recipient_global_self[recip] = {
            "canon_layer": lb_canon,
            "best_self_layer": best_self_layer,
            "val_self_by_layer": val_self_by_layer,
            "test_at_best_self_layer": res_global_self["donor_flip_rate"],
            "test_at_canon_layer": res_canon_self["donor_flip_rate"],
            "n_test_pairs": res_global_self["n"],
        }
        print(
            f"[{recip}] Global self-swap: best L{best_self_layer}={100*res_global_self['donor_flip_rate']:.1f}% "
            f"vs canon L{lb_canon}={100*res_canon_self['donor_flip_rate']:.1f}%",
            flush=True,
        )

        # Evaluate both donors -> this recipient
        for donor in MODELS:
            if donor == recip:
                continue
            pair_key = f"{donor}_to_{recip}"
            # Pairwise shared recalled splits (strictly subject-disjoint)
            sh_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and metas[donor]["valid_span"][i] and metas[recip]["valid_span"][i] and metas[donor]["recalled"][i] and metas[recip]["recalled"][i]]
            sh_va = [i for i, r in enumerate(rows) if r["split"] == "val" and metas[donor]["valid_span"][i] and metas[recip]["valid_span"][i] and metas[donor]["recalled"][i] and metas[recip]["recalled"][i]]
            sh_te = [i for i, r in enumerate(rows) if r["split"] == "test" and metas[donor]["valid_span"][i] and metas[recip]["valid_span"][i] and metas[donor]["recalled"][i] and metas[recip]["recalled"][i]]
            pair_all_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and metas[donor]["valid_span"][i] and metas[recip]["valid_span"][i]]

            val_pairs = build_swap_pairs(rows, sh_va, max_pairs=args.val_pairs, seed=args.seed + 1)
            test_pairs = build_swap_pairs(rows, sh_te, max_pairs=args.test_pairs, seed=args.seed + 2)
            d_test_idx = [d_i for d_i, _ in test_pairs]
            d_val_idx = [d_i for d_i, _ in val_pairs]

            la_sym = SYM_LAYERS[donor]
            la_enc = ENC_LAYERS[donor]

            # 1) Direct pairwise maps at symmetric canonical layers (all-train, outlier-filtered)
            xa_tr_raw = acts[donor][la_sym][pair_all_tr]
            xb_tr_raw = acts[recip][lb_canon][pair_all_tr]
            m_pair = filter_norm_outliers(xa_tr_raw, xb_tr_raw, max_med_ratio=5.0)
            xa_tr, xb_tr = xa_tr_raw[m_pair], xb_tr_raw[m_pair]

            pmap_full = fit_procrustes(xa_tr, xb_tr, use_gpu=True)
            pmap_k256 = fit_pca_procrustes(xa_tr, xb_tr, [args.k], use_gpu=True)[args.k]

            # Val-tuned Ridge Affine (both raw and spread-matched) to quantify non-rigid linear delta!
            lambdas = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
            aff_maps = fit_ridge_affine_sweep(xa_tr, xb_tr, lambdas, use_gpu=True)
            best_aff_cfg = (None, False, -1.0)
            xa_val = acts[donor][la_sym][d_val_idx]
            for lam in lambdas:
                for ms in (False, True):
                    vecs_v = aff_maps[lam].transform(xa_val, match_spread=ms)
                    res_v, _ = run_patched_eval_with_hits(model_b, tok_b, rows, tok_ids_b, subj_idx_b, val_pairs, lb_canon, vecs_v)
                    if res_v["donor_flip_rate"] > best_aff_cfg[2]:
                        best_aff_cfg = (lam, ms, res_v["donor_flip_rate"])
            best_lam, best_ms, best_aff_val = best_aff_cfg
            aff_best = aff_maps[best_lam]

            # Also direct pairwise k=256 at role-optimal layers (la_enc -> lb_canon)
            xa_enc_raw = acts[donor][la_enc][pair_all_tr]
            m_enc = filter_norm_outliers(xa_enc_raw, xb_tr_raw, max_med_ratio=5.0)
            pmap_enc_k256 = fit_pca_procrustes(xa_enc_raw[m_enc], xb_tr_raw[m_enc], [args.k], use_gpu=True)[args.k]

            # Held-out test evaluations
            xa_te_sym = acts[donor][la_sym][d_test_idx]
            xa_te_enc = acts[donor][la_enc][d_test_idx]

            # Self-swap on exact same test_pairs at lb_canon
            res_self, hits_self = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, acts[recip][lb_canon][d_test_idx]
            )
            # Direct pairwise full-rank (all-train)
            res_dir_full, hits_dir_full = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, pmap_full.transform(xa_te_sym)
            )
            # Direct pairwise k=256 (all-train, symmetric layers)
            res_dir_256, hits_dir_256 = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, pmap_k256.transform(xa_te_sym)
            )
            # Regularized Affine (val-tuned lam & spread-match)
            res_aff, hits_aff = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, aff_best.transform(xa_te_sym, match_spread=best_ms)
            )
            # Single 3-way Canonical k=256 Core (symmetric 1-layer-per-model, all3)
            vecs_canon_all3 = core_all3.translate(donor, recip, xa_te_sym)
            res_canon_all3, hits_canon_all3 = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, vecs_canon_all3
            )
            # Single 3-way Canonical k=256 Core (symmetric 1-layer-per-model, shared3)
            vecs_canon_sh3 = core_sh3.translate(donor, recip, xa_te_sym)
            res_canon_sh3, hits_canon_sh3 = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, vecs_canon_sh3
            )
            # Role-aware Canonical k=256 Core (donor-optimal encoder -> same frozen all3 consensus -> recip)
            vecs_canon_role = core_all3.nodes[recip].decode(enc_all3[donor].encode(xa_te_enc))
            res_canon_role, hits_canon_role = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, vecs_canon_role
            )
            # Direct pairwise k=256 at role-optimal layers for apples-to-apples comparison
            res_dir_role_256, hits_dir_role_256 = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, pmap_enc_k256.transform(xa_te_enc)
            )

            # Mandatory negative controls
            rmap = random_orthogonal_map(pmap_full, seed=args.seed + 77)
            res_haar, hits_haar = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, rmap.transform(xa_te_sym)
            )
            shuf_donors = build_deranged_donors(rows, test_pairs, seed=args.seed + 88)
            vecs_shuf = core_all3.translate(donor, recip, acts[donor][la_sym][shuf_donors])
            res_shuf, hits_shuf = run_patched_eval_with_hits(
                model_b, tok_b, rows, tok_ids_b, subj_idx_b, test_pairs, lb_canon, vecs_shuf
            )

            # Retention & paired McNemar stats
            ret_sym_vs_dir256 = res_canon_all3["donor_flip_rate"] / max(res_dir_256["donor_flip_rate"], 1e-9)
            ret_role_vs_dir256 = res_canon_role["donor_flip_rate"] / max(res_dir_role_256["donor_flip_rate"], 1e-9)
            ret_sym_vs_self = res_canon_all3["donor_flip_rate"] / max(res_self["donor_flip_rate"], 1e-9)

            gates_bool = {
                "haar_floor_le_3pct": res_haar["donor_flip_rate"] <= 0.03,
                "shuffled_deranged_le_3pct": res_shuf["donor_flip_rate"] <= 0.03,
                "canon_sym_ge_85pct_of_pairwise_k256": ret_sym_vs_dir256 >= 0.85,
                "canon_role_ge_85pct_of_pairwise_k256": ret_role_vs_dir256 >= 0.85,
                "collapse_le_2pct": res_canon_all3["collapse_rate"] <= 0.02,
            }

            pair_reports[pair_key] = {
                "donor": donor,
                "recipient": recip,
                "sym_layers": [la_sym, lb_canon],
                "role_layers": [la_enc, lb_canon],
                "n_test_pairs": len(test_pairs),
                "n_shared_train": len(sh_tr),
                "results": {
                    "self_swap_at_lb": res_self,
                    "direct_full_rank_alltrain": res_dir_full,
                    "direct_pairwise_k256": res_dir_256,
                    "ridge_affine_best": {**res_aff, "best_lam": best_lam, "match_spread": best_ms, "val_flip_rate": best_aff_val},
                    "canonical_3way_k256_all3": res_canon_all3,
                    "canonical_3way_k256_shared3": res_canon_sh3,
                    "canonical_3way_role_k256_all3": res_canon_role,
                    "direct_pairwise_role_k256": res_dir_role_256,
                    "haar_random_floor": res_haar,
                    "shuffled_deranged_floor": res_shuf,
                },
                "ratios": {
                    "canon_sym_vs_pairwise_k256": round(ret_sym_vs_dir256, 4),
                    "canon_role_vs_pairwise_k256": round(ret_role_vs_dir256, 4),
                    "canon_sym_vs_self_swap": round(ret_sym_vs_self, 4),
                    "affine_minus_full_rigid_pp": round(100.0 * (res_aff["donor_flip_rate"] - res_dir_full["donor_flip_rate"]), 2),
                },
                "paired_stats": {
                    "canon_sym_vs_pairwise_k256": mcnemar_and_bootstrap(hits_canon_all3, hits_dir_256),
                    "canon_sym_vs_haar": mcnemar_and_bootstrap(hits_canon_all3, hits_haar),
                    "affine_vs_direct_full_rigid": mcnemar_and_bootstrap(hits_aff, hits_dir_full),
                    "canon_role_vs_canon_sym": mcnemar_and_bootstrap(hits_canon_role, hits_canon_all3),
                },
                "gates": gates_bool,
            }
            print(
                f"[{pair_key}] Self={100*res_self['donor_flip_rate']:.1f}% | DirFull={100*res_dir_full['donor_flip_rate']:.1f}% | "
                f"Affine={100*res_aff['donor_flip_rate']:.1f}% (lam={best_lam},ms={best_ms}) | Dir256={100*res_dir_256['donor_flip_rate']:.1f}% | "
                f"Canon256={100*res_canon_all3['donor_flip_rate']:.1f}% ({100*ret_sym_vs_dir256:.1f}% of Dir256) | "
                f"CanonRole={100*res_canon_role['donor_flip_rate']:.1f}% ({100*ret_role_vs_dir256:.1f}% of DirRole) | "
                f"Haar={100*res_haar['donor_flip_rate']:.1f}% Shuf={100*res_shuf['donor_flip_rate']:.1f}% | "
                f"Gates={sum(gates_bool.values())}/{len(gates_bool)}",
                flush=True,
            )

        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
        peak_vram_overall = max(peak_vram_overall, peak_mib)
        print(f"[{recip}] finished in {time.time()-t_rec:.1f}s | peak_vram={peak_mib:.1f} MiB ({peak_mib/1024:.2f} GiB)", flush=True)
        del model_b
        gc.collect()
        torch.cuda.empty_cache()

    all_gates_passed = sum(sum(pr["gates"].values()) for pr in pair_reports.values())
    all_gates_total = sum(len(pr["gates"]) for pr in pair_reports.values())
    report = {
        "experiment": "PC-01b Track 2A: Single 3-Way Canonical k=256 Core",
        "date": "2026-12-05",
        "seed": args.seed,
        "k": args.k,
        "sym_layers": SYM_LAYERS,
        "enc_layers": ENC_LAYERS,
        "canonical_fit": {
            "all3": {
                "n_kept": n_all3_kept,
                "n_dropped": n_all3_drop,
                "iterations": core_all3.iterations,
                "final_delta": core_all3.final_delta,
                "mean_r2_to_consensus": core_all3.mean_r2_to_consensus,
                "var_explained": {m: core_all3.nodes[m].var_explained for m in MODELS},
            },
            "shared3": {
                "n_kept": n_sh3_kept,
                "n_dropped": n_sh3_drop,
                "iterations": core_sh3.iterations,
                "final_delta": core_sh3.final_delta,
                "mean_r2_to_consensus": core_sh3.mean_r2_to_consensus,
                "var_explained": {m: core_sh3.nodes[m].var_explained for m in MODELS},
            },
        },
        "recipient_global_self_swap": recipient_global_self,
        "pairs": pair_reports,
        "summary_gates": {"passed": all_gates_passed, "total": all_gates_total, "vram_lt_23gib": (peak_vram_overall / 1024.0) < 23.0},
        "peak_vram_mib": round(peak_vram_overall, 1),
        "peak_vram_gib": round(peak_vram_overall / 1024.0, 2),
        "wall_seconds": round(time.time() - t_global, 1),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(
        f"[PC-01b] COMPLETE in {report['wall_seconds']}s | peak_vram={report['peak_vram_gib']} GiB | "
        f"GATES={all_gates_passed}/{all_gates_total} | saved {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
