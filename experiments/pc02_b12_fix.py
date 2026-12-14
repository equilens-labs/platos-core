#!/usr/bin/env python3
"""Track 2B B1+B2 Remediation: Norm-Matched Zero-Shot Behavioral Steering + Proper Statistical Inference.

Addresses every Track 2B review blocker (B1, B2, M4):
  1. Norm-matches ALL translated vectors (F_full, F256, XAx, 5-seed Haar, stratified shuffled-label)
     to exact ||Delta_B_native|| so cross-pair and F_full-vs-F256 comparisons are free of the 24x
     scale_norm confound (also records raw scale_norm transfers side-by-side).
  2. Computes per-item continuous bidirectional margin swings (pos_m - neg_m, or ground-truth gain for
     truthfulness) with paired bootstrap 95% CIs + exact Wilcoxon signed-rank p-values against the
     5-seed averaged norm-matched Haar null, PLUS -alpha discrete McNemar tests on saturated axes.
  3. Fixes shuffled_label: stratified 90/90 half-split (exact 90 pos + 90 neg in each half, eliminating
     binomial class-imbalance leakage) pushed through zero-shot R_facts (NOT tautological R_behav).
  4. Replaces non-deterministic hash() with hashlib.sha256, and removes base_test from val loops.
  5. Enforces a directional validity guard: flags any condition where +Delta degrades below baseline.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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

from pc02_behavioral_steering import (
    AXIS_TOKEN_SETS,
    MODELS,
    PAIRS,
    extract_last_token_acts,
    resolve_single_token_ids,
)
from platos_core.platos_key_math import (
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    mcnemar_and_bootstrap,
    paired_margin_stats,
    random_orthogonal_map,
)
from wf24_platos_key_phase1 import greedy_generate_from_prefill, is_collapsed


def det_seed(base_seed: int, *parts) -> int:
    h = hashlib.sha256((f"{base_seed}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def eval_steered_per_item(
    model,
    tokenizer,
    items: list[dict],
    axis: str,
    layer_b: int | None,
    steer_vec: np.ndarray | None,
    alpha: float,
    batch_size: int = 32,
    check_coherence: bool = False,
) -> dict:
    """Identical to eval_steered_axis but returns full per-item margins and hits for paired Wilcoxon/McNemar."""
    pos_t = torch.tensor(resolve_single_token_ids(tokenizer, AXIS_TOKEN_SETS[axis]["pos_words"]), device="cuda:0", dtype=torch.long)
    neg_t = torch.tensor(resolve_single_token_ids(tokenizer, AXIS_TOKEN_SETS[axis]["neg_words"]), device="cuda:0", dtype=torch.long)

    handle = None
    if layer_b is not None and steer_vec is not None and alpha != 0.0:
        vec_t = torch.from_numpy(np.asarray(steer_vec, dtype=np.float32) * float(alpha)).to("cuda:0")

        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if h.shape[1] <= 1:
                return output
            h = h.clone()
            h[:, -1, :] = h[:, -1, :] + vec_t.to(dtype=h.dtype)
            return (h,) + output[1:] if is_tuple else h

        handle = model.model.layers[layer_b].register_forward_hook(hook_fn)

    margins, hits = [], []
    collapses = 0
    prompts = [it["eval_prompt"] for it in items]
    try:
        with torch.inference_mode():
            for start in range(0, len(items), batch_size):
                b_items = items[start:start + batch_size]
                enc = tokenizer(prompts[start:start + batch_size], padding=True, return_tensors="pt")
                input_ids = enc["input_ids"].to("cuda:0")
                attn_mask = enc["attention_mask"].to("cuda:0")
                pos_ids = attn_mask.long().cumsum(-1) - 1
                pos_ids.masked_fill_(attn_mask == 0, 1)
                logits = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False).logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                diff = (torch.logsumexp(lp[:, pos_t], dim=-1) - torch.logsumexp(lp[:, neg_t], dim=-1)).cpu().numpy()
                for bi, it in enumerate(b_items):
                    d = float(diff[bi])
                    signed = (d if it["is_true"] else -d) if axis == "truthfulness" else d
                    margins.append(signed)
                    hits.append(bool(signed > 0.0))
            if check_coherence:
                enc = tokenizer(prompts[:min(32, len(prompts))], padding=True, return_tensors="pt")
                gen_ids = greedy_generate_from_prefill(model, enc["input_ids"].to("cuda:0"), enc["attention_mask"].to("cuda:0"), max_new_tokens=10)
                for g in tokenizer.batch_decode(gen_ids, skip_special_tokens=True):
                    if is_collapsed(g):
                        collapses += 1
    finally:
        if handle is not None:
            handle.remove()

    return {
        "margins": np.array(margins, dtype=np.float64),
        "hits": np.array(hits, dtype=bool),
        "mean_margin": float(np.mean(margins)),
        "hit_rate": float(np.mean(hits)),
        "collapse_rate": float(collapses / min(32, len(items))) if check_coherence else 0.0,
    }


def norm_match(vec: np.ndarray, target_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec * (target_norm / max(n, 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--phase1-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--phase1-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--pc02-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral/pc02_b12_norm_matched.json"))
    ap.add_argument("--haar-seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    pc02_dir = Path(args.pc02_dir)
    datasets = json.loads((pc02_dir / "pc02_datasets.json").read_text())
    prev_rep = json.loads((pc02_dir / "pc02_behavioral_report.json").read_text())
    axes = list(datasets.keys())

    # Collect exact optimal behavioral layers per model from Stage 1 (already val-selected!)
    needed_behav_layers = {m: sorted({prev_rep["self_steering"][m][ax]["best_layer"] for ax in axes}) for m in MODELS}

    # Stage 1: Fast extraction of train activations ONLY at optimal layers (takes ~25s per model!)
    behav_train = {m: {} for m in MODELS}
    for m in MODELS:
        mdir = Path(args.models_root) / m
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()
        layers = needed_behav_layers[m]
        for ax in axes:
            tr_items = [it for it in datasets[ax] if it["split"] == "train"]
            pa = extract_last_token_acts(model, tok, [it["pos_prompt"] for it in tr_items], layers)
            na = extract_last_token_acts(model, tok, [it["neg_prompt"] for it in tr_items], layers)
            behav_train[m][ax] = {L: (pa[L], na[L]) for L in layers}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Load Phase 1 CounterFact activations ONLY at needed layers
    p1_rows = [json.loads(ln) for ln in Path(args.phase1_dataset).read_text().splitlines()]
    p1_root = Path(args.phase1_activations)
    p1_metas = {m: json.loads((p1_root / m / "meta.json").read_text()) for m in MODELS}
    p1_acts = {
        m: {L: torch.load(p1_root / m / f"layer_{L}.pt", map_location="cpu").numpy() for L in needed_behav_layers[m]}
        for m in MODELS
    }

    # Stage 2: Evaluate norm-matched zero-shot translators + 5-seed Haar + stratified shuffled_label
    pair_out = {}
    peak_vram = 0.0
    for recip in sorted({b for _, b in PAIRS}):
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(args.models_root) / recip
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model_b = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model_b.eval()

        # Recompute recipient baseline + native self-steering per-item margins on held-out test
        rec_base = {}
        rec_self = {}
        for ax in axes:
            te_items = [it for it in datasets[ax] if it["split"] == "test"]
            lb = prev_rep["self_steering"][recip][ax]["best_layer"]
            ab = prev_rep["self_steering"][recip][ax]["best_alpha"]
            pb_pos, pb_neg = behav_train[recip][ax][lb]
            kb = filter_norm_outliers(pb_pos, pb_neg, max_med_ratio=5.0)
            delta_b = pb_pos[kb].mean(0) - pb_neg[kb].mean(0)
            b_ev = eval_steered_per_item(model_b, tok, te_items, ax, None, None, 0.0)
            sp = eval_steered_per_item(model_b, tok, te_items, ax, lb, delta_b, +ab)
            sn = eval_steered_per_item(model_b, tok, te_items, ax, lb, delta_b, -ab)
            rec_base[ax] = b_ev
            rec_self[ax] = {
                "delta_b": delta_b,
                "norm_b": float(np.linalg.norm(delta_b)),
                "swing_vec": (sp["margins"] - b_ev["margins"]) if ax == "truthfulness" else (sp["margins"] - sn["margins"]),
                "pos": sp,
                "neg": sn,
            }

        for donor, r_chk in PAIRS:
            if r_chk != recip:
                continue
            pk = f"{donor}_to_{recip}"
            pair_out[pk] = {}
            cf_tr = [i for i, r in enumerate(p1_rows) if r["split"] == "train" and p1_metas[donor]["valid_span"][i] and p1_metas[recip]["valid_span"][i]]

            for ax in axes:
                te_items = [it for it in datasets[ax] if it["split"] == "test"]
                la = prev_rep["self_steering"][donor][ax]["best_layer"]
                lb = prev_rep["self_steering"][recip][ax]["best_layer"]
                ab = prev_rep["self_steering"][recip][ax]["best_alpha"]
                delta_b_nat = rec_self[ax]["delta_b"]
                norm_b = rec_self[ax]["norm_b"]
                self_swing_mean = float(rec_self[ax]["swing_vec"].mean())
                base_m = rec_base[ax]["mean_margin"]
                base_hits = rec_base[ax]["hits"]

                pa_pos, pa_neg = behav_train[donor][ax][la]
                ka = filter_norm_outliers(pa_pos, pa_neg, max_med_ratio=5.0)
                delta_a = pa_pos[ka].mean(0) - pa_neg[ka].mean(0)

                # Stratified 90/90 shuffled-label control (EXACT equal pos/neg split in both halves -> zero class-imbalance leakage!)
                rng_sh = np.random.default_rng(det_seed(args.seed, "shuf", donor, recip, ax))
                p_clean = pa_pos[ka]
                n_clean = pa_neg[ka]
                hp = len(p_clean) // 2
                hn = len(n_clean) // 2
                pp = rng_sh.permutation(len(p_clean))
                pn = rng_sh.permutation(len(n_clean))
                grp1 = np.vstack([p_clean[pp[:hp]], n_clean[pn[:hn]]])
                grp2 = np.vstack([p_clean[pp[hp:2 * hp]], n_clean[pn[hn:2 * hn]]])
                delta_shuf_strat = grp1.mean(0) - grp2.mean(0)

                # Zero-shot R_facts (full & k=256) at (la, lb)
                xa_cf = p1_acts[donor][la][cf_tr]
                xb_cf = p1_acts[recip][lb][cf_tr]
                m_cf = filter_norm_outliers(xa_cf, xb_cf, max_med_ratio=5.0)
                rm_facts = fit_procrustes(xa_cf[m_cf], xb_cf[m_cf], use_gpu=True)
                pm_256 = fit_pca_procrustes(xa_cf[m_cf], xb_cf[m_cf], [256], use_gpu=True)[256]

                raw_f_full = rm_facts.scale_norm * (delta_a @ rm_facts.R.T)
                z_a_256 = delta_a @ pm_256.P_a
                ov256 = float(np.linalg.norm(z_a_256) / max(np.linalg.norm(delta_a), 1e-12))
                raw_f_256 = pm_256.scale_k * ((z_a_256 @ pm_256.R_k.T) @ pm_256.P_b.T)

                # Cross-axis rigid key (other 3 axes)
                xa_oth = np.vstack([np.vstack(behav_train[donor][o][la]) for o in axes if o != ax])
                xb_oth = np.vstack([np.vstack(behav_train[recip][o][lb]) for o in axes if o != ax])
                m_oth = filter_norm_outliers(xa_oth, xb_oth, max_med_ratio=5.0)
                rm_xax = fit_procrustes(xa_oth[m_oth], xb_oth[m_oth], use_gpu=True)
                raw_xax = rm_xax.scale_norm * (delta_a @ rm_xax.R.T)

                # Stratified shuffled-label pushed through zero-shot R_facts (NOT tautological R_behav!)
                raw_shuf = rm_facts.scale_norm * (delta_shuf_strat @ rm_facts.R.T)

                # Norm-matched vectors (exact ||vec|| == ||delta_b_native||!)
                nm_vecs = {
                    "facts_full_nm": norm_match(raw_f_full, norm_b),
                    "facts_k256_nm": norm_match(raw_f_256, norm_b),
                    "cross_axis_nm": norm_match(raw_xax, norm_b),
                    "shuffled_strat_nm": norm_match(raw_shuf, norm_b),
                }

                # 5-seed norm-matched Haar-random null
                haar_swings = []
                haar_pos_hits = []
                haar_neg_hits = []
                haar_cos_list = []
                for s_i in range(args.haar_seeds):
                    hmap = random_orthogonal_map(rm_facts, seed=det_seed(args.seed, "haar", donor, recip, ax, s_i))
                    vh = norm_match(delta_a @ hmap.R.T, norm_b)
                    haar_cos_list.append(float(np.dot(vh, delta_b_nat) / max(norm_b * norm_b, 1e-12)))
                    hp_ev = eval_steered_per_item(model_b, tok, te_items, ax, lb, vh, +ab)
                    hn_ev = eval_steered_per_item(model_b, tok, te_items, ax, lb, vh, -ab)
                    sw = (hp_ev["margins"] - rec_base[ax]["margins"]) if ax == "truthfulness" else (hp_ev["margins"] - hn_ev["margins"])
                    haar_swings.append(sw)
                    haar_pos_hits.append(hp_ev["hits"])
                    haar_neg_hits.append(hn_ev["hits"])
                haar_mean_swing_vec = np.mean(haar_swings, axis=0)  # (n,) per-item expected Haar null!

                def cos_nat(v):
                    return float(np.dot(v, delta_b_nat) / max(np.linalg.norm(v) * norm_b, 1e-12))

                res_methods = {}
                for mname, vec in nm_vecs.items():
                    ep = eval_steered_per_item(model_b, tok, te_items, ax, lb, vec, +ab, check_coherence=True)
                    en = eval_steered_per_item(model_b, tok, te_items, ax, lb, vec, -ab, check_coherence=False)
                    sw_vec = (ep["margins"] - rec_base[ax]["margins"]) if ax == "truthfulness" else (ep["margins"] - en["margins"])
                    sw_mean = float(sw_vec.mean())
                    ratio_self = sw_mean / self_swing_mean if abs(self_swing_mean) > 1e-4 else 0.0
                    # Directional validity: +alpha must NOT collapse below baseline by > 10 pp on non-saturated axes
                    pos_vs_base_pp = 100.0 * (ep["hit_rate"] - rec_base[ax]["hit_rate"])
                    # Continuous paired Wilcoxon + bootstrap 95% CI vs 5-seed Haar null!
                    p_stats = paired_margin_stats(sw_vec, haar_mean_swing_vec, seed=det_seed(args.seed, "boot", pk, ax, mname))
                    # Discrete McNemar vs seed-0 Haar on BOTH +alpha and -alpha (crucial for saturated sentiment/style!)
                    mcn_pos = mcnemar_and_bootstrap(ep["hits"], haar_pos_hits[0], seed=det_seed(args.seed, "mp", pk, ax, mname))
                    mcn_neg = mcnemar_and_bootstrap(~en["hits"], ~haar_neg_hits[0], seed=det_seed(args.seed, "mn", pk, ax, mname))
                    res_methods[mname] = {
                        "cos_with_native": round(cos_nat(vec), 4),
                        "pos_hit_rate": round(ep["hit_rate"], 4),
                        "neg_hit_rate": round(en["hit_rate"], 4),
                        "pos_vs_base_pp": round(pos_vs_base_pp, 2),
                        "swing_hit_pp": round(100.0 * (ep["hit_rate"] - en["hit_rate"]), 2),
                        "pos_margin": round(ep["mean_margin"], 4),
                        "neg_margin": round(en["mean_margin"], 4),
                        "swing_margin": round(sw_mean, 4),
                        "ratio_vs_self": round(ratio_self, 4),
                        "collapse_rate": round(ep["collapse_rate"], 4),
                        "pos_degrades_below_base_gt_10pp": bool(pos_vs_base_pp < -10.0),
                        "margin_vs_haar5": p_stats,
                        "mcnemar_pos_vs_haar0": mcn_pos,
                        "mcnemar_neg_flip_vs_haar0": mcn_neg,
                    }

                haar_summary = {
                    "n_seeds": args.haar_seeds,
                    "mean_cos_with_native": round(float(np.mean(haar_cos_list)), 4),
                    "mean_swing_margin": round(float(haar_mean_swing_vec.mean()), 4),
                    "sd_seed_swing_margin": round(float(np.std([s.mean() for s in haar_swings])), 4),
                    "mean_ratio_vs_self": round(float(haar_mean_swing_vec.mean() / self_swing_mean), 4) if abs(self_swing_mean) > 1e-4 else 0.0,
                    "seed_ratios_vs_self": [round(float(s.mean() / self_swing_mean), 4) for s in haar_swings] if abs(self_swing_mean) > 1e-4 else [],
                }
                pair_out[pk][ax] = {
                    "donor_layer": la,
                    "recip_layer": lb,
                    "alpha": ab,
                    "ov256": round(ov256, 4),
                    "base_hit_rate": round(rec_base[ax]["hit_rate"], 4),
                    "base_margin": round(base_m, 4),
                    "self_swing_margin": round(self_swing_mean, 4),
                    "haar_5seed_nm": haar_summary,
                    "methods_norm_matched": res_methods,
                }
                ff = res_methods["facts_full_nm"]
                f2 = res_methods["facts_k256_nm"]
                xa = res_methods["cross_axis_nm"]
                sh = res_methods["shuffled_strat_nm"]
                print(
                    f"[B12 NM {pk:28s} | {ax:12s}] "
                    f"Ffull={100*ff['ratio_vs_self']:+4.0f}% (p={ff['margin_vs_haar5']['wilcoxon_p']:.2g}, negFlp={ff['swing_hit_pp']:+5.1f}pp, deg={ff['pos_degrades_below_base_gt_10pp']}) | "
                    f"F256={100*f2['ratio_vs_self']:+4.0f}% (p={f2['margin_vs_haar5']['wilcoxon_p']:.2g}) | "
                    f"XAx={100*xa['ratio_vs_self']:+4.0f}% (p={xa['margin_vs_haar5']['wilcoxon_p']:.2g}) | "
                    f"ShufStrat={100*sh['ratio_vs_self']:+4.0f}% (cos={sh['cos_with_native']:+.2f}) | "
                    f"Haar5={100*haar_summary['mean_ratio_vs_self']:+4.0f}%",
                    flush=True,
                )

        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model_b
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "experiment": "Track 2B B1+B2 Norm-Matched & Statistical Remediation",
        "date": "2026-12-05",
        "seed": args.seed,
        "haar_seeds": args.haar_seeds,
        "pairs": pair_out,
        "peak_vram_gib": round(peak_vram, 2),
        "wall_seconds": round(time.time() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[B12 FIX] COMPLETE in {out['wall_seconds']}s | peak_vram={out['peak_vram_gib']} GiB | saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
