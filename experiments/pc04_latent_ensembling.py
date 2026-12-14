#!/usr/bin/env python3
"""Phase 4 (PC-04): Mind-to-Mind Core_256 Latent Ensembling on CounterFact (3,051 val / 3,052 test).

Pre-registered plan: docs/phase4-plan.md
Tests whether blending 512-byte canonical Core_256 latent representations across Llama-3.1-8B,
Mistral-7B-v0.3, and Qwen2.5-7B produces a genuine net accuracy gain over standalone host models
and pure replacement (w_B = 0), compared head-to-head against fair blind cross-tokenizer output
ensembling (Seq-Prob-Avg, Seq-LogProb-Avg, Tok-Prob-Avg, Tok-LogProb-Avg) and mandatory matched
negative controls (5-seed Haar Core_256 blend, target-disjoint shuffled-donor blend, self-damping).

Zero new downloads — uses warm Phase 1 CounterFact activations and BF16 models.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from platos_core.platos_key_math import (
    _haar_orthogonal,
    cluster_bootstrap_diff,
    filter_norm_outliers,
    filter_norm_outliers_multi,
    fit_generalized_procrustes,
    fit_procrustes,
    holm_bonferroni,
    mcnemar_and_bootstrap,
)
from wf24_platos_key_phase1 import (
    find_subject_final_token,
    greedy_generate_from_prefill,
    is_collapsed,
    matches_target,
)

MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]

MODEL_REVISIONS = {
    "qwen25-7b": "Qwen/Qwen2.5-7B@d14972939875",
    "llama31-8b": "NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8",
    "mistral-7b-v03": "mistralai/Mistral-7B-v0.3@caa1feb0e54d",
}

# Phase 2 Track 2A canonical single-layer recipient hub & donor-optimal encoder layers (selected on Phase 1 val)
SYM_LAYERS = {
    "qwen25-7b": 12,
    "llama31-8b": 7,
    "mistral-7b-v03": 9,
}
ENC_LAYERS = {
    "qwen25-7b": 14,
    "llama31-8b": 17,
    "mistral-7b-v03": 9,
}

# Phase 1 val-optimal full-rank pairwise layers (donor -> recip)
P1_FULL_LAYERS = {
    ("mistral-7b-v03", "llama31-8b"): (9, 7),
    ("qwen25-7b", "llama31-8b"): (16, 7),
    ("qwen25-7b", "mistral-7b-v03"): (14, 9),
    ("llama31-8b", "qwen25-7b"): (17, 10),
    ("llama31-8b", "mistral-7b-v03"): (17, 9),
    ("mistral-7b-v03", "qwen25-7b"): (9, 10),
}

# Pre-registered 3-way simplex grid: (w_host, w_donor1, w_donor2)
SIMPLEX_GRID = [
    (0.80, 0.10, 0.10),
    (0.70, 0.15, 0.15),
    (0.60, 0.20, 0.20),
    (0.50, 0.25, 0.25),
    (0.40, 0.30, 0.30),
    (0.34, 0.33, 0.33),
    (0.50, 0.35, 0.15),
    (0.50, 0.15, 0.35),
    (0.40, 0.45, 0.15),
    (0.40, 0.15, 0.45),
    (0.30, 0.50, 0.20),
    (0.30, 0.20, 0.50),
    (0.20, 0.40, 0.40),
    (0.20, 0.60, 0.20),
    (0.20, 0.20, 0.60),
]

PURE_DONOR_GRID = [
    (0.00, 0.50, 0.50),
    (0.00, 0.70, 0.30),
    (0.00, 0.30, 0.70),
]

PAIRWISE_W_GRID = [0.15, 0.30, 0.45, 0.60, 0.75, 1.00]


def det_seed(base: int, *parts) -> int:
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def get_provenance(models_root: str, dataset_path: str, git_hash_arg: str) -> dict:
    git_hash = git_hash_arg
    if git_hash == "unknown":
        try:
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except Exception:
            pass
    gpu_temp = None
    try:
        gpu_temp = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        pass
    model_info = {}
    for m in MODELS:
        cfg_p = Path(models_root) / m / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
            model_info[m] = {
                "revision": MODEL_REVISIONS[m],
                "path": str(Path(models_root) / m),
                "hidden_size": cfg.get("hidden_size"),
                "num_layers": cfg.get("num_hidden_layers"),
                "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest()[:16],
            }
    from platos_core import platos_key_math as _pkm
    sp = Path(__file__)
    math_p = Path(_pkm.__file__).resolve()
    ds_p = Path(dataset_path)
    return {
        "argv": sys.argv,
        "git_hash": git_hash,
        "script_path": sp.name,
        "script_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
        "math_lib_sha256": hashlib.sha256(math_p.read_bytes()).hexdigest() if math_p.exists() else None,
        "dataset_sha256": hashlib.sha256(ds_p.read_bytes()).hexdigest()[:16] if ds_p.exists() else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_temp_c": gpu_temp,
        "models": model_info,
    }


def extract_first_span(gen_text: str) -> str:
    """Extract clean first entity span from a 6-token greedy generation (up to punctuation or 3 words)."""
    s = gen_text.strip()
    if not s:
        return ""
    s = re.split(r"[\n\r.,;:!?()\[\]\"']", s, maxsplit=1)[0].strip()
    words = s.split()
    return " ".join(words[:3]).strip()


def norm_word(tok_str: str) -> str:
    s = tok_str.strip().lower()
    s = re.sub(r"^[^\w]+|[^\w]+$", "", s)
    return s


def load_model_and_tokenizer(model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    return model, tok


def prepare_tokenized(tok, rows: list[dict], indices: list[int]) -> tuple[list[list[int]], list[int]]:
    tok_ids, s_idxs = [], []
    for idx in indices:
        r = rows[idx]
        ids, s_i, _ = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        s_idxs.append(s_i)
    return tok_ids, s_idxs


def run_standalone_pass(
    model,
    tok,
    rows: list[dict],
    indices: list[int],
    tok_ids: list[list[int]],
    batch_size: int = 64,
    max_new_tokens: int = 6,
) -> dict:
    """Single standalone pass capturing greedy generation, accuracy, step-0 p1, entropy H, and top-20 word probs."""
    pad_id = tok.pad_token_id
    hits, collapses, gens, spans = [], [], [], []
    p1_list, ent_list, top20_list = [], [], []

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            b_idx = indices[start:start + batch_size]
            b_toks = tok_ids[start:start + batch_size]
            max_len = max(len(x) for x in b_toks)
            bs = len(b_idx)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device="cuda:0")
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda:0")
            for bi, seq in enumerate(b_toks):
                pad = max_len - len(seq)
                input_ids[bi, pad:] = torch.tensor(seq, dtype=torch.long, device="cuda:0")
                attn_mask[bi, pad:] = 1

            # Step-0 logits + KV cache for exact greedy decoding
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            logits0 = out.logits[:, -1, :].float()
            probs0 = torch.softmax(logits0, dim=-1)
            logp0 = torch.log_softmax(logits0, dim=-1)
            ent = -(probs0 * logp0).sum(dim=-1).cpu().numpy()
            topv, topi = torch.topk(probs0, k=20, dim=-1)
            topv_np = topv.cpu().numpy()
            topi_np = topi.cpu().numpy()

            # Continue greedy generation from step-0 cache
            past = out.past_key_values
            next_tok = logits0.argmax(dim=-1, keepdim=True)
            gen_toks = [next_tok]
            cur_mask = attn_mask
            for _ in range(max_new_tokens - 1):
                cur_mask = torch.cat([cur_mask, torch.ones((bs, 1), dtype=torch.long, device="cuda:0")], dim=1)
                out = model(input_ids=next_tok, attention_mask=cur_mask, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_toks.append(next_tok)
            gen_ids = torch.cat(gen_toks, dim=1)
            decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)

            for bi, ridx in enumerate(b_idx):
                g = decoded[bi]
                tgt = rows[ridx]["target_true"]
                ok = matches_target(g, tgt)
                col = (not ok) and is_collapsed(g)
                hits.append(bool(ok))
                collapses.append(bool(col))
                gens.append(g)
                spans.append(extract_first_span(g))
                p1_list.append(float(topv_np[bi, 0]))
                ent_list.append(float(ent[bi]))
                # Aggregate top-20 tokens by normalized word
                wdict: dict[str, float] = {}
                for k_i in range(20):
                    w = norm_word(tok.decode([int(topi_np[bi, k_i])], skip_special_tokens=True))
                    if w:
                        wdict[w] = wdict.get(w, 0.0) + float(topv_np[bi, k_i])
                top20_list.append(wdict)

    return {
        "acc": float(np.mean(hits)),
        "collapse_rate": float(np.mean(collapses)),
        "hits": hits,
        "gens": gens,
        "spans": spans,
        "p1": p1_list,
        "entropy": ent_list,
        "top20": top20_list,
    }


def score_candidate_sequences(
    model,
    tok,
    rows: list[dict],
    indices: list[int],
    cand_pools: list[list[str]],
    batch_size: int = 64,
) -> list[dict[str, float]]:
    """Compute exact multi-token teacher-forced log P_M(cand | prompt) for every candidate in cand_pools.
    Only runs forward passes on prompts with >= 2 distinct candidates.
    """
    pad_id = tok.pad_token_id
    results: list[dict[str, float]] = [{} for _ in range(len(indices))]
    jobs: list[tuple[int, str, list[int], int]] = []  # (item_pos, cand, full_ids, score_start)

    for pos, (ridx, cands) in enumerate(zip(indices, cand_pools)):
        if len(cands) <= 1:
            if len(cands) == 1:
                results[pos][cands[0].strip().lower()] = 0.0
            continue
        prompt = rows[ridx]["prompt"]
        p_ids = tok.encode(prompt, add_special_tokens=True)
        for c in cands:
            ck = c.strip().lower()
            if not c:
                results[pos][ck] = -100.0
                continue
            f_ids = tok.encode(prompt + " " + c, add_special_tokens=True)
            # Find longest common prefix to handle BPE/SPM boundary cleanly
            lcp = 0
            lim = min(len(p_ids), len(f_ids))
            while lcp < lim and p_ids[lcp] == f_ids[lcp]:
                lcp += 1
            if lcp >= len(f_ids):
                results[pos][ck] = -100.0
                continue
            jobs.append((pos, ck, f_ids, lcp))

    with torch.no_grad():
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            max_len = max(len(j[2]) for j in batch)
            bs = len(batch)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device="cuda:0")
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda:0")
            for bi, (_, _, f_ids, _) in enumerate(batch):
                pad = max_len - len(f_ids)
                input_ids[bi, pad:] = torch.tensor(f_ids, dtype=torch.long, device="cuda:0")
                attn_mask[bi, pad:] = 1
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            for bi, (pos, c, f_ids, lcp) in enumerate(batch):
                pad = max_len - len(f_ids)
                # Position t predicts token f_ids[t+1]; we want tokens lcp .. len(f_ids)-1
                lp_sum = 0.0
                for tok_pos in range(lcp, len(f_ids)):
                    if tok_pos == 0:
                        continue
                    lp_sum += float(log_probs[bi, pad + tok_pos - 1, f_ids[tok_pos]].item())
                results[pos][c] = lp_sum

    return results


def run_patched_generation(
    model,
    tok,
    rows: list[dict],
    indices: list[int],
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    layer_b: int,
    patch_vectors: np.ndarray,
    batch_size: int = 64,
    max_new_tokens: int = 6,
    capture_top20: bool = False,
) -> dict:
    """Prefill-only residual patching at (layer_b, subj_tok_idx), returning exact accuracy, collapse, hits."""
    pad_id = tok.pad_token_id
    patch_state = {"cols": None, "vecs": None, "fired": False}

    def hook_fn(module, inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.shape[1] <= 1:
            return output
        h = hidden.clone()
        cols = patch_state["cols"]
        vecs = patch_state["vecs"].to(device=h.device, dtype=h.dtype)
        b_arange = torch.arange(h.shape[0], device=h.device)
        h[b_arange, cols, :] = vecs
        patch_state["fired"] = True
        return (h,) + output[1:] if is_tuple else h

    handle = model.model.layers[layer_b].register_forward_hook(hook_fn)
    hits, collapses = [], []
    top20_out = [] if capture_top20 else None
    gens_out = [] if capture_top20 else None

    try:
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                b_idx = indices[start:start + batch_size]
                b_toks = tok_ids[start:start + batch_size]
                b_sidx = subj_idxs[start:start + batch_size]
                max_len = max(len(x) for x in b_toks)
                bs = len(b_idx)
                input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device="cuda:0")
                attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda:0")
                cols = torch.empty(bs, dtype=torch.long, device="cuda:0")
                for bi, (seq, s_i) in enumerate(zip(b_toks, b_sidx)):
                    pad = max_len - len(seq)
                    input_ids[bi, pad:] = torch.tensor(seq, dtype=torch.long, device="cuda:0")
                    attn_mask[bi, pad:] = 1
                    cols[bi] = pad + s_i

                patch_state["cols"] = cols
                patch_state["vecs"] = torch.from_numpy(patch_vectors[start:start + bs].astype(np.float32))
                patch_state["fired"] = False

                if capture_top20:
                    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
                    assert patch_state["fired"], "Patch hook did not fire!"
                    logits0 = out.logits[:, -1, :].float()
                    probs0 = torch.softmax(logits0, dim=-1)
                    topv, topi = torch.topk(probs0, k=20, dim=-1)
                    topv_np, topi_np = topv.cpu().numpy(), topi.cpu().numpy()
                    past = out.past_key_values
                    next_tok = logits0.argmax(dim=-1, keepdim=True)
                    gen_toks = [next_tok]
                    cur_mask = attn_mask
                    for _ in range(max_new_tokens - 1):
                        cur_mask = torch.cat([cur_mask, torch.ones((bs, 1), dtype=torch.long, device="cuda:0")], dim=1)
                        out = model(input_ids=next_tok, attention_mask=cur_mask, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        gen_toks.append(next_tok)
                    gen_ids = torch.cat(gen_toks, dim=1)
                    decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
                    for bi in range(bs):
                        wdict: dict[str, float] = {}
                        for k_i in range(20):
                            w = norm_word(tok.decode([int(topi_np[bi, k_i])], skip_special_tokens=True))
                            if w:
                                wdict[w] = wdict.get(w, 0.0) + float(topv_np[bi, k_i])
                        top20_out.append(wdict)
                        gens_out.append(decoded[bi])
                else:
                    gen_ids = greedy_generate_from_prefill(model, input_ids, attn_mask, max_new_tokens=max_new_tokens)
                    assert patch_state["fired"], "Patch hook did not fire!"
                    decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)

                for bi, ridx in enumerate(b_idx):
                    g = decoded[bi]
                    ok = matches_target(g, rows[ridx]["target_true"])
                    col = (not ok) and is_collapsed(g)
                    hits.append(bool(ok))
                    collapses.append(bool(col))
    finally:
        handle.remove()

    res = {
        "acc": float(np.mean(hits)),
        "hits_count": int(sum(hits)),
        "n": len(hits),
        "collapse_rate": float(np.mean(collapses)),
        "hits": hits,
    }
    if capture_top20:
        res["top20"] = top20_out
        res["gens"] = gens_out
    return res


def blend_core_vectors(
    node_b,
    h_b: np.ndarray,
    u_b: np.ndarray,
    h_b_perp: np.ndarray,
    donor_us: list[np.ndarray],
    donor_ok_masks: list[np.ndarray],
    weights_per_row: np.ndarray,  # shape (N, 1 + len(donor_us)): col 0 = host, cols 1.. = donors
    mode: str = "linear",
    fp16_wire: bool = False,
) -> tuple[np.ndarray, int]:
    """Subspace-preserving Core_256 blend with train-only online attention-sink guard.

    Preserves h_b_perp (3,840-D orthogonal complement) 100% untouched.
    When any donor triggers the train-only >5x median norm guard on row i, that donor's weight is
    zeroed on row i and the remaining weights are renormalized (falling back to pure host if all donors fail).
    """
    N = h_b.shape[0]
    W = np.asarray(weights_per_row, dtype=np.float64).copy()
    n_guarded = 0
    for d_i, ok_mask in enumerate(donor_ok_masks):
        bad = ~ok_mask
        if np.any(bad):
            n_guarded += int(bad.sum())
            W[bad, 1 + d_i] = 0.0
    row_sums = W.sum(axis=1, keepdims=True)
    zero_rows = (row_sums[:, 0] <= 1e-12)
    if np.any(zero_rows):
        W[zero_rows, :] = 0.0
        W[zero_rows, 0] = 1.0
        row_sums = W.sum(axis=1, keepdims=True)
    W = W / row_sums

    u_out = W[:, 0:1] * u_b
    for d_i, u_d in enumerate(donor_us):
        if fp16_wire:
            u_use = u_d.astype(np.float16).astype(np.float64)
        else:
            u_use = u_d
        u_out = u_out + W[:, 1 + d_i:2 + d_i] * u_use

    if mode == "norm_matched":
        n_b = np.linalg.norm(u_b, axis=1, keepdims=True)
        n_o = np.linalg.norm(u_out, axis=1, keepdims=True)
        u_out = u_out * (n_b / np.maximum(n_o, 1e-12))

    return node_b.decode(u_out) + h_b_perp, n_guarded


def build_target_disjoint_perm(rows: list[dict], indices: list[int], seed: int) -> np.ndarray:
    """Deterministic permutation where perm[i] has a strictly different target_true from indices[i]."""
    rng = random.Random(seed)
    n = len(indices)
    tgts = [rows[idx]["target_true"].strip().lower() for idx in indices]
    perm = list(range(n))
    for i in range(n):
        found = None
        for _ in range(40):
            j = rng.randrange(n)
            if j != i and tgts[j] != tgts[i]:
                found = j
                break
        if found is None:
            for j in range(n):
                if j != i and tgts[j] != tgts[i]:
                    found = j
                    break
        perm[i] = found if found is not None else (i + 1) % n
    return np.array(perm, dtype=np.int64)


def quadrant_breakdown(
    hits_ens: list[bool],
    hits_host: list[bool],
    hits_donors: list[list[bool]],
) -> dict:
    """Four-quadrant accuracy breakdown: All Right, Host Only, Donor(s) Only, All Wrong (super-additive)."""
    e = np.asarray(hits_ens, dtype=bool)
    h = np.asarray(hits_host, dtype=bool)
    d_any = np.zeros_like(h)
    for dh in hits_donors:
        d_any |= np.asarray(dh, dtype=bool)
    quads = {
        "both_or_all_right": h & d_any,
        "host_only_right": h & (~d_any),
        "donor_only_right": (~h) & d_any,
        "all_wrong": (~h) & (~d_any),
    }
    out = {}
    for k, m in quads.items():
        cnt = int(m.sum())
        ok = int(e[m].sum()) if cnt > 0 else 0
        out[k] = {"n": cnt, "correct": ok, "acc": float(ok / cnt) if cnt > 0 else 0.0}
    return out


def eval_output_ensemble(
    rows: list[dict],
    indices: list[int],
    cand_pools: list[list[str]],
    seq_lps: dict[str, list[dict[str, float]]],
    top20s: dict[str, list[dict[str, float]]],
    models_in_ens: list[str],
    val_rows_mask: bool = False,
    weights_grid: list[tuple[float, ...]] | None = None,
    fixed_weights: tuple[float, ...] | None = None,
    mode: str = "seq_logprob",
) -> dict:
    """Evaluate fair blind cross-tokenizer output ensembling (Prob-Avg or LogProb-Avg)."""
    n = len(indices)

    def score_with_w(ws: tuple[float, ...]) -> list[bool]:
        hits = []
        for pos, ridx in enumerate(indices):
            tgt = rows[ridx]["target_true"]
            if mode.startswith("seq_"):
                cands = cand_pools[pos]
                if not cands:
                    hits.append(False)
                    continue
                if len(cands) == 1:
                    best_c = cands[0]
                else:
                    best_c, best_s = cands[0], -1e18
                    for c in cands:
                        ck = c.strip().lower()
                        if mode == "seq_logprob":
                            s = sum(w * seq_lps[m][pos].get(ck, -100.0) for w, m in zip(ws, models_in_ens))
                        else:
                            s = sum(w * math.exp(max(seq_lps[m][pos].get(ck, -100.0), -80.0)) for w, m in zip(ws, models_in_ens))
                        if s > best_s:
                            best_s, best_c = s, c
                hits.append(bool(matches_target(best_c, tgt)))
            else:
                # Top-20 step-0 surface word distribution
                all_words = set()
                for m in models_in_ens:
                    all_words.update(top20s[m][pos].keys())
                if not all_words:
                    hits.append(False)
                    continue
                best_w, best_s = "", -1e18
                for wd in all_words:
                    if mode == "tok_logprob":
                        s = sum(w * math.log(max(top20s[m][pos].get(wd, 1e-6), 1e-6)) for w, m in zip(ws, models_in_ens))
                    else:
                        s = sum(w * top20s[m][pos].get(wd, 0.0) for w, m in zip(ws, models_in_ens))
                    if s > best_s:
                        best_s, best_w = s, wd
                # Compare normalized first word of target against best_w
                tgt_first = norm_word(tgt.strip().split()[0]) if tgt.strip() else ""
                hits.append(bool(best_w == tgt_first and tgt_first != ""))
        return hits

    if fixed_weights is not None:
        h = score_with_w(fixed_weights)
        return {"weights": list(fixed_weights), "acc": float(np.mean(h)), "hits_count": int(sum(h)), "n": n, "hits": h}

    assert weights_grid is not None
    best_w, best_h, best_acc = None, None, -1.0
    for ws in weights_grid:
        h = score_with_w(ws)
        acc = float(np.mean(h))
        if acc > best_acc:
            best_acc, best_w, best_h = acc, ws, h
    return {"weights": list(best_w), "acc": best_acc, "hits_count": int(sum(best_h)), "n": n, "hits": best_h}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc04_latent_ensembling_report.json"))
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--cooldown-s", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--git-hash", default="unknown")
    args = ap.parse_args()

    t_global = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Cap PyTorch CPU threads to prevent CPU thermal spikes during SVD/load steps
    torch.set_num_threads(2)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    act_root = Path(args.activations_root)
    metas = {m: json.loads((act_root / m / "meta.json").read_text()) for m in MODELS}

    # Strictly subject-disjoint splits across all 3 models
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in MODELS)]
    val_idx = [i for i, r in enumerate(rows) if r["split"] == "val" and all(metas[m]["valid_span"][i] for m in MODELS)]
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test" and all(metas[m]["valid_span"][i] for m in MODELS)]

    subj_tr = {rows[i]["subj_norm"] for i in train_idx}
    subj_va = {rows[i]["subj_norm"] for i in val_idx}
    subj_te = {rows[i]["subj_norm"] for i in test_idx}
    assert len(subj_tr & subj_va) == 0 and len(subj_tr & subj_te) == 0 and len(subj_va & subj_te) == 0
    val_clusters = [rows[i]["subj_norm"] for i in val_idx]
    test_clusters = [rows[i]["subj_norm"] for i in test_idx]
    print(f"[PC-04] Valid splits: train={len(train_idx)}, val={len(val_idx)} ({len(subj_va)} subjs), test={len(test_idx)} ({len(subj_te)} subjs)", flush=True)

    # Load required cached activations into CPU RAM
    needed_layers: dict[str, set[int]] = {m: {SYM_LAYERS[m], ENC_LAYERS[m]} for m in MODELS}
    for (ma, mb), (la, lb) in P1_FULL_LAYERS.items():
        needed_layers[ma].add(la)
        needed_layers[mb].add(lb)
    acts = {
        m: {L: torch.load(act_root / m / f"layer_{L}.pt", map_location="cpu").numpy().astype(np.float32) for L in sorted(needed_layers[m])}
        for m in MODELS
    }

    # Fit 3-way Canonical Core_256 strictly on train_idx after joint train-only 5x median outlier filter
    raw_sym_tr = {m: acts[m][SYM_LAYERS[m]][train_idx] for m in MODELS}
    raw_enc_tr = {m: acts[m][ENC_LAYERS[m]][train_idx] for m in MODELS}
    joint_tr = {f"sym_{m}": raw_sym_tr[m] for m in MODELS}
    for m in MODELS:
        joint_tr[f"enc_{m}"] = raw_enc_tr[m]
    mask_tr = filter_norm_outliers_multi(joint_tr, max_med_ratio=5.0)
    core = fit_generalized_procrustes({m: raw_sym_tr[m][mask_tr] for m in MODELS}, k=args.k, n_iter=40, use_gpu=True)
    enc_nodes = {m: core.attach_encoder(f"enc_{m}", raw_enc_tr[m][mask_tr], use_gpu=True) for m in MODELS}
    print(
        f"[PC-04] Fitted Core_{args.k}: train_kept={int(mask_tr.sum())}/{len(train_idx)}, "
        f"iters={core.iterations}, R2={ {k: round(v, 4) for k, v in core.mean_r2_to_consensus.items()} }",
        flush=True,
    )

    # Train-only online attention-sink thresholds (5x train median norm per encoder layer & full-rank layer)
    enc_train_thresh = {}
    for m in MODELS:
        norms = np.linalg.norm(raw_enc_tr[m], axis=1)
        enc_train_thresh[m] = float(5.0 * np.median(norms[norms > 0]))
    full_train_thresh = {}
    for (ma, mb), (la, lb) in P1_FULL_LAYERS.items():
        norms = np.linalg.norm(acts[ma][la][train_idx], axis=1)
        full_train_thresh[(ma, la)] = float(5.0 * np.median(norms[norms > 0]))

    # Pre-fit pairwise full-rank Procrustes maps strictly on train_idx (recall-filtered, train-only 5x outlier guard)
    full_maps = {}
    full_fit_stats = {}
    for (ma, mb), (la, lb) in P1_FULL_LAYERS.items():
        j_idx = [i for i in train_idx if metas[ma]["recalled"][i] and metas[mb]["recalled"][i]]
        xa = acts[ma][la][j_idx]
        xb = acts[mb][lb][j_idx]
        m_ok = filter_norm_outliers(xa, xb, max_med_ratio=5.0)
        full_maps[(ma, mb)] = fit_procrustes(xa[m_ok], xb[m_ok], use_gpu=True)
        full_fit_stats[f"{ma}_to_{mb}"] = {
            "la": la, "lb": lb, "n_joint": len(j_idx), "n_clean": int(m_ok.sum())
        }
    print(f"[PC-04] Fitted 6 pairwise full-rank Procrustes maps: {full_fit_stats}", flush=True)

    # Precompute encoded Core_256 coordinates & online outlier masks for val & test
    u_sym_val = {m: core.nodes[m].encode(acts[m][SYM_LAYERS[m]][val_idx]) for m in MODELS}
    u_sym_test = {m: core.nodes[m].encode(acts[m][SYM_LAYERS[m]][test_idx]) for m in MODELS}
    u_enc_val = {m: enc_nodes[m].encode(acts[m][ENC_LAYERS[m]][val_idx]) for m in MODELS}
    u_enc_test = {m: enc_nodes[m].encode(acts[m][ENC_LAYERS[m]][test_idx]) for m in MODELS}
    ok_enc_val = {m: np.linalg.norm(acts[m][ENC_LAYERS[m]][val_idx], axis=1) <= enc_train_thresh[m] for m in MODELS}
    ok_enc_test = {m: np.linalg.norm(acts[m][ENC_LAYERS[m]][test_idx], axis=1) <= enc_train_thresh[m] for m in MODELS}

    # Precompute target-disjoint shuffle permutations on test
    shuf_perms = {m: build_target_disjoint_perm(rows, test_idx, det_seed(args.seed, "shuf", m)) for m in MODELS}

    # =========================================================================
    # STAGE 1: Standalone passes for all 3 models (collects greedy spans, p1, H, top20)
    # =========================================================================
    peak_vram_overall = 0.0
    standalone = {"val": {}, "test": {}}
    for m in MODELS:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        model, tok = load_model_and_tokenizer(Path(args.models_root) / m)
        val_toks, _ = prepare_tokenized(tok, rows, val_idx)
        test_toks, _ = prepare_tokenized(tok, rows, test_idx)
        standalone["val"][m] = run_standalone_pass(model, tok, rows, val_idx, val_toks, batch_size=args.batch_size)
        standalone["test"][m] = run_standalone_pass(model, tok, rows, test_idx, test_toks, batch_size=args.batch_size)
        pv = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_vram_overall = max(peak_vram_overall, pv)
        print(
            f"[Stage 1] {m}: val_acc={standalone['val'][m]['acc']*100:.2f}% | "
            f"test_acc={standalone['test'][m]['acc']*100:.2f}% | peak_vram={pv:.2f} GiB | {time.time()-t0:.1f}s",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(min(args.cooldown_s, 10))

    # Build blind candidate pools C(p) strictly from models' own greedy spans (zero oracle injection!)
    def build_blind_pools(split: str, model_subset: list[str]) -> list[list[str]]:
        n = len(val_idx if split == "val" else test_idx)
        pools = []
        for pos in range(n):
            seen = {}
            for m in model_subset:
                sp = standalone[split][m]["spans"][pos]
                key = sp.strip().lower()
                if key and key not in seen:
                    seen[key] = sp
            pools.append(list(seen.values()))
        return pools

    cand_pools_3way = {"val": build_blind_pools("val", MODELS), "test": build_blind_pools("test", MODELS)}
    cand_pools_pair = {}
    for i, m1 in enumerate(MODELS):
        for m2 in MODELS[i + 1:]:
            key = f"{m1}__{m2}"
            cand_pools_pair[key] = {
                "val": build_blind_pools("val", [m1, m2]),
                "test": build_blind_pools("test", [m1, m2]),
            }

    # =========================================================================
    # STAGE 2: Per-host model load -> Sequence Scoring + Latent Ensembling (Tracks 4A & 4B)
    # =========================================================================
    seq_lps = {"val": {}, "test": {}}
    host_reports = {}
    hybrid_top20_test = {}
    hybrid_gens_test = {}

    for host in MODELS:
        t_host = time.time()
        donors = [m for m in MODELS if m != host]
        d1, d2 = donors[0], donors[1]
        torch.cuda.reset_peak_memory_stats()
        model, tok = load_model_and_tokenizer(Path(args.models_root) / host)
        val_toks, val_sidx = prepare_tokenized(tok, rows, val_idx)
        test_toks, test_sidx = prepare_tokenized(tok, rows, test_idx)

        # 2.1 Blind multi-token sequence scoring for 3-way candidate pool (which is a superset of all pairwise pools!)
        t_seq = time.time()
        seq_lps["val"][host] = score_candidate_sequences(model, tok, rows, val_idx, cand_pools_3way["val"], batch_size=args.batch_size)
        seq_lps["test"][host] = score_candidate_sequences(model, tok, rows, test_idx, cand_pools_3way["test"], batch_size=args.batch_size)
        print(f"[Stage 2:{host}] Blind sequence scoring done in {time.time()-t_seq:.1f}s", flush=True)

        # Precompute host Core_256 orthogonal complements h_b_perp
        lb = SYM_LAYERS[host]
        node_b = core.nodes[host]
        hb_val = acts[host][lb][val_idx]
        hb_test = acts[host][lb][test_idx]
        hb_perp_val = hb_val - node_b.decode(u_sym_val[host])
        hb_perp_test = hb_test - node_b.decode(u_sym_test[host])

        # ---------------------------------------------------------------------
        # 2.2 PRIMARY ENDPOINT: Track 4A 3-Way Canonical Core_256 Latent Ensemble
        # ---------------------------------------------------------------------
        val_3way_curve = []
        best_3way = {"val_acc": -1.0, "weights": None, "mode": None}
        for mode in ("linear", "norm_matched"):
            for ws in SIMPLEX_GRID:
                W_val = np.tile(np.array(ws, dtype=np.float64), (len(val_idx), 1))
                pvecs, n_gd = blend_core_vectors(
                    node_b, hb_val, u_sym_val[host], hb_perp_val,
                    [u_enc_val[d1], u_enc_val[d2]], [ok_enc_val[d1], ok_enc_val[d2]],
                    W_val, mode=mode,
                )
                r_v = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb, pvecs, batch_size=args.batch_size)
                val_3way_curve.append({"mode": mode, "weights": list(ws), "val_acc": r_v["acc"], "val_col": r_v["collapse_rate"]})
                if r_v["acc"] > best_3way["val_acc"]:
                    best_3way = {"val_acc": r_v["acc"], "weights": ws, "mode": mode}

        # Best pure-donor replacement (w_host = 0) selected on val
        best_pure_donor = {"val_acc": -1.0, "weights": None, "mode": best_3way["mode"]}
        for ws in PURE_DONOR_GRID:
            W_val = np.tile(np.array(ws, dtype=np.float64), (len(val_idx), 1))
            pvecs, _ = blend_core_vectors(
                node_b, hb_val, u_sym_val[host], hb_perp_val,
                [u_enc_val[d1], u_enc_val[d2]], [ok_enc_val[d1], ok_enc_val[d2]],
                W_val, mode=best_3way["mode"],
            )
            r_v = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb, pvecs, batch_size=args.batch_size)
            if r_v["acc"] > best_pure_donor["val_acc"]:
                best_pure_donor = {"val_acc": r_v["acc"], "weights": ws, "mode": best_3way["mode"]}

        # Evaluate 3-way winner ONCE on test (capture top20 for Hybrid!)
        W_te = np.tile(np.array(best_3way["weights"], dtype=np.float64), (len(test_idx), 1))
        pvecs_te, n_gd_te = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [ok_enc_test[d1], ok_enc_test[d2]],
            W_te, mode=best_3way["mode"],
        )
        res_3way_te = run_patched_generation(
            model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_te, batch_size=args.batch_size, capture_top20=True
        )
        hybrid_top20_test[host] = res_3way_te.pop("top20")
        hybrid_gens_test[host] = res_3way_te.pop("gens")

        # Exact FP16 512-byte wire check on test winner
        pvecs_fp16, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [ok_enc_test[d1], ok_enc_test[d2]],
            W_te, mode=best_3way["mode"], fp16_wire=True,
        )
        res_3way_fp16 = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_fp16, batch_size=args.batch_size)

        # Unguarded sensitivity check (no train-only outlier guard)
        pvecs_ungd, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [np.ones(len(test_idx), dtype=bool), np.ones(len(test_idx), dtype=bool)],
            W_te, mode=best_3way["mode"],
        )
        res_3way_ungd = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_ungd, batch_size=args.batch_size)

        # Pure donor replacement (w_host = 0) on test
        W_pure = np.tile(np.array(best_pure_donor["weights"], dtype=np.float64), (len(test_idx), 1))
        pvecs_pure, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [ok_enc_test[d1], ok_enc_test[d2]],
            W_pure, mode=best_pure_donor["mode"],
        )
        res_pure_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_pure, batch_size=args.batch_size)

        # Mandatory Negative Control 1: 5-seed Haar Core_256 blend (matched w*, mode*)
        haar5_accs, haar5_hits_list = [], []
        for s_i in range(5):
            Q1 = _haar_orthogonal(args.k, seed=det_seed(args.seed, "haar3way", host, d1, s_i))
            Q2 = _haar_orthogonal(args.k, seed=det_seed(args.seed, "haar3way", host, d2, s_i))
            pvecs_h, _ = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [u_enc_test[d1] @ Q1.T, u_enc_test[d2] @ Q2.T], [ok_enc_test[d1], ok_enc_test[d2]],
                W_te, mode=best_3way["mode"],
            )
            rh = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_h, batch_size=args.batch_size)
            haar5_accs.append(rh["acc"])
            haar5_hits_list.append(rh["hits"])
        haar5_mean_per_item = np.mean(np.asarray(haar5_hits_list, dtype=np.float64), axis=0)

        # Mandatory Negative Control 2: Target-disjoint shuffled-donor Core_256 blend
        pvecs_sh, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1][shuf_perms[d1]], u_enc_test[d2][shuf_perms[d2]]],
            [ok_enc_test[d1][shuf_perms[d1]], ok_enc_test[d2][shuf_perms[d2]]],
            W_te, mode=best_3way["mode"],
        )
        res_shuf_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_sh, batch_size=args.batch_size)

        # Mandatory Negative Control 3: Self-damping control (donor u = 0 inside Core_256;
        # note: under norm_matched this rescales cleanly back to standalone host B, whereas under linear it tests pure shrinkage)
        pvecs_dp, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [np.zeros_like(u_enc_test[d1]), np.zeros_like(u_enc_test[d2])],
            [np.ones(len(test_idx), dtype=bool), np.ones(len(test_idx), dtype=bool)],
            W_te, mode=best_3way["mode"],
        )
        res_damp_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvecs_dp, batch_size=args.batch_size)

        # Paired statistics for Primary 3-way endpoint
        hits_base = standalone["test"][host]["hits"]
        hits_3w = res_3way_te["hits"]
        mc_vs_base = mcnemar_and_bootstrap(hits_3w, hits_base, n_boot=2000, seed=det_seed(args.seed, "mc_base", host))
        cb_vs_base = cluster_bootstrap_diff(hits_3w, hits_base, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_base", host))
        cb_vs_haar5 = cluster_bootstrap_diff(hits_3w, haar5_mean_per_item, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_haar5", host))
        cb_vs_shuf = cluster_bootstrap_diff(hits_3w, res_shuf_te["hits"], test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_shuf", host))
        cb_vs_damp = cluster_bootstrap_diff(hits_3w, res_damp_te["hits"], test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_damp", host))
        cb_vs_pure = cluster_bootstrap_diff(hits_3w, res_pure_te["hits"], test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_pure", host))

        quad_3w = quadrant_breakdown(hits_3w, hits_base, [standalone["test"][d1]["hits"], standalone["test"][d2]["hits"]])
        quad_haar0 = quadrant_breakdown(haar5_hits_list[0], hits_base, [standalone["test"][d1]["hits"], standalone["test"][d2]["hits"]])
        # Mean All-Wrong rescue across all 5 Haar seeds
        all_wrong_mask = (~np.asarray(hits_base)) & (~np.asarray(standalone["test"][d1]["hits"])) & (~np.asarray(standalone["test"][d2]["hits"]))
        all_wrong_haar5_acc = float(haar5_mean_per_item[all_wrong_mask].mean()) if all_wrong_mask.any() else 0.0
        all_wrong_damp_acc = float(np.asarray(res_damp_te["hits"], dtype=np.float64)[all_wrong_mask].mean()) if all_wrong_mask.any() else 0.0

        print(
            f"[3-Way Core_256 -> {host}] base={standalone['test'][host]['acc']*100:.2f}% | "
            f"3way={res_3way_te['acc']*100:.2f}% (w={best_3way['weights']}, {best_3way['mode']}) | "
            f"fp16={res_3way_fp16['acc']*100:.2f}% | pure_donors={res_pure_te['acc']*100:.2f}% | "
            f"haar5={np.mean(haar5_accs)*100:.2f}% | shuf={res_shuf_te['acc']*100:.2f}% | damp={res_damp_te['acc']*100:.2f}% | "
            f"delta={cb_vs_base['diff']*100:+.2f}pp (CI [{cb_vs_base['ci95_lo']*100:+.2f}, {cb_vs_base['ci95_hi']*100:+.2f}])",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # 2.3 SECONDARY: Pairwise Core_256 & Full-Rank R_facts Blends (both donors -> host)
        # ---------------------------------------------------------------------
        pairwise_res = {}
        for donor in donors:
            pk = f"{donor}_to_{host}"
            best_pw = {"val_acc": -1.0, "w": None, "mode": None}
            pw_curve = []
            for mode in ("linear", "norm_matched"):
                for w in PAIRWISE_W_GRID:
                    W_v = np.tile(np.array([1.0 - w, w], dtype=np.float64), (len(val_idx), 1))
                    pv_v, _ = blend_core_vectors(
                        node_b, hb_val, u_sym_val[host], hb_perp_val,
                        [u_enc_val[donor]], [ok_enc_val[donor]], W_v, mode=mode,
                    )
                    rv = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb, pv_v, batch_size=args.batch_size)
                    pw_curve.append({"mode": mode, "w": w, "val_acc": rv["acc"]})
                    if rv["acc"] > best_pw["val_acc"]:
                        best_pw = {"val_acc": rv["acc"], "w": w, "mode": mode}

            # Test pairwise winner + w=1.0 replace + 5-seed Haar + Shuf + Damp
            W_pw_te = np.tile(np.array([1.0 - best_pw["w"], best_pw["w"]], dtype=np.float64), (len(test_idx), 1))
            pv_te, n_gd_pw = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [u_enc_test[donor]], [ok_enc_test[donor]], W_pw_te, mode=best_pw["mode"],
            )
            r_pw_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pv_te, batch_size=args.batch_size)

            W_rep = np.tile(np.array([0.0, 1.0], dtype=np.float64), (len(test_idx), 1))
            pv_rep, _ = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [u_enc_test[donor]], [ok_enc_test[donor]], W_rep, mode=best_pw["mode"],
            )
            r_rep_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pv_rep, batch_size=args.batch_size)

            pw_h_accs, pw_h_hits = [], []
            for s_i in range(5):
                Qh = _haar_orthogonal(args.k, seed=det_seed(args.seed, "haar_pw", pk, s_i))
                pvh, _ = blend_core_vectors(
                    node_b, hb_test, u_sym_test[host], hb_perp_test,
                    [u_enc_test[donor] @ Qh.T], [ok_enc_test[donor]], W_pw_te, mode=best_pw["mode"],
                )
                rh = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvh, batch_size=args.batch_size)
                pw_h_accs.append(rh["acc"])
                pw_h_hits.append(rh["hits"])
            pw_h_mean_item = np.mean(np.asarray(pw_h_hits, dtype=np.float64), axis=0)

            pv_sh, _ = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [u_enc_test[donor][shuf_perms[donor]]], [ok_enc_test[donor][shuf_perms[donor]]], W_pw_te, mode=best_pw["mode"],
            )
            r_pw_sh = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pv_sh, batch_size=args.batch_size)

            pv_dp, _ = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [np.zeros_like(u_enc_test[donor])], [np.ones(len(test_idx), dtype=bool)], W_pw_te, mode=best_pw["mode"],
            )
            r_pw_dp = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pv_dp, batch_size=args.batch_size)

            # Full-rank pairwise Procrustes blend comparison at P1_FULL_LAYERS[(donor, host)]
            la_f, lb_f = P1_FULL_LAYERS[(donor, host)]
            fmap = full_maps[(donor, host)]
            xa_val_f = acts[donor][la_f][val_idx]
            xb_val_f = acts[host][lb_f][val_idx]
            xa_te_f = acts[donor][la_f][test_idx]
            xb_te_f = acts[host][lb_f][test_idx]
            ok_val_f = np.linalg.norm(xa_val_f, axis=1) <= full_train_thresh[(donor, la_f)]
            ok_te_f = np.linalg.norm(xa_te_f, axis=1) <= full_train_thresh[(donor, la_f)]
            trans_val_f = fmap.transform(xa_val_f)
            trans_te_f = fmap.transform(xa_te_f)
            trans_val_f[~ok_val_f] = xb_val_f[~ok_val_f]
            trans_te_f[~ok_te_f] = xb_te_f[~ok_te_f]

            best_fw = {"val_acc": -1.0, "w": None}
            for w in (0.15, 0.30, 0.45, 0.60, 0.75, 1.00):
                bl_v = (1.0 - w) * xb_val_f + w * trans_val_f
                rfv = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb_f, bl_v, batch_size=args.batch_size)
                if rfv["acc"] > best_fw["val_acc"]:
                    best_fw = {"val_acc": rfv["acc"], "w": w}
            bl_te = (1.0 - best_fw["w"]) * xb_te_f + best_fw["w"] * trans_te_f
            r_full_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb_f, bl_te, batch_size=args.batch_size)

            cb_pw_base = cluster_bootstrap_diff(r_pw_te["hits"], hits_base, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_pw_base", pk))
            cb_pw_haar = cluster_bootstrap_diff(r_pw_te["hits"], pw_h_mean_item, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_pw_haar", pk))
            mc_pw_base = mcnemar_and_bootstrap(r_pw_te["hits"], hits_base, n_boot=2000, seed=det_seed(args.seed, "mc_pw_base", pk))

            pairwise_res[pk] = {
                "donor": donor,
                "host": host,
                "val_best_w": best_pw["w"],
                "val_best_mode": best_pw["mode"],
                "val_best_acc": best_pw["val_acc"],
                "val_curve": pw_curve,
                "test_base_host_acc": standalone["test"][host]["acc"],
                "test_base_donor_acc": standalone["test"][donor]["acc"],
                "test_core256_acc": r_pw_te["acc"],
                "test_core256_collapse": r_pw_te["collapse_rate"],
                "test_guarded_rows": n_gd_pw,
                "test_pure_replace_acc": r_rep_te["acc"],
                "test_haar5_mean_acc": float(np.mean(pw_h_accs)),
                "test_haar5_seeds": pw_h_accs,
                "test_shuf_acc": r_pw_sh["acc"],
                "test_damp_acc": r_pw_dp["acc"],
                "test_full_rank_layers": [la_f, lb_f],
                "test_full_rank_best_w": best_fw["w"],
                "test_full_rank_acc": r_full_te["acc"],
                "test_full_rank_collapse": r_full_te["collapse_rate"],
                "stats_vs_base": {**cb_pw_base, "mcnemar_p": mc_pw_base["mcnemar_p"]},
                "stats_vs_haar5": cb_pw_haar,
                "quadrants": quadrant_breakdown(r_pw_te["hits"], hits_base, [standalone["test"][donor]["hits"]]),
            }
            print(
                f"  [Pair {pk}] base={standalone['test'][host]['acc']*100:.2f}% | "
                f"Core256={r_pw_te['acc']*100:.2f}% (w={best_pw['w']}, {best_pw['mode']}) | "
                f"Full={r_full_te['acc']*100:.2f}% (w={best_fw['w']}) | "
                f"rep={r_rep_te['acc']*100:.2f}% | haar5={np.mean(pw_h_accs)*100:.2f}% | "
                f"delta={cb_pw_base['diff']*100:+.2f}pp (p={mc_pw_base['mcnemar_p']:.2e})",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # 2.4 TRACK 4B: Uncertainty-Gated & 514-Byte Confidence-Weighted Adaptive Core_256
        # ---------------------------------------------------------------------
        p1_h_val = np.asarray(standalone["val"][host]["p1"], dtype=np.float64)
        p1_d1_val = np.asarray(standalone["val"][d1]["p1"], dtype=np.float64)
        p1_d2_val = np.asarray(standalone["val"][d2]["p1"], dtype=np.float64)
        p1_h_te = np.asarray(standalone["test"][host]["p1"], dtype=np.float64)
        p1_d1_te = np.asarray(standalone["test"][d1]["p1"], dtype=np.float64)
        p1_d2_te = np.asarray(standalone["test"][d2]["p1"], dtype=np.float64)

        # 4B-1: Host-uncertainty gate (0 extra bytes beyond 512B Core_256)
        best_hg = {"val_acc": -1.0, "tau": None}
        w_base_3 = np.array(best_3way["weights"], dtype=np.float64)
        for tau in (0.35, 0.50, 0.65, 0.80, 0.95):
            W_hg = np.tile(w_base_3, (len(val_idx), 1))
            conf = p1_h_val >= tau
            W_hg[conf] = np.array([1.0, 0.0, 0.0])
            pvhg, _ = blend_core_vectors(
                node_b, hb_val, u_sym_val[host], hb_perp_val,
                [u_enc_val[d1], u_enc_val[d2]], [ok_enc_val[d1], ok_enc_val[d2]],
                W_hg, mode=best_3way["mode"],
            )
            rhg = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb, pvhg, batch_size=args.batch_size)
            if rhg["acc"] > best_hg["val_acc"]:
                best_hg = {"val_acc": rhg["acc"], "tau": tau}
        W_hg_te = np.tile(w_base_3, (len(test_idx), 1))
        W_hg_te[p1_h_te >= best_hg["tau"]] = np.array([1.0, 0.0, 0.0])
        pvhg_te, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [ok_enc_test[d1], ok_enc_test[d2]],
            W_hg_te, mode=best_3way["mode"],
        )
        r_hg_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvhg_te, batch_size=args.batch_size)
        cb_hg_base = cluster_bootstrap_diff(r_hg_te["hits"], hits_base, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_hg", host))
        mc_hg_base = mcnemar_and_bootstrap(r_hg_te["hits"], hits_base, n_boot=2000, seed=det_seed(args.seed, "mc_hg", host))

        # 4B-2: 514-Byte Confidence-Weighted Gate (u_m [512B] + p1_m [2B FP16])
        best_cw = {"val_acc": -1.0, "gamma": None}
        for gamma in (0.5, 1.0, 2.0, 3.0):
            raw_w = np.stack([
                w_base_3[0] * np.power(np.clip(p1_h_val, 1e-4, 1.0), gamma),
                w_base_3[1] * np.power(np.clip(p1_d1_val, 1e-4, 1.0), gamma),
                w_base_3[2] * np.power(np.clip(p1_d2_val, 1e-4, 1.0), gamma),
            ], axis=1)
            pvcw, _ = blend_core_vectors(
                node_b, hb_val, u_sym_val[host], hb_perp_val,
                [u_enc_val[d1], u_enc_val[d2]], [ok_enc_val[d1], ok_enc_val[d2]],
                raw_w, mode=best_3way["mode"],
            )
            rcw = run_patched_generation(model, tok, rows, val_idx, val_toks, val_sidx, lb, pvcw, batch_size=args.batch_size)
            if rcw["acc"] > best_cw["val_acc"]:
                best_cw = {"val_acc": rcw["acc"], "gamma": gamma}
        raw_w_te = np.stack([
            w_base_3[0] * np.power(np.clip(p1_h_te, 1e-4, 1.0), best_cw["gamma"]),
            w_base_3[1] * np.power(np.clip(p1_d1_te, 1e-4, 1.0), best_cw["gamma"]),
            w_base_3[2] * np.power(np.clip(p1_d2_te, 1e-4, 1.0), best_cw["gamma"]),
        ], axis=1)
        pvcw_te, _ = blend_core_vectors(
            node_b, hb_test, u_sym_test[host], hb_perp_test,
            [u_enc_test[d1], u_enc_test[d2]], [ok_enc_test[d1], ok_enc_test[d2]],
            raw_w_te, mode=best_3way["mode"], fp16_wire=True,
        )
        r_cw_te = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvcw_te, batch_size=args.batch_size)
        # Matched 5-seed Haar control for 514-Byte Confidence-Weighted Gate
        cw_h_accs, cw_h_hits = [], []
        for s_i in range(5):
            Q1 = _haar_orthogonal(args.k, seed=det_seed(args.seed, "haar_cw", host, d1, s_i))
            Q2 = _haar_orthogonal(args.k, seed=det_seed(args.seed, "haar_cw", host, d2, s_i))
            pvcwh, _ = blend_core_vectors(
                node_b, hb_test, u_sym_test[host], hb_perp_test,
                [u_enc_test[d1] @ Q1.T, u_enc_test[d2] @ Q2.T], [ok_enc_test[d1], ok_enc_test[d2]],
                raw_w_te, mode=best_3way["mode"], fp16_wire=True,
            )
            rcwh = run_patched_generation(model, tok, rows, test_idx, test_toks, test_sidx, lb, pvcwh, batch_size=args.batch_size)
            cw_h_accs.append(rcwh["acc"])
            cw_h_hits.append(rcwh["hits"])
        cw_h_mean_item = np.mean(np.asarray(cw_h_hits, dtype=np.float64), axis=0)
        cb_cw_base = cluster_bootstrap_diff(r_cw_te["hits"], hits_base, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_cw_base", host))
        cb_cw_haar = cluster_bootstrap_diff(r_cw_te["hits"], cw_h_mean_item, test_clusters, n_boot=2000, seed=det_seed(args.seed, "cb_cw_haar", host))
        mc_cw_base = mcnemar_and_bootstrap(r_cw_te["hits"], hits_base, n_boot=2000, seed=det_seed(args.seed, "mc_cw_base", host))
        quad_cw = quadrant_breakdown(r_cw_te["hits"], hits_base, [standalone["test"][d1]["hits"], standalone["test"][d2]["hits"]])

        print(
            f"  [Track 4B:{host}] host-gate(tau={best_hg['tau']})={r_hg_te['acc']*100:.2f}% ({cb_hg_base['diff']*100:+.2f}pp) | "
            f"514B-conf(gamma={best_cw['gamma']})={r_cw_te['acc']*100:.2f}% ({cb_cw_base['diff']*100:+.2f}pp vs base, haar5={np.mean(cw_h_accs)*100:.2f}%)",
            flush=True,
        )

        pv = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_vram_overall = max(peak_vram_overall, pv)

        host_reports[host] = {
            "host": host,
            "donors": donors,
            "sym_layer": lb,
            "standalone_val_acc": standalone["val"][host]["acc"],
            "standalone_test_acc": standalone["test"][host]["acc"],
            "standalone_test_collapse": standalone["test"][host]["collapse_rate"],
            "track4a_3way_primary": {
                "val_best_weights": list(best_3way["weights"]),
                "val_best_mode": best_3way["mode"],
                "val_best_acc": best_3way["val_acc"],
                "val_grid": val_3way_curve,
                "test_acc": res_3way_te["acc"],
                "test_hits_count": res_3way_te["hits_count"],
                "test_n": res_3way_te["n"],
                "test_collapse_rate": res_3way_te["collapse_rate"],
                "test_fp16_512B_acc": res_3way_fp16["acc"],
                "test_unguarded_acc": res_3way_ungd["acc"],
                "test_guarded_donor_events": n_gd_te,
                "test_pure_donors_weights": list(best_pure_donor["weights"]),
                "test_pure_donors_acc": res_pure_te["acc"],
                "test_haar5_mean_acc": float(np.mean(haar5_accs)),
                "test_haar5_seeds": haar5_accs,
                "test_shuf_acc": res_shuf_te["acc"],
                "test_damp_acc": res_damp_te["acc"],
                "stats_vs_base": {**cb_vs_base, "mcnemar_p": mc_vs_base["mcnemar_p"]},
                "stats_vs_haar5": cb_vs_haar5,
                "stats_vs_shuf": cb_vs_shuf,
                "stats_vs_damp": cb_vs_damp,
                "stats_vs_pure_donors": cb_vs_pure,
                "quadrants": quad_3w,
                "all_wrong_controls": {
                    "n_all_wrong": int(all_wrong_mask.sum()),
                    "ens_acc": quad_3w["all_wrong"]["acc"],
                    "haar5_mean_acc": all_wrong_haar5_acc,
                    "damp_acc": all_wrong_damp_acc,
                },
            },
            "track4b_adaptive": {
                "host_uncertainty_gate": {
                    "val_best_tau": best_hg["tau"],
                    "val_acc": best_hg["val_acc"],
                    "test_acc": r_hg_te["acc"],
                    "test_collapse_rate": r_hg_te["collapse_rate"],
                    "frac_blended_test": float(np.mean(p1_h_te < best_hg["tau"])),
                    "stats_vs_base": {**cb_hg_base, "mcnemar_p": mc_hg_base["mcnemar_p"]},
                },
                "conf_weighted_514B": {
                    "val_best_gamma": best_cw["gamma"],
                    "val_acc": best_cw["val_acc"],
                    "test_acc": r_cw_te["acc"],
                    "test_collapse_rate": r_cw_te["collapse_rate"],
                    "test_haar5_mean_acc": float(np.mean(cw_h_accs)),
                    "test_haar5_seeds": cw_h_accs,
                    "stats_vs_base": {**cb_cw_base, "mcnemar_p": mc_cw_base["mcnemar_p"]},
                    "stats_vs_haar5": cb_cw_haar,
                    "quadrants": quad_cw,
                },
            },
            "pairwise": pairwise_res,
            "host_elapsed_s": round(time.time() - t_host, 1),
            "host_peak_vram_gib": round(pv, 2),
        }

        del model
        gc.collect()
        torch.cuda.empty_cache()
        # Checkpoint after each host
        out_path.write_text(json.dumps({"partial_hosts": host_reports}, indent=2))
        print(f"[Stage 2:{host}] Completed & checkpointed in {time.time()-t_host:.1f}s (cooling {args.cooldown_s}s)", flush=True)
        time.sleep(args.cooldown_s)

    # =========================================================================
    # STAGE 3: Fair Blind Cross-Tokenizer Output Ensembling + Gates + Holm-Bonferroni
    # =========================================================================
    val_top20s = {m: standalone["val"][m]["top20"] for m in MODELS}
    test_top20s = {m: standalone["test"][m]["top20"] for m in MODELS}

    # 3-way output ensembling weight grid (symmetric + asymmetric triples summing to 1)
    out_grid_3 = [
        (1 / 3, 1 / 3, 1 / 3),
        (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5),
        (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6),
        (0.45, 0.45, 0.10), (0.45, 0.10, 0.45), (0.10, 0.45, 0.45),
        (0.5, 0.35, 0.15), (0.5, 0.15, 0.35), (0.35, 0.5, 0.15),
        (0.15, 0.5, 0.35), (0.35, 0.15, 0.5), (0.15, 0.35, 0.5),
    ]
    out_3way = {}
    for omode in ("seq_logprob", "seq_prob", "tok_logprob", "tok_prob"):
        val_r = eval_output_ensemble(rows, val_idx, cand_pools_3way["val"], seq_lps["val"], val_top20s, MODELS, weights_grid=out_grid_3, mode=omode)
        te_r = eval_output_ensemble(rows, test_idx, cand_pools_3way["test"], seq_lps["test"], test_top20s, MODELS, fixed_weights=tuple(val_r["weights"]), mode=omode)
        best_single_m = max(MODELS, key=lambda m: standalone["test"][m]["acc"])
        cb_vs_best = cluster_bootstrap_diff(te_r["hits"], standalone["test"][best_single_m]["hits"], test_clusters, n_boot=2000, seed=det_seed(args.seed, "out3", omode))
        out_3way[omode] = {
            "models": MODELS,
            "val_best_weights": val_r["weights"],
            "val_acc": val_r["acc"],
            "test_acc": te_r["acc"],
            "test_hits_count": te_r["hits_count"],
            "test_n": te_r["n"],
            "best_standalone_model": best_single_m,
            "best_standalone_acc": standalone["test"][best_single_m]["acc"],
            "stats_vs_best_standalone": cb_vs_best,
        }

    # Pairwise output ensembling (3 unordered pairs)
    out_grid_2 = [(1.0 - a, a) for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    out_pairwise = {}
    for i, m1 in enumerate(MODELS):
        for m2 in MODELS[i + 1:]:
            pk = f"{m1}__{m2}"
            out_pairwise[pk] = {}
            for omode in ("seq_logprob", "seq_prob", "tok_logprob", "tok_prob"):
                val_r = eval_output_ensemble(rows, val_idx, cand_pools_pair[pk]["val"], seq_lps["val"], val_top20s, [m1, m2], weights_grid=out_grid_2, mode=omode)
                te_r = eval_output_ensemble(rows, test_idx, cand_pools_pair[pk]["test"], seq_lps["test"], test_top20s, [m1, m2], fixed_weights=tuple(val_r["weights"]), mode=omode)
                out_pairwise[pk][omode] = {
                    "val_best_weights": val_r["weights"],
                    "val_acc": val_r["acc"],
                    "test_acc": te_r["acc"],
                    "test_hits_count": te_r["hits_count"],
                }

    # Exploratory Hybrid (tok_prob combining each latent-blended host's step-0 top20 with the other 2 standalone models)
    hybrid_res = {}
    for host in MODELS:
        donors = [m for m in MODELS if m != host]
        hyb_top20 = {host: hybrid_top20_test[host], donors[0]: test_top20s[donors[0]], donors[1]: test_top20s[donors[1]]}
        # Use exact val-tuned weights from tok_prob 3-way (no test tuning!)
        ws_tok = out_3way["tok_prob"]["val_best_weights"]
        # Re-order ws_tok from MODELS order to [host, d1, d2]
        w_map = dict(zip(MODELS, ws_tok))
        ws_ord = (w_map[host], w_map[donors[0]], w_map[donors[1]])
        te_hyb = eval_output_ensemble(rows, test_idx, cand_pools_3way["test"], seq_lps["test"], hyb_top20, [host, donors[0], donors[1]], fixed_weights=ws_ord, mode="tok_prob")
        hybrid_res[host] = {
            "weights_from_val_tok_prob": list(ws_ord),
            "test_acc": te_hyb["acc"],
            "pure_tok_prob_test_acc": out_3way["tok_prob"]["test_acc"],
            "delta_vs_pure_tok_prob": te_hyb["acc"] - out_3way["tok_prob"]["test_acc"],
        }

    # Pre-registered Holm-Bonferroni & Gate verdicts on Track 4A 3-Way Primary Endpoint
    p_raw = {h: host_reports[h]["track4a_3way_primary"]["stats_vs_base"]["mcnemar_p"] for h in MODELS}
    p_holm = holm_bonferroni(p_raw)
    host_verdicts = {}
    for h in MODELS:
        p4 = host_reports[h]["track4a_3way_primary"]
        p4["holm_mcnemar_p"] = p_holm[h]
        d_base = p4["stats_vs_base"]["diff"]
        ci_base = p4["stats_vs_base"]["ci95_lo"]
        d_haar = p4["stats_vs_haar5"]["diff"]
        ci_haar = p4["stats_vs_haar5"]["ci95_lo"]
        d_shuf = p4["stats_vs_shuf"]["diff"]
        d_damp = p4["stats_vs_damp"]["diff"]
        d_pure = p4["stats_vs_pure_donors"]["diff"]
        col = p4["test_collapse_rate"]

        if (
            d_base >= 0.015 and ci_base > 0.0 and p_holm[h] < 0.05
            and d_haar >= 0.015 and ci_haar > 0.0
            and d_shuf >= 0.015 and d_damp >= 0.015
            and d_pure > 0.0 and col <= 0.02
        ):
            v = "PASS"
        elif (
            d_base >= 0.005 and ci_base > 0.0
            and d_haar > 0.0 and ci_haar > 0.0
            and d_shuf > 0.0 and d_damp > 0.0
            and col <= 0.02
        ):
            v = "PARTIAL"
        else:
            v = "BOUNDARY"
        p4["gate_verdict"] = v
        host_verdicts[h] = v

    n_pass = sum(1 for v in host_verdicts.values() if v == "PASS")
    n_part = sum(1 for v in host_verdicts.values() if v in ("PASS", "PARTIAL"))
    any_regress = any(host_reports[h]["track4a_3way_primary"]["stats_vs_base"]["ci95_hi"] < 0.0 for h in MODELS)
    track_verdict = "PASS" if (n_pass >= 2 and not any_regress) else ("PARTIAL" if n_part >= 2 else "BOUNDARY")

    # Oracle union ceiling on test (for context)
    oracle_3way = float(np.mean(
        np.asarray(standalone["test"][MODELS[0]]["hits"])
        | np.asarray(standalone["test"][MODELS[1]]["hits"])
        | np.asarray(standalone["test"][MODELS[2]]["hits"])
    ))

    report = {
        "schema_version": "pc04_latent_ensembling_v1",
        "seed": args.seed,
        "k": args.k,
        "elapsed_s": round(time.time() - t_global, 1),
        "peak_vram_gib": round(peak_vram_overall, 2),
        "provenance": get_provenance(args.models_root, args.dataset, args.git_hash),
        "splits": {
            "train_n": len(train_idx),
            "train_kept_core": int(mask_tr.sum()),
            "train_dropped_core": int((~mask_tr).sum()),
            "val_n": len(val_idx),
            "val_unique_subjects": len(subj_va),
            "test_n": len(test_idx),
            "test_unique_subjects": len(subj_te),
        },
        "core_fit": {
            "sym_layers": SYM_LAYERS,
            "enc_layers": ENC_LAYERS,
            "iterations": core.iterations,
            "final_delta": core.final_delta,
            "mean_r2_to_consensus": core.mean_r2_to_consensus,
            "enc_train_5x_thresholds": enc_train_thresh,
            "full_rank_fit_stats": full_fit_stats,
        },
        "standalone_summary": {
            sp: {m: {"acc": standalone[sp][m]["acc"], "collapse_rate": standalone[sp][m]["collapse_rate"]} for m in MODELS}
            for sp in ("val", "test")
        },
        "test_oracle_3way_union_acc": oracle_3way,
        "primary_track4a_verdict": {
            "track_verdict": track_verdict,
            "host_verdicts": host_verdicts,
            "holm_mcnemar_p": p_holm,
        },
        "hosts": host_reports,
        "output_ensembling_3way": out_3way,
        "output_ensembling_pairwise": out_pairwise,
        "exploratory_hybrid_tok_prob": hybrid_res,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[PC-04] ALL DONE in {time.time()-t_global:.1f}s | Peak VRAM {peak_vram_overall:.2f} GiB | Track 4A Verdict: {track_verdict} ({host_verdicts})", flush=True)
    print(f"[PC-04] 3-Way Output Ensembling: Seq-LogProb={out_3way['seq_logprob']['test_acc']*100:.2f}%, Seq-Prob={out_3way['seq_prob']['test_acc']*100:.2f}%, Oracle-Union={oracle_3way*100:.2f}%", flush=True)
    print(f"[PC-04] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
