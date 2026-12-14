#!/usr/bin/env python3
"""Shared causal-swap evaluation and model-loading utilities for Paper 1 experiments.

Provides the unified greedy-generation path, subject-token CounterFact tokenization,
patched swap evaluation, bit-packed hit-vector serialization, and audited target-/subject-
disjoint shuffled-donor derangements used by PC-17, PC-17b, and sheaf reviewer checks.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore

try:
    from wf24_platos_key_phase1 import (
        find_subject_final_token,
        is_collapsed,
        matches_target,
    )
except ImportError:  # pragma: no cover
    find_subject_final_token = None  # type: ignore
    is_collapsed = None  # type: ignore
    matches_target = None  # type: ignore


def pack_bools(flags) -> dict:
    """Pack a boolean sequence into a compact big-endian hex dictionary."""
    arr = np.asarray(flags, dtype=bool)
    return {
        "n": int(arr.size),
        "bitorder": "big",
        "hex": np.packbits(arr, bitorder="big").tobytes().hex(),
    }


def build_deranged_donors_audited(
    rows: list[dict], pairs: list[tuple[int, int]], seed: int
) -> tuple[list[int], dict]:
    """Target-disjoint and subject-disjoint shuffled-donor derangement with audit telemetry."""
    rng = random.Random(seed)
    donors = [d_i for d_i, _ in pairs]
    n = len(pairs)
    shuf = list(donors)
    fallback_used = False
    n_fallback_items = 0
    n_target_violations = 0
    n_subject_violations = 0
    n_self_violations = 0

    for i in range(n):
        d_i, r_i = pairs[i]
        d_tgt = rows[d_i]["target_true"].strip().lower()
        r_tgt = rows[r_i]["target_true"].strip().lower()
        d_subj = rows[d_i]["subj_norm"].strip().lower()
        r_subj = rows[r_i]["subj_norm"].strip().lower()

        found = None
        for _ in range(64):
            cand = donors[rng.randrange(n)]
            c_tgt = rows[cand]["target_true"].strip().lower()
            c_subj = rows[cand]["subj_norm"].strip().lower()
            if (
                cand != d_i
                and cand != r_i
                and c_tgt != d_tgt
                and c_tgt != r_tgt
                and c_subj != d_subj
                and c_subj != r_subj
            ):
                found = cand
                break
        if found is None:
            for cand in donors:
                c_tgt = rows[cand]["target_true"].strip().lower()
                c_subj = rows[cand]["subj_norm"].strip().lower()
                if (
                    cand != d_i
                    and cand != r_i
                    and c_tgt != d_tgt
                    and c_tgt != r_tgt
                    and c_subj != d_subj
                    and c_subj != r_subj
                ):
                    found = cand
                    break
        if found is None:
            fallback_used = True
            n_fallback_items += 1
            found = donors[(i + 1) % n]
        shuf[i] = found

        c_tgt = rows[found]["target_true"].strip().lower()
        c_subj = rows[found]["subj_norm"].strip().lower()
        if found == d_i or found == r_i:
            n_self_violations += 1
        if c_tgt == d_tgt or c_tgt == r_tgt:
            n_target_violations += 1
        if c_subj == d_subj or c_subj == r_subj:
            n_subject_violations += 1

    audit = {
        "n": n,
        "derangement_fallback_used": bool(fallback_used),
        "n_fallback_items": int(n_fallback_items),
        "n_target_violations": int(n_target_violations),
        "n_subject_violations": int(n_subject_violations),
        "n_self_violations": int(n_self_violations),
    }
    return shuf, audit


def unified_greedy_generate(
    model,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    max_new_tokens: int = 6,
) -> "torch.Tensor":
    """Unified greedy generation with explicit mask-derived position_ids.

    Derives explicit position_ids from attention_mask (cumsum(mask) - 1, pads clamped to 1)
    on prefill and increments sequentially during cached 1-token decode steps.
    """
    pos_ids = attention_mask.long().cumsum(-1) - 1
    pos_ids.masked_fill_(attention_mask == 0, 1)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=pos_ids,
        use_cache=True,
    )
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    cur_mask = attention_mask
    next_pos = pos_ids[:, -1:] + 1
    for _ in range(max_new_tokens - 1):
        cur_mask = torch.cat(
            [cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)],
            dim=1,
        )
        out = model(
            input_ids=next_tok,
            attention_mask=cur_mask,
            position_ids=next_pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_tokens.append(next_tok)
        next_pos = next_pos + 1
    return torch.cat(gen_tokens, dim=1)


def run_patched_swap_eval(
    model,
    tokenizer,
    rows: list[dict],
    tok_ids_list: list[list[int]],
    subj_tok_idx_list: list[int],
    pairs: list[tuple[int, int]],
    layer_b: int | None,
    patch_vectors: "np.ndarray | None",
    batch_size: int = 64,
    max_new_tokens: int = 6,
) -> tuple[dict, "np.ndarray", "np.ndarray", "np.ndarray"]:
    """Evaluate causal entity swap on `pairs` via unified_greedy_generate; returns summary + hit vectors."""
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

    flips = []
    retains = []
    collapses = []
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

                gen_ids = unified_greedy_generate(model, input_ids, attn_mask, max_new_tokens=max_new_tokens)
                if handle is not None:
                    assert patch_state["fired"], "Patch hook did not fire during prefill!"

                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, (d_i, r_i) in enumerate(b_pairs):
                    g = decoded[bi]
                    is_f = matches_target(g, rows[d_i]["target_true"])
                    is_r = matches_target(g, rows[r_i]["target_true"])
                    is_c = (not is_f) and (not is_r) and is_collapsed(g)
                    flips.append(bool(is_f))
                    retains.append(bool(is_r))
                    collapses.append(bool(is_c))
                    if len(samples) < 6:
                        samples.append({
                            "donor_subject": rows[d_i]["subject"],
                            "donor_target": rows[d_i]["target_true"],
                            "recipient_target": rows[r_i]["target_true"],
                            "generated": g,
                            "outcome": "flip" if is_f else ("retain" if is_r else ("collapse" if is_c else "other")),
                        })
    finally:
        if handle is not None:
            handle.remove()

    f_arr = np.asarray(flips, dtype=bool)
    r_arr = np.asarray(retains, dtype=bool)
    c_arr = np.asarray(collapses, dtype=bool)
    n = max(len(pairs), 1)
    summary = {
        "n": len(pairs),
        "donor_flip_count": int(f_arr.sum()),
        "donor_flip_rate": float(f_arr.sum() / n),
        "recipient_retain_count": int(r_arr.sum()),
        "recipient_retain_rate": float(r_arr.sum() / n),
        "collapse_count": int(c_arr.sum()),
        "collapse_rate": float(c_arr.sum() / n),
        "flip_bits": pack_bools(f_arr),
        "retain_bits": pack_bools(r_arr),
        "collapse_bits": pack_bools(c_arr),
        "samples": samples,
    }
    return summary, f_arr, r_arr, c_arr


def load_model_and_tokenizer(model_dir: Path):
    """Load a local BF16 causal LM and left-padded fast tokenizer on cuda:0."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    return model, tok


def tokenize_cf_rows(tokenizer, rows: list[dict]) -> tuple[list[list[int]], list[int], list[bool]]:
    """Tokenize CounterFact rows and locate the final token of each subject span."""
    tok_ids, subj_idx, valid = [], [], []
    for r in rows:
        ids, s_i, ok = find_subject_final_token(tokenizer, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idx.append(s_i)
        valid.append(ok)
    return tok_ids, subj_idx, valid
