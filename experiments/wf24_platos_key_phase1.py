#!/usr/bin/env python3
"""WF-24 Plato's Key Phase 1: Cross-Family Residual-Stream Alignment & Subspace Truncation.

Subcommands:
  prepare-data  : Clean CounterFact parquet and build strict subject-disjoint train/val/test splits.
  extract       : Sequentially load ONE BF16 model, evaluate standalone recall, extract FP16 residual vectors.
  eval-pair     : Load ONE frozen recipient model, run mKNN + val layer sweep + held-out test swaps,
                  controls (self-swap, Haar-random, shuffled, 5% early layer, mKNN-best), PCA sweep,
                  dark-memory unlock, and optional A -> M -> B chaining.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pq = None  # type: ignore
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore

import sys
_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from platos_core.platos_key_math import (
    ProcrustesMap,
    compose_procrustes,
    compute_mknn,
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    random_orthogonal_map,
)

MODEL_SPECS = {
    "qwen25-7b": {
        "hf_id": "Qwen/Qwen2.5-7B@d14972939875",
        "num_layers": 28,
        "hidden_size": 3584,
        "early_layer": 1,                                 # 3.6% depth
        "layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],       # 3.6% .. 57.1%
    },
    "llama31-8b": {
        "hf_id": "NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8",
        "num_layers": 32,
        "hidden_size": 4096,
        "early_layer": 1,                                 # 3.1% depth
        "layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],       # 3.1% .. 53.1%
    },
    "mistral-7b-v03": {
        "hf_id": "mistralai/Mistral-7B-v0.3@caa1feb0e54d",
        "num_layers": 32,
        "hidden_size": 4096,
        "early_layer": 1,                                 # 3.1% depth
        "layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],       # 3.1% .. 53.1%
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def matches_target(generated: str, target: str) -> bool:
    """Case-insensitive prefix match with alphanumeric word boundary."""
    g = generated.lstrip().lower()
    t = target.strip().lower()
    if not t or not g.startswith(t):
        return False
    if len(g) == len(t):
        return True
    nxt = g[len(t)]
    return not nxt.isalnum()


def is_collapsed(generated: str) -> bool:
    """Detect degenerate / non-textual collapse in short greedy completions."""
    s = generated.strip()
    if not s:
        return True
    alnum = sum(ch.isalnum() for ch in s)
    if alnum == 0 or (alnum / max(len(s), 1)) < 0.3:
        return True
    # Repeated single character or 2-char loop
    if len(s) >= 8 and len(set(s.replace(" ", ""))) <= 2:
        return True
    return False


def cmd_prepare_data(args: argparse.Namespace) -> None:
    src = Path(args.parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(src)
    raw_rows = table.to_pylist()
    print(f"Loaded {len(raw_rows)} rows from {src} (sha256={sha256_file(src)[:16]}...)")

    # Filter & deduplicate by (subject_norm, relation_id)
    seen_sr = set()
    cleaned = []
    skipped_span = 0
    for idx, r in enumerate(raw_rows):
        pref = str(r.get("relation_prefix", ""))
        subj = str(r.get("subject", ""))
        suff = str(r.get("relation_suffix", ""))
        prompt = str(r.get("prompt", ""))
        target = str(r.get("target_true", "")).strip()
        rel_id = str(r.get("relation_id", ""))
        rel = str(r.get("relation", ""))

        if len(subj.strip()) < 2 or len(target) < 1 or not rel_id:
            skipped_span += 1
            continue
        if prompt == pref + subj + suff:
            subj_start = len(pref)
            subj_end = subj_start + len(subj)
        else:
            pos = prompt.find(subj)
            if pos < 0:
                skipped_span += 1
                continue
            subj_start = pos
            subj_end = pos + len(subj)

        key = (subj.strip().lower(), rel_id)
        if key in seen_sr:
            continue
        seen_sr.add(key)
        cleaned.append({
            "raw_idx": idx,
            "relation_id": rel_id,
            "relation": rel,
            "relation_prefix": pref,
            "subject": subj,
            "relation_suffix": suff,
            "prompt": prompt,
            "subj_start": subj_start,
            "subj_end": subj_end,
            "target_true": target,
            "subj_norm": subj.strip().lower(),
        })

    # Keep relations with >= min_rel_count facts
    rel_counts = Counter(r["relation_id"] for r in cleaned)
    keep_rels = {rid for rid, cnt in rel_counts.items() if cnt >= args.min_rel_count}
    filtered = [r for r in cleaned if r["relation_id"] in keep_rels]

    # Strict subject-disjoint split: 70% train / 15% val / 15% test
    unique_subjs = sorted({r["subj_norm"] for r in filtered})
    rng = random.Random(args.seed)
    rng.shuffle(unique_subjs)
    n_subj = len(unique_subjs)
    n_train = int(0.70 * n_subj)
    n_val = int(0.15 * n_subj)
    subj_split = {}
    for i, s in enumerate(unique_subjs):
        if i < n_train:
            subj_split[s] = "train"
        elif i < n_train + n_val:
            subj_split[s] = "val"
        else:
            subj_split[s] = "test"

    # Assert zero overlap
    sets = {sp: {s for s, v in subj_split.items() if v == sp} for sp in ("train", "val", "test")}
    assert len(sets["train"] & sets["val"]) == 0
    assert len(sets["train"] & sets["test"]) == 0
    assert len(sets["val"] & sets["test"]) == 0

    out_jsonl = out_dir / "counterfact_prepared.jsonl"
    split_counts = Counter()
    with open(out_jsonl, "w") as f:
        for row_id, r in enumerate(filtered):
            r["id"] = row_id
            r["split"] = subj_split[r["subj_norm"]]
            split_counts[r["split"]] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "source_parquet": str(src),
        "source_sha256": sha256_file(src),
        "seed": args.seed,
        "min_rel_count": args.min_rel_count,
        "raw_rows": len(raw_rows),
        "skipped_span": skipped_span,
        "retained_rows": len(filtered),
        "retained_relations": len(keep_rels),
        "unique_subjects": n_subj,
        "subject_split_counts": {k: len(v) for k, v in sets.items()},
        "row_split_counts": dict(split_counts),
        "output_jsonl": str(out_jsonl),
        "output_sha256": sha256_file(out_jsonl),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def find_subject_final_token(tokenizer, prompt: str, subj_start: int, subj_end: int):
    """Return (input_ids, subj_tok_idx, valid_span) using fast tokenizer offset mapping."""
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    overlapping = [
        i for i, (a, b) in enumerate(offsets)
        if b > a and a < subj_end and b > subj_start
    ]
    if not overlapping:
        return ids, -1, False
    last_idx = overlapping[-1]
    tok_a, tok_b = offsets[last_idx]
    # Reject rare cases where the subject's final token swallows >=2 non-space chars of suffix
    if tok_b > subj_end:
        extra = prompt[subj_end:tok_b]
        if extra.strip():
            return ids, last_idx, False
    return ids, last_idx, True


def greedy_generate_from_prefill(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, max_new_tokens: int = 6):
    """Manual greedy loop so hooks see prefill (seq_len > 1) exactly once and decode steps have seq_len == 1."""
    pos_ids = attention_mask.long().cumsum(-1) - 1
    pos_ids.masked_fill_(attention_mask == 0, 1)
    out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    cur_mask = attention_mask
    next_pos = pos_ids[:, -1:] + 1
    for _ in range(max_new_tokens - 1):
        cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
        out = model(input_ids=next_tok, attention_mask=cur_mask, position_ids=next_pos, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_tokens.append(next_tok)
        next_pos = next_pos + 1
    return torch.cat(gen_tokens, dim=1)  # (B, max_new_tokens)


def cmd_extract(args: argparse.Namespace) -> None:
    t0 = time.time()
    spec = MODEL_SPECS[args.model]
    model_dir = Path(args.models_root) / args.model
    out_dir = Path(args.out_root) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    print(f"[{args.model}] Loading tokenizer from {model_dir} (local_files_only=True)...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Pre-tokenize and verify exact subject spans
    tok_ids_list = []
    subj_tok_idx_list = []
    valid_list = []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token(tokenizer, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids_list.append(ids)
        subj_tok_idx_list.append(s_idx)
        valid_list.append(ok)
    n_valid = sum(valid_list)
    print(f"[{args.model}] Tokenized {len(rows)} prompts: {n_valid} valid subject spans ({len(rows) - n_valid} skipped)")

    torch.cuda.reset_peak_memory_stats()
    print(f"[{args.model}] Loading BF16 model to cuda:0...")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    assert len(model.model.layers) == spec["num_layers"], f"Expected {spec['num_layers']} layers, got {len(model.model.layers)}"
    d_model = int(model.config.hidden_size)
    assert d_model == spec["hidden_size"]
    target_layers = spec["layers"]

    # Allocate CPU FP16 activation buffers
    acts = {L: torch.zeros((len(rows), d_model), dtype=torch.float16) for L in target_layers}
    generated_texts = [""] * len(rows)
    recalled_flags = [False] * len(rows)

    # Register extraction hooks that fire ONLY on prefill (seq_len > 1)
    batch_state = {"cols": None, "row_indices": None, "fired": set()}
    handles = []

    def make_extract_hook(layer_idx: int):
        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] <= 1:
                return
            cols = batch_state["cols"]
            r_idxs = batch_state["row_indices"]
            b_idx = torch.arange(hidden.shape[0], device=hidden.device)
            vecs = hidden[b_idx, cols, :].detach().to(dtype=torch.float16, device="cpu")
            acts[layer_idx][r_idxs] = vecs
            batch_state["fired"].add(layer_idx)
        return hook_fn

    for L in target_layers:
        handles.append(model.model.layers[L].register_forward_hook(make_extract_hook(L)))

    # Sort valid rows by length for fast minimal-padding batching
    valid_indices = [i for i, ok in enumerate(valid_list) if ok]
    valid_indices.sort(key=lambda i: len(tok_ids_list[i]))
    bs = args.batch_size
    pad_id = tokenizer.pad_token_id

    with torch.inference_mode():
        for start in range(0, len(valid_indices), bs):
            b_rows = valid_indices[start:start + bs]
            max_len = max(len(tok_ids_list[i]) for i in b_rows)
            input_ids = torch.full((len(b_rows), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(b_rows), max_len), dtype=torch.long)
            cols = torch.zeros(len(b_rows), dtype=torch.long)

            for bi, ri in enumerate(b_rows):
                ids = tok_ids_list[ri]
                pad_len = max_len - len(ids)
                input_ids[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, pad_len:] = 1
                col = pad_len + subj_tok_idx_list[ri]
                assert input_ids[bi, col].item() == ids[subj_tok_idx_list[ri]]
                cols[bi] = col

            input_ids = input_ids.to("cuda:0")
            attn_mask = attn_mask.to("cuda:0")
            batch_state["cols"] = cols.to("cuda:0")
            batch_state["row_indices"] = b_rows
            batch_state["fired"] = set()

            gen_ids = greedy_generate_from_prefill(model, input_ids, attn_mask, max_new_tokens=args.max_new_tokens)
            assert batch_state["fired"] == set(target_layers), "Hook did not fire on all target layers!"

            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, ri in enumerate(b_rows):
                g_txt = decoded[bi]
                generated_texts[ri] = g_txt
                recalled_flags[ri] = matches_target(g_txt, rows[ri]["target_true"])

            if (start // bs) % 50 == 0 or start + bs >= len(valid_indices):
                done = min(start + bs, len(valid_indices))
                rec_so_far = sum(recalled_flags[i] for i in valid_indices[:done])
                print(f"[{args.model}] {done}/{len(valid_indices)} done | recalled={rec_so_far} ({100*rec_so_far/max(done,1):.1f}%) | elapsed={time.time()-t0:.1f}s", flush=True)

    for h in handles:
        h.remove()

    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    # Save FP16 tensors
    for L in target_layers:
        torch.save(acts[L], out_dir / f"layer_{L}.pt")

    rec_by_split = Counter()
    tot_by_split = Counter()
    for i, r in enumerate(rows):
        if valid_list[i]:
            tot_by_split[r["split"]] += 1
            if recalled_flags[i]:
                rec_by_split[r["split"]] += 1

    meta = {
        "model": args.model,
        "hf_id": spec["hf_id"],
        "d_model": d_model,
        "num_layers": spec["num_layers"],
        "extracted_layers": target_layers,
        "num_rows": len(rows),
        "num_valid_spans": n_valid,
        "num_recalled": sum(recalled_flags),
        "recall_rate_valid": sum(recalled_flags) / max(n_valid, 1),
        "recalled_by_split": dict(rec_by_split),
        "valid_by_split": dict(tot_by_split),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "wall_seconds": round(time.time() - t0, 1),
        "valid_span": valid_list,
        "subj_tok_idx": subj_tok_idx_list,
        "recalled": recalled_flags,
        "generated": generated_texts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    print(f"[{args.model}] DONE in {meta['wall_seconds']}s | peak_vram={meta['peak_vram_mib']} MiB | recalled={meta['num_recalled']}/{n_valid} ({100*meta['recall_rate_valid']:.1f}%)")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def build_swap_pairs(rows: list[dict], indices: list[int], max_pairs: int, seed: int) -> list[tuple[int, int]]:
    """Build same-relation (donor_idx, recipient_idx) swap pairs with distinct subject and distinct target_true."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for i in indices:
        by_rel[rows[i]["relation_id"]].append(i)

    # First prioritize same (relation_id, relation_prefix) pairs, then fallback to same relation_id
    pairs = []
    rel_ids = sorted(by_rel.keys())
    for rid in rel_ids:
        pool = list(by_rel[rid])
        if len(pool) < 2:
            continue
        rng.shuffle(pool)
        # Pair each recipient with a donor of the same relation (and same prefix if possible) with different target
        by_pref = defaultdict(list)
        for idx in pool:
            by_pref[rows[idx]["relation_prefix"]].append(idx)

        for rec_idx in pool:
            rec_r = rows[rec_idx]
            candidates = [
                d for d in by_pref[rec_r["relation_prefix"]]
                if d != rec_idx
                and rows[d]["subj_norm"] != rec_r["subj_norm"]
                and rows[d]["target_true"].lower() != rec_r["target_true"].lower()
            ]
            if not candidates:
                candidates = [
                    d for d in pool
                    if d != rec_idx
                    and rows[d]["subj_norm"] != rec_r["subj_norm"]
                    and rows[d]["target_true"].lower() != rec_r["target_true"].lower()
                ]
            if candidates:
                pairs.append((rng.choice(candidates), rec_idx))

    rng.shuffle(pairs)
    return pairs[:max_pairs]


def run_patched_eval(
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
) -> dict:
    """Evaluate recipient model on swap pairs (donor_idx, recipient_idx).
    If layer_b is None or patch_vectors is None, runs unpatched baseline.
    """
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
                    if is_flip:
                        donor_flips += 1
                    elif is_ret:
                        recipient_retains += 1
                    elif is_col:
                        collapses += 1
                    if len(samples) < 12:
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
    }


def cmd_eval_pair(args: argparse.Namespace) -> None:
    t0 = time.time()
    donor_name = args.donor
    recip_name = args.recipient
    spec_a = MODEL_SPECS[donor_name]
    spec_b = MODEL_SPECS[recip_name]

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    act_root = Path(args.activations_root)
    meta_a = json.loads((act_root / donor_name / "meta.json").read_text())
    meta_b = json.loads((act_root / recip_name / "meta.json").read_text())

    # Shared recall splits (strictly subject-disjoint from prepare-data!)
    shared_by_split = {"train": [], "val": [], "test": []}
    dark_test_indices = []
    for i, r in enumerate(rows):
        ok_both = meta_a["valid_span"][i] and meta_b["valid_span"][i]
        if not ok_both:
            continue
        rec_a = meta_a["recalled"][i]
        rec_b = meta_b["recalled"][i]
        if rec_a and rec_b:
            shared_by_split[r["split"]].append(i)
        elif rec_a and (not rec_b) and r["split"] == "test":
            dark_test_indices.append(i)

    # Cap train at <= max_train_facts (deterministic)
    rng = random.Random(args.seed)
    train_idx = list(shared_by_split["train"])
    if len(train_idx) > args.max_train_facts:
        rng.shuffle(train_idx)
        train_idx = sorted(train_idx[:args.max_train_facts])
    val_idx = shared_by_split["val"]
    test_idx = shared_by_split["test"]

    # Verify ZERO subject overlap across splits
    s_tr = {rows[i]["subj_norm"] for i in train_idx}
    s_va = {rows[i]["subj_norm"] for i in val_idx}
    s_te = {rows[i]["subj_norm"] for i in test_idx}
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    val_pairs = build_swap_pairs(rows, val_idx, max_pairs=args.val_pairs, seed=args.seed + 1)
    test_pairs = build_swap_pairs(rows, test_idx, max_pairs=args.test_pairs, seed=args.seed + 2)
    same_pref_test = sum(
        1 for d_i, r_i in test_pairs if rows[d_i]["relation_prefix"] == rows[r_i]["relation_prefix"]
    )
    print(
        f"[{donor_name} -> {recip_name}] shared train={len(train_idx)}, val={len(val_idx)} ({len(val_pairs)} pairs), "
        f"test={len(test_idx)} ({len(test_pairs)} pairs, {same_pref_test}/{len(test_pairs)} same-prefix), dark_test={len(dark_test_indices)}",
        flush=True,
    )

    # Load all extracted FP16 layers on CPU
    acts_a = {L: torch.load(act_root / donor_name / f"layer_{L}.pt", map_location="cpu").numpy() for L in spec_a["layers"]}
    acts_b = {L: torch.load(act_root / recip_name / f"layer_{L}.pt", map_location="cpu").numpy() for L in spec_b["layers"]}

    # 1) Compute mKNN matrix on val split
    mknn_grid = {}
    best_mknn = (-1.0, None, None)
    val_sub = val_idx[:min(len(val_idx), 1000)]
    for la in spec_a["layers"]:
        for lb in spec_b["layers"]:
            val_m = compute_mknn(acts_a[la][val_sub], acts_b[lb][val_sub], k=10)
            mknn_grid[f"{la}:{lb}"] = round(val_m, 4)
            if val_m > best_mknn[0]:
                best_mknn = (val_m, la, lb)
    print(f"[{donor_name} -> {recip_name}] Best mKNN={best_mknn[0]:.4f} at L_A={best_mknn[1]}, L_B={best_mknn[2]}", flush=True)

    # Load frozen Recipient model B on GPU (ONLY ONE MODEL IN VRAM!)
    recip_dir = Path(args.models_root) / recip_name
    tokenizer_b = AutoTokenizer.from_pretrained(str(recip_dir), local_files_only=True, use_fast=True)
    if tokenizer_b.pad_token_id is None:
        tokenizer_b.pad_token = tokenizer_b.eos_token
    tokenizer_b.padding_side = "left"

    tok_ids_b = []
    subj_idx_b = []
    for r in rows:
        ids, s_idx, _ = find_subject_final_token(tokenizer_b, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids_b.append(ids)
        subj_idx_b.append(s_idx)

    torch.cuda.reset_peak_memory_stats()
    model_b = AutoModelForCausalLM.from_pretrained(
        str(recip_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model_b.eval()

    # 2) Validation sweep across mid layers (15%-55% depth = all layers >= index 2 in spec["layers"])
    mid_a = [L for L in spec_a["layers"] if L > spec_a["early_layer"] + 1]
    mid_b = [L for L in spec_b["layers"] if L > spec_b["early_layer"] + 1]
    val_donor_rows = [d_i for d_i, _ in val_pairs]

    def fit_clean_procrustes(xa_raw: np.ndarray, xb_raw: np.ndarray) -> tuple[ProcrustesMap, int]:
        mask = filter_norm_outliers(xa_raw, xb_raw, max_med_ratio=5.0)
        dropped = int((~mask).sum())
        return fit_procrustes(xa_raw[mask], xb_raw[mask]), dropped

    val_grid = {}
    best_val = (-1.0, None, None, None, 0)
    for la in mid_a:
        xa_tr = acts_a[la][train_idx]
        xa_val_d = acts_a[la][val_donor_rows]
        for lb in mid_b:
            xb_tr = acts_b[lb][train_idx]
            pmap, n_drop = fit_clean_procrustes(xa_tr, xb_tr)
            mapped_val = pmap.transform(xa_val_d, use_opt_scale=False)
            res = run_patched_eval(
                model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
                val_pairs, layer_b=lb, patch_vectors=mapped_val, batch_size=args.batch_size
            )
            acc = res["donor_flip_rate"]
            val_grid[f"{la}:{lb}"] = round(acc, 4)
            if acc > best_val[0]:
                best_val = (acc, la, lb, pmap, n_drop)
        print(f"  val sweep L_A={la:2d} done | best so far={best_val[0]:.3f} at ({best_val[1]}, {best_val[2]})", flush=True)

    best_val_acc, best_la, best_lb, best_map, opt_train_outliers_dropped = best_val
    print(f"[{donor_name} -> {recip_name}] Val-selected optimal layers: L_A={best_la}, L_B={best_lb} (val_flip={best_val_acc:.3f}, mKNN={mknn_grid[f'{best_la}:{best_lb}']:.4f}, train_outliers_dropped={opt_train_outliers_dropped})", flush=True)

    # Check s_norm vs s_opt on val at optimal pair
    mapped_val_opt = best_map.transform(acts_a[best_la][val_donor_rows], use_opt_scale=True)
    val_opt_res = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        val_pairs, layer_b=best_lb, patch_vectors=mapped_val_opt, batch_size=args.batch_size
    )

    # 3) Held-out TEST evaluation: all mandatory controls + full rank + PCA truncation + dark memories
    test_donor_rows = [d_i for d_i, _ in test_pairs]
    results = {}

    results["unpatched_baseline"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=None, patch_vectors=None, batch_size=args.batch_size
    )
    results["self_swap_ceiling"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=acts_b[best_lb][test_donor_rows].astype(np.float64),
        batch_size=args.batch_size
    )

    # Haar-random orthogonal control
    rand_map = random_orthogonal_map(best_map, seed=args.seed + 99)
    results["random_rotation_floor"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=rand_map.transform(acts_a[best_la][test_donor_rows]),
        batch_size=args.batch_size
    )

    # Shuffled-donor control (valid Procrustes R, mismatched random donor from test split)
    shuf_donors = list(test_donor_rows)
    rng_shuf = random.Random(args.seed + 77)
    for attempt in range(5):
        rng_shuf.shuffle(shuf_donors)
    results["shuffled_donor_floor"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=best_map.transform(acts_a[best_la][shuf_donors]),
        batch_size=args.batch_size
    )

    # Early-layer (5% depth) control
    ea, eb = spec_a["early_layer"], spec_b["early_layer"]
    early_map, _ = fit_clean_procrustes(acts_a[ea][train_idx], acts_b[eb][train_idx])
    results["early_layer_5pct_control"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=eb, patch_vectors=early_map.transform(acts_a[ea][test_donor_rows]),
        batch_size=args.batch_size
    )
    results["early_layer_5pct_control"]["layers"] = [ea, eb]
    results["early_layer_5pct_control"]["mknn"] = mknn_grid[f"{ea}:{eb}"]

    # mKNN-best layer control
    ma, mb = best_mknn[1], best_mknn[2]
    mknn_map, _ = fit_clean_procrustes(acts_a[ma][train_idx], acts_b[mb][train_idx])
    results["mknn_best_control"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=mb, patch_vectors=mknn_map.transform(acts_a[ma][test_donor_rows]),
        batch_size=args.batch_size
    )
    results["mknn_best_control"]["layers"] = [ma, mb]
    results["mknn_best_control"]["mknn"] = best_mknn[0]

    # Full-rank causal transfer (spread-matched scale_norm + scale_opt + all-train full-rank sensitivity)
    results["full_rank_transfer"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=best_map.transform(acts_a[best_la][test_donor_rows], use_opt_scale=False),
        batch_size=args.batch_size
    )
    results["full_rank_transfer_opt_scale"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=best_map.transform(acts_a[best_la][test_donor_rows], use_opt_scale=True),
        batch_size=args.batch_size
    )

    if opt_train_outliers_dropped > 0:
        raw_unfilt_map = fit_procrustes(acts_a[best_la][train_idx], acts_b[best_lb][train_idx])
        results["unfiltered_raw_transfer"] = run_patched_eval(
            model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
            test_pairs, layer_b=best_lb, patch_vectors=raw_unfilt_map.transform(acts_a[best_la][test_donor_rows], use_opt_scale=False),
            batch_size=args.batch_size
        )
        results["unfiltered_raw_transfer"]["scale_norm_unfiltered"] = round(raw_unfilt_map.scale_norm, 5)
        results["unfiltered_raw_transfer"]["train_outliers_present"] = opt_train_outliers_dropped

    # Full-rank sensitivity fit on ALL subject-disjoint train prompts (N >> d, eliminates N < d null-space)
    all_train_idx = [
        i for i, r in enumerate(rows)
        if r["split"] == "train" and meta_a["valid_span"][i] and meta_b["valid_span"][i]
    ]
    all_train_map, all_tr_drop = fit_clean_procrustes(acts_a[best_la][all_train_idx], acts_b[best_lb][all_train_idx])
    results["full_rank_all_train_fit"] = run_patched_eval(
        model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
        test_pairs, layer_b=best_lb, patch_vectors=all_train_map.transform(acts_a[best_la][test_donor_rows], use_opt_scale=False),
        batch_size=args.batch_size
    )
    results["full_rank_all_train_fit"]["n_train_all"] = len(all_train_idx) - all_tr_drop
    results["full_rank_all_train_fit"]["n_outliers_dropped"] = all_tr_drop

    # PCA rank truncation sweep (fit strictly on train_idx with same train-only outlier guard!)
    ks = [1024, 512, 256, 128, 64, 32, 16]
    opt_mask = filter_norm_outliers(acts_a[best_la][train_idx], acts_b[best_lb][train_idx], max_med_ratio=5.0)
    pca_maps = fit_pca_procrustes(acts_a[best_la][train_idx][opt_mask], acts_b[best_lb][train_idx][opt_mask], ks)
    results["pca_truncation"] = {}
    for k in ks:
        if k not in pca_maps:
            continue
        pm = pca_maps[k]
        res_k = run_patched_eval(
            model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
            test_pairs, layer_b=best_lb, patch_vectors=pm.transform(acts_a[best_la][test_donor_rows]),
            batch_size=args.batch_size
        )
        res_k["var_explained_a"] = round(pm.var_explained_a, 4)
        res_k["var_explained_b"] = round(pm.var_explained_b, 4)
        results["pca_truncation"][str(k)] = res_k

    # Dark memories (donor recalls, recipient fails standalone; patch recipient's OWN prompt with rotated donor key)
    dm_subset = dark_test_indices[:min(len(dark_test_indices), args.dark_max)]
    dm_pairs = [(i, i) for i in dm_subset]
    if dm_pairs:
        results["dark_memories"] = run_patched_eval(
            model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
            dm_pairs, layer_b=best_lb, patch_vectors=best_map.transform(acts_a[best_la][dm_subset]),
            batch_size=args.batch_size
        )
        results["dark_memories_random_control"] = run_patched_eval(
            model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
            dm_pairs, layer_b=best_lb, patch_vectors=rand_map.transform(acts_a[best_la][dm_subset]),
            batch_size=args.batch_size
        )

    # Optional chaining A -> M -> B (composed rigidly via M's layer, zero test-time use of M!)
    chain_info = None
    if args.chain_via:
        mid_name = args.chain_via
        spec_m = MODEL_SPECS[mid_name]
        meta_m = json.loads((act_root / mid_name / "meta.json").read_text())
        acts_m = {L: torch.load(act_root / mid_name / f"layer_{L}.pt", map_location="cpu").numpy() for L in spec_m["layers"]}

        # Shared train indices for A-M and M-B (strictly from train split!)
        tr_am = [i for i in range(len(rows)) if rows[i]["split"] == "train" and meta_a["valid_span"][i] and meta_m["valid_span"][i] and meta_a["recalled"][i] and meta_m["recalled"][i]]
        tr_mb = [i for i in range(len(rows)) if rows[i]["split"] == "train" and meta_m["valid_span"][i] and meta_b["valid_span"][i] and meta_m["recalled"][i] and meta_b["recalled"][i]]
        if len(tr_am) > args.max_train_facts:
            rng_c = random.Random(args.seed + 31)
            rng_c.shuffle(tr_am)
            tr_am = sorted(tr_am[:args.max_train_facts])
        if len(tr_mb) > args.max_train_facts:
            rng_c = random.Random(args.seed + 32)
            rng_c.shuffle(tr_mb)
            tr_mb = sorted(tr_mb[:args.max_train_facts])

        # Select optimal intermediate layer L_M on val_pairs
        mid_m_layers = [L for L in spec_m["layers"] if L > spec_m["early_layer"] + 1]
        best_chain = (-1.0, None, None)
        for lm in mid_m_layers:
            m_am, _ = fit_clean_procrustes(acts_a[best_la][tr_am], acts_m[lm][tr_am])
            m_mb, _ = fit_clean_procrustes(acts_m[lm][tr_mb], acts_b[best_lb][tr_mb])
            comp = compose_procrustes(m_am, m_mb)
            res_cv = run_patched_eval(
                model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
                val_pairs, layer_b=best_lb, patch_vectors=comp.transform(acts_a[best_la][val_donor_rows]),
                batch_size=args.batch_size
            )
            if res_cv["donor_flip_rate"] > best_chain[0]:
                best_chain = (res_cv["donor_flip_rate"], lm, comp)

        _, best_lm, best_comp = best_chain
        chain_res = run_patched_eval(
            model_b, tokenizer_b, rows, tok_ids_b, subj_idx_b,
            test_pairs, layer_b=best_lb, patch_vectors=best_comp.transform(acts_a[best_la][test_donor_rows]),
            batch_size=args.batch_size
        )
        chain_info = {
            "via_model": mid_name,
            "via_layer": best_lm,
            "n_train_am": len(tr_am),
            "n_train_mb": len(tr_mb),
            "val_flip_rate": round(best_chain[0], 4),
            "test_result": chain_res,
            "retention_vs_direct": round(chain_res["donor_flip_rate"] / max(results["full_rank_transfer"]["donor_flip_rate"], 1e-9), 4),
        }

    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    # Save fitted transform artifact
    tf_dir = Path(args.transforms_root)
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf_path = tf_dir / f"{donor_name}_to_{recip_name}_L{best_la}_to_L{best_lb}.npz"
    np.savez_compressed(
        tf_path,
        mu_a=best_map.mu_a,
        mu_b=best_map.mu_b,
        R=best_map.R.astype(np.float32),
        scale_norm=np.array([best_map.scale_norm]),
        scale_opt=np.array([best_map.scale_opt]),
        singular_values=best_map.singular_values,
    )

    # Compute Pass/Fail gates
    self_ceil = results["self_swap_ceiling"]["donor_flip_rate"]
    full_flip = results["full_rank_transfer"]["donor_flip_rate"]
    k256_flip = results["pca_truncation"]["256"]["donor_flip_rate"]
    rand_floor = results["random_rotation_floor"]["donor_flip_rate"]
    shuf_floor = results["shuffled_donor_floor"]["donor_flip_rate"]

    gates = {
        "random_rotation_floor_le_3pct": rand_floor <= 0.03,
        "shuffled_donor_floor_le_3pct": shuf_floor <= 0.03,
        "full_rank_ge_60pct_of_self_swap": (full_flip / max(self_ceil, 1e-9)) >= 0.60,
        "full_rank_ratio_vs_self_swap": round(full_flip / max(self_ceil, 1e-9), 4),
        "pca256_ge_70pct_of_full_rank": (k256_flip / max(full_flip, 1e-9)) >= 0.70,
        "pca256_ratio_vs_full_rank": round(k256_flip / max(full_flip, 1e-9), 4),
        "peak_vram_lt_23gib": peak_vram_mib < (23.0 * 1024),
    }

    report = {
        "pair": f"{donor_name} -> {recip_name}",
        "donor": donor_name,
        "donor_hf": spec_a["hf_id"],
        "recipient": recip_name,
        "recipient_hf": spec_b["hf_id"],
        "seed": args.seed,
        "splits": {
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "val_pairs": len(val_pairs),
            "test_pairs": len(test_pairs),
            "test_same_prefix_pairs": same_pref_test,
            "dark_test_candidates": len(dark_test_indices),
            "dark_test_evaluated": len(dm_pairs),
        },
        "optimal_layers": {
            "donor_layer": best_la,
            "donor_depth_pct": round(100.0 * best_la / spec_a["num_layers"], 1),
            "recipient_layer": best_lb,
            "recipient_depth_pct": round(100.0 * best_lb / spec_b["num_layers"], 1),
            "val_flip_norm_scale": round(best_val_acc, 4),
            "val_flip_opt_scale": round(val_opt_res["donor_flip_rate"], 4),
            "scale_norm": round(best_map.scale_norm, 4),
            "scale_opt": round(best_map.scale_opt, 4),
            "train_outliers_dropped": opt_train_outliers_dropped,
            "mknn_at_optimal": mknn_grid[f"{best_la}:{best_lb}"],
            "best_mknn": {"value": round(best_mknn[0], 4), "layers": [best_mknn[1], best_mknn[2]]},
        },
        "mknn_grid": mknn_grid,
        "val_flip_grid": val_grid,
        "test_results": results,
        "chaining": chain_info,
        "gates": gates,
        "transform_artifact": str(tf_path),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "wall_seconds": round(time.time() - t0, 1),
    }

    rep_dir = Path(args.reports_root)
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"{donor_name}_to_{recip_name}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== SUMMARY: {donor_name} -> {recip_name} ===")
    print(f"  Optimal layers : L_A={best_la} ({report['optimal_layers']['donor_depth_pct']}%) -> L_B={best_lb} ({report['optimal_layers']['recipient_depth_pct']}%) | mKNN={mknn_grid[f'{best_la}:{best_lb}']:.4f}")
    print(f"  Best mKNN      : {best_mknn[0]:.4f} at L_A={best_mknn[1]} -> L_B={best_mknn[2]} | mKNN-best test flip={results['mknn_best_control']['donor_flip_rate']*100:.1f}%")
    print(f"  5% Early ctrl  : L_A={ea} -> L_B={eb} | mKNN={mknn_grid[f'{ea}:{eb}']:.4f} | test flip={results['early_layer_5pct_control']['donor_flip_rate']*100:.1f}%")
    print(f"  Unpatched      : retain={results['unpatched_baseline']['recipient_retain_rate']*100:.1f}%")
    print(f"  Self-swap ceil : {self_ceil*100:.1f}%")
    print(f"  Full-rank A->B : {full_flip*100:.1f}% ({gates['full_rank_ratio_vs_self_swap']*100:.1f}% of self-swap) | opt-scale={results['full_rank_transfer_opt_scale']['donor_flip_rate']*100:.1f}% | all-train={results['full_rank_all_train_fit']['donor_flip_rate']*100:.1f}% (n={results['full_rank_all_train_fit']['n_train_all']})")
    print(f"  Random floor   : Haar={rand_floor*100:.1f}% | Shuffled={shuf_floor*100:.1f}%")
    print("  PCA curve      : " + ", ".join(f"k={k}:{results['pca_truncation'][str(k)]['donor_flip_rate']*100:.1f}%" for k in ks if str(k) in results["pca_truncation"]))
    if "dark_memories" in results:
        print(f"  Dark memories  : {results['dark_memories']['donor_flip_rate']*100:.1f}% vs rand={results['dark_memories_random_control']['donor_flip_rate']*100:.1f}% (n={len(dm_pairs)})")
    if chain_info:
        print(f"  Chained via {chain_info['via_model']} (L={chain_info['via_layer']}): {chain_info['test_result']['donor_flip_rate']*100:.1f}% ({chain_info['retention_vs_direct']*100:.1f}% of direct)")
    print(f"  Gates          : {gates}")
    print(f"  Peak VRAM      : {peak_vram_mib:.1f} MiB | Wall: {report['wall_seconds']}s | Saved: {rep_path}\n", flush=True)

    del model_b
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-data")
    p1.add_argument("--parquet", required=True)
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--min-rel-count", type=int, default=100)
    p1.add_argument("--seed", type=int, default=20261202)

    p2 = sub.add_parser("extract")
    p2.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    p2.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    p2.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    p2.add_argument("--out-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--max-new-tokens", type=int, default=6)

    p3 = sub.add_parser("eval-pair")
    p3.add_argument("--donor", required=True, choices=list(MODEL_SPECS.keys()))
    p3.add_argument("--recipient", required=True, choices=list(MODEL_SPECS.keys()))
    p3.add_argument("--chain-via", default=None, choices=list(MODEL_SPECS.keys()))
    p3.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    p3.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    p3.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    p3.add_argument("--transforms-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "transforms"))
    p3.add_argument("--reports-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports"))
    p3.add_argument("--max-train-facts", type=int, default=4500)
    p3.add_argument("--val-pairs", type=int, default=150)
    p3.add_argument("--test-pairs", type=int, default=500)
    p3.add_argument("--dark-max", type=int, default=500)
    p3.add_argument("--batch-size", type=int, default=32)
    p3.add_argument("--seed", type=int, default=20261202)

    args = p.parse_args()
    if args.cmd == "prepare-data":
        cmd_prepare_data(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "eval-pair":
        cmd_eval_pair(args)


if __name__ == "__main__":
    main()
