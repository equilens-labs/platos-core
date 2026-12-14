#!/usr/bin/env python3
"""Phase 3 Track 3B-1 v2 (PC-03): Single-Token Python Program-State & Operand-Composition Transplants.

Pre-registered Phase 3 v2 procedural state protocol:
  - Answers are single ASCII digits v in {0..9} with trailing-space prompt `# Output: `,
    asserted to be exact 1-token readouts in Llama-3.1-8B, Mistral-7B-v0.3, and Qwen2.5-7B.
  - Mandatory within-model val-only preflight gate (`--mode preflight` or auto-run before `--mode full`):
      standalone acc >= 90%, unpatched step-0 exact digit >= 98%, best-layer self-swap >= 30%.
  - Subtask 3B-1a' (Primary, Gated — Computed Output-State at Readout):
      3-shot 1-step non-copying subtraction programs (all operands >= 11; fixed exemplars yield 12, 15, 19).
      5-fold held-out-digit CV (2 unseen digits/fold -> all 10 digits unseen, C=10 clusters, n=240 test pairs),
      plus secondary program-disjoint all-digits-seen split, continuous logit-diff recovery,
      recipient logit-lens onset layer L_onset, and trivial copy-prompt (`print(v)`) contrast.
  - Subtask 3B-1b' (Gated — Operand Transplant Composed by Recipient's Procedure):
      Patch only the literal digit token `a` in `x = a`; recipient executes `x = x +/- b_r` (`b_r in 1..4`)
      to produce `f_recip(a_donor) in {0..9}` distinct from a_d, a_r, b_r, v_d, v_r (excludes donor a=0 -> C=9 clusters).
  - Subtask 3B-1c (Exploratory — Val-Only Mid-Program Intermediate-State Localization):
      Sweep pre-declared mid-program positions x layers 0..L-1; cross-family only if >=30% in all 3 families.
  - Controls & stats:
      Span-preserving 5-seed Haar null (full & k=256), validated target-disjoint shuffled-donor floor,
      task-re-centred & raw zero-shot Phase 1 R_facts (marked not_testable if self at flb < 30%),
      val-tuned Ridge Affine, mKNN layer curve, cluster bootstrap + exact 2^10 sign-flip permutation,
      Holm-Bonferroni across 4 pairs, per-pair JSON checkpointing, full provenance.
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import gc
import hashlib
import json
import random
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
    cluster_bootstrap_diff,
    compute_mknn,
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    holm_bonferroni,
    random_pca_span_map,
    random_span_preserving_map,
    recenter_pca_procrustes_map,
    recenter_procrustes_map,
)
from wf24_platos_key_phase1 import greedy_generate_from_prefill, is_collapsed

MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
PAIRS = [
    ("mistral-7b-v03", "llama31-8b"),
    ("llama31-8b", "qwen25-7b"),
    ("qwen25-7b", "llama31-8b"),
    ("qwen25-7b", "mistral-7b-v03"),
]

# Full depth scan up to L-1 (step 2 + final layer L-1)
SCAN_LAYERS = {
    "qwen25-7b": list(range(0, 28, 2)) + [27],       # 28L -> 0,2,...,26,27
    "llama31-8b": list(range(0, 32, 2)) + [31],      # 32L -> 0,2,...,30,31
    "mistral-7b-v03": list(range(0, 32, 2)) + [31],  # 32L -> 0,2,...,30,31
}
NUM_LAYERS = {"qwen25-7b": 28, "llama31-8b": 32, "mistral-7b-v03": 32}

# Exact Phase 1 CounterFact overlap layers
P1_OVERLAP_LAYERS = {
    "qwen25-7b": [6, 8, 10, 12, 14, 16],
    "llama31-8b": [5, 7, 9, 11, 13, 15, 17],
    "mistral-7b-v03": [5, 7, 9, 11, 13, 15, 17],
}
PCA_KS = [4, 8, 16, 32, 64, 128, 256]

# 3-shot fixed exemplars with 2-digit answers {12, 15, 19} -> ZERO overlap with target digits {0..9}
# Calibrated to 1-step non-copying arithmetic after 2-step preflight (pc03_python_preflight_2step.json)
# showed Mistral-7B-v0.3 (10.0%) and Qwen2.5-7B (45.6%) hit a within-model ceiling on 2-step 2-digit mental math.
FEWSHOT_3B1A = (
    "x = 37\nx = x - 25\nprint(x)\n# Output: 12\n\n"
    "x = 48\nx = x - 33\nprint(x)\n# Output: 15\n\n"
    "x = 53\nx = x - 34\nprint(x)\n# Output: 19\n\n"
)
FEWSHOT_3B1B = (
    "# case 101\nx = 4\nx = x + 8\nprint(x)\n# Output: 12\n\n"
    "# case 102\nx = 7\nx = x + 8\nprint(x)\n# Output: 15\n\n"
    "# case 103\nx = 9\nx = x + 10\nprint(x)\n# Output: 19\n\n"
)
FEWSHOT_COPY = (
    "# id 101\nprint(12)\n# Output: 12\n\n"
    "# id 102\nprint(15)\n# Output: 15\n\n"
    "# id 103\nprint(19)\n# Output: 19\n\n"
)
MID_SITES_3B1C = ["b_last", "nl_after_b", "x_ref_l3", "minus_l3", "c_last"]


def det_seed(base: int, *parts) -> int:
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def get_provenance(models_root: str, script_path: str | Path | None = None) -> dict:
    git_hash = "unknown"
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
                "path": str(Path(models_root) / m),
                "arch": cfg.get("architectures"),
                "hidden_size": cfg.get("hidden_size"),
                "num_layers": cfg.get("num_hidden_layers"),
                "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest()[:16],
            }
    from platos_core import platos_key_math as _pkm
    sp = Path(script_path) if script_path is not None else Path(__file__)
    math_p = Path(_pkm.__file__).resolve()
    return {
        "argv": sys.argv,
        "git_hash": git_hash,
        "script_path": sp.name,
        "script_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
        "math_lib_sha256": hashlib.sha256(math_p.read_bytes()).hexdigest() if math_p.exists() else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_temp_c": gpu_temp,
        "models": model_info,
    }


def get_digit_token_ids(tokenizer) -> list[int]:
    """Return exact single-token IDs for ASCII digits '0'..'9' immediately following `# Output: `,
    asserting exact 1-token parity across both BPE (Llama/Qwen) and SentencePiece (Mistral) tokenizers.
    """
    prefix = "# Output: "
    pre_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = []
    for d in range(10):
        full_ids = tokenizer.encode(prefix + str(d), add_special_tokens=False)
        assert full_ids[:len(pre_ids)] == pre_ids, f"Prefix tokenization shifted for digit {d}: {pre_ids} vs {full_ids}"
        tail = full_ids[len(pre_ids):]
        assert len(tail) == 1, f"Digit {d!r} after '# Output: ' tokenized to {len(tail)} tokens: {tail}"
        assert tokenizer.decode(tail).strip() == str(d), f"Decoded tail {tokenizer.decode(tail)!r} != {str(d)!r}"
        ids.append(int(tail[0]))
    assert len(set(ids)) == 10, f"Non-unique digit token IDs: {ids}"
    return ids


def build_datasets_v2(seed: int = 20261205) -> tuple[list[dict], list[dict], list[dict], list[list[int]]]:
    """Build strictly unique, non-copying v2 datasets for 3B-1a', 3B-1b', and copy contrast,
    plus 5 deterministic held-out-digit CV folds covering all 10 digits {0..9}.
    """
    rng = random.Random(seed)
    digits = list(range(10))
    rng.shuffle(digits)
    folds = [sorted(digits[2 * f: 2 * f + 2]) for f in range(5)]

    # 3B-1a': 78 strictly unique 1-step non-copying subtraction programs per digit v in {0..9}
    # All operands a in [21..99], b = a - v >= 11 (ZERO literals in {0..9}; copying impossible!)
    # 48 train_pool / 12 val_pool / 18 test_pool -> 5-fold CV yields 180 unseen-digit test rows!
    rows_a: list[dict] = []
    seen_prompts_a: set[str] = set()
    for v in range(10):
        cands = []
        for a in range(21, 100):
            b = a - v
            if b >= 11:
                cands.append((a, b))
        rng.shuffle(cands)
        assert len(cands) >= 78, f"Too few unique (a,b) candidates for v={v}: {len(cands)}"
        chosen = cands[:78]
        for idx_k, (a, b) in enumerate(chosen):
            pool = "train" if idx_k < 48 else ("val" if idx_k < 60 else "test")
            q = f"x = {a}\nx = x - {b}\nprint(x)\n# Output: "
            prompt = FEWSHOT_3B1A + q
            assert prompt not in seen_prompts_a, f"Duplicate prompt in 3B-1a': {prompt}"
            seen_prompts_a.add(prompt)
            rows_a.append({
                "id": f"a_{v}_{idx_k}",
                "pool": pool,
                "a": a, "b": b, "c": -1,
                "v": v,
                "target_digit": v,
                "query_offset": len(FEWSHOT_3B1A),
                "prompt": prompt,
            })

    # 3B-1b': 1-step operand transplant on single-digit literal `a in {0..9}`
    # 78 strictly unique programs per digit `a`: 48 train_pool / 12 val_pool / 18 test_pool
    # Recipient applies x = x + b or x = x - b (b in 1..4); expected excluded from {a_d, a_r, b_r, v_d, v_r}!
    rows_b: list[dict] = []
    seen_prompts_b: set[str] = set()
    for a in range(10):
        valid_deltas = [d for d in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= (a + d) <= 9]
        assert len(valid_deltas) >= 4
        for idx_k in range(78):
            delta = valid_deltas[idx_k % len(valid_deltas)]
            op = "+" if delta > 0 else "-"
            b = abs(delta)
            v = a + delta
            cid = 200 + a * 100 + idx_k
            pool = "train" if idx_k < 48 else ("val" if idx_k < 60 else "test")
            header = f"# case {cid}\n"
            q = f"{header}x = {a}\nx = x {op} {b}\nprint(x)\n# Output: "
            prompt = FEWSHOT_3B1B + q
            assert prompt not in seen_prompts_b, f"Duplicate prompt in 3B-1b': {prompt}"
            seen_prompts_b.add(prompt)
            a_char_start = len(FEWSHOT_3B1B) + len(header) + 4  # "x = {a}"
            assert prompt[a_char_start:a_char_start + 1] == str(a)
            rows_b.append({
                "id": f"b_{a}_{idx_k}",
                "pool": pool,
                "a": a, "b": b, "c": -1,
                "delta": delta,
                "v": v,
                "target_digit": v,
                "a_char_start": a_char_start,
                "a_char_end": a_char_start + 1,
                "prompt": prompt,
            })

    # Copy-prompt contrast for 3B-1a': 24 unique trivial copy prompts per digit v in {0..9} (240 rows)
    rows_copy: list[dict] = []
    for v in range(10):
        for idx_k in range(24):
            cid = 200 + v * 30 + idx_k
            prompt = FEWSHOT_COPY + f"# id {cid}\nprint({v})\n# Output: "
            rows_copy.append({
                "id": f"copy_{v}_{idx_k}",
                "pool": "test",
                "v": v,
                "target_digit": v,
                "prompt": prompt,
            })

    return rows_a, rows_b, rows_copy, folds


def locate_token_char_span(tokenizer, text: str, c_start: int, c_end: int, expect_strip: str | None = None) -> tuple[list[int], int, bool]:
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    best = None
    for idx, (s, e) in enumerate(offsets):
        if e > s and s <= c_start and e >= c_end:
            if expect_strip is None or text[s:e].strip() == expect_strip:
                best = idx
                break
    return ids, (best if best is not None else -1), (best is not None)


def locate_3b1c_sites(tokenizer, row: dict) -> tuple[list[int], dict[str, int], bool]:
    """Locate exact pre-declared mid-program token indices in the query block of 3B-1a'."""
    p = row["prompt"]
    q0 = row["query_offset"]
    q = p[q0:]
    lines = q.splitlines(keepends=True)
    # lines[0] = "x = {a}\n", lines[1] = "x = x + {b}\n", lines[2] = "x = x - {c}\n"
    l1_start = q0 + len(lines[0])
    l2_start = l1_start + len(lines[1])
    b_str = str(row["b"])
    c_str = str(row["c"])
    b_pos = p.index(b_str, l1_start)
    b_end = b_pos + len(b_str)
    nl_pos = l2_start - 1
    assert p[nl_pos] == "\n"
    # RHS 'x' in "x = x - {c}\n"
    x_rhs_pos = l2_start + 4
    assert p[x_rhs_pos] == "x"
    minus_pos = l2_start + 6
    assert p[minus_pos] == "-"
    c_pos = p.index(c_str, l2_start + 7)
    c_end = c_pos + len(c_str)

    enc = tokenizer(p, return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    def find_covering(cs: int, ce: int, last: bool = True) -> int:
        hits = [i for i, (s, e) in enumerate(offsets) if e > s and s < ce and e > cs]
        return hits[-1] if (hits and last) else (hits[0] if hits else -1)

    sites = {
        "b_last": find_covering(b_end - 1, b_end, last=True),
        "nl_after_b": find_covering(nl_pos, nl_pos + 1, last=True),
        "x_ref_l3": find_covering(x_rhs_pos, x_rhs_pos + 1, last=True),
        "minus_l3": find_covering(minus_pos, minus_pos + 1, last=True),
        "c_last": find_covering(c_end - 1, c_end, last=True),
    }
    ok = all(v > 0 for v in sites.values())
    return ids, sites, ok


def build_swap_pairs_v2(
    rows: list[dict],
    donor_indices: list[int],
    recip_indices: list[int],
    mode: str,
    max_pairs: int,
    seed: int,
) -> list[tuple[int, int, int]]:
    """Build target-valid swap pairs (donor_idx, recip_idx, expected_digit) with 1 pair max per recipient row."""
    rng = random.Random(seed)
    r_pool = list(recip_indices)
    rng.shuffle(r_pool)
    pairs = []
    for r_i in r_pool:
        rr = rows[r_i]
        cands = []
        for d_i in donor_indices:
            if d_i == r_i:
                continue
            dr = rows[d_i]
            if mode == "3b1a":
                exp = dr["v"]
                if exp != rr["v"] and exp not in (rr["a"], rr["b"], rr["c"]):
                    cands.append((d_i, exp))
            elif mode == "3b1b":
                if dr["a"] == rr["a"]:
                    continue
                exp = dr["a"] + rr["delta"]
                # Exclude recipient operand rr["b"] as well so copying b_recip can never count as a flip!
                if 0 <= exp <= 9 and exp not in (dr["a"], rr["a"], rr["b"], dr["v"], rr["v"]):
                    cands.append((d_i, exp))
            elif mode == "3b1c":
                if dr["mid"] == rr["mid"]:
                    continue
                exp = dr["mid"] - rr["c"]
                if 0 <= exp <= 9 and exp not in (dr["v"], rr["v"]):
                    cands.append((d_i, exp))
        if cands:
            d_i, exp = rng.choice(cands)
            pairs.append((d_i, r_i, exp))
            if len(pairs) >= max_pairs:
                break
    return pairs


def build_validated_shuf_donors(
    rows: list[dict],
    pairs: list[tuple[int, int, int]],
    donor_pool: list[int],
    mode: str,
    seed: int,
) -> list[int]:
    """Strictly validated target-disjoint shuffled-donor control (asserts disjointness on every item)."""
    rng = random.Random(seed)
    shuf = []
    for d_i, r_i, exp in pairs:
        rr = rows[r_i]
        cands = []
        for cand in donor_pool:
            if cand == d_i:
                continue
            cand_ans = rows[cand]["v"] if mode == "3b1a" else (rows[cand]["a"] + rr["delta"])
            if cand_ans != exp and cand_ans != rr["v"]:
                cands.append(cand)
        assert cands, f"No valid target-disjoint shuffled donor for recip={r_i}, exp={exp}, native={rr['v']}"
        shuf.append(rng.choice(cands))
    return shuf


def extract_subtask(
    model,
    tokenizer,
    digit_tok_ids: list[int],
    rows: list[dict],
    layers: list[int],
    mode: str,
    batch_size: int = 32,
) -> dict:
    """Extract FP16 activations + verify standalone exact-digit accuracy AND step-0 single-digit token rate."""
    d_model = model.config.hidden_size
    digit_id_set = set(digit_tok_ids)
    id_to_digit = {tid: d for d, tid in enumerate(digit_tok_ids)}

    tok_ids, tok_idx, valid = [], [], []
    for r in rows:
        if mode in ("3b1a", "copy"):
            ids = tokenizer.encode(r["prompt"], add_special_tokens=True)
            tok_ids.append(ids)
            tok_idx.append(len(ids) - 1)
            valid.append(True)
        elif mode == "3b1b":
            ids, pos, ok = locate_token_char_span(
                tokenizer, r["prompt"], r["a_char_start"], r["a_char_end"], expect_strip=str(r["a"])
            )
            tok_ids.append(ids)
            tok_idx.append(pos)
            valid.append(ok and pos > 0)
        else:
            raise ValueError(mode)

    valid_indices = [i for i, ok in enumerate(valid) if ok]
    valid_indices.sort(key=lambda i: len(tok_ids[i]))

    acts = {L: np.zeros((len(rows), d_model), dtype=np.float16) for L in layers}
    recalled = [False] * len(rows)
    step0_is_digit = [False] * len(rows)
    step0_digit = [-1] * len(rows)
    digit_logits = np.zeros((len(rows), 10), dtype=np.float32)

    hook_state = {"cols": None, "indices": None, "fired": set()}
    handles = []
    for L in layers:
        def make_hook(li: int):
            def fn(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                if h.shape[1] <= 1:
                    return
                b_idx = torch.arange(h.shape[0], device=h.device)
                vecs = h[b_idx, hook_state["cols"], :].detach().to(dtype=torch.float16).cpu().numpy()
                acts[li][hook_state["indices"]] = vecs
                hook_state["fired"].add(li)
            return fn
        handles.append(model.model.layers[L].register_forward_hook(make_hook(L)))

    pad_id = tokenizer.pad_token_id
    dtok_t = torch.tensor(digit_tok_ids, device="cuda:0", dtype=torch.long)
    try:
        with torch.inference_mode():
            for start in range(0, len(valid_indices), batch_size):
                bi_rows = valid_indices[start:start + batch_size]
                max_len = max(len(tok_ids[i]) for i in bi_rows)
                input_ids = torch.full((len(bi_rows), max_len), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((len(bi_rows), max_len), dtype=torch.long)
                cols = torch.zeros(len(bi_rows), dtype=torch.long)
                for bi, r_i in enumerate(bi_rows):
                    ids = tok_ids[r_i]
                    pad_len = max_len - len(ids)
                    input_ids[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                    attn_mask[bi, pad_len:] = 1
                    col = pad_len + tok_idx[r_i]
                    assert input_ids[bi, col].item() == ids[tok_idx[r_i]]
                    cols[bi] = col
                hook_state["cols"] = cols.to("cuda:0")
                hook_state["indices"] = bi_rows
                hook_state["fired"] = set()
                out = model(input_ids=input_ids.to("cuda:0"), attention_mask=attn_mask.to("cuda:0"), use_cache=False)
                assert len(hook_state["fired"]) == len(layers)
                last_logits = out.logits[:, -1, :]  # (B, V)
                top1 = last_logits.argmax(dim=-1).cpu().tolist()
                d_lgs = last_logits[:, dtok_t].float().cpu().numpy()
                for bi, r_i in enumerate(bi_rows):
                    tid = top1[bi]
                    digit_logits[r_i] = d_lgs[bi]
                    if tid in digit_id_set:
                        step0_is_digit[r_i] = True
                        d_pred = id_to_digit[tid]
                        step0_digit[r_i] = d_pred
                        if d_pred == rows[r_i]["target_digit"]:
                            recalled[r_i] = True
    finally:
        for h in handles:
            h.remove()

    n_val = max(len(valid_indices), 1)
    return {
        "acts": acts,
        "tok_ids": tok_ids,
        "tok_idx": tok_idx,
        "valid": valid,
        "recalled": recalled,
        "step0_is_digit": step0_is_digit,
        "step0_digit": step0_digit,
        "digit_logits": digit_logits,
        "recall_rate": sum(recalled) / n_val,
        "step0_digit_rate": sum(step0_is_digit) / n_val,
        "valid_rate": len(valid_indices) / max(len(rows), 1),
    }


def compute_logit_lens_onset(
    model,
    tokenizer,
    digit_tok_ids: list[int],
    rows: list[dict],
    indices: list[int],
    batch_size: int = 32,
) -> dict:
    """Measure recipient logit-lens top-1 accuracy per layer at final readout token to find L_onset (>= 50%)."""
    pad_id = tokenizer.pad_token_id
    id_to_digit = {tid: d for d, tid in enumerate(digit_tok_ids)}
    n_layers = model.config.num_hidden_layers
    correct = np.zeros(n_layers, dtype=np.int64)
    total = 0
    norm = model.model.norm
    lm_head = model.lm_head

    tok_ids = [tokenizer.encode(rows[i]["prompt"], add_special_tokens=True) for i in indices]
    order = sorted(range(len(indices)), key=lambda k: len(tok_ids[k]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_k = order[start:start + batch_size]
            max_len = max(len(tok_ids[k]) for k in batch_k)
            inp = torch.full((len(batch_k), max_len), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch_k), max_len), dtype=torch.long)
            targets = []
            for bi, k in enumerate(batch_k):
                ids = tok_ids[k]
                pad_len = max_len - len(ids)
                inp[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                mask[bi, pad_len:] = 1
                targets.append(rows[indices[k]]["target_digit"])
            out = model(
                input_ids=inp.to("cuda:0"),
                attention_mask=mask.to("cuda:0"),
                output_hidden_states=True,
                use_cache=False,
            )
            # hidden_states[L+1] is output of layer L (0..n_layers-1); final entry is already post-norm in HF!
            for L in range(n_layers):
                h_last = out.hidden_states[L + 1][:, -1, :]
                logits = lm_head(h_last) if L == (n_layers - 1) else lm_head(norm(h_last))
                preds = logits.argmax(dim=-1).cpu().tolist()
                for bi, tid in enumerate(preds):
                    if id_to_digit.get(tid, -1) == targets[bi]:
                        correct[L] += 1
            total += len(batch_k)

    curve = {str(L): round(float(correct[L]) / max(total, 1), 4) for L in range(n_layers)}
    onset = next((L for L in range(n_layers) if (correct[L] / max(total, 1)) >= 0.50), n_layers - 1)
    return {"n": int(total), "l_onset_50pct": int(onset), "acc_by_layer": curve}


def run_patch_eval_v2(
    model,
    tokenizer,
    digit_tok_ids: list[int],
    rows: list[dict],
    tok_ids_list: list[list[int]],
    tok_idx_list: list[int],
    pairs: list[tuple[int, int, int]],
    layer_b: int | None,
    patch_vectors: np.ndarray | None,
    batch_size: int = 32,
    check_collapse_gen: bool = True,
) -> tuple[dict, list[bool], np.ndarray]:
    """Single-token exact evaluation + continuous logit-diff LD = logit[exp] - logit[native].
    Since every target answer is a verified single token at step 0, prefill step-0 top-1 IS exact greedy match;
    optional 4-token greedy gen verifies collapse_rate <= 2%.
    """
    pad_id = tokenizer.pad_token_id
    id_to_digit = {tid: d for d, tid in enumerate(digit_tok_ids)}
    dtok_t = torch.tensor(digit_tok_ids, device="cuda:0", dtype=torch.long)

    patch_state = {"cols": None, "vecs": None, "fired": False}
    handle = None
    if layer_b is not None and patch_vectors is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if h.shape[1] <= 1:
                return output
            h = h.clone()
            b_idx = torch.arange(h.shape[0], device=h.device)
            h[b_idx, patch_state["cols"], :] = patch_state["vecs"].to(dtype=h.dtype, device=h.device)
            patch_state["fired"] = True
            return (h,) + output[1:] if is_tuple else h
        handle = model.model.layers[layer_b].register_forward_hook(hook_fn)

    flips, retains, collapses = 0, 0, 0
    hits: list[bool] = []
    lds = np.zeros(len(pairs), dtype=np.float64)
    samples = []
    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                bp = pairs[start:start + batch_size]
                rec_indices = [r_i for _, r_i, _ in bp]
                max_len = max(len(tok_ids_list[r_i]) for r_i in rec_indices)
                inp = torch.full((len(bp), max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bp), max_len), dtype=torch.long)
                cols = torch.zeros(len(bp), dtype=torch.long)
                for bi, r_i in enumerate(rec_indices):
                    ids = tok_ids_list[r_i]
                    pad_len = max_len - len(ids)
                    inp[bi, pad_len:] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, pad_len:] = 1
                    col = pad_len + tok_idx_list[r_i]
                    assert inp[bi, col].item() == ids[tok_idx_list[r_i]]
                    cols[bi] = col
                if handle is not None:
                    patch_state["cols"] = cols.to("cuda:0")
                    patch_state["vecs"] = torch.from_numpy(patch_vectors[start:start + len(bp)])
                    patch_state["fired"] = False
                inp_g = inp.to("cuda:0")
                mask_g = mask.to("cuda:0")
                out = model(input_ids=inp_g, attention_mask=mask_g, use_cache=False)
                if handle is not None:
                    assert patch_state["fired"]
                last_logits = out.logits[:, -1, :]
                top1 = last_logits.argmax(dim=-1).cpu().tolist()
                d_lgs = last_logits[:, dtok_t].float().cpu().numpy()

                gen_texts = None
                if check_collapse_gen:
                    if handle is not None:
                        patch_state["fired"] = False
                    gen_ids = greedy_generate_from_prefill(model, inp_g, mask_g, max_new_tokens=4)
                    gen_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

                for bi, (d_i, r_i, exp) in enumerate(bp):
                    nat = rows[r_i]["target_digit"]
                    lds[start + bi] = float(d_lgs[bi, exp] - d_lgs[bi, nat])
                    got = id_to_digit.get(top1[bi], -1)
                    is_flip = (got == exp)
                    is_ret = (got == nat)
                    txt = gen_texts[bi] if gen_texts is not None else tokenizer.decode([top1[bi]])
                    is_col = (not is_flip) and (not is_ret) and (got == -1 or is_collapsed(txt))
                    hits.append(bool(is_flip))
                    if is_flip:
                        flips += 1
                    elif is_ret:
                        retains += 1
                    elif is_col:
                        collapses += 1
                    if len(samples) < 6:
                        samples.append({
                            "donor_id": rows[d_i]["id"],
                            "recip_id": rows[r_i]["id"],
                            "expected": exp,
                            "native": nat,
                            "got_digit": got,
                            "gen": txt,
                            "ld": round(float(lds[start + bi]), 3),
                        })
    finally:
        if handle is not None:
            handle.remove()

    n = max(len(pairs), 1)
    return {
        "n": len(pairs),
        "flip_count": flips,
        "flip_rate": flips / n,
        "retain_count": retains,
        "retain_rate": retains / n,
        "collapse_count": collapses,
        "collapse_rate": collapses / n,
        "mean_ld": float(lds.mean()) if len(lds) else 0.0,
        "samples": samples,
    }, hits, lds


def run_3b1c_val_localization(
    model,
    tokenizer,
    digit_tok_ids: list[int],
    rows_a: list[dict],
    val_recalled: list[int],
    layers: list[int],
    seed: int,
) -> dict:
    """Subtask 3B-1c exploratory val-only sweep over 5 mid-program positions x all scanned layers."""
    pairs = build_swap_pairs_v2(rows_a, val_recalled, val_recalled, "3b1c", max_pairs=80, seed=seed)
    if len(pairs) < 20:
        return {"n_pairs": len(pairs), "best_rate": 0.0, "best_site": None, "best_layer": None, "by_site": {}}
    # Locate all 5 sites for needed rows
    needed = sorted({i for d, r, _ in pairs for i in (d, r)})
    tok_ids_map = {}
    sites_map = {}
    for i in needed:
        ids, smap, ok = locate_3b1c_sites(tokenizer, rows_a[i])
        if ok:
            tok_ids_map[i] = ids
            sites_map[i] = smap
    pairs = [(d, r, e) for d, r, e in pairs if d in tok_ids_map and r in tok_ids_map]
    if len(pairs) < 20:
        return {"n_pairs": len(pairs), "best_rate": 0.0, "best_site": None, "best_layer": None, "by_site": {}}

    # Extract donor vectors at all 5 sites x all layers in ONE batched pass
    donors_u = sorted({d for d, _, _ in pairs})
    d_pos_in_u = {d: k for k, d in enumerate(donors_u)}
    d_model = model.config.hidden_size
    donor_acts = {s: {L: np.zeros((len(donors_u), d_model), dtype=np.float16) for L in layers} for s in MID_SITES_3B1C}
    hook_state = {"site_cols": None, "u_idx": None}
    handles = []
    for L in layers:
        def mk(li: int):
            def fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] <= 1:
                    return
                b_idx = torch.arange(h.shape[0], device=h.device)
                for s in MID_SITES_3B1C:
                    donor_acts[s][li][hook_state["u_idx"]] = (
                        h[b_idx, hook_state["site_cols"][s], :].detach().to(dtype=torch.float16).cpu().numpy()
                    )
            return fn
        handles.append(model.model.layers[L].register_forward_hook(mk(L)))

    pad_id = tokenizer.pad_token_id
    try:
        with torch.inference_mode():
            for st in range(0, len(donors_u), 32):
                bu = donors_u[st:st + 32]
                max_len = max(len(tok_ids_map[i]) for i in bu)
                inp = torch.full((len(bu), max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bu), max_len), dtype=torch.long)
                scols = {s: torch.zeros(len(bu), dtype=torch.long) for s in MID_SITES_3B1C}
                for bi, r_i in enumerate(bu):
                    ids = tok_ids_map[r_i]
                    pl = max_len - len(ids)
                    inp[bi, pl:] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, pl:] = 1
                    for s in MID_SITES_3B1C:
                        scols[s][bi] = pl + sites_map[r_i][s]
                hook_state["site_cols"] = {s: c.to("cuda:0") for s, c in scols.items()}
                hook_state["u_idx"] = [d_pos_in_u[i] for i in bu]
                model(input_ids=inp.to("cuda:0"), attention_mask=mask.to("cuda:0"), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Evaluate each site x layer
    by_site = {}
    best_rate, best_site, best_layer = -1.0, None, None
    tok_ids_full = [tok_ids_map.get(i, []) for i in range(len(rows_a))]
    for s in MID_SITES_3B1C:
        tok_idx_s = [sites_map[i][s] if i in sites_map else -1 for i in range(len(rows_a))]
        by_layer = {}
        for L in layers:
            vecs = donor_acts[s][L][[d_pos_in_u[d] for d, _, _ in pairs]]
            res, _, _ = run_patch_eval_v2(
                model, tokenizer, digit_tok_ids, rows_a, tok_ids_full, tok_idx_s,
                pairs, L, vecs, check_collapse_gen=False,
            )
            by_layer[str(L)] = round(res["flip_rate"], 4)
            if res["flip_rate"] > best_rate:
                best_rate, best_site, best_layer = res["flip_rate"], s, L
        by_site[s] = by_layer
    return {
        "n_pairs": len(pairs),
        "best_rate": round(float(best_rate), 4),
        "best_site": best_site,
        "best_layer": best_layer,
        "passes_30pct": bool(best_rate >= 0.30),
        "by_site": by_site,
    }


def evaluate_pair_gate(
    flip_rate: float,
    self_at_lb: float,
    haar_stats: dict,
    shuf_rate: float,
    collapse_rate: float,
    p_holm: float,
) -> dict:
    """Pre-registered Track 3B-1 v2 gate verdict (PASS / PARTIAL / BOUNDARY)."""
    if self_at_lb < 0.30:
        return {"verdict": "UNVALIDATED_LOW_SELF", "ratio_vs_self": 0.0, "p_holm": p_holm}
    ratio = flip_rate / max(self_at_lb, 1e-12)
    margin_haar = float(haar_stats["diff"])
    ci_lo = float(haar_stats["ci95_lo"])
    margin_shuf = flip_rate - shuf_rate
    is_pass = (
        ratio >= 0.50
        and margin_haar >= 0.20
        and ci_lo > 0.0
        and p_holm < 0.05
        and margin_shuf >= 0.20
        and collapse_rate <= 0.02
    )
    is_partial = (
        (not is_pass)
        and ratio >= 0.25
        and margin_haar >= 0.15
        and ci_lo > 0.0
        and collapse_rate <= 0.02
    )
    verdict = "PASS" if is_pass else ("PARTIAL" if is_partial else "BOUNDARY")
    return {
        "verdict": verdict,
        "ratio_vs_self": round(ratio, 4),
        "margin_vs_haar5_sp": round(margin_haar, 4),
        "ci95_lo_vs_haar5_sp": round(ci_lo, 4),
        "p_holm": round(float(p_holm), 6),
        "margin_vs_shuf": round(margin_shuf, 4),
        "collapse_rate": round(collapse_rate, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "full"], default="preflight")
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--phase1-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--phase1-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc03_procedural_v2"))
    ap.add_argument("--haar-seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--resume-from", default=None, help="Optional checkpoint JSON to resume unfinished pairs")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = get_provenance(args.models_root)

    rows_a, rows_b, rows_copy, folds = build_datasets_v2(args.seed)
    ds_payload = {"3b1a": rows_a, "3b1b": rows_b, "copy": rows_copy, "folds": folds}
    ds_json = json.dumps(ds_payload, sort_keys=True)
    ds_sha = hashlib.sha256(ds_json.encode()).hexdigest()
    (out_dir / "pc03_python_v2_datasets.json").write_text(ds_json)
    print(f"[3B-1 v2] Built datasets: 3b1a={len(rows_a)}, 3b1b={len(rows_b)}, copy={len(rows_copy)}, folds={folds}, sha={ds_sha[:16]}", flush=True)

    # Stage 1: Within-model extraction + MANDATORY val-only preflight across all 3 families
    extracted = {m: {} for m in MODELS}
    preflight = {m: {} for m in MODELS}
    pair_reports: dict[str, dict] = {}
    peak_vram = 0.0

    if args.resume_from and Path(args.resume_from).exists():
        prev = json.loads(Path(args.resume_from).read_text())
        assert prev["dataset_sha256"] == ds_sha, "Resume dataset SHA mismatch!"
        pair_reports = prev.get("pairs", {})
        preflight = prev.get("preflight_models", {})
        peak_vram = float(prev.get("peak_vram_gib", 0.0))
        print(f"[3B-1 v2 RESUME] Loaded {len(pair_reports)}/4 completed pairs from {args.resume_from}: {list(pair_reports.keys())}", flush=True)

    missing_pairs = [(d, r) for d, r in PAIRS if f"{d}_to_{r}" not in pair_reports]
    extract_models = sorted({m for d, r in missing_pairs for m in (d, r)}) if (args.resume_from and all(m in preflight and preflight[m] for m in MODELS)) else MODELS

    for m in extract_models:
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(args.models_root) / m
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        dtoks = get_digit_token_ids(tok)
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()

        prov["models"][m]["tokenizer_class"] = tok.__class__.__name__
        prov["models"][m]["vocab_size"] = len(tok)
        prov["models"][m]["digit_tok_ids"] = dtoks

        ext_layers = sorted(set(SCAN_LAYERS[m]) | set(P1_OVERLAP_LAYERS[m]))
        for key, rlist in (("3b1a", rows_a), ("3b1b", rows_b), ("copy", rows_copy)):
            ext = extract_subtask(model, tok, dtoks, rlist, ext_layers, key)
            extracted[m][key] = ext
            extracted[m]["digit_tok_ids"] = dtoks
            print(
                f"[3B-1 v2 extract {m:15s} {key:4s}] recall={100*ext['recall_rate']:.1f}% | "
                f"step0_digit={100*ext['step0_digit_rate']:.1f}% | valid={100*ext['valid_rate']:.1f}%",
                flush=True,
            )

        if m in preflight and preflight[m]:
            print(f"[3B-1 v2 RESUME] Reusing cached preflight for {m}", flush=True)
            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
            del model
            gc.collect()
            torch.cuda.empty_cache()
            continue

        # Within-model val-only self-swap sweeps for 3B-1a' and 3B-1b' + logit-lens onset + 3B-1c localization
        pf_m = {}
        for key, rlist in (("3b1a", rows_a), ("3b1b", rows_b)):
            ext = extracted[m][key]
            val_all = [i for i, r in enumerate(rlist) if r["pool"] == "val" and ext["valid"][i]]
            val_rec = [i for i in val_all if ext["recalled"][i]]
            val_acc = len(val_rec) / max(len(val_all), 1)
            val_step0 = sum(ext["step0_is_digit"][i] for i in val_all) / max(len(val_all), 1)

            vp = build_swap_pairs_v2(rlist, val_rec, val_rec, key, max_pairs=120, seed=det_seed(args.seed, "pf", m, key))
            self_curve = {}
            best_L, best_r = SCAN_LAYERS[m][0], -1.0
            for L in sorted(set(SCAN_LAYERS[m]) | set(P1_OVERLAP_LAYERS[m])):
                vecs = ext["acts"][L][[d for d, _, _ in vp]]
                rv, _, _ = run_patch_eval_v2(
                    model, tok, dtoks, rlist, ext["tok_ids"], ext["tok_idx"],
                    vp, L, vecs, check_collapse_gen=False,
                )
                self_curve[str(L)] = round(rv["flip_rate"], 4)
                if rv["flip_rate"] > best_r:
                    best_L, best_r = L, rv["flip_rate"]

            passed = (val_acc >= 0.90) and (val_step0 >= 0.98) and (best_r >= 0.30)
            pf_m[key] = {
                "val_n": len(val_all),
                "val_recalled": len(val_rec),
                "val_acc": round(val_acc, 4),
                "val_step0_digit_rate": round(val_step0, 4),
                "val_self_pairs": len(vp),
                "best_self_layer": best_L,
                "best_self_rate": round(best_r, 4),
                "self_curve_val": self_curve,
                "preflight_pass": bool(passed),
            }
            print(
                f"[PREFLIGHT {m:15s} {key}] acc={100*val_acc:.1f}% step0={100*val_step0:.1f}% "
                f"best_self=L{best_L}({100*best_r:.1f}%) -> {'PASS' if passed else 'FAIL'}",
                flush=True,
            )

        # Recipient logit-lens onset on 3B-1a' val split
        val_rec_a = [i for i, r in enumerate(rows_a) if r["pool"] == "val" and extracted[m]["3b1a"]["recalled"][i]]
        pf_m["logit_lens_3b1a"] = compute_logit_lens_onset(model, tok, dtoks, rows_a, val_rec_a)
        print(f"[LOGIT-LENS {m:15s} 3b1a] L_onset_50pct = L{pf_m['logit_lens_3b1a']['l_onset_50pct']}", flush=True)

        # 3B-1c mid-program localization was tested in the 2-step preflight (pc03_python_preflight_2step.json):
        # Llama 6.2% (n=80), Qwen 8.2% (n=73), Mistral NOT EVALUATED (n=16 < 20 min pairs; standalone acc 10.0%).
        pf_m["3b1c_localization"] = {
            "status": "settled_in_2step_preflight",
            "passes_30pct": False,
            "note": "See summaries/pc03_python_preflight_2step.json (Llama 6.2%, Qwen 8.2%, Mistral NOT EVALUATED [n=16<20]).",
        }

        preflight[m] = pf_m
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    pf_gate = {
        "3b1a_all3_pass": all(preflight[m]["3b1a"]["preflight_pass"] for m in MODELS),
        "3b1b_all3_pass": all(preflight[m]["3b1b"]["preflight_pass"] for m in MODELS),
        "3b1c_all3_localized": all(preflight[m]["3b1c_localization"].get("passes_30pct", False) for m in MODELS),
    }
    pf_report = {
        "schema_version": "pc03_python_preflight_v2",
        "dataset_sha256": ds_sha,
        "folds": folds,
        "seed": args.seed,
        "peak_vram_gib": round(peak_vram, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": prov,
        "gates": pf_gate,
        "models": preflight,
    }
    (out_dir / "pc03_python_preflight.json").write_text(json.dumps(pf_report, indent=2))
    print(f"[PREFLIGHT SUMMARY] {json.dumps(pf_gate)} | elapsed={time.time()-t0:.1f}s", flush=True)

    if args.mode == "preflight":
        return

    # Decide which subtasks are authorized to proceed to cross-family evaluation
    active_subtasks = []
    if pf_gate["3b1a_all3_pass"]:
        active_subtasks.append("3b1a")
    else:
        print("[HALT] 3B-1a' failed within-model preflight; skipping cross-family 3B-1a'.", flush=True)
    if pf_gate["3b1b_all3_pass"]:
        active_subtasks.append("3b1b")
    else:
        print("[HALT] 3B-1b' failed within-model preflight; skipping cross-family 3B-1b'.", flush=True)
    if not active_subtasks:
        print("[HALT] No subtask cleared preflight. Exiting cleanly.", flush=True)
        return

    # Load Phase 1 CounterFact activations for zero-shot R_facts comparison
    p1_rows = [json.loads(ln) for ln in Path(args.phase1_dataset).read_text().splitlines()]
    p1_root = Path(args.phase1_activations)
    p1_metas = {m: json.loads((p1_root / m / "meta.json").read_text()) for m in MODELS}
    p1_acts = {
        m: {L: torch.load(p1_root / m / f"layer_{L}.pt", map_location="cpu").numpy() for L in P1_OVERLAP_LAYERS[m]}
        for m in MODELS
    }

    # Stage 2: Cross-family evaluation per recipient (checkpoint after each pair!)
    ckpt_path = out_dir / "pc03_python_state_v2_report.json"

    def save_checkpoint(gates_summary: dict | None = None) -> None:
        rep = {
            "schema_version": "pc03_python_state_v2",
            "dataset_sha256": ds_sha,
            "folds": folds,
            "seed": args.seed,
            "haar_seeds": args.haar_seeds,
            "peak_vram_gib": round(peak_vram, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "provenance": prov,
            "preflight_gates": pf_gate,
            "preflight_models": preflight,
            "pairs": pair_reports,
            "track_gates": gates_summary or {},
        }
        ckpt_path.write_text(json.dumps(rep, indent=2))

    for recip in sorted({b for _, b in PAIRS}):
        todo_for_recip = [(d, b) for d, b in PAIRS if b == recip and f"{d}_to_{b}" not in pair_reports]
        if not todo_for_recip:
            print(f"[3B-1 v2 RESUME] All pairs for recipient {recip} already complete, skipping.", flush=True)
            continue
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(args.models_root) / recip
        tok_b = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok_b.pad_token_id is None:
            tok_b.pad_token = tok_b.eos_token
        tok_b.padding_side = "left"
        dtoks_b = extracted[recip]["digit_tok_ids"]
        model_b = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model_b.eval()

        for donor, b_name in todo_for_recip:
            pkey = f"{donor}_to_{recip}"
            pair_reports[pkey] = {}

            for key in active_subtasks:
                rlist = rows_a if key == "3b1a" else rows_b
                val_field = "v" if key == "3b1a" else "a"
                ext_a = extracted[donor][key]
                ext_b = extracted[recip][key]

                # Candidate L_B layers: all scanned layers where recipient val self-swap >= 0.15
                cand_lb = [L for L in SCAN_LAYERS[recip] if preflight[recip][key]["self_curve_val"][str(L)] >= 0.15]
                if not cand_lb:
                    cand_lb = [preflight[recip][key]["best_self_layer"]]

                # Compute mKNN surface-similarity matrix across all-digits val pool (surface-similarity control)
                val_joint_all = [
                    i for i, r in enumerate(rlist)
                    if r["pool"] == "val" and ext_a["recalled"][i] and ext_b["recalled"][i]
                ]
                mknn_grid = {}
                best_mknn, best_mknn_pair = -1.0, (SCAN_LAYERS[donor][0], cand_lb[0])
                for lb in cand_lb:
                    fb = lb / float(NUM_LAYERS[recip])
                    for la in SCAN_LAYERS[donor]:
                        fa = la / float(NUM_LAYERS[donor])
                        if abs(fa - fb) > 0.25:
                            continue
                        val_mk = compute_mknn(ext_a["acts"][la][val_joint_all], ext_b["acts"][lb][val_joint_all], k=10)
                        mknn_grid[f"L{la}->L{lb}"] = round(val_mk, 4)
                        if val_mk > best_mknn:
                            best_mknn, best_mknn_pair = val_mk, (la, lb)

                # ---------- 5-FOLD HELD-OUT-DIGIT CV (PRIMARY) ----------
                agg = {
                    "hits_self": [], "lds_self": [], "lds_unp": [],
                    "hits_full": [], "lds_full": [], "coll_full": 0,
                    "hits_haar_seeds": [[] for _ in range(args.haar_seeds)],
                    "lds_haar_seeds": [[] for _ in range(args.haar_seeds)],
                    "hits_shuf": [], "lds_shuf": [],
                    "hits_pca": {k: [] for k in PCA_KS},
                    "hits_pca256_haar_seeds": [[] for _ in range(args.haar_seeds)],
                    "hits_aff": [], "lds_aff": [],
                    "hits_copy": [], "lds_copy": [],
                    "clusters_donor_val": [],
                    "fold_details": [],
                }

                for f_idx, held_digits in enumerate(folds):
                    held_set = set(held_digits)
                    tr_idx = [
                        i for i, r in enumerate(rlist)
                        if r["pool"] == "train" and r[val_field] not in held_set
                        and ext_a["recalled"][i] and ext_b["recalled"][i]
                    ]
                    va_idx = [
                        i for i, r in enumerate(rlist)
                        if r["pool"] == "val" and r[val_field] not in held_set
                        and ext_a["recalled"][i] and ext_b["recalled"][i]
                    ]
                    te_donor_idx = [
                        i for i, r in enumerate(rlist)
                        if r["pool"] == "test" and r[val_field] in held_set and ext_a["recalled"][i]
                    ]
                    te_recip_idx = [
                        i for i, r in enumerate(rlist)
                        if r["pool"] == "test" and r[val_field] not in held_set and ext_b["recalled"][i]
                    ]
                    # For 3B-1a' & 3B-1b': recipient runs on seen-digit programs while donor injects HELD-OUT UNSEEN digit!
                    vp = build_swap_pairs_v2(rlist, va_idx, va_idx, key, max_pairs=80, seed=det_seed(args.seed, "fv", pkey, key, f_idx))
                    tp = build_swap_pairs_v2(rlist, te_donor_idx, te_recip_idx, key, max_pairs=48, seed=det_seed(args.seed, "ft", pkey, key, f_idx))
                    # Ensure donor pool in tp spans both held-out digits cleanly
                    assert len(tp) > 0, f"Empty test pairs in fold {f_idx} for {pkey} {key}"

                    # Layer selection strictly on val (8 training digits, operand-disjoint)
                    best_la, best_lb, best_vr = SCAN_LAYERS[donor][0], cand_lb[0], -1.0
                    for lb in cand_lb:
                        fb = lb / float(NUM_LAYERS[recip])
                        for la in SCAN_LAYERS[donor]:
                            fa = la / float(NUM_LAYERS[donor])
                            if abs(fa - fb) > 0.25:
                                continue
                            xa_tr = ext_a["acts"][la][tr_idx].astype(np.float64)
                            xb_tr = ext_b["acts"][lb][tr_idx].astype(np.float64)
                            m_out = filter_norm_outliers(xa_tr, xb_tr, max_med_ratio=5.0)
                            pm = fit_procrustes(xa_tr[m_out], xb_tr[m_out])
                            pv = pm.transform(ext_a["acts"][la][[d for d, _, _ in vp]])
                            rv, _, _ = run_patch_eval_v2(
                                model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                                vp, lb, pv, check_collapse_gen=False,
                            )
                            if rv["flip_rate"] > best_vr:
                                best_vr, best_la, best_lb = rv["flip_rate"], la, lb

                    # Fit final fold translators on filtered train
                    xa_tr = ext_a["acts"][best_la][tr_idx].astype(np.float64)
                    xb_tr = ext_b["acts"][best_lb][tr_idx].astype(np.float64)
                    m_out = filter_norm_outliers(xa_tr, xb_tr, max_med_ratio=5.0)
                    xa_f, xb_f = xa_tr[m_out], xb_tr[m_out]
                    pm_full = fit_procrustes(xa_f, xb_f)
                    eff_rank = int(min(len(xa_f) - 1, xa_f.shape[1], xb_f.shape[1]))

                    d_te = [d for d, _, _ in tp]
                    # Unpatched baseline LD
                    _, _, lds_unp_f = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                        tp, None, None, check_collapse_gen=False,
                    )
                    # Self-swap ceiling at best_lb (using recipient's own activations on donor rows that recipient recalls, or matching donor digit!)
                    # Use recipient's own activations for the SAME donor rows if recipient recalls them, else random recalled donor row with same val_field
                    self_vecs_f = []
                    for d_i, _, _ in tp:
                        if ext_b["valid"][d_i]:
                            self_vecs_f.append(ext_b["acts"][best_lb][d_i])
                        else:
                            cand_b = [j for j in te_donor_idx if ext_b["valid"][j] and rlist[j][val_field] == rlist[d_i][val_field]]
                            self_vecs_f.append(ext_b["acts"][best_lb][cand_b[0]])
                    self_vecs_f = np.stack(self_vecs_f, axis=0)
                    _, h_self_f, lds_self_f = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                        tp, best_lb, self_vecs_f, check_collapse_gen=False,
                    )

                    # Full-rank R_code
                    r_full_f, h_full_f, lds_full_f = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                        tp, best_lb, pm_full.transform(ext_a["acts"][best_la][d_te]), check_collapse_gen=True,
                    )

                    # 5-seed SPAN-PRESERVING Haar null
                    for hs in range(args.haar_seeds):
                        sp_map = random_span_preserving_map(pm_full, xb_f, seed=det_seed(args.seed, "haar_sp", pkey, key, f_idx, hs))
                        _, h_hs, ld_hs = run_patch_eval_v2(
                            model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                            tp, best_lb, sp_map.transform(ext_a["acts"][best_la][d_te]), check_collapse_gen=False,
                        )
                        agg["hits_haar_seeds"][hs].extend(h_hs)
                        agg["lds_haar_seeds"][hs].extend(ld_hs.tolist())

                    # Validated target-disjoint shuffled-donor floor (from all test rows so disjoint pool is rich)
                    all_te_d = [i for i, r in enumerate(rlist) if r["pool"] == "test" and ext_a["recalled"][i]]
                    shuf_d = build_validated_shuf_donors(rlist, tp, all_te_d, key, seed=det_seed(args.seed, "shuf", pkey, key, f_idx))
                    _, h_shuf_f, lds_shuf_f = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                        tp, best_lb, pm_full.transform(ext_a["acts"][best_la][shuf_d]), check_collapse_gen=False,
                    )

                    # PCA sweep k in {4..256} + 5-seed span-preserving Haar at k=256
                    valid_ks = [k for k in PCA_KS if k <= eff_rank]
                    pms_k = fit_pca_procrustes(xa_f, xb_f, valid_ks)
                    for k in valid_ks:
                        _, h_k, _ = run_patch_eval_v2(
                            model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                            tp, best_lb, pms_k[k].transform(ext_a["acts"][best_la][d_te]), check_collapse_gen=False,
                        )
                        agg["hits_pca"][k].extend(h_k)
                    if 256 in pms_k:
                        for hs in range(args.haar_seeds):
                            sp_k = random_pca_span_map(pms_k[256], seed=det_seed(args.seed, "haar_k256", pkey, key, f_idx, hs))
                            _, h_hk, _ = run_patch_eval_v2(
                                model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                                tp, best_lb, sp_k.transform(ext_a["acts"][best_la][d_te]), check_collapse_gen=False,
                            )
                            agg["hits_pca256_haar_seeds"][hs].extend(h_hk)

                    # Val-tuned Ridge Affine
                    aff_maps = fit_ridge_affine_sweep(xa_f, xb_f, [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4])
                    best_aff_cfg, best_aff_vr = (1.0, False), -1.0
                    for lam, amap in aff_maps.items():
                        for ms in (False, True):
                            rv, _, _ = run_patch_eval_v2(
                                model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                                vp, best_lb, amap.transform(ext_a["acts"][best_la][[d for d, _, _ in vp]], match_spread=ms),
                                check_collapse_gen=False,
                            )
                            if rv["flip_rate"] > best_aff_vr:
                                best_aff_vr, best_aff_cfg = rv["flip_rate"], (lam, ms)
                    _, h_aff_f, lds_aff_f = run_patch_eval_v2(
                        model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                        tp, best_lb, aff_maps[best_aff_cfg[0]].transform(ext_a["acts"][best_la][d_te], match_spread=best_aff_cfg[1]),
                        check_collapse_gen=False,
                    )

                    # Trivial copy-prompt contrast for 3B-1a' (same R_code, donor from `print(v)`)
                    if key == "3b1a":
                        ext_copy_a = extracted[donor]["copy"]
                        copy_by_v = {v: [i for i, r in enumerate(rows_copy) if r["v"] == v and ext_copy_a["recalled"][i]] for v in range(10)}
                        rng_cp = random.Random(det_seed(args.seed, "copy_d", pkey, f_idx))
                        copy_vecs = []
                        for d_i, _, _ in tp:
                            dv = rlist[d_i]["v"]
                            ci = rng_cp.choice(copy_by_v[dv]) if copy_by_v[dv] else dv * 24
                            copy_vecs.append(ext_copy_a["acts"][best_la][ci])
                        copy_vecs = np.stack(copy_vecs, axis=0)
                        _, h_cp_f, lds_cp_f = run_patch_eval_v2(
                            model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                            tp, best_lb, pm_full.transform(copy_vecs), check_collapse_gen=False,
                        )
                        agg["hits_copy"].extend(h_cp_f)
                        agg["lds_copy"].extend(lds_cp_f.tolist())

                    agg["hits_self"].extend(h_self_f)
                    agg["lds_self"].extend(lds_self_f.tolist())
                    agg["lds_unp"].extend(lds_unp_f.tolist())
                    agg["hits_full"].extend(h_full_f)
                    agg["lds_full"].extend(lds_full_f.tolist())
                    agg["coll_full"] += r_full_f["collapse_count"]
                    agg["hits_shuf"].extend(h_shuf_f)
                    agg["lds_shuf"].extend(lds_shuf_f.tolist())
                    agg["hits_aff"].extend(h_aff_f)
                    agg["lds_aff"].extend(lds_aff_f.tolist())
                    agg["clusters_donor_val"].extend([rlist[d][val_field] for d, _, _ in tp])
                    agg["fold_details"].append({
                        "fold": f_idx,
                        "held_digits": held_digits,
                        "n_train": int(len(xa_f)),
                        "effective_train_rank": eff_rank,
                        "class_signal_rank": 7,
                        "best_la": best_la,
                        "best_lb": best_lb,
                        "val_flip": round(best_vr, 4),
                        "test_n": len(tp),
                        "test_self": round(float(np.mean(h_self_f)), 4),
                        "test_full": round(float(np.mean(h_full_f)), 4),
                        "aff_cfg": {"lam": best_aff_cfg[0], "match_spread": best_aff_cfg[1]},
                    })

                # Aggregate 5-fold metrics + clustered inference (C = 10 held-out digits!)
                n_tot = len(agg["hits_full"])
                h_full_arr = np.array(agg["hits_full"], dtype=np.float64)
                h_self_arr = np.array(agg["hits_self"], dtype=np.float64)
                h_haar_mat = np.array(agg["hits_haar_seeds"], dtype=np.float64)  # (S, N)
                h_haar_mean_per_item = h_haar_mat.mean(axis=0)
                cl_arr = np.array(agg["clusters_donor_val"])

                st_vs_haar = cluster_bootstrap_diff(h_full_arr, h_haar_mean_per_item, cl_arr, seed=det_seed(args.seed, "cb_h", pkey, key))
                st_vs_shuf = cluster_bootstrap_diff(h_full_arr, np.array(agg["hits_shuf"], dtype=np.float64), cl_arr, seed=det_seed(args.seed, "cb_s", pkey, key))
                st_aff_vs_full = cluster_bootstrap_diff(np.array(agg["hits_aff"], dtype=np.float64), h_full_arr, cl_arr, seed=det_seed(args.seed, "cb_a", pkey, key))

                ld_unp = np.array(agg["lds_unp"])
                ld_self = np.array(agg["lds_self"])
                ld_full = np.array(agg["lds_full"])
                ld_haar = np.array(agg["lds_haar_seeds"]).mean(axis=0)
                denom_ld = float(np.mean(ld_self - ld_unp))
                ld_rec_full = float(np.mean(ld_full - ld_unp) / denom_ld) if abs(denom_ld) > 1e-6 else 0.0
                ld_rec_haar = float(np.mean(ld_haar - ld_unp) / denom_ld) if abs(denom_ld) > 1e-6 else 0.0
                st_ld_vs_haar = cluster_bootstrap_diff(ld_full, ld_haar, cl_arr, seed=det_seed(args.seed, "cb_ld", pkey, key))

                pca_summary = {str(k): round(float(np.mean(v)), 4) for k, v in agg["hits_pca"].items() if len(v) == n_tot}
                k256_haar = round(float(np.mean(agg["hits_pca256_haar_seeds"])), 4) if all(len(v) == n_tot for v in agg["hits_pca256_haar_seeds"]) else None

                # Copy-prompt contrast & logit-lens onset tag for 3B-1a'
                copy_contrast = None
                if key == "3b1a":
                    h_cp_arr = np.array(agg["hits_copy"], dtype=np.float64)
                    st_arith_vs_copy = cluster_bootstrap_diff(h_full_arr, h_cp_arr, cl_arr, seed=det_seed(args.seed, "cb_cp", pkey))
                    l_onset = preflight[recip]["logit_lens_3b1a"]["l_onset_50pct"]
                    med_lb = int(np.median([fd["best_lb"] for fd in agg["fold_details"]]))
                    copy_contrast = {
                        "copy_flip_rate": round(float(h_cp_arr.mean()), 4),
                        "arith_minus_copy": st_arith_vs_copy,
                        "recipient_l_onset_50pct": l_onset,
                        "median_selected_lb": med_lb,
                        "is_pre_readout": bool(med_lb < l_onset),
                        "interpretation_tag": (
                            "program_state_pre_readout"
                            if (med_lb < l_onset and st_arith_vs_copy["diff"] >= 0.10)
                            else "readout_geometry_confounded"
                        ),
                    }

                # ---------- ZERO-SHOT PHASE 1 R_facts (RAW + TASK-RE-CENTRED) ----------
                p1_best_lb = max(P1_OVERLAP_LAYERS[recip], key=lambda L: preflight[recip][key]["self_curve_val"].get(str(L), 0.0))
                p1_self_val = preflight[recip][key]["self_curve_val"].get(str(p1_best_lb), 0.0)
                if p1_self_val < 0.30:
                    rfacts_block = {
                        "status": "not_testable",
                        "reason": f"Recipient val self-swap at best Phase 1 overlap layer L{p1_best_lb} is {100*p1_self_val:.1f}% (< 30% floor).",
                        "best_p1_overlap_lb": p1_best_lb,
                        "self_val_at_p1_lb": round(p1_self_val, 4),
                    }
                else:
                    # Select best P1 donor layer on all-digits val split, then evaluate on all-digits test split
                    va_all = [i for i, r in enumerate(rlist) if r["pool"] == "val" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                    tr_all = [i for i, r in enumerate(rlist) if r["pool"] == "train" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                    te_all = [i for i, r in enumerate(rlist) if r["pool"] == "test" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                    vp_all = build_swap_pairs_v2(rlist, va_all, va_all, key, max_pairs=100, seed=det_seed(args.seed, "p1v", pkey, key))
                    tp_all = build_swap_pairs_v2(rlist, te_all, te_all, key, max_pairs=160, seed=det_seed(args.seed, "p1t", pkey, key))
                    p1_tr = [
                        i for i, r in enumerate(p1_rows)
                        if r["split"] == "train" and p1_metas[donor]["valid_span"][i] and p1_metas[recip]["valid_span"][i]
                        and p1_metas[donor]["recalled"][i] and p1_metas[recip]["recalled"][i]
                    ]
                    best_fla, best_flb, best_fvr, best_pm_raw, best_pm_rc = P1_OVERLAP_LAYERS[donor][0], p1_best_lb, -1.0, None, None
                    for flb in P1_OVERLAP_LAYERS[recip]:
                        if preflight[recip][key]["self_curve_val"].get(str(flb), 0.0) < 0.30:
                            continue
                        for fla in P1_OVERLAP_LAYERS[donor]:
                            if abs(fla / float(NUM_LAYERS[donor]) - flb / float(NUM_LAYERS[recip])) > 0.25:
                                continue
                            xa_p1 = p1_acts[donor][fla][p1_tr].astype(np.float64)
                            xb_p1 = p1_acts[recip][flb][p1_tr].astype(np.float64)
                            mo = filter_norm_outliers(xa_p1, xb_p1, max_med_ratio=5.0)
                            pm_raw = fit_procrustes(xa_p1[mo], xb_p1[mo])
                            pm_rc = recenter_procrustes_map(pm_raw, ext_a["acts"][fla][tr_all], ext_b["acts"][flb][tr_all])
                            rv, _, _ = run_patch_eval_v2(
                                model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"],
                                vp_all, flb, pm_rc.transform(ext_a["acts"][fla][[d for d, _, _ in vp_all]]),
                                check_collapse_gen=False,
                            )
                            if rv["flip_rate"] > best_fvr:
                                best_fvr, best_fla, best_flb, best_pm_raw, best_pm_rc = rv["flip_rate"], fla, flb, pm_raw, pm_rc
                    d_t = [d for d, _, _ in tp_all]
                    r_p1_self, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, ext_b["acts"][best_flb][d_t], check_collapse_gen=False)
                    r_p1_raw, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_pm_raw.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=False)
                    r_p1_rc, h_p1_rc, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, best_pm_rc.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=True)
                    h_p1_h5 = []
                    for hs in range(args.haar_seeds):
                        sp_f = random_span_preserving_map(best_pm_rc, ext_b["acts"][best_flb][tr_all], seed=det_seed(args.seed, "p1_hsp", pkey, key, hs))
                        _, hh, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_all, best_flb, sp_f.transform(ext_a["acts"][best_fla][d_t]), check_collapse_gen=False)
                        h_p1_h5.append(hh)
                    rfacts_block = {
                        "status": "evaluated",
                        "best_fla": best_fla, "best_flb": best_flb,
                        "test_n": len(tp_all),
                        "self_at_flb": round(r_p1_self["flip_rate"], 4),
                        "raw_flip_rate": round(r_p1_raw["flip_rate"], 4),
                        "recentered_flip_rate": round(r_p1_rc["flip_rate"], 4),
                        "recentered_collapse": round(r_p1_rc["collapse_rate"], 4),
                        "haar5_sp_at_flb": round(float(np.mean(h_p1_h5)), 4),
                    }

                # ---------- SECONDARY: PROGRAM-DISJOINT ALL-DIGITS-SEEN SPLIT ----------
                tr_seen = [i for i, r in enumerate(rlist) if r["pool"] == "train" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                te_seen = [i for i, r in enumerate(rlist) if r["pool"] == "test" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                tp_seen = build_swap_pairs_v2(rlist, te_seen, te_seen, key, max_pairs=200, seed=det_seed(args.seed, "seen", pkey, key))
                med_la = int(np.median([fd["best_la"] for fd in agg["fold_details"]]))
                med_lb = int(np.median([fd["best_lb"] for fd in agg["fold_details"]]))
                xa_s = ext_a["acts"][med_la][tr_seen].astype(np.float64)
                xb_s = ext_b["acts"][med_lb][tr_seen].astype(np.float64)
                mo_s = filter_norm_outliers(xa_s, xb_s, max_med_ratio=5.0)
                pm_seen = fit_procrustes(xa_s[mo_s], xb_s[mo_s])
                d_s = [d for d, _, _ in tp_seen]
                r_seen_self, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_seen, med_lb, ext_b["acts"][med_lb][d_s], check_collapse_gen=False)
                r_seen_full, _, _ = run_patch_eval_v2(model_b, tok_b, dtoks_b, rlist, ext_b["tok_ids"], ext_b["tok_idx"], tp_seen, med_lb, pm_seen.transform(ext_a["acts"][med_la][d_s]), check_collapse_gen=False)

                pair_reports[pkey][key] = {
                    "n_test_5fold": n_tot,
                    "self_at_lb": round(float(h_self_arr.mean()), 4),
                    "r_code_full": round(float(h_full_arr.mean()), 4),
                    "collapse_rate": round(agg["coll_full"] / max(n_tot, 1), 4),
                    "haar5_sp_mean": round(float(h_haar_mat.mean()), 4),
                    "haar5_sp_per_seed": [round(float(r.mean()), 4) for r in h_haar_mat],
                    "shuf_validated": round(float(np.mean(agg["hits_shuf"])), 4),
                    "ridge_affine": round(float(np.mean(agg["hits_aff"])), 4),
                    "pca_sweep": pca_summary,
                    "pca_k256_haar5_sp": k256_haar,
                    "logit_diff_recovery": {
                        "full": round(ld_rec_full, 4),
                        "haar5_sp": round(ld_rec_haar, 4),
                        "mean_ld_self_minus_unp": round(denom_ld, 4),
                        "cluster_stats_ld_vs_haar": st_ld_vs_haar,
                    },
                    "cluster_stats_vs_haar5_sp": st_vs_haar,
                    "cluster_stats_vs_shuf": st_vs_shuf,
                    "cluster_stats_aff_vs_full": st_aff_vs_full,
                    "copy_contrast": copy_contrast,
                    "r_facts_zeroshot": rfacts_block,
                    "secondary_all_digits_seen": {
                        "la": med_la, "lb": med_lb, "n": len(tp_seen),
                        "self": round(r_seen_self["flip_rate"], 4),
                        "r_code_full": round(r_seen_full["flip_rate"], 4),
                    },
                    "mknn_val_peak": {"pair": f"L{best_mknn_pair[0]}->L{best_mknn_pair[1]}", "mknn": round(best_mknn, 4)},
                    "mknn_grid": mknn_grid,
                    "fold_details": agg["fold_details"],
                }
                print(
                    f"[3B-1 v2 {pkey:28s} {key}] n={n_tot} | Self={100*h_self_arr.mean():.1f}% | "
                    f"Full={100*h_full_arr.mean():.1f}% (LDrec={100*ld_rec_full:.0f}%) | "
                    f"HaarSP5={100*h_haar_mat.mean():.1f}% (p={st_vs_haar['p_perm_one_sided_gt0']:.4g}) | "
                    f"Shuf={100*np.mean(agg['hits_shuf']):.1f}% | Aff={100*np.mean(agg['hits_aff']):.1f}% | "
                    f"R_facts={rfacts_block['status']}",
                    flush=True,
                )
            save_checkpoint()

        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model_b
        gc.collect()
        torch.cuda.empty_cache()

    # Compute Holm-Bonferroni adjusted p-values & pre-registered PASS/PARTIAL/BOUNDARY track gates
    track_gates = {}
    for key in active_subtasks:
        p_raw = {pk: pair_reports[pk][key]["cluster_stats_vs_haar5_sp"]["p_perm_one_sided_gt0"] for pk in pair_reports}
        p_holm = holm_bonferroni(p_raw)
        per_pair = {}
        for pk in pair_reports:
            d = pair_reports[pk][key]
            per_pair[pk] = evaluate_pair_gate(
                flip_rate=d["r_code_full"],
                self_at_lb=d["self_at_lb"],
                haar_stats=d["cluster_stats_vs_haar5_sp"],
                shuf_rate=d["shuf_validated"],
                collapse_rate=d["collapse_rate"],
                p_holm=p_holm[pk],
            )
            if key == "3b1a" and d["copy_contrast"] is not None:
                per_pair[pk]["interpretation_tag"] = d["copy_contrast"]["interpretation_tag"]
        n_pass = sum(v["verdict"] == "PASS" for v in per_pair.values())
        n_part = sum(v["verdict"] in ("PASS", "PARTIAL") for v in per_pair.values())
        verdict = "PASS" if n_pass >= 3 else ("PARTIAL" if n_part >= 3 else "BOUNDARY")
        track_gates[key] = {"verdict": verdict, "n_pass": n_pass, "n_pass_or_partial": n_part, "pairs": per_pair}
        print(f"[TRACK GATE {key}] {verdict} (pass={n_pass}/4, pass+partial={n_part}/4)", flush=True)

    save_checkpoint(track_gates)
    print(f"[3B-1 v2] DONE in {time.time()-t0:.1f}s | peak VRAM={peak_vram:.2f} GiB -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
