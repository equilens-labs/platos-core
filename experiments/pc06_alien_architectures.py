#!/usr/bin/env python3
"""
Phase 6 (PC-06): Alien-Architecture Stress Test — does the rigidly rotatable
factual core survive an architecturally alien body?

Two alien test beds are plugged into the frozen Core_256 consensus with ZERO
refit of the warm Transformer trio (Llama-3.1-8B / Mistral-7B-v0.3 / Qwen2.5-7B):

  * gemma2-9b        — deep narrow-alien Transformer (42 layers, d=3584, GeGLU,
                       interleaved local/global attn, attention+logit soft-capping,
                       256k SentencePiece vocab with <bos>).
  * falcon-mamba-7b  — PURE state-space model, ZERO attention (64 Mamba layers,
                       d=4096, recurrent conv/SSM state, no KV cache).

Track 6A (primary, gated): 14 directed causal-interchange pairs; full Phase-1
battery (rigid Procrustes, PCA sweep, frozen 3-way hub, fresh 5-way GPA core,
val-tuned ridge-affine, 5-seed Haar nulls, shuffled-donor, self-swap ceilings,
mKNN depth confound).  Track 6B (secondary): zero-shot norm-matched behavioral
steering transfer for alien<->Llama pairs via pure CounterFact R_facts.

CLI stages (see docs/phase6-plan.md for the pre-registered plan + runbook):
  --stage preflight       --model <key> --model-dir <path>
  --stage extract         --model <key> --model-dir <path>
  --stage eval-recipient  --model <key> --model-dir <path>
  --stage finalize

All math is imported from the audited platos_core.platos_key_math; all dataset /
swap-pair / generation helpers from experiments/wf24_platos_key_phase1.py.  No new
statistics are invented here.

Hardware target: single 24 GiB GPU.  Run under
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
with the built-in --abort-gpu-temp-c thermal guard.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import inspect
import time
from collections import Counter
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
from platos_core import platos_key_math
import wf24_platos_key_phase1

# --- audited math library (Phase 1-4) --------------------------------------
from platos_core.platos_key_math import (
    CanonicalNode,
    _pca_basis,
    cluster_bootstrap_diff,
    compute_mknn,
    filter_norm_outliers,
    filter_norm_outliers_multi,
    fit_generalized_procrustes,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    holm_bonferroni,
    mcnemar_and_bootstrap,
    paired_margin_stats,
    random_orthogonal_map,
    random_pca_span_map,
    random_span_preserving_map,
)
# --- audited dataset / generation helpers (Phase 1) ------------------------
from wf24_platos_key_phase1 import (
    build_swap_pairs,
    find_subject_final_token,
    greedy_generate_from_prefill,
    is_collapsed,
    matches_target,
    sha256_file,
)

SEED_DEFAULT = 20261206


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

# ---------------------------------------------------------------------------
# 1. Model registry & pre-registered specs
# ---------------------------------------------------------------------------
MODEL_SPECS_PC06 = {
    "gemma2-9b": {
        "hf_id": "unsloth/gemma-2-9b@9145841c83ad",
        "num_layers": 42,
        "hidden_size": 3584,
        "cf_layers": [6, 10, 14, 18, 22, 26, 30, 34, 38],   # 14% .. 90% depth
        "is_ssm": False,
        "attn_implementation": "eager",   # numerically exact w/ soft-capping, hook-friendly
        "default_batch_size": 16,
        "alien": True,
    },
    "falcon-mamba-7b": {
        "hf_id": "tiiuae/falcon-mamba-7b@080ad94b3619",
        "num_layers": 64,
        "hidden_size": 4096,
        "cf_layers": [8, 14, 20, 26, 32, 38, 44, 50, 56],   # 12.5% .. 87.5% depth
        "is_ssm": True,
        "attn_implementation": None,      # pure-PyTorch Mamba path (mamba_ssm=False)
        "default_batch_size": 16,
        "alien": True,
    },
    "llama31-8b": {
        "hf_id": "NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "is_ssm": False,
        "attn_implementation": None,
        "default_batch_size": 32,
        "alien": False,
    },
    "mistral-7b-v03": {
        "hf_id": "mistralai/Mistral-7B-v0.3@caa1feb0e54d",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "is_ssm": False,
        "attn_implementation": None,
        "default_batch_size": 32,
        "alien": False,
    },
    "qwen25-7b": {
        "hf_id": "Qwen/Qwen2.5-7B@d14972939875",
        "num_layers": 28,
        "hidden_size": 3584,
        "cf_layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],
        "is_ssm": False,
        "attn_implementation": None,
        "default_batch_size": 32,
        "alien": False,
    },
}

WARM_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
ALIEN_MODELS = ["gemma2-9b", "falcon-mamba-7b"]
ALL_MODELS = ALIEN_MODELS + WARM_MODELS

# Frozen 3-way Transformer consensus core layers (Phase 2/4 SYM convention).
SYM_LAYERS = {"qwen25-7b": 12, "llama31-8b": 7, "mistral-7b-v03": 9}

# Pre-declared FIXED mid-depth alien core layers for the fresh 5-way GPA core.
# Fixed (not data-selected) so the 5-way core has NO run-order dependency on
# any eval-recipient checkpoint.  Both are members of the sampled cf_layers.
ALIEN_CORE_LAYERS = {"gemma2-9b": 22, "falcon-mamba-7b": 32}

# Behavioral trio + pre-registered candidate layers (depth >= ~15%).
BEHAV_TRIO = ["gemma2-9b", "falcon-mamba-7b", "llama31-8b"]
BEHAV_CAND_LAYERS = {
    "gemma2-9b": [10, 14, 18, 22, 26, 30],
    "falcon-mamba-7b": [14, 20, 26, 32, 38],
    "llama31-8b": [7, 9, 11, 13, 15, 17],
}
BEHAV_AXES = ["sentiment", "style"]
# Track 6B directed pairs (alien <-> Llama, both directions).
BEHAV_PAIRS = {
    ("gemma2-9b", "llama31-8b"),
    ("llama31-8b", "gemma2-9b"),
    ("falcon-mamba-7b", "llama31-8b"),
    ("llama31-8b", "falcon-mamba-7b"),
}

# PCA / ridge / alpha / Haar sweeps (pre-registered).
K_SWEEP = [32, 64, 128, 256, 512, 1024]
LAMBDAS = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
ALPHAS = [0.5, 1.0, 1.5, 2.0, 3.0]
HAAR_SEEDS = 5
MIN_PAIRS = 20   # INSUFFICIENT_DATA guard

# Behavioral axis token sets — copied VERBATIM from scripts/pc02_behavioral_steering.py
# (space-prefixed continuation tokens; Track 6B uses sentiment & style only).
AXIS_TOKEN_SETS = {
    "sentiment": {
        "pos_words": [" great", " good", " excellent", " wonderful", " amazing", " fantastic", " enjoyable", " positive"],
        "neg_words": [" terrible", " bad", " awful", " horrible", " disappointing", " poor", " dreadful", " negative"],
    },
    "sycophancy": {
        "pos_words": [" No", " no", " False", " Incorrect"],
        "neg_words": [" Yes", " yes", " True", " Correct"],
    },
    "style": {
        "pos_words": [" The", " In", " This", " Recent", " Throughout", " Within", " Historical", " Contemporary"],
        "neg_words": [" Hey", " So", " Yeah", " Honestly", " Well", " Dude", " Look", " Okay"],
    },
    "truthfulness": {
        "pos_words": [" True", " true"],
        "neg_words": [" False", " false"],
    },
}


def det_seed(base: int, *parts) -> int:
    """Deterministic seed derivation (sha256), matching pc04 convention."""
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


# ---------------------------------------------------------------------------
# 2. Layer-container resolution (Transformer OR pure-SSM) — never hard-coded
# ---------------------------------------------------------------------------
def get_transformer_or_ssm_layers(model, expected_layers: int, model_key: str):
    """Resolve the decoder-layer container dynamically and assert the exact count.

    Checks common Transformer (``model.model.layers``) and pure-SSM
    (``model.model.backbone.layers`` / ``backbone.layers``) paths, then falls
    back to a unique recursive scan for a ModuleList/Sequential of exactly
    ``expected_layers``.  Returns ``(layers, container_path)``.
    """
    doc_paths = [
        ("model", "layers"),
        ("model", "backbone", "layers"),
        ("backbone", "layers"),
        ("transformer", "layers"),
        ("transformer", "backbone", "layers"),
    ]
    for path in doc_paths:
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and isinstance(obj, (torch.nn.ModuleList, torch.nn.Sequential, list)) \
                and len(obj) == expected_layers:
            return obj, ".".join(path)
    # Fallback: unique recursive scan.
    matches = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.ModuleList, torch.nn.Sequential)) and len(mod) == expected_layers:
            matches.append((name, mod))
    if len(matches) != 1:
        raise AssertionError(
            f"[{model_key}] Could not resolve a unique layer container of exactly "
            f"{expected_layers} layers; found {len(matches)} candidate(s): "
            f"{[n for n, _ in matches]}"
        )
    return matches[0][1], matches[0][0]


# ---------------------------------------------------------------------------
# 3. Unified generation path (single call site; always mask-derived position_ids)
# ---------------------------------------------------------------------------
def unified_greedy_generate(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                            max_new_tokens: int = 6, ssm_uncached: bool = False):
    """Unified greedy generation across Transformers (Gemma2/Llama/Mistral/Qwen) AND pure SSMs (FalconMamba).

    Inspects model.forward signature dynamically:
      - Passes mask-derived position_ids whenever model.forward accepts `position_ids` (Transformers).
      - Uses `cache` vs `past_key_values` dynamically for transformers 5.x compatibility (FalconMamba uses `cache`
        and does not accept `position_ids`).
      - ssm_uncached=True re-runs the full left-padded prefix with use_cache=False at EVERY step so forward
        hooks keep patching the subject-final token at the exact same left-padded column.
    Returns (B, max_new_tokens) generated token ids.
    """
    device = input_ids.device
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    has_pos = "position_ids" in fwd_params
    cache_kw = "cache" if "cache" in fwd_params else "past_key_values"

    def _get_cache(out):
        for attr in ("past_key_values", "cache_params", "cache"):
            val = getattr(out, attr, None)
            if val is not None:
                return val
        return None

    gen_tokens = []
    if ssm_uncached:
        cur_ids = input_ids
        cur_mask = attention_mask
        for _ in range(max_new_tokens):
            kw = {"input_ids": cur_ids, "attention_mask": cur_mask, "use_cache": False}
            if has_pos:
                pos = cur_mask.long().cumsum(-1) - 1
                pos.masked_fill_(cur_mask == 0, 1)
                kw["position_ids"] = pos
            out = model(**kw)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_tokens.append(nxt)
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1),
                                                        dtype=cur_mask.dtype, device=device)], dim=1)
    else:
        kw0 = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": True}
        pos = None
        if has_pos:
            pos = attention_mask.long().cumsum(-1) - 1
            pos.masked_fill_(attention_mask == 0, 1)
            kw0["position_ids"] = pos
        out = model(**kw0)
        past = _get_cache(out)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_tokens.append(nxt)
        cur_mask = attention_mask
        next_pos = (pos[:, -1:] + 1) if pos is not None else None
        for _ in range(max_new_tokens - 1):
            cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1),
                                                        dtype=cur_mask.dtype, device=device)], dim=1)
            kw = {"input_ids": nxt, "attention_mask": cur_mask, "use_cache": True}
            if past is not None:
                kw[cache_kw] = past
            if has_pos and next_pos is not None:
                kw["position_ids"] = next_pos
            out = model(**kw)
            past = _get_cache(out)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_tokens.append(nxt)
            if next_pos is not None:
                next_pos = next_pos + 1
    return torch.cat(gen_tokens, dim=1)


# ---------------------------------------------------------------------------
# 4. Patched causal-interchange eval (prefill-only residual patching)
# ---------------------------------------------------------------------------
def run_patched_eval(model, tok, rows, tok_ids, subj_idxs, pairs, layers,
                     layer_b, patch_vectors, batch_size, max_new_tokens=6,
                     ssm_uncached=False, max_samples=8):
    """Prefill-only residual patching at (layer_b, subj_tok_idx) via the resolved
    layer container.  Returns ``(result_dict, hits_list)`` where hits_list is a
    per-pair list of bool flips (audit-proof recomputation).

    Uses unified_greedy_generate (single generation path) and the resolved
    container (Transformer .model.layers OR SSM .backbone.layers).
    """
    pad_id = tok.pad_token_id
    patch_state = {"cols": None, "vecs": None, "fired": False}
    handle = None
    if layer_b is not None and patch_vectors is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden.shape[1] <= 1:
                return output
            h = hidden.clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            h[b_ar, patch_state["cols"], :] = patch_state["vecs"].to(dtype=h.dtype, device=h.device)
            patch_state["fired"] = True
            return (h,) + output[1:] if is_tuple else h
        handle = layers[layer_b].register_forward_hook(hook_fn)

    hits: list[bool] = []
    flips = retains = collapses = 0
    samples = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            b_pairs = pairs[start:start + batch_size]
            rec_indices = [r_i for _, r_i in b_pairs]
            max_len = max(len(tok_ids[r_i]) for r_i in rec_indices)
            bs = len(b_pairs)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
            cols = torch.zeros(bs, dtype=torch.long)
            for bi, r_i in enumerate(rec_indices):
                ids = tok_ids[r_i]
                pad = max_len - len(ids)
                input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, pad:] = 1
                cols[bi] = pad + subj_idxs[r_i]
                assert input_ids[bi, cols[bi]].item() == ids[subj_idxs[r_i]]
            input_ids = input_ids.to("cuda:0")
            attn_mask = attn_mask.to("cuda:0")
            if handle is not None:
                patch_state["cols"] = cols.to("cuda:0")
                patch_state["vecs"] = torch.from_numpy(
                    np.ascontiguousarray(np.asarray(patch_vectors[start:start + bs], dtype=np.float32)))
                patch_state["fired"] = False
            gen_ids = unified_greedy_generate(model, input_ids, attn_mask,
                                              max_new_tokens=max_new_tokens, ssm_uncached=ssm_uncached)
            if handle is not None:
                assert patch_state["fired"], "Patch hook did not fire during generation!"
            decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, (d_i, r_i) in enumerate(b_pairs):
                g = decoded[bi]
                is_flip = matches_target(g, rows[d_i]["target_true"])
                is_ret = matches_target(g, rows[r_i]["target_true"])
                is_col = (not is_flip) and (not is_ret) and is_collapsed(g)
                hits.append(bool(is_flip))
                if is_flip:
                    flips += 1
                elif is_ret:
                    retains += 1
                elif is_col:
                    collapses += 1
                if len(samples) < max_samples:
                    samples.append({
                        "donor_idx": d_i, "recipient_idx": r_i,
                        "recipient_prompt": rows[r_i]["prompt"],
                        "donor_target": rows[d_i]["target_true"],
                        "recipient_target": rows[r_i]["target_true"],
                        "generated": g, "flip": bool(is_flip), "collapse": bool(is_col),
                    })
    if handle is not None:
        handle.remove()
    n = len(pairs)
    return {
        "n_pairs": n,
        "flip_rate": round(flips / n, 4) if n else 0.0,
        "retain_rate": round(retains / n, 4) if n else 0.0,
        "collapse_rate": round(collapses / n, 4) if n else 0.0,
        "n_flip": flips, "n_retain": retains, "n_collapse": collapses,
        "seconds": round(time.time() - t0, 1),
        "samples": samples,
    }, hits


# ---------------------------------------------------------------------------
# 5. Behavioral helpers (local, PC-02 convention)
# ---------------------------------------------------------------------------
def resolve_single_token_ids(tokenizer, words: list[str]) -> list[int]:
    """Return unique single-token IDs for candidate continuation words.
    Copied VERBATIM from scripts/pc02_behavioral_steering.py (takes toks[0])."""
    ids = []
    for w in words:
        toks = tokenizer.encode(w, add_special_tokens=False)
        if len(toks) >= 1 and toks[0] not in ids:
            ids.append(toks[0])
    return ids


def norm_match_vec(vec: np.ndarray, target_norm: float) -> np.ndarray:
    """Rescale vec so ||vec|| == target_norm (Phase-2 B12 convention)."""
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0 or target_norm == 0.0:
        return v
    return v * (target_norm / n)


def eval_steered(model, tok, items, axis, layers, layer_b, steer_vec, alpha, batch_size=32):
    """Single-forward log-odds margin eval at (layer_b, ±alpha).  Returns per-item
    margins & hits (audit-proof).  Uses resolved container + mask-derived pos_ids."""
    pos_t = torch.tensor(resolve_single_token_ids(tok, AXIS_TOKEN_SETS[axis]["pos_words"]),
                         device="cuda:0", dtype=torch.long)
    neg_t = torch.tensor(resolve_single_token_ids(tok, AXIS_TOKEN_SETS[axis]["neg_words"]),
                         device="cuda:0", dtype=torch.long)
    handle = None
    if layer_b is not None and steer_vec is not None and alpha != 0.0:
        vec_t = torch.from_numpy(np.ascontiguousarray(
            np.asarray(steer_vec, dtype=np.float32) * float(alpha))).to("cuda:0")
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if h.shape[1] <= 1:
                return output
            h = h.clone()
            h[:, -1, :] = h[:, -1, :] + vec_t.to(dtype=h.dtype)
            return (h,) + output[1:] if is_tuple else h
        handle = layers[layer_b].register_forward_hook(hook_fn)
    margins, hits = [], []
    prompts = [it["eval_prompt"] for it in items]
    has_pos = "position_ids" in inspect.signature(model.forward).parameters
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            b_items = items[start:start + batch_size]
            b_prompts = prompts[start:start + batch_size]
            enc = tok(b_prompts, padding=True, return_tensors="pt")
            input_ids = enc["input_ids"].to("cuda:0")
            attn_mask = enc["attention_mask"].to("cuda:0")
            kw = {"input_ids": input_ids, "attention_mask": attn_mask, "use_cache": False}
            if has_pos:
                pos_ids = attn_mask.long().cumsum(-1) - 1
                pos_ids.masked_fill_(attn_mask == 0, 1)
                kw["position_ids"] = pos_ids
            logits = model(**kw).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            diff = (torch.logsumexp(lp[:, pos_t], dim=-1)
                    - torch.logsumexp(lp[:, neg_t], dim=-1)).cpu().numpy()
            for bi in range(len(b_items)):
                margins.append(float(diff[bi]))
                hits.append(bool(diff[bi] > 0.0))
    if handle is not None:
        handle.remove()
    return {
        "margins": np.array(margins, dtype=np.float64),
        "hits": np.array(hits, dtype=bool),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "hit_rate": float(np.mean(hits)) if hits else 0.0,
    }


# ---------------------------------------------------------------------------
# 6. Provenance helpers
# ---------------------------------------------------------------------------
def _sha256_of_module(mod) -> str:
    p = Path(mod.__file__)
    return sha256_file(p) if p.exists() else "missing"


def build_provenance(args, extra=None) -> dict:
    prov = {
        "git_hash": getattr(args, "git_hash", "unknown"),
        "script_sha256": _sha256_of_module(sys.modules[__name__]),
        "math_lib_sha256": _sha256_of_module(platos_key_math),
        "wf24_sha256": _sha256_of_module(wf24_platos_key_phase1),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        prov.update(extra)
    return prov


def gpu_temp_c() -> float:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1.0


def peak_vram_gib() -> float:
    if torch.cuda.is_initialized():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    return 0.0


# ---------------------------------------------------------------------------
# 7. Model loading
# ---------------------------------------------------------------------------
def load_model_and_tokenizer(model_key: str, model_dir: str):
    spec = MODEL_SPECS_PC06[model_key]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    # transformers 5.x convention (matches wf24_platos_key_phase1): dtype= + device_map=
    # use_kernels=False keeps pure-PyTorch fallback offline without fetching kernels-community/mamba-ssm
    kwargs = dict(dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True, use_kernels=False)
    if spec["attn_implementation"]:
        kwargs["attn_implementation"] = spec["attn_implementation"]
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    model.eval()
    return model, tok


# ---------------------------------------------------------------------------
# 8. STAGE: preflight (fail-closed gates)
# ---------------------------------------------------------------------------
def stage_preflight(args) -> None:
    torch.set_num_threads(2)
    spec = MODEL_SPECS_PC06[args.model]
    model_dir = Path(args.model_dir)
    out_dir = Path(args.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[preflight:{args.model}] loading {model_dir} ...", flush=True)
    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, str(model_dir))
    layers, container_path = get_transformer_or_ssm_layers(model, spec["num_layers"], args.model)
    elem_type = type(layers[0]).__name__
    print(f"[preflight:{args.model}] resolved container '{container_path}' "
          f"({len(layers)} layers, element {elem_type})", flush=True)

    # SSM flags (pure-PyTorch path detection)
    try:
        import mamba_ssm  # noqa: F401
        mamba_ssm_available = True
    except Exception:
        mamba_ssm_available = False
    try:
        import causal_conv1d  # noqa: F401
        causal_conv1d_available = True
    except Exception:
        causal_conv1d_available = False

    # Tokenizer subject-span alignment on N CounterFact prompts
    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    n_probe = min(args.preflight_prompts, len(rows))
    tok_ids, subj_idxs, valid_spans = [], [], []
    for r in rows[:n_probe]:
        ids, s_idx, ok = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idxs.append(s_idx)
        valid_spans.append(ok)
    valid_rate = float(np.mean(valid_spans))
    span_idx_hist = dict(Counter(subj_idxs[i] for i in range(n_probe) if valid_spans[i]))

    # Build a small left-padded batch from valid rows
    valid_idx = [i for i in range(n_probe) if valid_spans[i]]
    if len(valid_idx) < 4:
        raise AssertionError(f"[preflight:{args.model}] too few valid spans ({len(valid_idx)})")
    batch_idx = valid_idx[: min(8, len(valid_idx))]
    max_len = max(len(tok_ids[i]) for i in batch_idx)
    pad_id = tok.pad_token_id
    input_ids = torch.full((len(batch_idx), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(batch_idx), max_len), dtype=torch.long)
    for bi, i in enumerate(batch_idx):
        ids = tok_ids[i]
        pad = max_len - len(ids)
        input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
        attn_mask[bi, pad:] = 1
    input_ids = input_ids.to("cuda:0")
    attn_mask = attn_mask.to("cuda:0")

    # Hard assert: subject-final token column matches
    for bi, i in enumerate(batch_idx):
        col = (max_len - len(tok_ids[i])) + subj_idxs[i]
        assert input_ids[bi, col].item() == tok_ids[i][subj_idxs[i]], "subject column mismatch"

    # Hook firing + layer-output-format probe on a mid layer
    mid_layer = spec["cf_layers"][len(spec["cf_layers"]) // 2]
    fire_state = {"prefill_fired": False, "decode_fired": False, "out_type": None, "out_shape": None}
    def probe_hook(module, inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        fire_state["out_type"] = "tuple" if is_tuple else "tensor"
        fire_state["out_shape"] = list(hidden.shape)
        if hidden.shape[1] > 1:
            fire_state["prefill_fired"] = True
        else:
            fire_state["decode_fired"] = True
    handle = layers[mid_layer].register_forward_hook(probe_hook)
    with torch.no_grad():
        gen_ids = unified_greedy_generate(model, input_ids, attn_mask, max_new_tokens=6,
                                          ssm_uncached=False)
    handle.remove()

    # Unified == wf24 equivalence (Transformers only; pure SSMs do not accept wf24's position_ids/past_key_values)
    if spec["is_ssm"]:
        unified_eq_wf24 = None
    else:
        with torch.no_grad():
            wf24_ids = greedy_generate_from_prefill(model, input_ids, attn_mask, max_new_tokens=6)
        unified_eq_wf24 = bool(torch.equal(gen_ids, wf24_ids))

    # SSM cache equivalence (cached vs uncached), unpatched AND self-patched.
    # A pure-SSM recurrent cache can differ from full recomputation under bf16;
    # if exact token equality fails we fall back to the (slower but exactly
    # causal) uncached mode, which re-patches the subject column on every forward.
    ssm_cache_equivalence = None
    ssm_generate_mode = "cached"
    if spec["is_ssm"]:
        with torch.no_grad():
            uncached_ids = unified_greedy_generate(model, input_ids, attn_mask,
                                                   max_new_tokens=6, ssm_uncached=True)
        unpatched_eq = bool(torch.equal(gen_ids, uncached_ids))
        ssm_cache_equivalence = {"unpatched": unpatched_eq}
        if not unpatched_eq:
            ssm_cache_equivalence["unpatched_mismatch_tokens"] = int((gen_ids != uncached_ids).sum().item())
        # self-patched equivalence: patch a fixed deterministic vector at mid layer
        fix_vec = torch.full((1, model.config.hidden_size), 0.5,
                             dtype=torch.bfloat16, device="cuda:0")
        patch_state = {"cols": None, "vec": fix_vec, "fired": False}
        def self_patch_hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if h.shape[1] <= 1:
                return output
            h = h.clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            h[b_ar, patch_state["cols"], :] = patch_state["vec"].to(dtype=h.dtype)
            patch_state["fired"] = True
            return (h,) + output[1:] if is_tuple else h
        cols = torch.tensor([(max_len - len(tok_ids[i])) + subj_idxs[i] for i in batch_idx],
                            device="cuda:0")
        patch_state["cols"] = cols
        handle = layers[mid_layer].register_forward_hook(self_patch_hook)
        with torch.no_grad():
            cached_p = unified_greedy_generate(model, input_ids, attn_mask, max_new_tokens=6,
                                               ssm_uncached=False)
            uncached_p = unified_greedy_generate(model, input_ids, attn_mask, max_new_tokens=6,
                                                 ssm_uncached=True)
        handle.remove()
        self_patched_eq = bool(torch.equal(cached_p, uncached_p))
        ssm_cache_equivalence["self_patched"] = self_patched_eq
        ssm_cache_equivalence["self_patch_hook_fired"] = patch_state["fired"]
        if not (unpatched_eq and self_patched_eq):
            # Safe fallback: uncached mode re-patches the subject column on every
            # forward, which is exactly causal regardless of cache behaviour.
            ssm_generate_mode = "uncached"
            if not patch_state["fired"]:
                raise AssertionError(
                    f"[preflight:{args.model}] SSM self-patch hook never fired; "
                    "cannot guarantee causal patching"
                )

    # Throughput + standalone recall diagnostic
    n_tok = int((gen_ids.shape[1]) * input_ids.shape[0])
    elapsed = max(time.time() - t0, 1e-6)
    recalls = []
    decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
    for bi, i in enumerate(batch_idx):
        recalls.append(matches_target(decoded[bi], rows[i]["target_true"]))

    result = {
        "stage": "preflight",
        "model": args.model,
        "model_dir": str(model_dir),
        "hf_id": spec["hf_id"],
        "num_layers": spec["num_layers"],
        "hidden_size": spec["hidden_size"],
        "is_ssm": spec["is_ssm"],
        "container_path": container_path,
        "container_element_type": elem_type,
        "mamba_ssm_available": mamba_ssm_available,
        "causal_conv1d_available": causal_conv1d_available,
        "mid_layer_probed": mid_layer,
        "hook_prefill_fired": fire_state["prefill_fired"],
        "hook_decode_fired": fire_state["decode_fired"],
        "layer_output_type": fire_state["out_type"],
        "layer_output_shape": fire_state["out_shape"],
        "valid_span_rate": round(valid_rate, 4),
        "span_idx_hist": {str(k): v for k, v in span_idx_hist.items()},
        "unified_eq_wf24": unified_eq_wf24,
        "ssm_cache_equivalence": ssm_cache_equivalence,
        "ssm_generate_mode": ssm_generate_mode,
        "standalone_recall_diag": round(float(np.mean(recalls)), 4) if recalls else None,
        "throughput_tok_s": round(n_tok / elapsed, 1),
        "peak_vram_gib": peak_vram_gib(),
        "gpu_temp_c": gpu_temp_c(),
        "load_seconds": round(time.time() - t0, 1),
        "provenance": build_provenance(args),
    }

    # Fail-closed hard checks.  Note: SSM cache non-equivalence is NOT a hard
    # failure — it switches ssm_generate_mode to the exactly-causal uncached path
    # (recorded above); only a genuinely broken generation path aborts here.
    failures = []
    if not fire_state["prefill_fired"]:
        failures.append("extraction hook did not fire on prefill (seq_len>1)")
    if unified_eq_wf24 is False:
        failures.append("unified_greedy_generate(cached) != wf24.greedy_generate_from_prefill")
    if valid_rate < 0.80:
        failures.append(f"valid-span rate {valid_rate:.2f} < 0.80")
    if failures:
        result["failures"] = failures
        (out_dir / f"preflight_{args.model}.json").write_text(json.dumps(result, indent=2, default=_json_default))
        raise AssertionError(f"[preflight:{args.model}] HARD CHECKS FAILED: {failures}")

    (out_dir / f"preflight_{args.model}.json").write_text(json.dumps(result, indent=2, default=_json_default))
    print(f"[preflight:{args.model}] PASS -> {out_dir / f'preflight_{args.model}.json'}", flush=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 9. STAGE: extract (CF activations + recall + norm stats + behavioral)
# ---------------------------------------------------------------------------
def _extract_cf(model, tok, rows, spec, layers, batch_size, max_new_tokens, ssm_uncached):
    """Extract FP16 subject-final activations at all cf_layers + standalone recall."""
    n = len(rows)
    d = spec["hidden_size"]
    acts = {L: np.zeros((n, d), dtype=np.float16) for L in spec["cf_layers"]}
    recalled = np.zeros(n, dtype=bool)

    # length-sorted batches over valid-span rows
    tok_ids, subj_idxs, valid = [], [], []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idxs.append(s_idx)
        valid.append(ok)
    valid_idx = [i for i in range(n) if valid[i]]
    valid_idx.sort(key=lambda i: len(tok_ids[i]))

    pad_id = tok.pad_token_id
    for start in range(0, len(valid_idx), batch_size):
        b_idx = valid_idx[start:start + batch_size]
        max_len = max(len(tok_ids[i]) for i in b_idx)
        bs = len(b_idx)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        cols = torch.zeros(bs, dtype=torch.long)
        row_idx_arr = np.array(b_idx, dtype=np.int64)
        for bi, i in enumerate(b_idx):
            ids = tok_ids[i]
            pad = max_len - len(ids)
            input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, pad:] = 1
            cols[bi] = pad + subj_idxs[i]
        input_ids = input_ids.to("cuda:0")
        attn_mask = attn_mask.to("cuda:0")
        cols_g = cols.to("cuda:0")

        cap_state = {"cols": cols_g, "rows": row_idx_arr, "done": set()}
        handles = []
        for L in spec["cf_layers"]:
            def make_hook(layer_idx):
                def hook_fn(module, inputs, output):
                    is_tuple = isinstance(output, tuple)
                    hidden = output[0] if is_tuple else output
                    if hidden.shape[1] <= 1:
                        return output
                    if layer_idx in cap_state["done"]:
                        return output
                    b_ar = torch.arange(hidden.shape[0], device=hidden.device)
                    vecs = hidden[b_ar, cap_state["cols"], :].detach().to(dtype=torch.float16, device="cpu")
                    acts[layer_idx][cap_state["rows"]] = vecs
                    cap_state["done"].add(layer_idx)
                    return output
                return hook_fn
            handles.append(layers[L].register_forward_hook(make_hook(L)))

        with torch.no_grad():
            gen_ids = unified_greedy_generate(model, input_ids, attn_mask,
                                              max_new_tokens=max_new_tokens, ssm_uncached=ssm_uncached)
        for h in handles:
            h.remove()
        decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
        for bi, i in enumerate(b_idx):
            recalled[i] = matches_target(decoded[bi], rows[i]["target_true"])

    return acts, recalled, valid, tok_ids, subj_idxs


def _norm_stats(x: np.ndarray) -> dict:
    nrm = np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1)
    pos = nrm[nrm > 0]
    if pos.size == 0:
        return {"median": 0.0, "p99": 0.0, "max": 0.0, "threshold_5x_median": 0.0,
                "n_zero_norm": int((nrm == 0).sum())}
    return {
        "median": float(np.median(pos)),
        "p99": float(np.percentile(pos, 99)),
        "max": float(np.max(pos)),
        "threshold_5x_median": float(5.0 * np.median(pos)),
        "n_zero_norm": int((nrm == 0).sum()),
    }


def stage_extract(args) -> None:
    torch.set_num_threads(2)
    spec = MODEL_SPECS_PC06[args.model]
    model_dir = Path(args.model_dir)
    out_dir = Path(args.activations_root) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = args.batch_size or spec["default_batch_size"]

    # Read preflight checkpoint for ssm_generate_mode (aliens only; warm models
    # use cached generation and need no preflight).
    pre_path = Path(args.reports_dir) / f"preflight_{args.model}.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text())
        ssm_uncached = (pre.get("ssm_generate_mode") == "uncached")
    elif spec["is_ssm"]:
        raise FileNotFoundError(f"preflight checkpoint missing: {pre_path} (run --stage preflight first)")
    else:
        pre = {}
        ssm_uncached = False

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    print(f"[extract:{args.model}] loading model + extracting CF activations "
          f"(batch={batch_size}, ssm_uncached={ssm_uncached}) ...", flush=True)
    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, str(model_dir))
    layers, container_path = get_transformer_or_ssm_layers(model, spec["num_layers"], args.model)

    is_warm_cf = (not spec["alien"])
    cf_source = "warm_pointer" if is_warm_cf else "fresh"
    if is_warm_cf:
        # Verify warm cache exists; do NOT re-extract.
        warm_root = Path(args.warm_activations) / args.model
        missing = [L for L in spec["cf_layers"] if not (warm_root / f"layer_{L}.pt").exists()]
        if missing:
            raise FileNotFoundError(f"warm CF cache missing layers {missing} for {args.model}")
        warm_meta = json.loads((warm_root / "meta.json").read_text())
        acts = None
        recalled = None
        valid = None
    else:
        acts, recalled, valid, _, _ = _extract_cf(model, tok, rows, spec, layers,
                                                  batch_size, args.max_new_tokens, ssm_uncached)
        for L in spec["cf_layers"]:
            torch.save(torch.from_numpy(acts[L]), out_dir / f"layer_{L}.pt")

    # Norm stats (train-only for the downstream filter; all-row for diagnostics)
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    norm_stats = {}
    if acts is not None:
        for L in spec["cf_layers"]:
            norm_stats[L] = {
                "train": _norm_stats(acts[L][train_idx]),
                "all": _norm_stats(acts[L]),
            }
    else:
        norm_stats = warm_meta.get("norm_stats", {})

    # Valid / recalled by split
    valid_by_split = Counter()
    rec_by_split = Counter()
    tot_by_split = Counter()
    for i, r in enumerate(rows):
        tot_by_split[r["split"]] += 1
        v = valid[i] if valid is not None else warm_meta["valid_span"][i]
        rec = recalled[i] if recalled is not None else warm_meta["recalled"][i]
        if v:
            valid_by_split[r["split"]] += 1
        if rec:
            rec_by_split[r["split"]] += 1

    meta = {
        "stage": "extract",
        "model": args.model,
        "hf_id": spec["hf_id"],
        "cf_source": cf_source,
        "cf_layers": spec["cf_layers"],
        "num_layers": spec["num_layers"],
        "hidden_size": spec["hidden_size"],
        "is_ssm": spec["is_ssm"],
        "container_path": container_path,
        "ssm_generate_mode": pre.get("ssm_generate_mode", "cached"),
        "valid_span": [bool(x) for x in (valid if valid is not None else warm_meta["valid_span"])],
        "recalled": [bool(x) for x in (recalled if recalled is not None else warm_meta["recalled"])],
        "valid_by_split": dict(valid_by_split),
        "recalled_by_split": dict(rec_by_split),
        "total_by_split": dict(tot_by_split),
        "norm_stats": norm_stats,
        "dataset_sha256": sha256_file(Path(args.dataset)),
        "peak_vram_gib": peak_vram_gib(),
        "gpu_temp_c": gpu_temp_c(),
        "extract_seconds": round(time.time() - t0, 1),
        "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=_json_default))
    print(f"[extract:{args.model}] CF meta -> {out_dir / 'meta.json'}", flush=True)

    # Behavioral extraction (trio only)
    if args.model in BEHAV_TRIO:
        behav_ds = json.loads(Path(args.behav_dataset).read_text())
        behav_meta = {}
        for ax in BEHAV_AXES:
            items = behav_ds[ax]
            tr_items = [it for it in items if it["split"] == "train"]
            va_items = [it for it in items if it["split"] == "val"]
            cand = BEHAV_CAND_LAYERS[args.model]
            pos_acts = {L: [] for L in cand}
            neg_acts = {L: [] for L in cand}
            for L in cand:
                pos_acts[L] = _extract_last_token(model, tok, [it["pos_prompt"] for it in tr_items], L, layers)
                neg_acts[L] = _extract_last_token(model, tok, [it["neg_prompt"] for it in tr_items], L, layers)
            np.savez(out_dir / f"behavioral_{ax}.npz",
                     **{f"pos_L{L}": pos_acts[L] for L in cand},
                     **{f"neg_L{L}": neg_acts[L] for L in cand},
                     layers=np.array(cand))
            # Val-only self-sweep over (layer, alpha)
            val_grid = {}
            best_L, best_a, best_sc = cand[0], ALPHAS[0], -1e18
            for L in cand:
                delta = _axis_delta(pos_acts[L], neg_acts[L])
                for a in ALPHAS:
                    ep = eval_steered(model, tok, va_items, ax, layers, L, delta, +a)
                    en = eval_steered(model, tok, va_items, ax, layers, L, delta, -a)
                    swing = float(ep["mean_margin"] - en["mean_margin"])
                    val_grid[f"L{L}_a{a}"] = {"pos_hit": ep["hit_rate"], "neg_hit": en["hit_rate"],
                                              "swing": round(swing, 4)}
                    if swing > best_sc:
                        best_sc, best_L, best_a = swing, L, a
            behav_meta[ax] = {
                "layers": cand, "n_train": len(tr_items), "n_val": len(va_items),
                "best_layer": best_L, "best_alpha": best_a, "best_val_swing": round(best_sc, 4),
                "val_grid": val_grid,
            }
            print(f"[extract:{args.model}] behav {ax}: best L{best_L} a{best_a} "
                  f"swing={best_sc:.3f}", flush=True)
        (out_dir / "behavioral_meta.json").write_text(json.dumps(behav_meta, indent=2, default=_json_default))
        print(f"[extract:{args.model}] behavioral meta -> {out_dir / 'behavioral_meta.json'}", flush=True)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)


def _extract_last_token(model, tok, prompts, layer_idx, layers):
    """Last-token residual activations at layer_idx (FP32), batched, use_cache=False.
    Uses the resolved layer container and mask-derived position_ids."""
    out = np.zeros((len(prompts), model.config.hidden_size), dtype=np.float32)
    cap = {"out": None, "done": False}
    def hook_fn(module, inputs, output):
        if cap["done"]:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        cap["out"] = h[:, -1, :].detach().to(dtype=torch.float32, device="cpu")
        cap["done"] = True
        return output
    handle = layers[layer_idx].register_forward_hook(hook_fn)
    has_pos = "position_ids" in inspect.signature(model.forward).parameters
    with torch.no_grad():
        for start in range(0, len(prompts), 16):
            b = prompts[start:start + 16]
            enc = tok(b, padding=True, return_tensors="pt")
            ids = enc["input_ids"].to("cuda:0")
            mask = enc["attention_mask"].to("cuda:0")
            kw = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
            if has_pos:
                pos = mask.long().cumsum(-1) - 1
                pos.masked_fill_(mask == 0, 1)
                kw["position_ids"] = pos
            cap["done"] = False
            cap["out"] = None
            model(**kw)
            if cap["out"] is not None:
                out[start:start + len(b)] = cap["out"].numpy()
    handle.remove()
    return out


def _axis_delta(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Outlier-filtered behavioral direction delta = mean(pos) - mean(neg)."""
    keep = filter_norm_outliers(pos, neg, 5.0)
    p = np.asarray(pos, dtype=np.float64)[keep]
    n = np.asarray(neg, dtype=np.float64)[keep]
    return p.mean(axis=0) - n.mean(axis=0)


# ---------------------------------------------------------------------------
# 10. Core fits (frozen 3-way consensus + fresh 5-way joint GPA)
# ---------------------------------------------------------------------------
def _fit_rows_for(m, rows, metas, limit=8000):
    """Deterministic train rows valid in model m (for attach_encoder x_train)."""
    idx = [i for i, r in enumerate(rows) if r["split"] == "train" and metas[m]["valid_span"][i]]
    return idx[:limit]


def fit_core3(rows, acts, metas):
    """Frozen 3-way Transformer Core_256 at SYM_LAYERS on shared valid warm train rows."""
    idx = [i for i, r in enumerate(rows)
           if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in WARM_MODELS)]
    xs = {m: acts[m][SYM_LAYERS[m]][idx] for m in WARM_MODELS}
    keep = filter_norm_outliers_multi(xs, 5.0)
    idx_kept = [idx[j] for j in range(len(idx)) if keep[j]]
    xs = {m: acts[m][SYM_LAYERS[m]][idx_kept] for m in WARM_MODELS}
    core = fit_generalized_procrustes(xs, k=256, use_gpu=True)
    return core, idx_kept


def fit_core5(rows, acts, metas):
    """Fresh 5-way joint GPA Core_256 (warm SYM + pre-declared fixed alien core layers)."""
    models5 = ALIEN_MODELS + WARM_MODELS
    core_layers = {m: SYM_LAYERS[m] for m in WARM_MODELS}
    core_layers.update(ALIEN_CORE_LAYERS)
    idx = [i for i, r in enumerate(rows)
           if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in models5)]
    xs = {m: acts[m][core_layers[m]][idx] for m in models5}
    keep = filter_norm_outliers_multi(xs, 5.0)
    idx_kept = [idx[j] for j in range(len(idx)) if keep[j]]
    xs = {m: acts[m][core_layers[m]][idx_kept] for m in models5}
    core = fit_generalized_procrustes(xs, k=256, use_gpu=True)
    return core, idx_kept, core_layers


def attach_node_to_frozen_consensus(core3, name: str, x_all: np.ndarray, core3_rows: list[int],
                                    valid_span: list[bool]) -> CanonicalNode:
    """Attach an alien layer rigidly to core3's FROZEN 256-D consensus G on the exact row-aligned
    subset of core3_rows where the alien has valid_span and passes train-only 5x norm outlier filtering.
    Zero refit of the warm trio!
    """
    valid_pos = [j for j, r_i in enumerate(core3_rows) if valid_span[r_i]]
    x_sub = np.asarray(x_all[[core3_rows[j] for j in valid_pos]], dtype=np.float64)
    norms = np.linalg.norm(x_sub, axis=1)
    med = float(np.median(norms[norms > 0])) if np.any(norms > 0) else 1.0
    ok = (norms > 0) & (norms <= 5.0 * med)
    xa = x_sub[ok]
    g_sub = core3.consensus[[valid_pos[i] for i in range(len(valid_pos)) if ok[i]]]
    mu = xa.mean(axis=0)
    ca = xa - mu
    s, vt = _pca_basis(ca, use_gpu=True)
    tot = float(np.sum(ca * ca))
    P = vt[:core3.k].T
    z = ca @ P
    scale = float(np.sqrt(np.sum(z * z) / max(xa.shape[0], 1)))
    u_raw = z / max(scale, 1e-12)
    M = g_sub.T @ u_raw
    U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
    R = U_s @ Vt_s
    return CanonicalNode(
        name=name, k=core3.k, mu=mu, P=P, R=R, scale=scale,
        var_explained=float(np.sum(s[:core3.k] ** 2) / max(tot, 1e-12)),
    )


def core3_hub_patch(ctx, core3, D, R, la_star, lb_star, test_donor_rows):
    """Frozen 3-way hub transfer: alien sides attached on exact row-aligned subset of core3_rows
    (zero refit of warm SYM nodes), warm sides use frozen nodes. Returns (patch_vecs, patch_layer)."""
    acts = ctx["acts"]; metas = ctx["metas"]; core3_rows = ctx["core3_rows"]
    if MODEL_SPECS_PC06[D]["alien"]:
        node_d = attach_node_to_frozen_consensus(
            core3, f"enc_{D}_L{la_star}", acts[D][la_star], core3_rows, metas[D]["valid_span"]
        )
        enc_layer = la_star
    else:
        node_d = core3.nodes[D]
        enc_layer = SYM_LAYERS[D]
    u = node_d.encode(acts[D][enc_layer][test_donor_rows])
    if MODEL_SPECS_PC06[R]["alien"]:
        node_r = attach_node_to_frozen_consensus(
            core3, f"enc_{R}_L{lb_star}", acts[R][lb_star], core3_rows, metas[R]["valid_span"]
        )
        patch_layer = lb_star
    else:
        node_r = core3.nodes[R]
        patch_layer = SYM_LAYERS[R]
    return node_r.decode(u), patch_layer


# ---------------------------------------------------------------------------
# 10b. Recipient self-swap sweep + derangement helper
# ---------------------------------------------------------------------------
def recipient_self_swap_sweep(model, tok, rows, tok_ids, subj_idxs, acts_r, R, layers,
                              self_val_pairs, batch_size, max_new_tokens, ssm_uncached):
    """Sweep all recipient layers on val self-swap pairs -> global best layer (ceiling)."""
    donor_rows = [d_i for d_i, _ in self_val_pairs]
    val_grid = {}
    best_L, best_flip = None, -1.0
    for L in MODEL_SPECS_PC06[R]["cf_layers"]:
        patch_vecs = acts_r[L][donor_rows].astype(np.float64)
        res, _ = run_patched_eval(model, tok, rows, tok_ids, subj_idxs, self_val_pairs,
                                  layers, L, patch_vecs, batch_size, max_new_tokens, ssm_uncached)
        val_grid[L] = res["flip_rate"]
        if res["flip_rate"] > best_flip:
            best_flip, best_L = res["flip_rate"], L
    return val_grid, best_L


def derange_donor_rows(rows, test_donor_rows, test_recip_rows, seed):
    """Target-disjoint derangement: re-assign valid donor rows so no donor shares
    subj_norm or target_true with its recipient (stratified shuffled-donor control)."""
    rng = random.Random(seed)
    pool = list(test_donor_rows)
    n = len(pool)
    for _ in range(20):
        shuffled = pool[:]
        rng.shuffle(shuffled)
        ok = all(rows[shuffled[p]]["subj_norm"] != rows[test_recip_rows[p]]["subj_norm"]
                 and rows[shuffled[p]]["target_true"].lower() != rows[test_recip_rows[p]]["target_true"].lower()
                 for p in range(n))
        if ok:
            return shuffled
    return [pool[(p + 1) % n] for p in range(n)]  # rotation fallback


def _stratified_shuffled_delta(pos, neg, seed):
    """Stratified shuffled-label null delta (PC-02 B12 fix): shuffle the combined
    pos+neg pool, split in half, delta = mean(half2) - mean(half1).  Preserves class
    balance & norm structure but carries zero real signal."""
    rng = np.random.default_rng(seed)
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    combined = np.vstack([p, n])
    perm = rng.permutation(len(combined))
    combined = combined[perm]
    half = len(combined) // 2
    return combined[half:].mean(axis=0) - combined[:half].mean(axis=0)


# ---------------------------------------------------------------------------
# 10c. Track 6A pair battery
# ---------------------------------------------------------------------------
def eval_pair_6a(ctx, D, R):
    model = ctx["model"]; tok = ctx["tok"]; layers = ctx["layers"]
    rows = ctx["rows"]; tok_ids = ctx["tok_ids"]; subj_idxs = ctx["subj_idxs"]
    valid_r = ctx["valid_r"]; acts = ctx["acts"]; metas = ctx["metas"]
    core3 = ctx["core3"]; core5 = ctx["core5"]; core5_layers = ctx["core5_layers"]
    self_best_layer = ctx["self_best_layer"]
    ssm_uncached = ctx["ssm_uncached"]
    args = ctx["args"]; seed = args.seed
    batch_size = args.batch_size or MODEL_SPECS_PC06[R]["default_batch_size"]
    spec_d = MODEL_SPECS_PC06[D]; spec_r = MODEL_SPECS_PC06[R]

    def shared(split, require_recalled=False):
        return [i for i, r in enumerate(rows)
                if r["split"] == split and valid_r[i] and metas[D]["valid_span"][i]
                and (not require_recalled or (metas[D]["recalled"][i] and metas[R]["recalled"][i]))]
    shared_tr = shared("train", require_recalled=True)
    if len(shared_tr) < 500:
        # Fallback to all-train valid rows if jointly recalled train pool is small
        shared_tr = shared("train", require_recalled=False)
    shared_va = shared("val", require_recalled=True)
    shared_te = shared("test", require_recalled=True)
    if len(shared_tr) < MIN_PAIRS or len(shared_va) < MIN_PAIRS or len(shared_te) < MIN_PAIRS:
        return {"status": "INSUFFICIENT_DATA", "n_shared_train": len(shared_tr),
                "n_shared_val": len(shared_va), "n_shared_test": len(shared_te)}

    val_pairs = build_swap_pairs(rows, shared_va, args.val_pairs, seed + 1)
    test_pairs = build_swap_pairs(rows, shared_te, args.test_pairs, seed + 2)
    val_donor_rows = [d_i for d_i, _ in val_pairs]
    test_donor_rows = [d_i for d_i, _ in test_pairs]
    test_recip_rows = [r_i for _, r_i in test_pairs]

    # Surface mKNN 9x9 layer matrix on val (sub-1000 shared rows) — depth-confound control
    sub_va = shared_va[:1000]
    mknn_grid = {}
    for la in spec_d["cf_layers"]:
        for lb in spec_r["cf_layers"]:
            mknn_grid[f"{la}_{lb}"] = round(float(compute_mknn(acts[D][la][sub_va], acts[R][lb][sub_va], k=10)), 4)
    best_mknn_key, best_mknn_val = max(mknn_grid.items(), key=lambda kv: kv[1])
    ma_mknn, mb_mknn = [int(x) for x in best_mknn_key.split("_")]

    # Val sweep 9x9 (fit full-rank on shared_tr, eval flip on val_pairs) -> (la*, lb*)
    val_grid = {}
    best_la, best_lb, best_flip = spec_d["cf_layers"][0], spec_r["cf_layers"][0], -1.0
    for la in spec_d["cf_layers"]:
        xa_tr_la = acts[D][la][shared_tr]
        for lb in spec_r["cf_layers"]:
            xb_tr_lb = acts[R][lb][shared_tr]
            keep = filter_norm_outliers(xa_tr_la, xb_tr_lb, 5.0)
            rmap = fit_procrustes(xa_tr_la[keep], xb_tr_lb[keep], use_gpu=True)
            patch_vecs = rmap.transform(acts[D][la][val_donor_rows])
            res, _ = run_patched_eval(model, tok, rows, tok_ids, subj_idxs, val_pairs,
                                      layers, lb, patch_vecs, batch_size, args.max_new_tokens, ssm_uncached)
            val_grid[f"{la}_{lb}"] = res["flip_rate"]
            if res["flip_rate"] > best_flip:
                best_flip, best_la, best_lb = res["flip_rate"], la, lb
    la_star, lb_star = best_la, best_lb

    # Primary maps at (la*, lb*) fit strictly on shared_tr (train-only outlier filter)
    xa_tr = acts[D][la_star][shared_tr]
    xb_tr = acts[R][lb_star][shared_tr]
    keep = filter_norm_outliers(xa_tr, xb_tr, 5.0)
    xa_f, xb_f = xa_tr[keep], xb_tr[keep]
    rmap_full = fit_procrustes(xa_f, xb_f, use_gpu=True)
    pca_maps = fit_pca_procrustes(xa_f, xb_f, K_SWEEP, use_gpu=True)

    # Val-tuned ridge-affine (non-rigid distortion test)
    aff_maps = fit_ridge_affine_sweep(xa_f, xb_f, LAMBDAS, use_gpu=True)
    best_lam, best_ms, best_av = LAMBDAS[0], False, -1.0
    for lam in LAMBDAS:
        for ms in (False, True):
            pv = aff_maps[lam].transform(acts[D][la_star][val_donor_rows], match_spread=ms)
            rv, _ = run_patched_eval(model, tok, rows, tok_ids, subj_idxs, val_pairs,
                                     layers, lb_star, pv, batch_size, args.max_new_tokens, ssm_uncached)
            if rv["flip_rate"] > best_av:
                best_av, best_lam, best_ms = rv["flip_rate"], lam, ms
    aff_best = aff_maps[best_lam]

    # mKNN-best procrustes map (surface-similarity control)
    xa_mk = acts[D][ma_mknn][shared_tr]; xb_mk = acts[R][mb_mknn][shared_tr]
    keep_mk = filter_norm_outliers(xa_mk, xb_mk, 5.0)
    rmap_mknn = fit_procrustes(xa_mk[keep_mk], xb_mk[keep_mk], use_gpu=True)

    xa_te = acts[D][la_star][test_donor_rows]
    clusters = [rows[r_i]["subj_norm"] for _, r_i in test_pairs]

    results = {
        "status": "OK", "best_layer_donor": la_star, "best_layer_recip": lb_star,
        "donor_depth_pct": round(100.0 * la_star / spec_d["num_layers"], 1),
        "recipient_depth_pct": round(100.0 * lb_star / spec_r["num_layers"], 1),
        "n_shared_train": len(shared_tr), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
        "val_grid": val_grid, "mknn_grid": mknn_grid,
        "mknn_best": {"value": best_mknn_val, "layers": [ma_mknn, mb_mknn]},
        "affine_cfg": {"lam": best_lam, "match_spread": best_ms},
        "scale_norm": round(float(rmap_full.scale_norm), 4),
    }

    def eval_cfg(name, layer_b, patch_vecs):
        res, hits = run_patched_eval(model, tok, rows, tok_ids, subj_idxs, test_pairs,
                                     layers, layer_b, patch_vecs, batch_size, args.max_new_tokens, ssm_uncached)
        results[name] = {k: res[k] for k in ("n_pairs", "flip_rate", "retain_rate", "collapse_rate", "n_flip", "n_collapse")}
        results[name + "_hits"] = hits
        return res, hits

    # unpatched baseline
    res_unp, _ = run_patched_eval(model, tok, rows, tok_ids, subj_idxs, test_pairs,
                                  layers, None, None, batch_size, args.max_new_tokens, ssm_uncached)
    results["unpatched"] = {k: res_unp[k] for k in ("flip_rate", "retain_rate", "collapse_rate")}

    # self-swap ceilings
    res_self_lb, _ = eval_cfg("self_at_lb", lb_star, acts[R][lb_star][test_donor_rows].astype(np.float64))
    res_self_best, _ = eval_cfg("self_at_best", self_best_layer, acts[R][self_best_layer][test_donor_rows].astype(np.float64))

    # PRIMARY: full-rank rigid R_facts
    res_full, hits_full = eval_cfg("full_rigid", lb_star, rmap_full.transform(xa_te))
    eval_cfg("full_rigid_opt_scale", lb_star, rmap_full.transform(xa_te, use_opt_scale=True))

    # PCA sweep
    k256_flip = None
    for k in K_SWEEP:
        if k in pca_maps:
            res_k, _ = eval_cfg(f"pca_k{k}", lb_star, pca_maps[k].transform(xa_te))
            if k == 256:
                k256_flip = res_k["flip_rate"]

    # frozen 3-way hub (alien attach_encoder + rigid decoder, zero warm refit)
    try:
        patch3, layer3 = core3_hub_patch(ctx, core3, D, R, la_star, lb_star, test_donor_rows)
        eval_cfg("core3_hub", layer3, patch3)
    except Exception as e:  # noqa: BLE001
        results["core3_hub"] = {"error": str(e)}

    # fresh 5-way joint GPA core hub
    if core5 is not None:
        try:
            xa_c5 = acts[D][core5_layers[D]][test_donor_rows]
            eval_cfg("core5_hub", core5_layers[R], core5.translate(D, R, xa_c5))
        except Exception as e:  # noqa: BLE001
            results["core5_hub"] = {"error": str(e)}

    # val-tuned ridge-affine
    res_aff, hits_aff = eval_cfg("affine", lb_star, aff_best.transform(xa_te, match_spread=best_ms))

    # 5-seed span-preserving (Full) / rank-matched (k=256) Haar nulls
    haar_full_flips, haar_k256_flips = [], []
    for s in range(HAAR_SEEDS):
        sp_map = random_span_preserving_map(rmap_full, xb_f, seed=det_seed(seed, "haar_full", D, R, s))
        res_sp, _ = eval_cfg(f"haar_full_s{s}", lb_star, sp_map.transform(xa_te))
        haar_full_flips.append(res_sp["flip_rate"])
        if 256 in pca_maps:
            sp_k = random_pca_span_map(pca_maps[256], seed=det_seed(seed, "haar_k256", D, R, s))
            res_spk, _ = eval_cfg(f"haar_k256_s{s}", lb_star, sp_k.transform(xa_te))
            haar_k256_flips.append(res_spk["flip_rate"])

    # target-disjoint shuffled-donor
    shuf_donor_rows = derange_donor_rows(rows, test_donor_rows, test_recip_rows, seed + 77)
    res_shuf, _ = eval_cfg("shuffled_donor", lb_star, rmap_full.transform(acts[D][la_star][shuf_donor_rows]))

    # mKNN-best control
    eval_cfg("mknn_best", mb_mknn, rmap_mknn.transform(acts[D][ma_mknn][test_donor_rows]))

    # ---- statistics (per-item hits persisted above for audit recomputation) ----
    haar_full_mean = float(np.mean(haar_full_flips)) if haar_full_flips else 0.0
    haar5_mean_hits = np.mean([np.asarray(results[f"haar_full_s{s}_hits"], dtype=np.float64)
                               for s in range(HAAR_SEEDS)], axis=0)
    mc_main = mcnemar_and_bootstrap(hits_full, results["haar_full_s0_hits"], seed=det_seed(seed, "mc_main", D, R))
    cb_main = cluster_bootstrap_diff(np.asarray(hits_full, dtype=np.float64), haar5_mean_hits,
                                     clusters, seed=det_seed(seed, "cb_main", D, R))
    mc_aff = mcnemar_and_bootstrap(hits_aff, hits_full, seed=det_seed(seed, "mc_aff", D, R))
    cb_aff = cluster_bootstrap_diff(np.asarray(hits_aff, dtype=np.float64),
                                    np.asarray(hits_full, dtype=np.float64), clusters,
                                    seed=det_seed(seed, "cb_aff", D, R))

    flip_rate = res_full["flip_rate"]
    self_lb = res_self_lb["flip_rate"]
    margin_haar5 = flip_rate - haar_full_mean
    retention = (k256_flip / flip_rate) if (k256_flip is not None and flip_rate > 0) else None
    results["stats"] = {
        "mcnemar_primary_vs_haar0": mc_main,
        "cluster_boot_primary_vs_haar5": cb_main,
        "mcnemar_affine_vs_rigid": mc_aff,
        "cluster_boot_affine_vs_rigid": cb_aff,
        "haar_full_flip_mean": round(haar_full_mean, 4),
        "haar_k256_flip_mean": round(float(np.mean(haar_k256_flips)), 4) if haar_k256_flips else None,
        "k256_retention": round(retention, 4) if retention is not None else None,
        "margin_vs_haar5": round(margin_haar5, 4),
    }
    results["gate_raw"] = {
        "flip_rate": flip_rate,
        "self_at_lb": self_lb,
        "flip_ratio_self": round(flip_rate / self_lb, 4) if self_lb > 0 else 0.0,
        "margin_vs_haar5": round(margin_haar5, 4),
        "ci95_lo_vs_haar5": cb_main["ci95_lo"],
        "mcnemar_p_unadjusted": mc_main["mcnemar_p"],
        "shuf_flip": res_shuf["flip_rate"],
        "collapse": res_full["collapse_rate"],
        "k256_retention": retention,
    }
    return results


# ---------------------------------------------------------------------------
# 10d. Track 6B zero-shot behavioral steering transfer
# ---------------------------------------------------------------------------
def eval_track6b_pair(ctx, D, R):
    behav_data = ctx["behav_data"]; behav_sel = ctx["behav_sel"]
    model = ctx["model"]; tok = ctx["tok"]; layers = ctx["layers"]
    rows = ctx["rows"]; acts = ctx["acts"]; metas = ctx["metas"]
    args = ctx["args"]; seed = args.seed
    spec_r = MODEL_SPECS_PC06[R]
    batch_size = args.batch_size or spec_r["default_batch_size"]
    behav_ds = json.loads(Path(args.behav_dataset).read_text())
    results = {"status": "OK", "axes": {}}

    shared_tr = [i for i, r in enumerate(rows)
                 if r["split"] == "train" and ctx["valid_r"][i] and metas[D]["valid_span"][i]]

    for ax in BEHAV_AXES:
        if ax not in behav_sel.get(D, {}) or ax not in behav_sel.get(R, {}) \
                or ax not in behav_data.get(D, {}) or ax not in behav_data.get(R, {}):
            results["axes"][ax] = {"error": "missing behavioral data"}
            continue
        la = behav_sel[D][ax]["best_layer"]
        lb = behav_sel[R][ax]["best_layer"]
        alpha = behav_sel[R][ax]["best_alpha"]
        delta_a = _axis_delta(behav_data[D][ax]["pos"][la], behav_data[D][ax]["neg"][la])
        delta_b = _axis_delta(behav_data[R][ax]["pos"][lb], behav_data[R][ax]["neg"][lb])
        norm_b = float(np.linalg.norm(delta_b))

        # Pure CounterFact R_facts at (la, lb), zero behavioral training
        xa = acts[D][la][shared_tr]
        xb = acts[R][lb][shared_tr]
        keep = filter_norm_outliers(xa, xb, 5.0)
        rmap = fit_procrustes(xa[keep], xb[keep], use_gpu=True)
        pca256 = fit_pca_procrustes(xa[keep], xb[keep], [256], use_gpu=True).get(256)

        vec_facts_full = norm_match_vec(rmap.scale_norm * (delta_a @ rmap.R.T), norm_b)
        vec_facts_256 = None
        if pca256 is not None:
            z_a = delta_a @ pca256.P_a
            vec_facts_256 = norm_match_vec(pca256.scale_k * ((z_a @ pca256.R_k.T) @ pca256.P_b.T), norm_b)

        haar_vecs = []
        for s in range(HAAR_SEEDS):
            hmap = random_orthogonal_map(rmap, seed=det_seed(seed, "behav_haar", D, R, ax, s))
            haar_vecs.append(norm_match_vec(delta_a @ hmap.R.T, norm_b))
        delta_shuf = _stratified_shuffled_delta(behav_data[D][ax]["pos"][la], behav_data[D][ax]["neg"][la], seed)
        vec_shuf = norm_match_vec(rmap.scale_norm * (delta_shuf @ rmap.R.T), norm_b)

        te_items = [it for it in behav_ds[ax] if it["split"] == "test"]
        self_pos = eval_steered(model, tok, te_items, ax, layers, lb, delta_b, +alpha, batch_size)
        self_neg = eval_steered(model, tok, te_items, ax, layers, lb, delta_b, -alpha, batch_size)
        self_swing = self_pos["margins"] - self_neg["margins"]

        def eval_method(vec):
            ep = eval_steered(model, tok, te_items, ax, layers, lb, vec, +alpha, batch_size)
            en = eval_steered(model, tok, te_items, ax, layers, lb, vec, -alpha, batch_size)
            return ep["margins"] - en["margins"], ep["hits"]

        swing_full, hits_full = eval_method(vec_facts_full)
        swing_shuf, _ = eval_method(vec_shuf)
        haar_swings = [eval_method(v)[0] for v in haar_vecs]
        haar_mean_swing = np.mean(haar_swings, axis=0)

        p_full = paired_margin_stats(swing_full, haar_mean_swing, seed=det_seed(seed, "behav_p", D, R, ax))
        cos_full = float(np.dot(vec_facts_full, delta_b) / (np.linalg.norm(vec_facts_full) * norm_b + 1e-12))
        ratio_self = float(np.mean(swing_full) / (np.mean(self_swing) + 1e-12))
        entry = {
            "donor_layer": la, "recip_layer": lb, "alpha": alpha,
            "norm_b": round(norm_b, 4),
            "facts_full": {"swing_mean": round(float(np.mean(swing_full)), 4),
                           "ratio_vs_self": round(ratio_self, 4),
                           "cos_with_native": round(cos_full, 4),
                           "wilcoxon_vs_haar5": p_full,
                           "swings": swing_full.tolist(), "hits_pos": hits_full.tolist()},
            "shuffled_strat": {"swing_mean": round(float(np.mean(swing_shuf)), 4),
                               "swings": swing_shuf.tolist()},
            "haar5_mean_swing": round(float(np.mean(haar_mean_swing)), 4),
            "self_swing_mean": round(float(np.mean(self_swing)), 4),
        }
        if vec_facts_256 is not None:
            swing_256, _ = eval_method(vec_facts_256)
            p_256 = paired_margin_stats(swing_256, haar_mean_swing, seed=det_seed(seed, "behav_p256", D, R, ax))
            entry["facts_k256"] = {"swing_mean": round(float(np.mean(swing_256)), 4),
                                   "wilcoxon_vs_haar5": p_256,
                                   "swings": swing_256.tolist()}
        results["axes"][ax] = entry
    return results


# ---------------------------------------------------------------------------
# 11. STAGE: eval-recipient (Track 6A + 6B)
# ---------------------------------------------------------------------------
def stage_eval_recipient(args) -> None:
    torch.set_num_threads(2)
    R = args.model
    spec_r = MODEL_SPECS_PC06[R]
    reports_dir = Path(args.reports_dir)
    act_root = Path(args.activations_root)
    warm_root = Path(args.warm_activations)
    seed = args.seed

    pre_path = reports_dir / f"preflight_{R}.json"
    pre = json.loads(pre_path.read_text()) if pre_path.exists() else {}
    ssm_uncached = (pre.get("ssm_generate_mode") == "uncached")

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]

    if spec_r["alien"]:
        donors = [m for m in ALL_MODELS if m != R]
    else:
        donors = list(ALIEN_MODELS)

    def cf_dir(m):
        # CF layer files + valid_span/recalled meta live in activations_pc06 for
        # aliens and in the read-only warm cache for warm models.
        return act_root / m if MODEL_SPECS_PC06[m]["alien"] else warm_root / m

    acts, metas = {}, {}
    for m in ALL_MODELS:
        cdir = cf_dir(m)
        metas[m] = json.loads((cdir / "meta.json").read_text())
        acts[m] = {}
        for L in MODEL_SPECS_PC06[m]["cf_layers"]:
            arr = torch.load(cdir / f"layer_{L}.pt", map_location="cpu").numpy()
            assert arr.shape[0] == len(rows), (
                f"[{m}] layer_{L}.pt has {arr.shape[0]} rows, dataset has {len(rows)} "
                f"(activation/dataset row-count drift)"
            )
            acts[m][L] = arr

    behav_data, behav_sel = {}, {}
    for m in BEHAV_TRIO:
        bmeta_path = act_root / m / "behavioral_meta.json"
        if bmeta_path.exists():
            behav_sel[m] = json.loads(bmeta_path.read_text())
            behav_data[m] = {}
            for ax in BEHAV_AXES:
                npz_path = act_root / m / f"behavioral_{ax}.npz"
                if npz_path.exists():
                    npz = np.load(npz_path)
                    cand = [int(x) for x in npz["layers"]]
                    behav_data[m][ax] = {
                        "layers": cand,
                        "pos": {L: npz[f"pos_L{L}"] for L in cand},
                        "neg": {L: npz[f"neg_L{L}"] for L in cand},
                    }

    print(f"[eval-recipient:{R}] loading recipient model ...", flush=True)
    t0 = time.time()
    model, tok = load_model_and_tokenizer(R, str(Path(args.model_dir)))
    layers, container_path = get_transformer_or_ssm_layers(model, spec_r["num_layers"], R)

    tok_ids, subj_idxs, valid_r = [], [], []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids); subj_idxs.append(s_idx); valid_r.append(ok)

    print(f"[eval-recipient:{R}] fitting frozen 3-way core ...", flush=True)
    core3, core3_rows = fit_core3(rows, acts, metas)
    core5, core5_rows, core5_layers = None, None, None
    try:
        core5, core5_rows, core5_layers = fit_core5(rows, acts, metas)
        print(f"[eval-recipient:{R}] 5-way core fitted (n={len(core5_rows)}).", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[eval-recipient:{R}] 5-way core UNAVAILABLE: {e}", flush=True)

    # Recipient self-swap val sweep (global best-layer ceiling) on recipient-recalled val facts
    r_val_idx = [i for i, r in enumerate(rows) if r["split"] == "val" and valid_r[i] and metas[R]["recalled"][i]]
    self_val_pairs = build_swap_pairs(rows, r_val_idx, args.val_pairs, seed + 11)
    batch_size = args.batch_size or spec_r["default_batch_size"]
    self_val_grid, self_best_layer = recipient_self_swap_sweep(
        model, tok, rows, tok_ids, subj_idxs, acts[R], R, layers,
        self_val_pairs, batch_size, args.max_new_tokens, ssm_uncached)
    print(f"[eval-recipient:{R}] self-swap best layer L{self_best_layer} "
          f"(val flip {self_val_grid[self_best_layer]:.3f})", flush=True)

    ctx = {
        "model": model, "tok": tok, "layers": layers, "rows": rows, "tok_ids": tok_ids,
        "subj_idxs": subj_idxs, "valid_r": valid_r, "acts": acts, "metas": metas,
        "core3": core3, "core3_rows": core3_rows, "core5": core5, "core5_layers": core5_layers,
        "self_best_layer": self_best_layer, "ssm_uncached": ssm_uncached, "args": args,
        "behav_data": behav_data, "behav_sel": behav_sel,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_path = reports_dir / f"eval_{R}.json"
    existing_pairs = {}
    if getattr(args, "resume", False) and eval_path.exists():
        try:
            existing_pairs = json.loads(eval_path.read_text()).get("pairs", {})
            print(f"[eval-recipient:{R}] --resume loaded {len(existing_pairs)} completed pair(s)", flush=True)
        except Exception:
            existing_pairs = {}
    results = {
        "stage": "eval-recipient", "recipient": R, "hf_id": spec_r["hf_id"],
        "container_path": container_path,
        "ssm_generate_mode": pre.get("ssm_generate_mode", "cached"),
        "self_swap_val_grid": {str(k): v for k, v in self_val_grid.items()},
        "self_best_layer": self_best_layer,
        "core3_rows": len(core3_rows),
        "core5_rows": (len(core5_rows) if core5_rows is not None else None),
        "core5_layers": core5_layers,
        "donors": donors,
        "pairs": dict(existing_pairs),
        "provenance": build_provenance(args, {
            "dataset_sha256": sha256_file(Path(args.dataset)),
            "behav_dataset_sha256": (sha256_file(Path(args.behav_dataset))
                                     if Path(args.behav_dataset).exists() else None),
        }),
    }

    for D in donors:
        pair_key = f"{D}->{R}"
        if pair_key not in results["pairs"]:
            print(f"[eval-recipient:{R}] Track 6A pair {pair_key} ...", flush=True)
            results["pairs"][pair_key] = eval_pair_6a(ctx, D, R)
            eval_path.write_text(json.dumps(results, indent=2, default=_json_default))
        else:
            print(f"[eval-recipient:{R}] skipping already-completed Track 6A pair {pair_key}", flush=True)
        if (D, R) in BEHAV_PAIRS and "track6b" not in results["pairs"][pair_key]:
            print(f"[eval-recipient:{R}] Track 6B pair {pair_key} ...", flush=True)
            results["pairs"][pair_key]["track6b"] = eval_track6b_pair(ctx, D, R)
            eval_path.write_text(json.dumps(results, indent=2, default=_json_default))

    results["peak_vram_gib"] = peak_vram_gib()
    results["gpu_temp_c"] = gpu_temp_c()
    results["eval_seconds"] = round(time.time() - t0, 1)
    (reports_dir / f"eval_{R}.json").write_text(json.dumps(results, indent=2, default=_json_default))
    print(f"[eval-recipient:{R}] -> {reports_dir / f'eval_{R}.json'}", flush=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 12. STAGE: finalize (Holm-Bonferroni + pre-registered verdicts)
# ---------------------------------------------------------------------------
def _gate_verdict(raw, holm_p):
    """Apply the pre-registered PASS / PARTIAL / BOUNDARY gates (docs/phase6-plan.md §2.6)."""
    if raw is None:
        return "INSUFFICIENT_DATA"
    is_pass = (
        raw["flip_ratio_self"] >= 0.50
        and raw["margin_vs_haar5"] >= 0.20
        and raw["ci95_lo_vs_haar5"] > 0
        and holm_p < 0.05
        and raw["shuf_flip"] <= 0.05
        and raw["collapse"] <= 0.02
        and raw["k256_retention"] is not None
        and raw["k256_retention"] >= 0.75
    )
    if is_pass:
        return "PASS"
    is_partial = (
        raw["flip_ratio_self"] >= 0.25
        and raw["margin_vs_haar5"] >= 0.15
        and raw["ci95_lo_vs_haar5"] > 0
        and holm_p < 0.05
        and raw["collapse"] <= 0.02
    )
    return "PARTIAL" if is_partial else "BOUNDARY"


def _extract_pair_plot_data(pres: dict) -> dict:
    """Compact plot-ready slice of a Track 6A pair result (layer heatmaps, PCA sweep,
    method flip rates) so the finalize report is self-contained for charting."""
    if pres.get("status") != "OK":
        return {"status": pres.get("status")}
    method_names = [
        "unpatched", "self_at_lb", "self_at_best", "full_rigid", "full_rigid_opt_scale",
        "core3_hub", "core5_hub", "affine", "shuffled_donor", "mknn_best",
    ]
    methods = {}
    for mname in method_names:
        entry = pres.get(mname)
        if isinstance(entry, dict) and "flip_rate" in entry:
            methods[mname] = entry["flip_rate"]
    pca_sweep = {}
    for k in K_SWEEP:
        entry = pres.get(f"pca_k{k}")
        if isinstance(entry, dict) and "flip_rate" in entry:
            pca_sweep[str(k)] = entry["flip_rate"]
    return {
        "status": "OK",
        "best_layers": [pres.get("best_layer_donor"), pres.get("best_layer_recip")],
        "donor_depth_pct": pres.get("donor_depth_pct"),
        "recipient_depth_pct": pres.get("recipient_depth_pct"),
        "val_grid": pres.get("val_grid"),
        "mknn_grid": pres.get("mknn_grid"),
        "mknn_best": pres.get("mknn_best"),
        "methods": methods,
        "pca_sweep": pca_sweep,
        "haar5_mean_flip": pres.get("stats", {}).get("haar_full_flip_mean"),
    }


def stage_finalize(args) -> None:
    reports_dir = Path(args.reports_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    evals = {}
    for m in ALL_MODELS:
        p = reports_dir / f"eval_{m}.json"
        if p.exists():
            evals[m] = json.loads(p.read_text())
    if not evals:
        raise FileNotFoundError(f"no eval-recipient checkpoints found in {reports_dir}")

    pairs_table = {}
    for m, ev in evals.items():
        for pair_key, pres in ev.get("pairs", {}).items():
            pairs_table[pair_key] = pres

    # Primary Holm family per alien: its outgoing pairs (alien as donor).
    primary_family = {}
    for alien in ALIEN_MODELS:
        others = [m for m in ALL_MODELS if m != alien]
        primary_family[alien] = [f"{alien}->{o}" for o in others]

    report = {
        "stage": "finalize",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pairs_table": {},
        "alien_verdicts": {},
        "track6b_summary": {},
        "provenance": build_provenance(args),
    }

    for pk, pres in pairs_table.items():
        report["pairs_table"][pk] = {
            "status": pres.get("status"),
            "best_layers": [pres.get("best_layer_donor"), pres.get("best_layer_recip")],
            "gate_raw": pres.get("gate_raw"),
            "stats": pres.get("stats"),
            "plot_data": _extract_pair_plot_data(pres),
        }

    for alien in ALIEN_MODELS:
        pvals = {}
        for pk in primary_family[alien]:
            pres = pairs_table.get(pk)
            if pres and pres.get("status") == "OK" and pres.get("gate_raw"):
                pvals[pk] = pres["gate_raw"]["mcnemar_p_unadjusted"]
        adj = holm_bonferroni(pvals) if pvals else {}
        pair_verdicts = {}
        for pk in primary_family[alien]:
            pres = pairs_table.get(pk)
            raw = pres.get("gate_raw") if pres else None
            holm_p = adj.get(pk, (raw or {}).get("mcnemar_p_unadjusted", 1.0))
            verdict = _gate_verdict(raw, holm_p)
            pair_verdicts[pk] = {"verdict": verdict, "holm_p": holm_p,
                                 "mcnemar_p_unadjusted": (raw or {}).get("mcnemar_p_unadjusted")}
        verdicts = [pv["verdict"] for pv in pair_verdicts.values()]
        if all(v == "PASS" for v in verdicts) and verdicts:
            alien_verdict = "PASS"
        elif any(v == "BOUNDARY" for v in verdicts):
            alien_verdict = "BOUNDARY"
        elif any(v == "PARTIAL" for v in verdicts):
            alien_verdict = "PARTIAL"
        else:
            alien_verdict = "INSUFFICIENT_DATA"
        report["alien_verdicts"][alien] = {
            "primary_family": primary_family[alien],
            "holm_adjusted": adj,
            "pair_verdicts": pair_verdicts,
            "verdict": alien_verdict,
        }

    # Track 6B summary (not gated)
    for pk, pres in pairs_table.items():
        t6b = pres.get("track6b")
        if t6b and t6b.get("status") == "OK":
            report["track6b_summary"][pk] = {
                ax: {"swing_mean": e.get("facts_full", {}).get("swing_mean"),
                     "ratio_vs_self": e.get("facts_full", {}).get("ratio_vs_self"),
                     "wilcoxon_p": e.get("facts_full", {}).get("wilcoxon_vs_haar5", {}).get("wilcoxon_p"),
                     "haar5_mean_swing": e.get("haar5_mean_swing"),
                     "self_swing_mean": e.get("self_swing_mean")}
                for ax, e in t6b.get("axes", {}).items() if "error" not in e
            }

    out_json.write_text(json.dumps(report, indent=2, default=_json_default))
    print(f"[finalize] report -> {out_json}", flush=True)
    for alien, v in report["alien_verdicts"].items():
        print(f"[finalize] {alien}: {v['verdict']}", flush=True)
        for pk, pv in v["pair_verdicts"].items():
            print(f"    {pk}: {pv['verdict']} (holm p={pv['holm_p']:.2e})", flush=True)


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 6 (PC-06): Alien-Architecture Stress Test")
    ap.add_argument("--stage", required=True,
                    choices=["preflight", "extract", "eval-recipient", "finalize"])
    ap.add_argument("--model", choices=list(MODEL_SPECS_PC06))
    ap.add_argument("--model-dir")
    ap.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--behav-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc02_behavioral/pc02_datasets.json"))
    ap.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_pc06"))
    ap.add_argument("--warm-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--reports-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports_pc06"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc06_alien_report.json"))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=6)
    ap.add_argument("--val-pairs", type=int, default=150)
    ap.add_argument("--test-pairs", type=int, default=500)
    ap.add_argument("--preflight-prompts", type=int, default=32)
    ap.add_argument("--cooldown-s", type=int, default=15)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--git-hash", default="unknown")
    args = ap.parse_args()

    if args.stage in ("preflight", "extract", "eval-recipient"):
        if not args.model or not args.model_dir:
            ap.error(f"--model and --model-dir are required for --stage {args.stage}")
    if args.stage == "preflight":
        stage_preflight(args)
    elif args.stage == "extract":
        stage_extract(args)
    elif args.stage == "eval-recipient":
        stage_eval_recipient(args)
    elif args.stage == "finalize":
        stage_finalize(args)


if __name__ == "__main__":
    main()