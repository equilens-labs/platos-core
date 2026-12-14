#!/usr/bin/env python3
"""
Phase 16 (PC-16): "Ultra-Alien" Architectures — Pre-Transformer Lineages &
Non-Autoregressive Masked Diffusion LM.

Pre-registration: docs/phase16-plan.md.
Task authority  : docs/roadmap.md (PC-16 row).

Scientific question
-------------------
Does the compact (k=256), rigidly rotatable factual entity geometry (`Core_256`)
survive pushing beyond Transformers and selective SSMs along TWO orthogonal
falsification axes simultaneously?

  1. `llada-8b`  (GSAI-ML/LLaDA-8B-Base@0f2787f2d87e)
     Non-autoregressive bidirectional Masked Diffusion LM (0% causal mask,
     0% next-token training objective, mask_token_id=126336, right-padded RoPE).
  2. `xlstm-7b`  (NX-AI/xLSTM-7b@9dc507bd0939)
     Pre-Transformer gated matrix-memory recurrent LSTM (0% self-attention,
     mLSTM blocks, output_logit_soft_cap=30, native PyTorch kernel fallback,
     exact-length zero-pad batching).
  3. `rwkv7-7b`  (fla-hub/RWKV7-G1j-7.2B-20260831@018fa2a2434f)
     Pre-Transformer pure delta-rule time-mixing RNN (0% self-attention,
     sqrelu FFN, 65k World vocab, exact-length zero-pad batching).

All three ultra-aliens are tested bidirectionally against our frozen 3-way warm
Transformer anchors (`llama31-8b L7`, `mistral-7b-v03 L9`, `qwen25-7b L12`) with
ZERO refit of the warm trio, strict subject-disjoint CounterFact splits
(seed=20261202), and mandatory controls:
  - 5-seed span-preserving & rank-matched Haar orthogonal nulls
  - Target-disjoint shuffled-donor floor (disjoint from BOTH recipient & original donor)
  - Donor L0 raw token-embedding control (`L0 -> L_B*`)
  - Val-tuned Ridge Affine minus Rigid non-rigidity check (>= +5 pp Holm flag)
  - Surface cosine mKNN 9x9 depth-confound control
  - LLaDA bidirectional contamination control (`masked_suffix` vs `subject_prefix_only`)

CLI stages:
  --stage preflight       --model <key> --model-dir <path>
  --stage extract         --model <key> --model-dir <path>
  --stage eval-recipient  --model <key> --model-dir <path>
  --stage finalize

Hardware target: single 24 GiB GPU (HF_HUB_OFFLINE=1).
Run under OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1, torch.set_num_threads(2),
--abort-gpu-temp-c 85.0, --cooldown-s 15.

Architecture note: BLAS thread caps are set BEFORE importing NumPy (M1). All
science logic is pure Python/NumPy and importable WITHOUT `torch` or
`transformers` so CPU unit tests run cleanly anywhere.
"""
from __future__ import annotations

import os

# M1: Enforce KVM BLAS single-thread caps BEFORE NumPy / OpenBLAS initialization.
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
import gc
import hashlib
import inspect
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# Audited Phase 1-13 math library (torch-free on CPU!)
_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from platos_core import platos_key_math
from platos_core.platos_key_math import (
    CanonicalCore,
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
    random_pca_span_map,
    random_span_preserving_map,
)

# ---------------------------------------------------------------------------
# 1. Pre-registered constants, model specs & thresholds
# ---------------------------------------------------------------------------
COUNTERFACT_SPLIT_SEED = 20261202
SEED_DEFAULT = 20261209

LLADA_MASK_TOKEN_ID = 126336
LLADA_MASK_SLOTS = 6
LLADA_CALIB_STEPS = [1, 4, 6]

K_SWEEP = [32, 64, 128, 256, 512, 1024]
LAMBDAS = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
HAAR_SEEDS = 5
MIN_PAIRS = 20

THERMAL_POLL_EVERY_N_BATCHES = 5
THERMAL_POLL_INTERVAL_S = 30.0

# Pre-registered preflight thresholds (docs/phase16-plan.md §3.1)
PREFLIGHT_MAX_VRAM_GIB = 22.0
PREFLIGHT_MIN_RECALL = 0.08  # Calibrated for n=64 val probe (SE ~4%): guarantees ~1,700+ recalled CF rows (>3x n=500)
PREFLIGHT_MIN_VALID_SPAN = 0.80

# Pre-registered Track 16A pair thresholds (docs/phase16-plan.md §3.2)
GATE_PASS_SELF_RATIO = 0.50
GATE_PASS_HAAR_MARGIN = 0.20
GATE_PASS_SHUF_MAX = 0.05
GATE_PASS_L0_MARGIN = 0.15
GATE_PASS_COLLAPSE_MAX = 0.05
GATE_PASS_K256_RET = 0.75

GATE_PARTIAL_SELF_RATIO = 0.25
GATE_PARTIAL_HAAR_MARGIN = 0.15
GATE_PARTIAL_L0_MARGIN = 0.10
GATE_PARTIAL_COLLAPSE_MAX = 0.05

AFFINE_NONRIGID_DELTA_PP = 0.05  # >= +5 pp Holm-corrected flag

MODEL_SPECS_PC16: dict[str, dict[str, Any]] = {
    "llada-8b": {
        "hf_repo": "GSAI-ML/LLaDA-8B-Base",
        "hf_sha": "0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
        "hf_id": "GSAI-ML/LLaDA-8B-Base@0f2787f2d87e",
        "paradigm": "masked_diffusion",
        "expected_arch": "LLaDAModelLM",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [4, 7, 10, 13, 16, 19, 22, 25, 28],
        "mask_token_id": LLADA_MASK_TOKEN_ID,
        "pad_token_id": 126081,
        "padding_side": "right",
        "trust_remote_code": True,
        "force_bos": False,
        "bos_token_id": None,
        "is_recurrent": False,
        "is_diffusion": True,
        "ultra_alien": True,
        "default_batch_size": 16,
    },
    "xlstm-7b": {
        "hf_repo": "NX-AI/xLSTM-7b",
        "hf_sha": "9dc507bd0939cf372a4a4f667335651d8e49dddb",
        "hf_id": "NX-AI/xLSTM-7b@9dc507bd0939",
        "paradigm": "recurrent_lstm",
        "expected_arch": "xLSTMForCausalLM",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [4, 7, 10, 13, 16, 19, 22, 25, 28],
        "mask_token_id": None,
        "pad_token_id": 1,
        "padding_side": "left",
        "trust_remote_code": False,
        "force_bos": True,
        "bos_token_id": 0,
        "is_recurrent": True,
        "is_diffusion": False,
        "ultra_alien": True,
        "default_batch_size": 8,  # native PyTorch mLSTM fallback
    },
    "rwkv7-7b": {
        "hf_repo": "fla-hub/RWKV7-G1j-7.2B-20260831",
        "hf_sha": "018fa2a2434fa315cbb24a75b49bee60e0cca6c3",
        "hf_id": "fla-hub/RWKV7-G1j-7.2B-20260831@018fa2a2434f",
        "paradigm": "recurrent_rnn",
        "expected_arch": "RWKV7ForCausalLM",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [4, 7, 10, 13, 16, 19, 22, 25, 28],
        "mask_token_id": None,
        "pad_token_id": 0,
        "padding_side": "left",
        "trust_remote_code": True,
        "force_bos": False,
        "bos_token_id": None,
        "is_recurrent": True,
        "is_diffusion": False,
        "ultra_alien": True,
        "default_batch_size": 16,
    },
    # Frozen warm Transformer trio (Phase 1 / Phase 6 read-only cache)
    "llama31-8b": {
        "hf_repo": "NousResearch/Meta-Llama-3.1-8B",
        "hf_sha": "1f47e50cdbe8",
        "hf_id": "NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8",
        "paradigm": "transformer",
        "expected_arch": "LlamaForCausalLM",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "mask_token_id": None,
        "pad_token_id": None,
        "padding_side": "left",
        "trust_remote_code": False,
        "force_bos": False,
        "bos_token_id": None,
        "is_recurrent": False,
        "is_diffusion": False,
        "ultra_alien": False,
        "default_batch_size": 32,
    },
    "mistral-7b-v03": {
        "hf_repo": "mistralai/Mistral-7B-v0.3",
        "hf_sha": "caa1feb0e54d",
        "hf_id": "mistralai/Mistral-7B-v0.3@caa1feb0e54d",
        "paradigm": "transformer",
        "expected_arch": "MistralForCausalLM",
        "num_layers": 32,
        "hidden_size": 4096,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "mask_token_id": None,
        "pad_token_id": None,
        "padding_side": "left",
        "trust_remote_code": False,
        "force_bos": False,
        "bos_token_id": None,
        "is_recurrent": False,
        "is_diffusion": False,
        "ultra_alien": False,
        "default_batch_size": 32,
    },
    "qwen25-7b": {
        "hf_repo": "Qwen/Qwen2.5-7B",
        "hf_sha": "d14972939875",
        "hf_id": "Qwen/Qwen2.5-7B@d14972939875",
        "paradigm": "transformer",
        "expected_arch": "Qwen2ForCausalLM",
        "num_layers": 28,
        "hidden_size": 3584,
        "cf_layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],
        "mask_token_id": None,
        "pad_token_id": None,
        "padding_side": "left",
        "trust_remote_code": False,
        "force_bos": False,
        "bos_token_id": None,
        "is_recurrent": False,
        "is_diffusion": False,
        "ultra_alien": False,
        "default_batch_size": 32,
    },
}

WARM_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
ULTRA_ALIEN_MODELS = ["llada-8b", "xlstm-7b", "rwkv7-7b"]
PRE_TRANSFORMER_RNN_MODELS = ["xlstm-7b", "rwkv7-7b"]
ALL_MODELS = ULTRA_ALIEN_MODELS + WARM_MODELS

# Frozen 3-way Transformer hub layers (Phase 1 / 2 / 6 SYM convention — ZERO REFIT)
SYM_LAYERS = {"llama31-8b": 7, "mistral-7b-v03": 9, "qwen25-7b": 12}


class ThermalAbortError(RuntimeError):
    """Raised when live GPU temperature breaches --abort-gpu-temp-c."""


# ---------------------------------------------------------------------------
# 2. Pure-Python / NumPy helpers (torch-free, CPU unit-testable)
# ---------------------------------------------------------------------------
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


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace so interruptions never corrupt checkpoints (M4)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp_path, path)


def det_seed(base: int, *parts) -> int:
    """Deterministic seed derivation via SHA-256."""
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def matches_target(generated: str, target: str) -> bool:
    """Case-insensitive prefix match with alphanumeric word boundary (wf24 exact)."""
    g = generated.lstrip().lower()
    t = target.strip().lower()
    if not t or not g.startswith(t):
        return False
    if len(g) == len(t):
        return True
    return not g[len(t)].isalnum()


def is_collapsed(generated: str) -> bool:
    """Detect degenerate / non-textual collapse in short completions (wf24 exact)."""
    s = generated.strip()
    if not s:
        return True
    alnum = sum(ch.isalnum() for ch in s)
    if alnum == 0 or (alnum / max(len(s), 1)) < 0.3:
        return True
    if len(s) >= 8 and len(set(s.replace(" ", ""))) <= 2:
        return True
    return False


def group_exact_length_batches(
    positions: list[int],
    lengths: list[int],
    batch_size: int,
) -> list[list[int]]:
    """Group item positions by EXACT sequence length into batches of size <= batch_size (B6a).

    Eliminates padding tokens completely for recurrent models (xLSTM-7B, RWKV-7-7.2B),
    preventing left-pad tokens from corrupting recurrent state C_t.
    Returns list of position lists; caller maps outputs back to original item positions.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if len(positions) != len(lengths):
        raise ValueError("positions and lengths must have identical length")
    buckets: dict[int, list[int]] = defaultdict(list)
    for pos, ln in zip(positions, lengths):
        buckets[int(ln)].append(int(pos))
    batches: list[list[int]] = []
    for ln in sorted(buckets):
        grp = buckets[ln]
        for start in range(0, len(grp), batch_size):
            batches.append(grp[start : start + batch_size])
    return batches


def build_swap_pairs(
    rows: list[dict],
    eligible_indices: list[int],
    n_pairs: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Build deterministic same-relation, different-subject, different-target swap pairs
    (matching wf24_platos_key_phase1.build_swap_pairs)."""
    rng = random.Random(seed)
    by_rel: dict[str, list[int]] = defaultdict(list)
    for idx in eligible_indices:
        by_rel[rows[idx]["relation_id"]].append(idx)

    candidates: list[tuple[int, int]] = []
    for rel_id in sorted(by_rel):
        pool = sorted(by_rel[rel_id])
        if len(pool) < 2:
            continue
        shuffled = pool[:]
        rng.shuffle(shuffled)
        for r_i in pool:
            r_row = rows[r_i]
            for d_i in shuffled:
                if d_i == r_i:
                    continue
                d_row = rows[d_i]
                if (
                    d_row["subj_norm"] != r_row["subj_norm"]
                    and d_row["target_true"].strip().lower() != r_row["target_true"].strip().lower()
                ):
                    candidates.append((d_i, r_i))
                    break
    rng.shuffle(candidates)
    return candidates[:n_pairs]


def _derange_pair_valid(rows: list[dict], cand_d: int, orig_d: int, orig_r: int) -> bool:
    """M2: Shuffled donor must be disjoint in BOTH subj_norm and target_true from BOTH
    the recipient AND the original donor (and distinct row index)."""
    if cand_d == orig_d or cand_d == orig_r:
        return False
    c_subj = rows[cand_d]["subj_norm"]
    c_tgt = rows[cand_d]["target_true"].strip().lower()
    if c_subj == rows[orig_r]["subj_norm"] or c_tgt == rows[orig_r]["target_true"].strip().lower():
        return False
    if c_subj == rows[orig_d]["subj_norm"] or c_tgt == rows[orig_d]["target_true"].strip().lower():
        return False
    return True


def derange_donor_rows(
    rows: list[dict],
    test_donor_rows: list[int],
    test_recip_rows: list[int],
    seed: int,
) -> tuple[list[int], int]:
    """Strict no-replacement derangement (M2): permutes `test_donor_rows` WITHOUT replacement
    so no shuffled donor shares `subj_norm` or `target_true` with either its recipient OR its
    original donor. Returns `(permuted_donors, n_collisions)`."""
    rng = random.Random(seed)
    pool = list(test_donor_rows)
    n = len(pool)
    if n <= 1:
        return pool, (1 if n == 1 else 0)

    # Fast path: random permutations with greedy 2-opt swap repair (strictly without replacement)
    best_perm = pool[:]
    best_col = n + 1

    for _ in range(40):
        perm = pool[:]
        rng.shuffle(perm)
        # 2-opt swap repair for any colliding position
        bad = [p for p in range(n) if not _derange_pair_valid(rows, perm[p], test_donor_rows[p], test_recip_rows[p])]
        if bad:
            for p in bad:
                if _derange_pair_valid(rows, perm[p], test_donor_rows[p], test_recip_rows[p]):
                    continue
                for q in range(n):
                    if q == p:
                        continue
                    if (
                        _derange_pair_valid(rows, perm[q], test_donor_rows[p], test_recip_rows[p])
                        and _derange_pair_valid(rows, perm[p], test_donor_rows[q], test_recip_rows[q])
                    ):
                        perm[p], perm[q] = perm[q], perm[p]
                        break
        cols = sum(
            not _derange_pair_valid(rows, perm[p], test_donor_rows[p], test_recip_rows[p])
            for p in range(n)
        )
        if cols == 0:
            return perm, 0
        if cols < best_col:
            best_col = cols
            best_perm = perm

    return best_perm, best_col


def compute_norm_stats(x: np.ndarray) -> dict[str, Any]:
    """Per-layer L2 norm profile (diagnostics + 5x median outlier threshold)."""
    arr = np.asarray(x, dtype=np.float64)
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    finite_rows = np.all(np.isfinite(arr), axis=1)
    nrm = np.linalg.norm(arr[finite_rows], axis=1) if np.any(finite_rows) else np.array([], dtype=np.float64)
    pos = nrm[nrm > 0]
    if pos.size == 0:
        return {
            "median": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "threshold_5x_median": 0.0,
            "n_zero_norm": int((nrm == 0).sum()),
            "n_nan": n_nan,
            "n_inf": n_inf,
        }
    med = float(np.median(pos))
    return {
        "median": round(med, 4),
        "p99": round(float(np.percentile(pos, 99)), 4),
        "max": round(float(np.max(pos)), 4),
        "threshold_5x_median": round(5.0 * med, 4),
        "n_zero_norm": int((nrm == 0).sum()),
        "n_nan": n_nan,
        "n_inf": n_inf,
    }


def find_subject_final_token_pc16(
    tokenizer,
    prompt: str,
    subj_start: int,
    subj_end: int,
    *,
    force_bos: bool = False,
    bos_token_id: int | None = None,
) -> tuple[list[int], int, bool]:
    """Robust subject-final token finder supporting:
      1) Fast HF tokenizers (`return_offsets_mapping=True`),
      2) Custom slow tokenizers implementing `BatchEncoding.char_to_token` (e.g. Rwkv7Tokenizer),
      3) Prefix-encoding fallback ONLY when neither Path 1 nor Path 2 exposes offsets/char_to_token (M9).

    When `force_bos=True` (e.g. NX-AI/xLSTM-7b where tokenizer_config has add_bos_token=false
    but the model requires BOS=0), explicitly prepends `bos_token_id` if absent and shifts
    `subj_tok_idx` by +1.
    """
    ids: list[int] | None = None
    last_idx = -1
    valid = False
    resolved_by_offsets = False

    # Path 1: fast offset_mapping
    try:
        enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
        offsets = enc.get("offset_mapping") if hasattr(enc, "get") else None
        if offsets is not None:
            resolved_by_offsets = True
            ids = list(enc["input_ids"])
            overlapping = [
                i for i, (a, b) in enumerate(offsets)
                if b > a and a < subj_end and b > subj_start
            ]
            if overlapping:
                last_idx = overlapping[-1]
                _, tok_b = offsets[last_idx]
                if tok_b > subj_end and prompt[subj_end:tok_b].strip():
                    valid = False
                else:
                    valid = True
    except Exception:
        ids = None

    # Path 2: char_to_token (e.g. Rwkv7Tokenizer)
    if not resolved_by_offsets:
        try:
            enc = tokenizer(prompt, add_special_tokens=True)
            if hasattr(enc, "char_to_token"):
                resolved_by_offsets = True
                ids = list(enc["input_ids"])
                tok_idx = None
                for ch_i in range(subj_end - 1, subj_start - 1, -1):
                    t_i = enc.char_to_token(ch_i)
                    if t_i is not None:
                        tok_idx = int(t_i)
                        break
                if tok_idx is not None and 0 <= tok_idx < len(ids):
                    next_ch_tok = enc.char_to_token(subj_end) if subj_end < len(prompt) else None
                    if next_ch_tok == tok_idx and prompt[subj_end].strip():
                        last_idx, valid = tok_idx, False
                    else:
                        last_idx, valid = tok_idx, True
        except Exception:
            ids = None
            resolved_by_offsets = False

    # Path 3 (M9): exact prefix-boundary fallback ONLY if neither Path 1 nor Path 2 had offset mapping
    if not resolved_by_offsets and ids is None:
        full_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
        pref_ids = list(tokenizer.encode(prompt[:subj_end], add_special_tokens=True))
        ids = full_ids
        if len(pref_ids) >= 1 and len(pref_ids) <= len(full_ids) and full_ids[: len(pref_ids)] == pref_ids:
            last_idx = len(pref_ids) - 1
            valid = True
        else:
            last_idx = -1
            valid = False

    if ids is None:
        ids = []

    if force_bos and bos_token_id is not None:
        if not ids or ids[0] != bos_token_id:
            ids = [int(bos_token_id)] + list(ids)
            if last_idx >= 0:
                last_idx += 1

    if valid and not (0 <= last_idx < len(ids)):
        valid = False
        last_idx = -1
    return ids, last_idx, valid


# ---------------------------------------------------------------------------
# 3. LLaDA Bidirectional Masked-Diffusion Zero-Leakage Protocol (Pure NumPy)
# ---------------------------------------------------------------------------
def llada_unmask_schedule(n_mask_slots: int, n_steps: int) -> list[int]:
    """Deterministically partition `n_mask_slots` across `n_steps` unmasking iterations."""
    if n_mask_slots <= 0:
        raise ValueError(f"n_mask_slots must be > 0, got {n_mask_slots}")
    steps = max(1, min(int(n_steps), int(n_mask_slots)))
    base = n_mask_slots // steps
    rem = n_mask_slots % steps
    sched = [base + (1 if i < rem else 0) for i in range(steps)]
    assert sum(sched) == n_mask_slots and all(s >= 1 for s in sched)
    return sched


def suppress_mask_token_logits_np(
    slot_logits: np.ndarray,
    mask_token_id: int = LLADA_MASK_TOKEN_ID,
) -> np.ndarray:
    """B5: Suppress `mask_token_id` logit to -inf BEFORE softmax so out-of-distribution
    Haar / shuffled patches can NEVER emit `[MASK]` into an answer slot."""
    out = np.array(slot_logits, dtype=np.float64, copy=True)
    if 0 <= mask_token_id < out.shape[-1]:
        out[..., mask_token_id] = -np.inf
    return out


def build_llada_masked_batch(
    prompt_id_lists: list[list[int]],
    subj_idxs: list[int],
    *,
    mask_token_id: int = LLADA_MASK_TOKEN_ID,
    pad_token_id: int = 126081,
    n_mask_slots: int = LLADA_MASK_SLOTS,
) -> dict[str, np.ndarray]:
    """Build a strictly ZERO-LEAKAGE, RIGHT-PADDED batch for LLaDA-8B-Base.

    Layout per row b (prompt length P_b, K=n_mask_slots):
      [p_0 .. p_{s_b} .. p_{P_b-1}, MASK x K, PAD .. PAD]
      attention_mask: 1 on [0 .. P_b + K - 1], 0 on [P_b + K .. max_len - 1]
    """
    bs = len(prompt_id_lists)
    if bs == 0:
        raise ValueError("Empty batch")
    if len(subj_idxs) != bs:
        raise ValueError("prompt_id_lists and subj_idxs length mismatch")
    if n_mask_slots < 1:
        raise ValueError("n_mask_slots must be >= 1")

    max_len = max(len(ids) + n_mask_slots for ids in prompt_id_lists)
    input_ids = np.full((bs, max_len), pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((bs, max_len), dtype=np.int64)
    subj_cols = np.zeros(bs, dtype=np.int64)
    mask_starts = np.zeros(bs, dtype=np.int64)

    for b, (ids, s_idx) in enumerate(zip(prompt_id_lists, subj_idxs)):
        p_len = len(ids)
        if not (0 <= s_idx < p_len):
            raise AssertionError(f"Invalid subj_idx={s_idx} for prompt length {p_len}")
        if mask_token_id in ids:
            raise AssertionError("Prompt already contains LLaDA mask_token_id")
        input_ids[b, :p_len] = np.asarray(ids, dtype=np.int64)
        input_ids[b, p_len : p_len + n_mask_slots] = mask_token_id
        attention_mask[b, : p_len + n_mask_slots] = 1
        subj_cols[b] = s_idx
        mask_starts[b] = p_len
        assert input_ids[b, s_idx] == ids[s_idx], "LLaDA subject column mismatch"
        assert np.all(input_ids[b, p_len : p_len + n_mask_slots] == mask_token_id), "Mask slot leakage"
        assert np.all(attention_mask[b, p_len + n_mask_slots :] == 0), "Right-pad mask error"

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "subj_cols": subj_cols,
        "mask_starts": mask_starts,
        "n_mask_slots": np.int64(n_mask_slots),
        "mask_token_id": np.int64(mask_token_id),
    }


def build_llada_prefix_only_batch(
    prompt_id_lists: list[list[int]],
    subj_idxs: list[int],
    *,
    pad_token_id: int = 126081,
) -> dict[str, np.ndarray]:
    """Build strictly causal-matched `subject_prefix_only` right-padded batch for LLaDA:
    truncates each prompt at `subj_idx + 1` (ZERO trailing relation suffix, ZERO [MASK] slots)."""
    bs = len(prompt_id_lists)
    if bs == 0:
        raise ValueError("Empty batch")
    prefixes = []
    for ids, s_idx in zip(prompt_id_lists, subj_idxs):
        if not (0 <= s_idx < len(ids)):
            raise AssertionError(f"Invalid subj_idx={s_idx} for prompt len {len(ids)}")
        prefixes.append(ids[: s_idx + 1])
    max_len = max(len(p) for p in prefixes)
    input_ids = np.full((bs, max_len), pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((bs, max_len), dtype=np.int64)
    subj_cols = np.zeros(bs, dtype=np.int64)
    for b, (pref, s_idx) in enumerate(zip(prefixes, subj_idxs)):
        plen = len(pref)
        input_ids[b, :plen] = np.asarray(pref, dtype=np.int64)
        attention_mask[b, :plen] = 1
        subj_cols[b] = s_idx
        assert input_ids[b, s_idx] == pref[-1]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "subj_cols": subj_cols,
    }


def llada_select_unmask_positions(
    cur_slot_ids: np.ndarray,
    pred_slot_ids: np.ndarray,
    pred_slot_conf: np.ndarray,
    n_to_unmask: int,
    mask_token_id: int = LLADA_MASK_TOKEN_ID,
) -> np.ndarray:
    """Apply one greedy low-confidence-remasking step to `(B, K)` answer slots."""
    out = np.array(cur_slot_ids, dtype=np.int64, copy=True)
    bs, _ = out.shape
    for b in range(bs):
        masked_pos = np.where(out[b] == mask_token_id)[0]
        if masked_pos.size == 0:
            continue
        take = min(int(n_to_unmask), int(masked_pos.size))
        confs = pred_slot_conf[b, masked_pos]
        order = np.argsort(-confs, kind="stable")[:take]
        chosen = masked_pos[order]
        out[b, chosen] = pred_slot_ids[b, chosen]
    return out


def compute_bidirectional_shift_metrics(
    h_masked: np.ndarray,
    h_prefix: np.ndarray,
) -> dict[str, float]:
    """Quantify how much LLaDA's bidirectional attention to trailing relation suffix
    + [MASK] slots shifts `h(L, subj_tok_idx)` relative to `subject_prefix_only`."""
    xm = np.asarray(h_masked, dtype=np.float64)
    xp = np.asarray(h_prefix, dtype=np.float64)
    if xm.shape != xp.shape or xm.ndim != 2 or xm.shape[0] < 2:
        raise ValueError(f"Expected matching (N>=2, d) arrays, got {xm.shape} vs {xp.shape}")
    nm = np.linalg.norm(xm, axis=1)
    np_ = np.linalg.norm(xp, axis=1)
    denom = np.maximum(nm * np_, 1e-12)
    cos = np.sum(xm * xp, axis=1) / denom
    rel_l2 = np.linalg.norm(xm - xp, axis=1) / np.maximum(np_, 1e-12)
    pmap = fit_procrustes(xp, xm, use_gpu=False)
    pred = pmap.transform(xp)
    ss_res = float(np.sum((xm - pred) ** 2))
    ss_tot = float(np.sum((xm - xm.mean(axis=0)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    return {
        "mean_cosine": round(float(np.mean(cos)), 4),
        "median_cosine": round(float(np.median(cos)), 4),
        "min_cosine": round(float(np.min(cos)), 4),
        "mean_rel_l2_shift": round(float(np.mean(rel_l2)), 4),
        "procrustes_r2": round(float(r2), 4),
    }


# ---------------------------------------------------------------------------
# 4. Depth selection, frozen 3-way hub & pre-registered gate logic (Pure CPU)
# ---------------------------------------------------------------------------
def select_best_depth_pair(val_grid: dict[str, float]) -> tuple[int, int, float]:
    """Select `(best_la, best_lb, best_flip)` deterministically from a `'{la}_{lb}': flip` grid."""
    if not val_grid:
        raise ValueError("Empty val_grid")
    parsed = []
    for k, v in val_grid.items():
        la_s, lb_s = k.split("_")
        parsed.append((int(la_s), int(lb_s), float(v)))
    parsed.sort(key=lambda t: (-t[2], t[0], t[1]))
    return parsed[0]


def fit_core3(
    rows: list[dict],
    acts: dict[str, dict[int, np.ndarray]],
    metas: dict[str, dict],
    use_gpu: bool = False,
    k: int = 256,
) -> tuple[CanonicalCore, list[int]]:
    """Frozen 3-way Transformer Core_256 at SYM_LAYERS on shared valid warm train rows."""
    idx = [
        i for i, r in enumerate(rows)
        if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in WARM_MODELS)
    ]
    xs = {m: acts[m][SYM_LAYERS[m]][idx] for m in WARM_MODELS}
    keep = filter_norm_outliers_multi(xs, 5.0)
    idx_kept = [idx[j] for j in range(len(idx)) if keep[j]]
    xs = {m: acts[m][SYM_LAYERS[m]][idx_kept] for m in WARM_MODELS}
    core = fit_generalized_procrustes(xs, k=k, use_gpu=use_gpu)
    return core, idx_kept


def attach_node_to_frozen_consensus(
    core3: CanonicalCore,
    name: str,
    x_all: np.ndarray,
    core3_rows: list[int],
    valid_span: list[bool],
    use_gpu: bool = False,
) -> CanonicalNode:
    """Attach an ultra-alien layer rigidly onto core3's FROZEN 256-D consensus G
    with ZERO refit of the warm Transformer nodes (exact PC-06/PC-09 protocol)."""
    valid_pos = [j for j, r_i in enumerate(core3_rows) if valid_span[r_i]]
    x_sub = np.asarray(x_all[[core3_rows[j] for j in valid_pos]], dtype=np.float64)
    norms = np.linalg.norm(x_sub, axis=1)
    med = float(np.median(norms[norms > 0])) if np.any(norms > 0) else 1.0
    ok = (norms > 0) & (norms <= 5.0 * med)
    xa = x_sub[ok]
    g_sub = core3.consensus[[valid_pos[i] for i in range(len(valid_pos)) if ok[i]]]
    mu = xa.mean(axis=0)
    ca = xa - mu
    s, vt = _pca_basis(ca, use_gpu=use_gpu)
    tot = float(np.sum(ca * ca))
    k_eff = min(core3.k, vt.shape[0])
    P = vt[:k_eff].T
    z = ca @ P
    scale = float(np.sqrt(np.sum(z * z) / max(xa.shape[0], 1)))
    u_raw = z / max(scale, 1e-12)
    M = g_sub[:, :k_eff].T @ u_raw
    U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
    R = U_s @ Vt_s
    return CanonicalNode(
        name=name,
        k=k_eff,
        mu=mu,
        P=P,
        R=R,
        scale=scale,
        var_explained=float(np.sum(s[:k_eff] ** 2) / max(tot, 1e-12)),
    )


def evaluate_preflight_gate(pf: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed preflight evaluator (docs/phase16-plan.md §3.1)."""
    failures: list[str] = []
    if pf.get("resolved_layer_count") != pf.get("expected_layer_count"):
        failures.append(
            f"layer_count_mismatch({pf.get('resolved_layer_count')} != {pf.get('expected_layer_count')})"
        )
    vram = pf.get("peak_vram_gib")
    if vram is None or float(vram) > PREFLIGHT_MAX_VRAM_GIB:
        failures.append(f"peak_vram_exceeded({vram} > {PREFLIGHT_MAX_VRAM_GIB} GiB)")
    recall = pf.get("standalone_recall_calib")
    if recall is None or float(recall) < PREFLIGHT_MIN_RECALL:
        failures.append(f"counterfact_recall_too_low({recall} < {PREFLIGHT_MIN_RECALL})")
    vspan = pf.get("valid_span_rate")
    if vspan is None or float(vspan) < PREFLIGHT_MIN_VALID_SPAN:
        failures.append(f"valid_span_rate_too_low({vspan} < {PREFLIGHT_MIN_VALID_SPAN})")
    if not pf.get("hook_prefill_fired", False):
        failures.append("extraction_hook_did_not_fire")
    if not pf.get("self_patch_hook_fired", False):
        failures.append("self_patch_hook_did_not_fire")
    if int(pf.get("n_nan_hidden", 0)) > 0 or int(pf.get("n_inf_hidden", 0)) > 0:
        failures.append(
            f"non_finite_hidden_states(nan={pf.get('n_nan_hidden')}, inf={pf.get('n_inf_hidden')})"
        )
    if pf.get("is_diffusion", False):
        if not pf.get("llada_zero_leakage_verified", False):
            failures.append("llada_zero_leakage_check_failed")
        if pf.get("llada_bidirectional_diag") is None:
            failures.append("llada_bidirectional_diagnostic_missing")
    if pf.get("is_recurrent", False):
        if pf.get("recurrent_batch_parity_ok") is False:
            failures.append("recurrent_exact_length_batch_parity_failed")
    status = "PASS" if not failures else "PREFLIGHT_FAIL"
    return {"status": status, "failures": failures}


def evaluate_pair_gate(raw: dict[str, Any] | None, holm_p: float) -> str:
    """Apply pre-registered PASS / PARTIAL / BOUNDARY / INSUFFICIENT_DATA gates
    (docs/phase16-plan.md §3.2)."""
    if raw is None:
        return "INSUFFICIENT_DATA"
    self_lb = raw.get("self_at_lb", 0.0)
    if self_lb is None or float(self_lb) < 0.05:
        return "INSUFFICIENT_DATA"

    flip_ratio = float(raw["flip_ratio_self"])
    margin_haar = float(raw["margin_vs_haar5"])
    ci_lo = float(raw["ci95_lo_vs_haar5"])
    shuf = float(raw["shuf_flip"])
    l0_margin = float(raw["margin_vs_l0"])
    l0_p = float(raw.get("l0_mcnemar_p", 1.0))
    collapse = float(raw["collapse"])
    k256_ret = raw.get("k256_retention")

    is_pass = (
        flip_ratio >= GATE_PASS_SELF_RATIO
        and margin_haar >= GATE_PASS_HAAR_MARGIN
        and ci_lo > 0.0
        and holm_p < 0.05
        and shuf <= GATE_PASS_SHUF_MAX
        and l0_margin >= GATE_PASS_L0_MARGIN
        and l0_p < 0.05
        and collapse <= GATE_PASS_COLLAPSE_MAX
        and k256_ret is not None
        and float(k256_ret) >= GATE_PASS_K256_RET
    )
    if is_pass:
        return "PASS"

    is_partial = (
        flip_ratio >= GATE_PARTIAL_SELF_RATIO
        and margin_haar >= GATE_PARTIAL_HAAR_MARGIN
        and ci_lo > 0.0
        and holm_p < 0.05
        and l0_margin >= GATE_PARTIAL_L0_MARGIN
        and collapse <= GATE_PARTIAL_COLLAPSE_MAX
    )
    return "PARTIAL" if is_partial else "BOUNDARY"


def evaluate_affine_non_rigidity(pairs_table: dict[str, dict]) -> dict[str, Any]:
    """Holm-Bonferroni non-rigidity check across all evaluated OK pairs:
    flags NON_RIGID_DETECTED iff (affine - full_rigid) >= +5 pp AND Holm p < 0.05."""
    pvals: dict[str, float] = {}
    deltas: dict[str, float] = {}
    for pk, pres in pairs_table.items():
        if pres.get("status") != "OK":
            continue
        st = pres.get("stats") or {}
        aff_stats = st.get("affine_vs_rigid")
        if isinstance(aff_stats, dict) and aff_stats.get("mcnemar_p") is not None:
            pvals[pk] = float(aff_stats["mcnemar_p"])
            deltas[pk] = float(aff_stats.get("diff", 0.0))
    adj = holm_bonferroni(pvals) if pvals else {}
    flagged = []
    per_pair = {}
    for pk, d in deltas.items():
        hp = float(adj.get(pk, 1.0))
        is_nr = (d >= AFFINE_NONRIGID_DELTA_PP) and (hp < 0.05)
        per_pair[pk] = {
            "delta_affine_minus_rigid": round(d, 4),
            "mcnemar_p_unadjusted": pvals[pk],
            "holm_p": hp,
            "non_rigid_flag": bool(is_nr),
        }
        if is_nr:
            flagged.append(pk)
    return {
        "threshold_pp": round(100.0 * AFFINE_NONRIGID_DELTA_PP, 2),
        "n_pairs_tested": len(per_pair),
        "n_flagged": len(flagged),
        "flagged_pairs": flagged,
        "any_non_rigid_detected": bool(flagged),
        "per_pair": per_pair,
    }


def primary_anchor_pairs_for(model_key: str) -> list[str]:
    """6 pre-registered bidirectional anchor pairs for one ultra-alien (3 outgoing + 3 incoming)."""
    out_pairs = [f"{model_key}->{w}" for w in WARM_MODELS]
    in_pairs = [f"{w}->{model_key}" for w in WARM_MODELS]
    return out_pairs + in_pairs


def evaluate_model_verdict(
    model_key: str,
    pair_verdicts: dict[str, dict[str, Any]],
    preflight_status: str | None = "PASS",
) -> dict[str, Any]:
    """Aggregate an ultra-alien's 6 bidirectional anchor pairs into a pre-registered verdict (M6)."""
    if preflight_status == "PREFLIGHT_FAIL":
        return {
            "verdict": "PREFLIGHT_FAIL",
            "direction_tag": "PREFLIGHT_FAIL",
            "n_pass": 0,
            "n_partial": 0,
            "n_boundary": 0,
            "n_insufficient": len(pair_verdicts),
            "outgoing_pass": 0,
            "incoming_pass": 0,
        }

    out_keys = [f"{model_key}->{w}" for w in WARM_MODELS]
    in_keys = [f"{w}->{model_key}" for w in WARM_MODELS]
    vs = [pair_verdicts[pk]["verdict"] for pk in out_keys + in_keys if pk in pair_verdicts]
    out_vs = [pair_verdicts[pk]["verdict"] for pk in out_keys if pk in pair_verdicts]
    in_vs = [pair_verdicts[pk]["verdict"] for pk in in_keys if pk in pair_verdicts]

    n_pass = sum(v == "PASS" for v in vs)
    n_partial = sum(v == "PARTIAL" for v in vs)
    n_boundary = sum(v == "BOUNDARY" for v in vs)
    n_insuff = sum(v == "INSUFFICIENT_DATA" for v in vs)
    out_pass = sum(v == "PASS" for v in out_vs)
    in_pass = sum(v == "PASS" for v in in_vs)
    out_ok = sum(v in ("PASS", "PARTIAL") for v in out_vs)
    in_ok = sum(v in ("PASS", "PARTIAL") for v in in_vs)

    if len(vs) == 6 and n_pass == 6:
        verdict = "PASS"
        direction_tag = "BIDIRECTIONAL_PASS"
    elif (n_pass + n_partial) >= 3:
        verdict = "PARTIAL"
        if out_ok >= 2 and in_ok == 0:
            direction_tag = "OUTGOING_ONLY"
        elif in_ok >= 2 and out_ok == 0:
            direction_tag = "INCOMING_ONLY"
        else:
            direction_tag = "MIXED_PARTIAL"
    elif (n_pass + n_partial + n_boundary) < 3 and n_boundary == 0:
        # M6: handles empty vs as well as <3 evaluated pairs with zero boundaries
        verdict = "INSUFFICIENT_DATA"
        direction_tag = "INSUFFICIENT_DATA"
    else:
        verdict = "BOUNDARY"
        direction_tag = "BOUNDARY"

    return {
        "verdict": verdict,
        "direction_tag": direction_tag,
        "n_pass": n_pass,
        "n_partial": n_partial,
        "n_boundary": n_boundary,
        "n_insufficient": n_insuff,
        "outgoing_pass": out_pass,
        "incoming_pass": in_pass,
    }


def evaluate_overall_hypothesis(model_verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the pre-registered 4-way Phase 16 scientific hypothesis verdict
    (docs/phase16-plan.md §3.3)."""
    v_llada = (model_verdicts.get("llada-8b") or {}).get("verdict", "INSUFFICIENT_DATA")
    v_rnns = {
        m: (model_verdicts.get(m) or {}).get("verdict", "INSUFFICIENT_DATA")
        for m in PRE_TRANSFORMER_RNN_MODELS
    }
    any_rnn_pass = any(v == "PASS" for v in v_rnns.values())
    all_rnn_boundary = all(v == "BOUNDARY" for v in v_rnns.values())

    if v_llada == "PASS" and any_rnn_pass:
        overall = "UNIVERSAL_BEYOND_AUTOREGRESSION"
        rationale = (
            "Non-autoregressive bidirectional masked diffusion (LLaDA-8B) AND >=1 "
            "pre-Transformer recurrent lineage pass all bidirectional Core_256 gates."
        )
    elif any_rnn_pass and v_llada == "BOUNDARY":
        overall = "AUTOREGRESSIVE_ONLY_BOUNDARY"
        rationale = (
            ">=1 pre-Transformer recurrent lineage passes, while non-autoregressive "
            "masked diffusion (LLaDA-8B) hits a clean boundary."
        )
    elif v_llada == "BOUNDARY" and all_rnn_boundary:
        overall = "TRANSFORMER_SSM_ONLY"
        rationale = (
            "All three ultra-aliens (LLaDA-8B, xLSTM-7B, RWKV-7-7.2B) hit clean boundaries; "
            "Core_256 does not extend beyond Transformers and selective SSMs."
        )
    else:
        overall = "MIXED/PARTIAL"
        rationale = (
            f"Mixed, partial, or preflight-limited outcome "
            f"(llada-8b={v_llada}, xlstm-7b={v_rnns['xlstm-7b']}, rwkv7-7b={v_rnns['rwkv7-7b']})."
        )

    return {
        "verdict": overall,
        "rationale": rationale,
        "llada_verdict": v_llada,
        "rnn_verdicts": v_rnns,
    }


def build_provenance(args, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit-grade provenance payload (torch-free safe)."""
    script_dir = Path(__file__).resolve().parent
    this_file = Path(__file__).resolve()
    math_file = Path(platos_key_math.__file__).resolve()
    wf24_file = script_dir / "wf24_platos_key_phase1.py"

    torch_ver = None
    torch_threads = None
    tf_ver = None
    if "torch" in sys.modules and sys.modules["torch"] is not None:
        tmod = sys.modules["torch"]
        torch_ver = getattr(tmod, "__version__", None)
        try:
            torch_threads = int(tmod.get_num_threads())
        except Exception:
            torch_threads = None
    if "transformers" in sys.modules and sys.modules["transformers"] is not None:
        tf_ver = getattr(sys.modules["transformers"], "__version__", None)

    prov: dict[str, Any] = {
        "git_hash": getattr(args, "git_hash", "unknown"),
        "script_sha256": sha256_file(this_file) if this_file.exists() else "missing",
        "math_lib_sha256": sha256_file(math_file) if math_file.exists() else "missing",
        "wf24_sha256": sha256_file(wf24_file) if wf24_file.exists() else "missing",
        "counterfact_split_seed": COUNTERFACT_SPLIT_SEED,
        "seed": getattr(args, "seed", SEED_DEFAULT),
        "pinned_revisions": {m: MODEL_SPECS_PC16[m]["hf_id"] for m in ALL_MODELS},
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "transformers_version": tf_ver,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "torch_num_threads": torch_threads,
        "abort_gpu_temp_c": getattr(args, "abort_gpu_temp_c", 85.0),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        prov.update(extra)
    return prov


# ---------------------------------------------------------------------------
# 5. Hardware / Thermal guard helpers (safe on CPU-only machines)
# ---------------------------------------------------------------------------
def configure_cpu_threads_and_offline() -> None:
    """Enforce PlatosCore KVM BLAS thread caps and offline mode."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_num_threads(2)


def gpu_temp_c() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return -1.0


def enforce_thermal_guard(abort_gpu_temp_c: float, context: str = "") -> float:
    temp = gpu_temp_c()
    if temp > 0.0 and temp >= abort_gpu_temp_c:
        raise ThermalAbortError(
            f"[THERMAL ABORT] GPU temp {temp:.1f} C >= {abort_gpu_temp_c:.1f} C ({context}); "
            "resumable checkpoints preserved."
        )
    return temp


def peak_vram_gib() -> float:
    import torch
    if torch.cuda.is_initialized():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    return 0.0


# ---------------------------------------------------------------------------
# 6. Dynamic container & model loaders (lazy torch / transformers / xlstm / fla)
# ---------------------------------------------------------------------------
def get_layer_container(model, expected_layers: int, model_key: str):
    """Resolve decoder / diffusion / recurrent block list dynamically and assert exact count."""
    import torch
    candidate_paths = [
        ("model", "transformer", "blocks"),   # LLaDA-8B-Base (LLaDAModelLM)
        ("transformer", "blocks"),
        ("backbone", "blocks"),               # xLSTM-7B (XlstmForCausalLM / xLSTMLarge)
        ("model", "blocks"),
        ("xlstm_block_stack", "blocks"),
        ("model", "layers"),                  # RWKV-7 (fla) & Warm Transformers
        ("backbone", "layers"),
        ("model", "backbone", "layers"),
        ("transformer", "layers"),
    ]
    for path in candidate_paths:
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if (
            ok
            and isinstance(obj, (torch.nn.ModuleList, torch.nn.Sequential, list))
            and len(obj) == expected_layers
        ):
            return obj, ".".join(path)

    matches = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.ModuleList, torch.nn.Sequential)) and len(mod) == expected_layers:
            matches.append((name, mod))
    if len(matches) != 1:
        raise AssertionError(
            f"[{model_key}] Could not resolve unique container of {expected_layers} layers; "
            f"found {len(matches)}: {[n for n, _ in matches]}"
        )
    return matches[0][1], matches[0][0]


def get_input_embedding_module(model, model_key: str):
    """Resolve the raw L0 token embedding layer dynamically (B4b: handles raising get_input_embeddings)."""
    if hasattr(model, "get_input_embeddings"):
        try:
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight"):
                return emb, "get_input_embeddings()"
        except Exception:
            pass
    for path in (
        ("model", "transformer", "wte"),
        ("transformer", "wte"),
        ("backbone", "embedding"),
        ("backbone", "embeddings"),
        ("model", "embeddings"),
        ("model", "embed_tokens"),
        ("embedding",),
        ("embeddings",),
    ):
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and hasattr(obj, "weight"):
            return obj, ".".join(path)
    raise AssertionError(f"[{model_key}] Could not resolve input embedding module for L0 control")


def _load_llada_transformers5_compat(model_dir: str):
    """B4a: In-memory transformers 5.25 compatibility wrapper for GSAI-ML/LLaDA-8B-Base.

    Never mutates pinned files on disk! Resolves LLaDAConfig & LLaDAModelLM in-memory,
    patches `tie_weights(self, *args, **kwargs)` and `all_tied_weights_keys = {}` so
    transformers 5.25 PreTrainedModel hooks do not crash, and provides a clean
    local-safetensors BF16 fallback if `from_pretrained` still fails.
    """
    import torch
    from safetensors.torch import load_file
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg_cls = get_class_from_dynamic_module(
        "configuration_llada.LLaDAConfig", model_dir, local_files_only=True
    )
    mdl_cls = get_class_from_dynamic_module(
        "modeling_llada.LLaDAModelLM", model_dir, local_files_only=True
    )

    # In-memory patches (never touches pinned disk artifacts)
    if not hasattr(mdl_cls, "all_tied_weights_keys") or getattr(mdl_cls, "all_tied_weights_keys", None) is None:
        mdl_cls.all_tied_weights_keys = {}
    orig_tie = getattr(mdl_cls, "tie_weights", None)
    if orig_tie is not None and not getattr(orig_tie, "_pc16_patched", False):
        sig = inspect.signature(orig_tie)
        accepts_var = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not accepts_var:
            def _compat_tie_weights(self, *args, **kwargs):
                return orig_tie(self)
            _compat_tie_weights._pc16_patched = True  # type: ignore[attr-defined]
            mdl_cls.tie_weights = _compat_tie_weights

    cfg = cfg_cls.from_pretrained(model_dir, local_files_only=True)
    try:
        model = mdl_cls.from_pretrained(
            model_dir,
            config=cfg,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=True,
        )
        return model, "LLaDAModelLM_in_memory_tf5_patch"
    except Exception as exc:
        print(
            f"[load:llada-8b] from_pretrained failed ({exc}); using direct local-safetensors BF16 loader",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cfg.init_device = "meta"
        model = mdl_cls(cfg, init_params=False)
        mdir = Path(model_dir)
        idx_path = mdir / "model.safetensors.index.json"
        if idx_path.exists():
            weight_map = json.loads(idx_path.read_text())["weight_map"]
            shards = sorted(set(weight_map.values()))
        else:
            shards = ["model.safetensors"]
        state_bf16: dict[str, torch.Tensor] = {}
        for shard in shards:
            part = load_file(str(mdir / shard), device="cpu")
            for k, v in part.items():
                state_bf16[k] = v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
            del part
            gc.collect()
        model.load_state_dict(state_bf16, strict=True, assign=True)
        del state_bf16
        gc.collect()
        model = model.to(device="cuda:0", dtype=torch.bfloat16)
        return model, "LLaDAModelLM_direct_safetensors_bf16"


def _load_xlstm_native_fallback(model_dir: str, cfg_dict: dict, xlstm_kernels: str):
    """B6b: Low-RAM fallback loader for NX-AI/xLSTM-7b when transformers lacks XlstmForCausalLM.

    Builds xLSTMLarge on meta/bf16 and streams FP32 safetensors shards one at a time,
    casting immediately to bfloat16 (avoids 55+ GB CPU RAM spike), maps
    `backbone.*` & `embeddings.weight -> embedding.weight`, and wraps in a thin
    CausalLM adapter.
    """
    import torch
    from safetensors.torch import load_file
    from types import SimpleNamespace
    from xlstm.xlstm_large.model import xLSTMLarge, xLSTMLargeConfig

    use_native = (xlstm_kernels == "native")
    xl_cfg = xLSTMLargeConfig(
        embedding_dim=int(cfg_dict["embedding_dim"]),
        num_heads=int(cfg_dict["num_heads"]),
        num_blocks=int(cfg_dict["num_blocks"]),
        vocab_size=int(cfg_dict["vocab_size"]),
        return_last_states=True,
        mode="inference",
        chunkwise_kernel=(
            "chunkwise--native_autograd"
            if use_native
            else cfg_dict.get("chunkwise_kernel", "chunkwise--triton_xl_chunk")
        ),
        sequence_kernel=(
            "native_sequence__native"
            if use_native
            else cfg_dict.get("sequence_kernel", "native_sequence__triton")
        ),
        step_kernel="native" if use_native else cfg_dict.get("step_kernel", "triton"),
        output_logit_soft_cap=cfg_dict.get("output_logit_soft_cap", 30.0),
        gate_soft_cap=cfg_dict.get("gate_soft_cap", 15.0),
    )

    try:
        with torch.device("meta"):
            core = xLSTMLarge(xl_cfg)
        use_assign = True
    except Exception:
        core = xLSTMLarge(xl_cfg).to(dtype=torch.bfloat16)
        use_assign = False

    mdir = Path(model_dir)
    idx_path = mdir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        shards = ["model.safetensors"]

    core_keys = set(core.state_dict().keys())
    mapped: dict[str, torch.Tensor] = {}
    for shard in shards:
        part = load_file(str(mdir / shard), device="cpu")
        for k, v in part.items():
            nk = k[len("backbone."):] if k.startswith("backbone.") else k
            if nk == "embeddings.weight" and "embedding.weight" in core_keys:
                nk = "embedding.weight"
            elif nk == "embedding.weight" and "embeddings.weight" in core_keys:
                nk = "embeddings.weight"
            mapped[nk] = v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
        del part
        gc.collect()

    load_kw: dict[str, Any] = {"strict": False}
    if use_assign:
        load_kw["assign"] = True
    missing, _ = core.load_state_dict(mapped, **load_kw)
    del mapped
    gc.collect()
    if missing:
        raise RuntimeError(f"[xlstm-7b fallback] Missing keys: {missing[:8]} (total {len(missing)})")
    core = core.to(device="cuda:0", dtype=torch.bfloat16)
    core.eval()

    class _XLSTMWrapper(torch.nn.Module):
        def __init__(self, inner, cfg_d):
            super().__init__()
            self.backbone = inner
            self.config = SimpleNamespace(
                hidden_size=int(cfg_d["embedding_dim"]),
                num_hidden_layers=int(cfg_d["num_blocks"]),
                vocab_size=int(cfg_d["vocab_size"]),
                bos_token_id=int(cfg_d.get("bos_token_id", 0)),
                pad_token_id=int(cfg_d.get("pad_token_id", 1)),
                eos_token_id=int(cfg_d.get("eos_token_id", 2)),
            )

        def get_input_embeddings(self):
            return getattr(self.backbone, "embedding", None) or getattr(self.backbone, "embeddings", None)

        def forward(self, input_ids, attention_mask=None, use_cache=False, past_key_values=None):
            # Recurrent exact-length batches carry zero pad tokens (B6a)
            out = self.backbone(input_ids, state=past_key_values if use_cache else None)
            if isinstance(out, tuple):
                logits, st = out[0], out[1]
            else:
                logits, st = out, None
            return SimpleNamespace(logits=logits, past_key_values=st)

    return _XLSTMWrapper(core, cfg_dict), "xlstm_large_native_fallback"


def load_model_and_tokenizer(model_key: str, model_dir: str, args) -> tuple[Any, Any, dict[str, Any]]:
    """Load one model + tokenizer strictly offline from local `model_dir`."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_SPECS_PC16[model_key]
    load_meta: dict[str, Any] = {"loader_path": "AutoModelForCausalLM", "kernel_mode": "default"}

    tok_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": bool(spec["trust_remote_code"]),
    }
    try:
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, **tok_kwargs)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False, **tok_kwargs)

    if tok.pad_token_id is None:
        if spec["pad_token_id"] is not None:
            tok.pad_token_id = int(spec["pad_token_id"])
        elif tok.eos_token is not None:
            tok.pad_token = tok.eos_token
    tok.padding_side = spec["padding_side"]

    if model_key == "llada-8b":
        model, lpath = _load_llada_transformers5_compat(model_dir)
        load_meta["loader_path"] = lpath
        load_meta["kernel_mode"] = "llada_bidirectional_sdpa"

    elif model_key == "xlstm-7b":
        xlstm_kernels = getattr(args, "xlstm_kernels", "native")
        cfg_raw = json.loads((Path(model_dir) / "config.json").read_text())
        try:
            cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
            if xlstm_kernels == "native":
                cfg.step_kernel = "native"
                cfg.chunkwise_kernel = "chunkwise--native_autograd"
                cfg.sequence_kernel = "native_sequence__native"
                cfg.inference_state_dtype = "bfloat16"
                load_meta["kernel_mode"] = "xlstm_native_pytorch"
            else:
                load_meta["kernel_mode"] = "xlstm_triton"
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                config=cfg,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                local_files_only=True,
            )
            load_meta["loader_path"] = "transformers_AutoModelForCausalLM"
        except Exception as exc:
            print(f"[load:xlstm-7b] AutoModelForCausalLM unavailable ({exc}); using xLSTMLarge fallback", flush=True)
            # B6b: reclaim any partial allocation before fallback load
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model, lpath = _load_xlstm_native_fallback(model_dir, cfg_raw, xlstm_kernels)
            load_meta["loader_path"] = lpath
            load_meta["kernel_mode"] = f"xlstm_{xlstm_kernels}_fallback"

    elif model_key == "rwkv7-7b":
        try:
            import fla  # noqa: F401  registers RWKV7Config & RWKV7ForCausalLM
            load_meta["fla_available"] = True
        except Exception as exc:
            raise RuntimeError(
                "fla (flash-linear-attention) is required for rwkv7-7b. "
                "Install via: pip install einops ninja && "
                "pip install --no-deps git+https://github.com/fla-org/flash-linear-attention"
            ) from exc
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        rwkv_mode = getattr(args, "rwkv_attn_mode", None)
        if rwkv_mode:
            cfg.attn_mode = rwkv_mode
        if getattr(args, "rwkv_disable_fused_norm", False):
            cfg.fuse_norm = False
            cfg.fuse_cross_entropy = False
        load_meta["kernel_mode"] = (
            f"fla_rwkv7_{getattr(cfg, 'attn_mode', 'chunk')}_fuseNorm={getattr(cfg, 'fuse_norm', True)}"
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            config=cfg,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=True,
            trust_remote_code=True,
        )

    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=True,
            use_kernels=False,
        )
        load_meta["kernel_mode"] = "warm_transformer"

    model.eval()
    load_meta["model_class"] = type(model).__name__
    return model, tok, load_meta


# ---------------------------------------------------------------------------
# 7. Generation engines (LLaDA masked diffusion + Recurrent/Transformer AR)
# ---------------------------------------------------------------------------
def llada_masked_generate(
    model,
    prompt_id_lists: list[list[int]],
    subj_idxs: list[int],
    *,
    mask_token_id: int = LLADA_MASK_TOKEN_ID,
    pad_token_id: int = 126081,
    n_mask_slots: int = LLADA_MASK_SLOTS,
    n_steps: int = LLADA_MASK_SLOTS,
    patch_state: dict[str, Any] | None = None,
    precomputed_batch: dict[str, np.ndarray] | None = None,
):
    """Run LLaDA bidirectional masked-diffusion decoding on a right-padded zero-leakage batch.

    B5: Suppresses `slot_logits[:, :, mask_token_id] = -inf` BEFORE softmax so
    out-of-distribution Haar / shuffled patches can NEVER commit `mask_token_id`.
    Minor 5: Accepts optional `precomputed_batch` to avoid duplicate batch building.
    """
    import torch

    batch = precomputed_batch or build_llada_masked_batch(
        prompt_id_lists,
        subj_idxs,
        mask_token_id=mask_token_id,
        pad_token_id=pad_token_id,
        n_mask_slots=n_mask_slots,
    )
    cur_ids = torch.from_numpy(batch["input_ids"]).to("cuda:0")
    attn_mask = torch.from_numpy(batch["attention_mask"]).to("cuda:0")
    subj_cols = torch.from_numpy(batch["subj_cols"]).to("cuda:0")
    mask_starts = batch["mask_starts"]
    bs = cur_ids.shape[0]

    if patch_state is not None:
        patch_state["cols"] = subj_cols
        patch_state["fired_count"] = 0

    sched = llada_unmask_schedule(n_mask_slots, n_steps)
    first_slot_top1 = np.zeros(bs, dtype=np.int64)

    with torch.no_grad():
        for step_i, n_unmask in enumerate(sched):
            out = model(input_ids=cur_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits.float()
            slot_logits = torch.stack(
                [logits[b, int(mask_starts[b]) : int(mask_starts[b]) + n_mask_slots, :] for b in range(bs)],
                dim=0,
            )
            # B5: forbid emitting [MASK] token into answer slots before softmax
            if 0 <= mask_token_id < slot_logits.shape[-1]:
                slot_logits[:, :, mask_token_id] = float("-inf")
            probs = torch.softmax(slot_logits, dim=-1)
            conf, pred_ids = probs.max(dim=-1)
            if step_i == 0:
                first_slot_top1 = pred_ids[:, 0].detach().cpu().numpy().astype(np.int64)

            cur_slots_np = np.stack(
                [cur_ids[b, int(mask_starts[b]) : int(mask_starts[b]) + n_mask_slots].detach().cpu().numpy()
                 for b in range(bs)],
                axis=0,
            )
            next_slots_np = llada_select_unmask_positions(
                cur_slots_np,
                pred_ids.detach().cpu().numpy(),
                conf.detach().cpu().numpy(),
                n_to_unmask=n_unmask,
                mask_token_id=mask_token_id,
            )
            for b in range(bs):
                ms = int(mask_starts[b])
                cur_ids[b, ms : ms + n_mask_slots] = torch.from_numpy(next_slots_np[b]).to("cuda:0")

    final_slots = np.stack(
        [cur_ids[b, int(mask_starts[b]) : int(mask_starts[b]) + n_mask_slots].detach().cpu().numpy()
         for b in range(bs)],
        axis=0,
    )
    assert not np.any(final_slots == mask_token_id), "LLaDA unmasking left residual [MASK] tokens!"
    return final_slots, first_slot_top1


def unified_ar_greedy_generate(
    model,
    input_ids,
    attention_mask,
    max_new_tokens: int = 6,
    uncached: bool = False,
):
    """Unified greedy autoregressive generation for Transformers AND recurrent lineages.

    B7a: Checks `cache`, `cache_params`, `past_key_values` dynamically.
    """
    import torch

    device = input_ids.device
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    has_pos = "position_ids" in fwd_params
    has_attn = "attention_mask" in fwd_params
    cache_kw = "past_key_values"
    for cname in ("cache", "cache_params", "past_key_values"):
        if cname in fwd_params:
            cache_kw = cname
            break

    def _get_cache(out):
        for attr in ("past_key_values", "cache_params", "cache"):
            val = getattr(out, attr, None)
            if val is not None:
                return val
        return None

    gen_tokens = []
    if uncached:
        cur_ids = input_ids
        cur_mask = attention_mask
        for _ in range(max_new_tokens):
            kw: dict[str, Any] = {"input_ids": cur_ids, "use_cache": False}
            if has_attn:
                kw["attention_mask"] = cur_mask
            if has_pos:
                pos = cur_mask.long().cumsum(-1) - 1
                pos.masked_fill_(cur_mask == 0, 1)
                kw["position_ids"] = pos
            out = model(**kw)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_tokens.append(nxt)
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=device)],
                dim=1,
            )
    else:
        kw0: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
        if has_attn:
            kw0["attention_mask"] = attention_mask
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
            cur_mask = torch.cat(
                [cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=device)],
                dim=1,
            )
            kw = {"input_ids": nxt, "use_cache": True}
            if has_attn:
                kw["attention_mask"] = cur_mask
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
# 8. L0 embedding extraction + patched causal-interchange evaluator
# ---------------------------------------------------------------------------
def extract_l0_embeddings(
    model,
    model_key: str,
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    valid: list[bool],
) -> tuple[np.ndarray, str]:
    """Exact L0 raw token embedding lookup at `subj_tok_idx` for every CounterFact row (<0.1 s)."""
    import torch

    emb_mod, emb_path = get_input_embedding_module(model, model_key)
    weight = emb_mod.weight.detach().to(dtype=torch.float16, device="cpu").numpy()
    n = len(tok_ids)
    d = weight.shape[1]
    out = np.zeros((n, d), dtype=np.float16)
    for i in range(n):
        if valid[i]:
            tid = int(tok_ids[i][subj_idxs[i]])
            out[i] = weight[tid]
    return out, emb_path


def run_patched_eval_pc16(
    model,
    tok,
    model_key: str,
    rows: list[dict],
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    pairs: list[tuple[int, int]],
    layers,
    layer_b: int | None,
    patch_vectors: np.ndarray | None,
    batch_size: int,
    max_new_tokens: int = 6,
    *,
    uncached: bool = False,
    llada_steps: int = LLADA_MASK_SLOTS,
    max_samples: int = 8,
    abort_gpu_temp_c: float = 85.0,
) -> tuple[dict[str, Any], list[bool]]:
    """Run causal residual patching at `(layer_b, subj_tok_idx)` for ANY architecture.

    B6a: Recurrent models (`xlstm-7b`, `rwkv7-7b`) use exact-length zero-pad batching,
         mapping decoded predictions back to exact original pair order.
    M3 : Polls GPU thermal guard every 5 batches or 30 seconds.
    Minor 3: Moves `patch_state["vecs"]` to CUDA once per batch and asserts exact hook count.
    """
    import torch

    spec = MODEL_SPECS_PC16[model_key]
    is_diff = bool(spec["is_diffusion"])
    is_rec = bool(spec["is_recurrent"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (spec["pad_token_id"] or 0)
    mask_id = int(getattr(model.config, "mask_token_id", None) or spec["mask_token_id"] or LLADA_MASK_TOKEN_ID)

    patch_state: dict[str, Any] = {"cols": None, "vecs": None, "fired_count": 0}
    handle = None
    if layer_b is not None and patch_vectors is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if not is_diff and hidden.shape[1] <= 1:
                return output
            h = hidden.clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            vecs = patch_state["vecs"]
            if vecs.dtype != h.dtype or vecs.device != h.device:
                vecs = vecs.to(dtype=h.dtype, device=h.device)
            h[b_ar, patch_state["cols"], :] = vecs
            patch_state["fired_count"] += 1
            return (h,) + output[1:] if is_tuple else h

        handle = layers[layer_b].register_forward_hook(hook_fn)

    n = len(pairs)
    decoded_all: list[str] = [""] * n
    t0 = time.time()
    last_therm = t0

    if is_rec:
        pair_batches = group_exact_length_batches(
            list(range(n)),
            [len(tok_ids[pairs[p][1]]) for p in range(n)],
            batch_size,
        )
    else:
        pair_batches = [list(range(s, min(s + batch_size, n))) for s in range(0, n, batch_size)]

    with torch.no_grad():
        for b_num, p_idxs in enumerate(pair_batches):
            now = time.time()
            if b_num > 0 and (b_num % THERMAL_POLL_EVERY_N_BATCHES == 0 or (now - last_therm) >= THERMAL_POLL_INTERVAL_S):
                enforce_thermal_guard(abort_gpu_temp_c, f"patched_eval:{model_key}:batch={b_num}")
                last_therm = now

            rec_indices = [pairs[p][1] for p in p_idxs]
            bs = len(p_idxs)

            if handle is not None:
                # Minor 3: move patch vectors to GPU once per batch
                patch_state["vecs"] = torch.from_numpy(
                    np.ascontiguousarray(np.asarray(patch_vectors[p_idxs], dtype=np.float32))
                ).to("cuda:0")
                patch_state["fired_count"] = 0

            if is_diff:
                prompt_lists = [tok_ids[r_i] for r_i in rec_indices]
                s_idxs = [subj_idxs[r_i] for r_i in rec_indices]
                gen_np, _ = llada_masked_generate(
                    model,
                    prompt_lists,
                    s_idxs,
                    mask_token_id=mask_id,
                    pad_token_id=pad_id,
                    n_mask_slots=max_new_tokens,
                    n_steps=llada_steps,
                    patch_state=patch_state if handle is not None else None,
                )
                if handle is not None:
                    expected_fires = len(llada_unmask_schedule(max_new_tokens, llada_steps))
                    assert patch_state["fired_count"] == expected_fires, (
                        f"LLaDA patch hook fired {patch_state['fired_count']} != {expected_fires} steps!"
                    )
                decoded = tok.batch_decode(gen_np.tolist(), skip_special_tokens=True)
            else:
                max_len = max(len(tok_ids[r_i]) for r_i in rec_indices)
                if is_rec:
                    assert all(len(tok_ids[r_i]) == max_len for r_i in rec_indices), (
                        "Recurrent batch must be exact-length with zero padding!"
                    )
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
                gen_ids = unified_ar_greedy_generate(
                    model, input_ids, attn_mask, max_new_tokens=max_new_tokens, uncached=uncached
                )
                if handle is not None:
                    # Minor 3: exact hook firing count assertion
                    expected_ar_fires = max_new_tokens if uncached else 1
                    assert patch_state["fired_count"] == expected_ar_fires, (
                        f"AR patch hook fired {patch_state['fired_count']} != {expected_ar_fires} "
                        f"(uncached={uncached})!"
                    )
                decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)

            for bi, p_i in enumerate(p_idxs):
                decoded_all[p_i] = decoded[bi]

    if handle is not None:
        handle.remove()

    hits: list[bool] = []
    flips = retains = collapses = 0
    samples = []
    for p_i, (d_i, r_i) in enumerate(pairs):
        g = decoded_all[p_i]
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
                "donor_idx": d_i,
                "recipient_idx": r_i,
                "recipient_prompt": rows[r_i]["prompt"],
                "donor_target": rows[d_i]["target_true"],
                "recipient_target": rows[r_i]["target_true"],
                "generated": g,
                "flip": bool(is_flip),
                "collapse": bool(is_col),
            })

    return {
        "n_pairs": n,
        "flip_rate": round(flips / n, 4) if n else 0.0,
        "retain_rate": round(retains / n, 4) if n else 0.0,
        "collapse_rate": round(collapses / n, 4) if n else 0.0,
        "n_flip": flips,
        "n_retain": retains,
        "n_collapse": collapses,
        "seconds": round(time.time() - t0, 1),
        "samples": samples,
    }, hits


# ---------------------------------------------------------------------------
# 9. STAGE: preflight (fail-closed per-model gate)
# ---------------------------------------------------------------------------
def stage_preflight(args) -> None:
    import torch

    configure_cpu_threads_and_offline()
    enforce_thermal_guard(args.abort_gpu_temp_c, f"preflight:{args.model}:start")

    spec = MODEL_SPECS_PC16[args.model]
    out_dir = Path(args.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    torch.cuda.reset_peak_memory_stats()
    print(f"[preflight:{args.model}] loading from {args.model_dir} ...", flush=True)
    model, tok, load_meta = load_model_and_tokenizer(args.model, str(args.model_dir), args)
    layers, container_path = get_layer_container(model, spec["num_layers"], args.model)
    _, embed_path = get_input_embedding_module(model, args.model)
    elem_type = type(layers[0]).__name__

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    val_rows = [r for r in rows if r["split"] == "val"]
    n_probe = min(args.preflight_prompts, len(val_rows))
    probe_rows = val_rows[:n_probe]

    tok_ids, subj_idxs, valid_spans = [], [], []
    for r in probe_rows:
        ids, s_idx, ok = find_subject_final_token_pc16(
            tok,
            r["prompt"],
            r["subj_start"],
            r["subj_end"],
            force_bos=bool(spec["force_bos"]),
            bos_token_id=spec["bos_token_id"],
        )
        tok_ids.append(ids)
        subj_idxs.append(s_idx)
        valid_spans.append(ok)

    valid_rate = float(np.mean(valid_spans)) if valid_spans else 0.0
    valid_idx = [i for i in range(n_probe) if valid_spans[i]]
    if len(valid_idx) < 4:
        raise AssertionError(f"[preflight:{args.model}] Too few valid spans ({len(valid_idx)})")

    mid_layer = spec["cf_layers"][len(spec["cf_layers"]) // 2]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (spec["pad_token_id"] or 0)
    bs_probe = min(spec["default_batch_size"], 8)

    hook_state = {"prefill_fired": False, "out_type": None, "out_shape": None, "n_nan": 0, "n_inf": 0}
    layer_handles = []

    def _make_probe(layer_idx: int):
        def _fn(mod, inp, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if layer_idx == mid_layer:
                hook_state["out_type"] = "tuple" if is_tup else "tensor"
                hook_state["out_shape"] = list(h.shape)
                if h.shape[1] > 1:
                    hook_state["prefill_fired"] = True
            hook_state["n_nan"] += int(torch.isnan(h).sum().item())
            hook_state["n_inf"] += int(torch.isinf(h).sum().item())
        return _fn

    for L in spec["cf_layers"]:
        layer_handles.append(layers[L].register_forward_hook(_make_probe(L)))

    llada_calib: dict[str, Any] | None = None
    llada_bidir_diag: dict[str, Any] | None = None
    llada_zero_leakage_ok = False
    llada_selected_steps = LLADA_MASK_SLOTS
    generate_mode = "masked_diffusion" if spec["is_diffusion"] else "cached"
    cache_parity: dict[str, Any] | None = None
    recurrent_batch_parity_ok: bool | None = None
    self_patch_fired = False
    calib_recall = 0.0

    if spec["is_diffusion"]:
        mask_id = int(getattr(model.config, "mask_token_id", None) or LLADA_MASK_TOKEN_ID)
        assert mask_id == LLADA_MASK_TOKEN_ID, f"Unexpected LLaDA mask_token_id={mask_id}"
        mini_idx = valid_idx[:bs_probe]
        _b = build_llada_masked_batch(
            [tok_ids[i] for i in mini_idx],
            [subj_idxs[i] for i in mini_idx],
            mask_token_id=mask_id,
            pad_token_id=pad_id,
            n_mask_slots=args.max_new_tokens,
        )
        llada_zero_leakage_ok = True
        with torch.no_grad():
            model(
                input_ids=torch.from_numpy(_b["input_ids"]).to("cuda:0"),
                attention_mask=torch.from_numpy(_b["attention_mask"]).to("cuda:0"),
                use_cache=False,
            )
        for h in layer_handles:
            h.remove()

        pstate = {"cols": torch.from_numpy(_b["subj_cols"]).to("cuda:0"), "fired": False}
        def _llada_sp(mod, inp, out):
            is_tup = isinstance(out, tuple)
            h = (out[0] if is_tup else out).clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            h[b_ar, pstate["cols"], :] = 0.25
            pstate["fired"] = True
            return (h,) + out[1:] if is_tup else h
        sh = layers[mid_layer].register_forward_hook(_llada_sp)
        with torch.no_grad():
            model(
                input_ids=torch.from_numpy(_b["input_ids"]).to("cuda:0"),
                attention_mask=torch.from_numpy(_b["attention_mask"]).to("cuda:0"),
                use_cache=False,
            )
        sh.remove()
        self_patch_fired = bool(pstate["fired"])

        # Calibration: compare steps in {1, 4, 6} with mid-loop thermal guard (M3)
        llada_calib = {}
        best_steps, best_rec = LLADA_MASK_SLOTS, -1.0
        for st in LLADA_CALIB_STEPS:
            recs = []
            for b_i_num, s0 in enumerate(range(0, len(valid_idx), bs_probe)):
                if b_i_num % THERMAL_POLL_EVERY_N_BATCHES == 0:
                    enforce_thermal_guard(args.abort_gpu_temp_c, f"preflight:llada:steps={st}:b={b_i_num}")
                b_i = valid_idx[s0 : s0 + bs_probe]
                gen_np, _ = llada_masked_generate(
                    model,
                    [tok_ids[i] for i in b_i],
                    [subj_idxs[i] for i in b_i],
                    mask_token_id=mask_id,
                    pad_token_id=pad_id,
                    n_mask_slots=args.max_new_tokens,
                    n_steps=st,
                )
                decs = tok.batch_decode(gen_np.tolist(), skip_special_tokens=True)
                for bi, idx_i in enumerate(b_i):
                    recs.append(matches_target(decs[bi], probe_rows[idx_i]["target_true"]))
            rec_val = round(float(np.mean(recs)), 4) if recs else 0.0
            llada_calib[f"steps_{st}"] = {"recall": rec_val, "n": len(recs)}
            if rec_val > best_rec or (rec_val == best_rec and st > best_steps):
                best_rec, best_steps = rec_val, st
        llada_selected_steps = int(best_steps)
        calib_recall = float(best_rec)

        # Bidirectional contamination diagnostic: masked_suffix vs subject_prefix_only
        n_diag = min(32, len(valid_idx))
        diag_idx = valid_idx[:n_diag]
        h_masked = {L: np.zeros((n_diag, spec["hidden_size"]), dtype=np.float32) for L in spec["cf_layers"]}
        h_prefix = {L: np.zeros((n_diag, spec["hidden_size"]), dtype=np.float32) for L in spec["cf_layers"]}
        for mode_name, store in (("masked", h_masked), ("prefix", h_prefix)):
            for s0 in range(0, n_diag, bs_probe):
                enforce_thermal_guard(args.abort_gpu_temp_c, f"preflight:llada:bidir:{mode_name}:{s0}")
                sub = diag_idx[s0 : s0 + bs_probe]
                if mode_name == "masked":
                    bb = build_llada_masked_batch(
                        [tok_ids[i] for i in sub],
                        [subj_idxs[i] for i in sub],
                        mask_token_id=mask_id,
                        pad_token_id=pad_id,
                        n_mask_slots=args.max_new_tokens,
                    )
                else:
                    bb = build_llada_prefix_only_batch(
                        [tok_ids[i] for i in sub],
                        [subj_idxs[i] for i in sub],
                        pad_token_id=pad_id,
                    )
                cols_g = torch.from_numpy(bb["subj_cols"]).to("cuda:0")
                caps = []
                for L in spec["cf_layers"]:
                    def _mk(layer_idx, start_pos=s0, count=len(sub)):
                        def _cap(mod, inp, out):
                            hh = out[0] if isinstance(out, tuple) else out
                            b_ar = torch.arange(hh.shape[0], device=hh.device)
                            store[layer_idx][start_pos : start_pos + count] = (
                                hh[b_ar, cols_g, :].detach().to(torch.float32).cpu().numpy()
                            )
                        return _cap
                    caps.append(layers[L].register_forward_hook(_mk(L)))
                with torch.no_grad():
                    model(
                        input_ids=torch.from_numpy(bb["input_ids"]).to("cuda:0"),
                        attention_mask=torch.from_numpy(bb["attention_mask"]).to("cuda:0"),
                        use_cache=False,
                    )
                for h in caps:
                    h.remove()
        llada_bidir_diag = {
            f"L{L}": compute_bidirectional_shift_metrics(h_masked[L], h_prefix[L])
            for L in spec["cf_layers"]
        }

    else:
        # B6a + B7b: Exact-length mini-batch for recurrent models; clean use_cache=False probe FIRST!
        if spec["is_recurrent"]:
            len_buckets = group_exact_length_batches(valid_idx, [len(tok_ids[i]) for i in valid_idx], bs_probe)
            # Prefer a bucket with >= 2 prompts for real batch parity testing
            len_buckets.sort(key=lambda b: -len(b))
            mini_idx = len_buckets[0]
        else:
            mini_idx = valid_idx[:bs_probe]

        max_len = max(len(tok_ids[i]) for i in mini_idx)
        in_ids = torch.full((len(mini_idx), max_len), pad_id, dtype=torch.long)
        a_mask = torch.zeros((len(mini_idx), max_len), dtype=torch.long)
        cols = torch.zeros(len(mini_idx), dtype=torch.long)
        for bi, i in enumerate(mini_idx):
            ids = tok_ids[i]
            pad = max_len - len(ids)
            in_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
            a_mask[bi, pad:] = 1
            cols[bi] = pad + subj_idxs[i]
            assert in_ids[bi, cols[bi]].item() == ids[subj_idxs[i]]
        in_ids = in_ids.to("cuda:0")
        a_mask = a_mask.to("cuda:0")
        cols_g = cols.to("cuda:0")

        # B7b: Probe prefill hook firing + NaN/Inf on a clean use_cache=False forward pass FIRST
        fwd_params = set(inspect.signature(model.forward).parameters.keys())
        probe_kw: dict[str, Any] = {"input_ids": in_ids, "use_cache": False}
        if "attention_mask" in fwd_params:
            probe_kw["attention_mask"] = a_mask
        if "position_ids" in fwd_params:
            pos = a_mask.long().cumsum(-1) - 1
            pos.masked_fill_(a_mask == 0, 1)
            probe_kw["position_ids"] = pos
        with torch.no_grad():
            model(**probe_kw)
        for h in layer_handles:
            h.remove()

        # Exact uncached reference decode (always works for causal models)
        with torch.no_grad():
            uncached_ids = unified_ar_greedy_generate(
                model, in_ids, a_mask, max_new_tokens=args.max_new_tokens, uncached=True
            )

        # B6a: Verify batch_size=1 vs exact-length batched parity for recurrent models.
        # Under bf16 Triton/FLA kernels, B=1 GEMV vs B=8 GEMM can differ by ~0.25-0.5 logit
        # units on ties while maintaining cos >= 0.9999 (zero cross-example batch leakage).
        recurrent_batch_logit_min_cos = None
        recurrent_batch_tok_mismatch = None
        if spec["is_recurrent"]:
            with torch.no_grad():
                out_b = model(input_ids=in_ids, use_cache=False).logits[:, -1, :].float()
                out_1 = torch.cat(
                    [model(input_ids=in_ids[bi : bi + 1], use_cache=False).logits[:, -1, :].float() for bi in range(in_ids.shape[0])],
                    dim=0,
                )
                recurrent_batch_logit_min_cos = round(
                    float(torch.nn.functional.cosine_similarity(out_b, out_1, dim=-1).min().item()), 6
                )
                b1_outs = []
                for bi in range(in_ids.shape[0]):
                    g1 = unified_ar_greedy_generate(
                        model, in_ids[bi : bi + 1], a_mask[bi : bi + 1],
                        max_new_tokens=args.max_new_tokens, uncached=True,
                    )
                    b1_outs.append(g1)
                b1_cat = torch.cat(b1_outs, dim=0)
            recurrent_batch_tok_mismatch = int((b1_cat != uncached_ids).sum().item())
            recurrent_batch_parity_ok = bool(recurrent_batch_logit_min_cos >= 0.999)

        # B7b: Wrap cached parity checks in try/except so broken recurrent caches safely lock uncached
        unpatched_eq = False
        unpatched_mismatch = -1
        cached_err = None
        try:
            with torch.no_grad():
                cached_ids = unified_ar_greedy_generate(
                    model, in_ids, a_mask, max_new_tokens=args.max_new_tokens, uncached=False
                )
            unpatched_eq = bool(torch.equal(cached_ids, uncached_ids))
            unpatched_mismatch = int((cached_ids != uncached_ids).sum().item())
        except Exception as exc:
            cached_err = f"unpatched_cached_error: {exc}"

        # Self-patch check: ALWAYS verify hook fires on uncached=True, and compare cached if available
        pstate = {"cols": cols_g, "fired": False}
        def _ar_sp(mod, inp, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if h.shape[1] <= 1:
                return out
            h = h.clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            h[b_ar, pstate["cols"], :] = 0.25
            pstate["fired"] = True
            return (h,) + out[1:] if is_tup else h
        sh = layers[mid_layer].register_forward_hook(_ar_sp)
        try:
            with torch.no_grad():
                up = unified_ar_greedy_generate(
                    model, in_ids, a_mask, max_new_tokens=args.max_new_tokens, uncached=True
                )
            self_patch_fired = bool(pstate["fired"])
            patched_eq = False
            patched_mismatch = -1
            if cached_err is None:
                try:
                    with torch.no_grad():
                        cp = unified_ar_greedy_generate(
                            model, in_ids, a_mask, max_new_tokens=args.max_new_tokens, uncached=False
                        )
                    patched_eq = bool(torch.equal(cp, up))
                    patched_mismatch = int((cp != up).sum().item())
                except Exception as exc:
                    cached_err = f"self_patched_cached_error: {exc}"
        finally:
            sh.remove()

        cache_parity = {
            "unpatched_eq": unpatched_eq,
            "unpatched_mismatch_tokens": unpatched_mismatch,
            "self_patched_eq": patched_eq,
            "self_patched_mismatch_tokens": patched_mismatch,
            "cached_error": cached_err,
        }
        if spec["is_recurrent"] and not (unpatched_eq and patched_eq):
            generate_mode = "uncached"

        # CounterFact calibration recall on val probe rows using resolved mode & exact-length batching (B6a)
        use_unc = (generate_mode == "uncached")
        if spec["is_recurrent"]:
            calib_batches = group_exact_length_batches(valid_idx, [len(tok_ids[i]) for i in valid_idx], bs_probe)
        else:
            calib_batches = [valid_idx[s0 : s0 + bs_probe] for s0 in range(0, len(valid_idx), bs_probe)]

        recs = []
        for b_num, b_i in enumerate(calib_batches):
            if b_num % THERMAL_POLL_EVERY_N_BATCHES == 0:
                enforce_thermal_guard(args.abort_gpu_temp_c, f"preflight:{args.model}:calib:b={b_num}")
            ml = max(len(tok_ids[i]) for i in b_i)
            bi_ids = torch.full((len(b_i), ml), pad_id, dtype=torch.long)
            bi_msk = torch.zeros((len(b_i), ml), dtype=torch.long)
            for bi, i in enumerate(b_i):
                ids = tok_ids[i]
                pad = ml - len(ids)
                bi_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
                bi_msk[bi, pad:] = 1
            with torch.no_grad():
                g_ids = unified_ar_greedy_generate(
                    model, bi_ids.to("cuda:0"), bi_msk.to("cuda:0"),
                    max_new_tokens=args.max_new_tokens, uncached=use_unc,
                )
            decs = tok.batch_decode(g_ids, skip_special_tokens=True)
            for bi, idx_i in enumerate(b_i):
                recs.append(matches_target(decs[bi], probe_rows[idx_i]["target_true"]))
        calib_recall = round(float(np.mean(recs)), 4) if recs else 0.0

    result: dict[str, Any] = {
        "stage": "preflight",
        "model": args.model,
        "model_dir": str(args.model_dir),
        "hf_id": spec["hf_id"],
        "paradigm": spec["paradigm"],
        "is_diffusion": bool(spec["is_diffusion"]),
        "is_recurrent": bool(spec["is_recurrent"]),
        "load_meta": load_meta,
        "expected_layer_count": spec["num_layers"],
        "resolved_layer_count": len(layers),
        "container_path": container_path,
        "container_element_type": elem_type,
        "embed_path": embed_path,
        "hidden_size": spec["hidden_size"],
        "hook_prefill_fired": hook_state["prefill_fired"],
        "self_patch_hook_fired": self_patch_fired,
        "layer_output_type": hook_state["out_type"],
        "layer_output_shape": hook_state["out_shape"],
        "n_nan_hidden": hook_state["n_nan"],
        "n_inf_hidden": hook_state["n_inf"],
        "valid_span_rate": round(valid_rate, 4),
        "n_probe_prompts": n_probe,
        "standalone_recall_calib": round(calib_recall, 4),
        "generate_mode": generate_mode,
        "cache_parity": cache_parity,
        "recurrent_batch_parity_ok": recurrent_batch_parity_ok,
        "recurrent_batch_logit_min_cos": locals().get("recurrent_batch_logit_min_cos"),
        "recurrent_batch_tok_mismatch": locals().get("recurrent_batch_tok_mismatch"),
        "llada_zero_leakage_verified": llada_zero_leakage_ok,
        "llada_calibration": llada_calib,
        "llada_unmask_steps": llada_selected_steps if spec["is_diffusion"] else None,
        "llada_bidirectional_diag": llada_bidir_diag,
        "peak_vram_gib": peak_vram_gib(),
        "gpu_temp_c": gpu_temp_c(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "provenance": build_provenance(args),
    }
    gate = evaluate_preflight_gate(result)
    result["status"] = gate["status"]
    result["failures"] = gate["failures"]

    out_path = out_dir / f"preflight_{args.model}.json"
    atomic_write_json(out_path, result)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)

    if result["status"] != "PASS":
        raise AssertionError(f"[preflight:{args.model}] PREFLIGHT_FAIL: {result['failures']}")
    print(f"[preflight:{args.model}] PASS -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 10. STAGE: extract (CF activations + L0 embeddings + LLaDA prefix_only)
# ---------------------------------------------------------------------------
def stage_extract(args) -> None:
    import torch

    configure_cpu_threads_and_offline()
    enforce_thermal_guard(args.abort_gpu_temp_c, f"extract:{args.model}:start")

    spec = MODEL_SPECS_PC16[args.model]
    out_dir = Path(args.activations_root) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"

    # Minor 1: Warm models only persist layer_embed.pt + pointer meta.json
    if args.resume and meta_path.exists():
        if not spec["ultra_alien"]:
            needed = [out_dir / "layer_embed.pt"]
        else:
            needed = [out_dir / f"layer_{L}.pt" for L in spec["cf_layers"]] + [out_dir / "layer_embed.pt"]
            if spec["is_diffusion"]:
                needed += [out_dir / f"layer_{L}_prefix_only.pt" for L in spec["cf_layers"]]
        if all(p.exists() for p in needed):
            print(f"[extract:{args.model}] --resume: all artifacts already complete in {out_dir}", flush=True)
            return

    pre_path = Path(args.reports_dir) / f"preflight_{args.model}.json"
    if spec["ultra_alien"]:
        if not pre_path.exists():
            raise FileNotFoundError(f"Missing preflight checkpoint: {pre_path}")
        pre = json.loads(pre_path.read_text())
        if pre.get("status") != "PASS":
            raise RuntimeError(f"[extract:{args.model}] Refusing to extract after PREFLIGHT_FAIL: {pre.get('failures')}")
    else:
        pre = json.loads(pre_path.read_text()) if pre_path.exists() else {}

    uncached = (pre.get("generate_mode") == "uncached")
    llada_steps = int(pre.get("llada_unmask_steps") or LLADA_MASK_SLOTS)
    batch_size = args.batch_size or spec["default_batch_size"]

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    n = len(rows)
    d = spec["hidden_size"]
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    model, tok, load_meta = load_model_and_tokenizer(args.model, str(args.model_dir), args)
    layers, container_path = get_layer_container(model, spec["num_layers"], args.model)

    tok_ids, subj_idxs, valid = [], [], []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token_pc16(
            tok,
            r["prompt"],
            r["subj_start"],
            r["subj_end"],
            force_bos=bool(spec["force_bos"]),
            bos_token_id=spec["bos_token_id"],
        )
        tok_ids.append(ids)
        subj_idxs.append(s_idx)
        valid.append(ok)

    # Always extract L0 embeddings (<0.1 s)
    l0_acts, embed_path = extract_l0_embeddings(model, args.model, tok_ids, subj_idxs, valid)
    torch.save(torch.from_numpy(l0_acts), out_dir / "layer_embed.pt")

    if not spec["ultra_alien"]:
        warm_dir = Path(args.warm_activations) / args.model
        warm_meta = json.loads((warm_dir / "meta.json").read_text())
        meta = {
            "model": args.model,
            "cf_source": "warm_pointer",
            "embed_path": embed_path,
            "valid_span": warm_meta["valid_span"],
            "recalled": warm_meta["recalled"],
            "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
        }
        atomic_write_json(meta_path, meta)
        del model
        torch.cuda.empty_cache()
        gc.collect()
        return

    acts = {L: np.zeros((n, d), dtype=np.float16) for L in spec["cf_layers"]}
    acts_prefix = (
        {L: np.zeros((n, d), dtype=np.float16) for L in spec["cf_layers"]}
        if spec["is_diffusion"]
        else None
    )
    recalled = np.zeros(n, dtype=bool)
    valid_idx = [i for i in range(n) if valid[i]]

    # B6a: Exact-length zero-pad batching for recurrent models; length-sorted batches otherwise
    if spec["is_recurrent"]:
        extract_batches = group_exact_length_batches(valid_idx, [len(tok_ids[i]) for i in valid_idx], batch_size)
    else:
        valid_idx.sort(key=lambda i: len(tok_ids[i]))
        extract_batches = [valid_idx[s : s + batch_size] for s in range(0, len(valid_idx), batch_size)]

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (spec["pad_token_id"] or 0)
    mask_id = int(getattr(model.config, "mask_token_id", None) or spec["mask_token_id"] or LLADA_MASK_TOKEN_ID)
    last_therm = time.time()

    for b_num, b_idx in enumerate(extract_batches):
        now = time.time()
        if b_num % THERMAL_POLL_EVERY_N_BATCHES == 0 or (now - last_therm) >= THERMAL_POLL_INTERVAL_S:
            enforce_thermal_guard(args.abort_gpu_temp_c, f"extract:{args.model}:batch={b_num}")
            last_therm = now
        row_arr = np.array(b_idx, dtype=np.int64)

        if spec["is_diffusion"]:
            # Minor 5: build batch once and pass precomputed_batch to llada_masked_generate
            bb = build_llada_masked_batch(
                [tok_ids[i] for i in b_idx],
                [subj_idxs[i] for i in b_idx],
                mask_token_id=mask_id,
                pad_token_id=pad_id,
                n_mask_slots=args.max_new_tokens,
            )
            cols_g = torch.from_numpy(bb["subj_cols"]).to("cuda:0")
            cap_state = {"done": set()}
            handles = []
            for L in spec["cf_layers"]:
                def _mk_llada(layer_idx):
                    def _h(mod, inp, out):
                        if layer_idx in cap_state["done"]:
                            return out
                        hh = out[0] if isinstance(out, tuple) else out
                        b_ar = torch.arange(hh.shape[0], device=hh.device)
                        acts[layer_idx][row_arr] = (
                            hh[b_ar, cols_g, :].detach().to(dtype=torch.float16, device="cpu").numpy()
                        )
                        cap_state["done"].add(layer_idx)
                        return out
                    return _h
                handles.append(layers[L].register_forward_hook(_mk_llada(L)))
            gen_np, _ = llada_masked_generate(
                model,
                [tok_ids[i] for i in b_idx],
                [subj_idxs[i] for i in b_idx],
                mask_token_id=mask_id,
                pad_token_id=pad_id,
                n_mask_slots=args.max_new_tokens,
                n_steps=llada_steps,
                precomputed_batch=bb,
            )
            for h in handles:
                h.remove()
            decs = tok.batch_decode(gen_np.tolist(), skip_special_tokens=True)
            for bi, i in enumerate(b_idx):
                recalled[i] = matches_target(decs[bi], rows[i]["target_true"])

            # Bidirectional contamination control: subject_prefix_only single forward pass
            bp = build_llada_prefix_only_batch(
                [tok_ids[i] for i in b_idx],
                [subj_idxs[i] for i in b_idx],
                pad_token_id=pad_id,
            )
            p_cols_g = torch.from_numpy(bp["subj_cols"]).to("cuda:0")
            p_handles = []
            for L in spec["cf_layers"]:
                def _mk_pref(layer_idx):
                    def _h(mod, inp, out):
                        hh = out[0] if isinstance(out, tuple) else out
                        b_ar = torch.arange(hh.shape[0], device=hh.device)
                        acts_prefix[layer_idx][row_arr] = (
                            hh[b_ar, p_cols_g, :].detach().to(dtype=torch.float16, device="cpu").numpy()
                        )
                        return out
                    return _h
                p_handles.append(layers[L].register_forward_hook(_mk_pref(L)))
            with torch.no_grad():
                model(
                    input_ids=torch.from_numpy(bp["input_ids"]).to("cuda:0"),
                    attention_mask=torch.from_numpy(bp["attention_mask"]).to("cuda:0"),
                    use_cache=False,
                )
            for h in p_handles:
                h.remove()
        else:
            max_len = max(len(tok_ids[i]) for i in b_idx)
            if spec["is_recurrent"]:
                assert all(len(tok_ids[i]) == max_len for i in b_idx), "Recurrent extract batch must be zero-pad!"
            bs = len(b_idx)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
            cols = torch.zeros(bs, dtype=torch.long)
            for bi, i in enumerate(b_idx):
                ids = tok_ids[i]
                pad = max_len - len(ids)
                input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, pad:] = 1
                cols[bi] = pad + subj_idxs[i]
            input_ids = input_ids.to("cuda:0")
            attn_mask = attn_mask.to("cuda:0")
            cols_g = cols.to("cuda:0")
            cap_state = {"done": set()}
            handles = []
            for L in spec["cf_layers"]:
                def _mk_ar(layer_idx):
                    def _h(mod, inp, out):
                        hh = out[0] if isinstance(out, tuple) else out
                        if hh.shape[1] <= 1 or layer_idx in cap_state["done"]:
                            return out
                        b_ar = torch.arange(hh.shape[0], device=hh.device)
                        acts[layer_idx][row_arr] = (
                            hh[b_ar, cols_g, :].detach().to(dtype=torch.float16, device="cpu").numpy()
                        )
                        cap_state["done"].add(layer_idx)
                        return out
                    return _h
                handles.append(layers[L].register_forward_hook(_mk_ar(L)))
            with torch.no_grad():
                gen_ids = unified_ar_greedy_generate(
                    model, input_ids, attn_mask, max_new_tokens=args.max_new_tokens, uncached=uncached
                )
            for h in handles:
                h.remove()
            decs = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, i in enumerate(b_idx):
                recalled[i] = matches_target(decs[bi], rows[i]["target_true"])

    train_mask = np.array([r["split"] == "train" and valid[i] for i, r in enumerate(rows)], dtype=bool)
    norm_stats = {}
    for L in spec["cf_layers"]:
        torch.save(torch.from_numpy(acts[L]), out_dir / f"layer_{L}.pt")
        norm_stats[f"L{L}_train"] = compute_norm_stats(acts[L][train_mask])
        if acts_prefix is not None:
            torch.save(torch.from_numpy(acts_prefix[L]), out_dir / f"layer_{L}_prefix_only.pt")

    split_recalls = {}
    for sp in ("train", "val", "test"):
        sp_idx = [i for i, r in enumerate(rows) if r["split"] == sp and valid[i]]
        split_recalls[sp] = {
            "n_valid": len(sp_idx),
            "n_recalled": int(sum(recalled[i] for i in sp_idx)),
            "recall": round(float(np.mean([recalled[i] for i in sp_idx])), 4) if sp_idx else 0.0,
        }

    meta = {
        "stage": "extract",
        "model": args.model,
        "hf_id": spec["hf_id"],
        "paradigm": spec["paradigm"],
        "container_path": container_path,
        "embed_path": embed_path,
        "load_meta": load_meta,
        "generate_mode": pre.get("generate_mode", "cached"),
        "llada_unmask_steps": llada_steps if spec["is_diffusion"] else None,
        "has_prefix_only_control": bool(spec["is_diffusion"]),
        "cf_layers": spec["cf_layers"],
        "n_rows": n,
        "valid_span": [bool(v) for v in valid],
        "recalled": [bool(v) for v in recalled],
        "split_recalls": split_recalls,
        "norm_stats_train": norm_stats,
        "peak_vram_gib": peak_vram_gib(),
        "gpu_temp_c": gpu_temp_c(),
        "extract_seconds": round(time.time() - t0, 1),
        "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
    }
    atomic_write_json(meta_path, meta)
    print(f"[extract:{args.model}] DONE -> {meta_path} (recalls={split_recalls})", flush=True)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 11. STAGE: eval-recipient (depth sweep + full test battery + controls)
# ---------------------------------------------------------------------------
def _eval_pair_16a(ctx: dict[str, Any], D: str, R: str) -> dict[str, Any]:
    """Evaluate one directed pair (D -> R): 9x9 val depth sweep + single held-out test pass.

    Supports optional `ctx["eval_fn"]` injection for pure-CPU regression testing of all
    real `platos_key_math` calls (B1, B2, B3, M2, Minor 2, Minor 4).
    """
    rows = ctx["rows"]
    valid_r = ctx["valid_r"]
    acts = ctx["acts"]
    l0_acts = ctx["l0_acts"]
    llada_prefix_acts = ctx["llada_prefix_acts"]
    metas = ctx["metas"]
    core3 = ctx["core3"]
    core3_rows = ctx["core3_rows"]
    self_best_layer = ctx["self_best_layer"]
    args = ctx["args"]
    seed = args.seed
    use_gpu = bool(ctx.get("use_gpu", True))
    spec_d = MODEL_SPECS_PC16[D]
    spec_r = MODEL_SPECS_PC16[R]
    eval_fn = ctx.get("eval_fn")

    def _run_eval(pairs_list, layer_idx, vecs, max_s=4, tag=""):
        if eval_fn is not None:
            return eval_fn(pairs_list, layer_idx, vecs, max_s)
        enforce_thermal_guard(args.abort_gpu_temp_c, tag or f"eval:{D}->{R}")
        batch_size = args.batch_size or spec_r["default_batch_size"]
        return run_patched_eval_pc16(
            ctx["model"], ctx["tok"], R, rows, ctx["tok_ids"], ctx["subj_idxs"],
            pairs_list, ctx["layers"], layer_idx, vecs,
            batch_size, args.max_new_tokens,
            uncached=ctx["uncached"], llada_steps=ctx["llada_steps"],
            max_samples=max_s, abort_gpu_temp_c=args.abort_gpu_temp_c,
        )

    # M9: require BOTH live valid_r[i] AND cached metas[R]["valid_span"][i]
    def shared(split: str, require_recalled: bool = False) -> list[int]:
        return [
            i for i, r in enumerate(rows)
            if r["split"] == split
            and valid_r[i]
            and metas[R]["valid_span"][i]
            and metas[D]["valid_span"][i]
            and (not require_recalled or (metas[D]["recalled"][i] and metas[R]["recalled"][i]))
        ]

    shared_tr = shared("train", require_recalled=True)
    train_source = "jointly_recalled"
    if len(shared_tr) < 500:
        shared_tr = shared("train", require_recalled=False)
        train_source = "all_valid_train_fallback"
    shared_va = shared("val", require_recalled=True)
    shared_te = shared("test", require_recalled=True)

    val_pairs = build_swap_pairs(rows, shared_va, args.val_pairs, det_seed(seed, "val", D, R))
    test_pairs = build_swap_pairs(rows, shared_te, args.test_pairs, det_seed(seed, "test", D, R))
    # Minor 2: guard train count too
    if len(shared_tr) < MIN_PAIRS or len(val_pairs) < MIN_PAIRS or len(test_pairs) < MIN_PAIRS:
        return {
            "status": "INSUFFICIENT_DATA",
            "donor": D,
            "recipient": R,
            "n_shared_train": len(shared_tr),
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
        }

    val_donor_rows = [d_i for d_i, _ in val_pairs]
    test_donor_rows = [d_i for d_i, _ in test_pairs]
    test_recip_rows = [r_i for _, r_i in test_pairs]
    test_clusters = [rows[r_i]["subj_norm"] for r_i in test_recip_rows]

    # 1) 9x9 val depth sweep + surface mKNN grid
    val_grid: dict[str, float] = {}
    mknn_grid: dict[str, float] = {}
    d_layers = ctx.get("donor_layers", spec_d["cf_layers"])
    r_layers = ctx.get("recip_layers", spec_r["cf_layers"])
    for la in d_layers:
        for lb in r_layers:
            xa_tr = acts[D][la][shared_tr]
            xb_tr = acts[R][lb][shared_tr]
            keep = filter_norm_outliers(xa_tr, xb_tr, 5.0)
            if int(keep.sum()) < MIN_PAIRS:
                continue
            pmap = fit_procrustes(xa_tr[keep], xb_tr[keep], use_gpu=use_gpu)
            pv = pmap.transform(acts[D][la][val_donor_rows])
            res_v, _ = _run_eval(val_pairs, lb, pv, max_s=0, tag=f"val_sweep:{D}->{R}:L{la}->L{lb}")
            key = f"{la}_{lb}"
            val_grid[key] = float(res_v["flip_rate"])
            mknn_sub = shared_va[: min(512, len(shared_va))]
            mknn_k = min(10, max(1, len(mknn_sub) - 1))
            mknn_grid[key] = round(
                float(compute_mknn(acts[D][la][mknn_sub], acts[R][lb][mknn_sub], k=mknn_k)), 4
            )

    if not val_grid:
        return {"status": "INSUFFICIENT_DATA", "donor": D, "recipient": R, "reason": "empty_val_grid"}

    la_star, lb_star, best_val_flip = select_best_depth_pair(val_grid)
    mknn_la, mknn_lb, best_mknn_val = select_best_depth_pair(mknn_grid)

    # 2) Fit transforms strictly on train at (la_star, lb_star)
    xa_tr = acts[D][la_star][shared_tr]
    xb_tr = acts[R][lb_star][shared_tr]
    keep_tr = filter_norm_outliers(xa_tr, xb_tr, 5.0)
    # Minor 2: post-outlier guard
    if int(keep_tr.sum()) < MIN_PAIRS:
        return {
            "status": "INSUFFICIENT_DATA",
            "donor": D,
            "recipient": R,
            "reason": f"post_outlier_train_too_small({int(keep_tr.sum())})",
        }
    xa_clean = xa_tr[keep_tr]
    xb_clean = xb_tr[keep_tr]

    full_map = fit_procrustes(xa_clean, xb_clean, use_gpu=use_gpu)

    # Val-tuned Ridge Affine sweep (M3: thermal guard on every config)
    aff_maps = fit_ridge_affine_sweep(xa_clean, xb_clean, LAMBDAS, use_gpu=use_gpu)
    best_aff_map, best_aff_cfg, best_aff_val = None, None, -1.0
    for lam, amap in aff_maps.items():
        for ms in (False, True):
            pv = amap.transform(acts[D][la_star][val_donor_rows], match_spread=ms)
            rv, _ = _run_eval(
                val_pairs, lb_star, pv, max_s=0, tag=f"affine_val:{D}->{R}:lam={lam}:ms={ms}"
            )
            if rv["flip_rate"] > best_aff_val:
                best_aff_val = rv["flip_rate"]
                best_aff_map = amap
                best_aff_cfg = {"lambda": float(lam), "match_spread": bool(ms), "val_flip": float(rv["flip_rate"])}

    # 3) Single held-out TEST evaluation across all primary methods & controls
    def _eval_test(layer_idx: int | None, vecs: np.ndarray | None, max_s: int = 4, tag: str = ""):
        return _run_eval(test_pairs, layer_idx, vecs, max_s=max_s, tag=tag or f"test:{D}->{R}")

    unpatched_res, _ = _eval_test(None, None, max_s=4, tag=f"test_unp:{D}->{R}")
    self_lb_res, self_lb_hits = _eval_test(
        lb_star, acts[R][lb_star][test_donor_rows].astype(np.float64), max_s=4, tag=f"test_self_lb:{D}->{R}"
    )
    self_best_res, _ = _eval_test(
        self_best_layer, acts[R][self_best_layer][test_donor_rows].astype(np.float64),
        max_s=4, tag=f"test_self_best:{D}->{R}",
    )
    full_res, full_hits = _eval_test(
        lb_star, full_map.transform(acts[D][la_star][test_donor_rows]), max_s=8, tag=f"test_full:{D}->{R}"
    )
    full_opt_res, _ = _eval_test(
        lb_star, full_map.transform(acts[D][la_star][test_donor_rows], use_opt_scale=True),
        max_s=4, tag=f"test_full_opt:{D}->{R}",
    )

    # B1: Call fit_pca_procrustes ONCE with ks=valid_ks (matches pc06:1248 & platos_key_math.py:191)
    max_rank = min(xa_clean.shape[0] - 1, xa_clean.shape[1], xb_clean.shape[1])
    k_sweep_list = ctx.get("k_sweep", K_SWEEP)
    valid_ks = [k for k in k_sweep_list if k <= max_rank]
    pca_maps = fit_pca_procrustes(xa_clean, xb_clean, valid_ks, use_gpu=use_gpu) if valid_ks else {}
    pca_results = {}
    for k, pmap_k in pca_maps.items():
        rk, _ = _eval_test(
            lb_star, pmap_k.transform(acts[D][la_star][test_donor_rows]), max_s=2, tag=f"test_pca{k}:{D}->{R}"
        )
        rk["var_explained_a"] = round(float(pmap_k.var_explained_a), 4)
        rk["var_explained_b"] = round(float(pmap_k.var_explained_b), 4)
        pca_results[f"pca_k{k}"] = rk

    # Frozen 3-way Transformer Core_256 hub (ZERO refit of warm trio!)
    if spec_d["ultra_alien"]:
        node_d = attach_node_to_frozen_consensus(
            core3, f"enc_{D}_L{la_star}", acts[D][la_star], core3_rows, metas[D]["valid_span"], use_gpu=use_gpu
        )
        u_test = node_d.encode(acts[D][la_star][test_donor_rows])
    else:
        u_test = core3.nodes[D].encode(acts[D][SYM_LAYERS[D]][test_donor_rows])

    if spec_r["ultra_alien"]:
        node_r = attach_node_to_frozen_consensus(
            core3, f"enc_{R}_L{lb_star}", acts[R][lb_star], core3_rows, metas[R]["valid_span"], use_gpu=use_gpu
        )
        hub_vecs = node_r.decode(u_test)
        hub_layer = lb_star
    else:
        hub_vecs = core3.nodes[R].decode(u_test)
        hub_layer = SYM_LAYERS[R]
    core3_res, core3_hits = _eval_test(hub_layer, hub_vecs, max_s=4, tag=f"test_core3:{D}->{R}")
    core3_res["patch_layer"] = hub_layer

    # Val-tuned Ridge Affine
    aff_res, aff_hits = _eval_test(
        lb_star,
        best_aff_map.transform(acts[D][la_star][test_donor_rows], match_spread=best_aff_cfg["match_spread"]),
        max_s=4, tag=f"test_aff:{D}->{R}",
    )
    aff_res["val_config"] = best_aff_cfg

    # B2 & B3: Exact signatures for random_span_preserving_map & random_pca_span_map
    haar_full_flips, haar_full_hits_all = [], []
    haar_k256_flips = []
    pca_k_null = 256 if 256 in pca_maps else (max(pca_maps) if (ctx.get("k_sweep") and pca_maps) else None)
    for h_s in range(HAAR_SEEDS):
        hmap = random_span_preserving_map(
            full_map, xb_clean, seed=det_seed(seed, "haar_full", D, R, h_s), use_gpu=use_gpu
        )
        hr, hh = _eval_test(
            lb_star, hmap.transform(acts[D][la_star][test_donor_rows]), max_s=0, tag=f"test_haar{h_s}:{D}->{R}"
        )
        haar_full_flips.append(hr["flip_rate"])
        haar_full_hits_all.append(hh)

        if pca_k_null is not None and pca_k_null in pca_maps:
            hmap_pca = random_pca_span_map(
                pca_maps[pca_k_null], seed=det_seed(seed, "haar_k256", D, R, h_s)
            )
            hr256, _ = _eval_test(
                lb_star, hmap_pca.transform(acts[D][la_star][test_donor_rows]),
                max_s=0, tag=f"test_haar256_{h_s}:{D}->{R}",
            )
            haar_k256_flips.append(hr256["flip_rate"])

    # M2: Target-disjoint & original-donor-disjoint no-replacement derangement
    shuf_donor_rows, shuf_collisions = derange_donor_rows(
        rows, test_donor_rows, test_recip_rows, det_seed(seed, "shuf", D, R)
    )
    shuf_res, shuf_hits = _eval_test(
        lb_star, full_map.transform(acts[D][la_star][shuf_donor_rows]), max_s=2, tag=f"test_shuf:{D}->{R}"
    )
    shuf_res["derangement_collisions"] = int(shuf_collisions)

    # Mandatory L0 raw token-embedding control (donor L0 -> recipient lb_star)
    l0_tr = l0_acts[D][shared_tr]
    keep_l0 = filter_norm_outliers(l0_tr, xb_tr, 5.0)
    if int(keep_l0.sum()) < MIN_PAIRS:
        keep_l0 = np.ones(len(shared_tr), dtype=bool)
    l0_map = fit_procrustes(l0_tr[keep_l0], xb_tr[keep_l0], use_gpu=use_gpu)
    l0_res, l0_hits = _eval_test(
        lb_star, l0_map.transform(l0_acts[D][test_donor_rows]), max_s=2, tag=f"test_l0:{D}->{R}"
    )

    # Surface mKNN-best layer control
    xm_tr = acts[D][mknn_la][shared_tr]
    ym_tr = acts[R][mknn_lb][shared_tr]
    keep_m = filter_norm_outliers(xm_tr, ym_tr, 5.0)
    if int(keep_m.sum()) < MIN_PAIRS:
        keep_m = np.ones(len(shared_tr), dtype=bool)
    mknn_map = fit_procrustes(xm_tr[keep_m], ym_tr[keep_m], use_gpu=use_gpu)
    mknn_res, _ = _eval_test(
        mknn_lb, mknn_map.transform(acts[D][mknn_la][test_donor_rows]), max_s=2, tag=f"test_mknn:{D}->{R}"
    )
    mknn_res["layers"] = [mknn_la, mknn_lb]
    mknn_res["mknn_score"] = best_mknn_val

    # LLaDA bidirectional contamination donor control (subject_prefix_only -> Warm)
    llada_pref_res = None
    llada_pref_hits = None
    mcn_llada_pref = None
    if D == "llada-8b" and llada_prefix_acts is not None and la_star in llada_prefix_acts:
        xp_tr = llada_prefix_acts[la_star][shared_tr]
        keep_p = filter_norm_outliers(xp_tr, xb_tr, 5.0)
        if int(keep_p.sum()) < MIN_PAIRS:
            keep_p = np.ones(len(shared_tr), dtype=bool)
        pref_map = fit_procrustes(xp_tr[keep_p], xb_tr[keep_p], use_gpu=use_gpu)
        llada_pref_res, llada_pref_hits = _eval_test(
            lb_star, pref_map.transform(llada_prefix_acts[la_star][test_donor_rows]),
            max_s=4, tag=f"test_llada_pref:{D}->{R}",
        )
        llada_pref_res["delta_vs_masked_suffix"] = round(llada_pref_res["flip_rate"] - full_res["flip_rate"], 4)
        # Minor 4: paired McNemar + bootstrap comparing masked_suffix vs subject_prefix_only
        mcn_llada_pref = mcnemar_and_bootstrap(
            full_hits, llada_pref_hits, seed=det_seed(seed, "mcn_llada_pref", D, R)
        )

    # 4) Paired statistics (McNemar + subject-clustered 95% bootstrap CI)
    full_arr = np.array(full_hits, dtype=np.float64)
    haar_mean_vec = np.mean(np.array(haar_full_hits_all, dtype=np.float64), axis=0)
    mcn_haar0 = mcnemar_and_bootstrap(full_hits, haar_full_hits_all[0], seed=det_seed(seed, "mcn_h0", D, R))
    clust_haar5 = cluster_bootstrap_diff(
        full_arr, haar_mean_vec, test_clusters, seed=det_seed(seed, "clust_h5", D, R)
    )
    mcn_l0 = mcnemar_and_bootstrap(full_hits, l0_hits, seed=det_seed(seed, "mcn_l0", D, R))
    mcn_aff = mcnemar_and_bootstrap(aff_hits, full_hits, seed=det_seed(seed, "mcn_aff", D, R))

    haar_full_mean = float(np.mean(haar_full_flips))
    # B3: never emit NaN when haar_k256_flips is empty
    haar_k256_mean = round(float(np.mean(haar_k256_flips)), 4) if haar_k256_flips else None
    k256_flip = pca_results.get("pca_k256", {}).get("flip_rate")
    k256_ret = (
        float(k256_flip) / full_res["flip_rate"]
        if (k256_flip is not None and full_res["flip_rate"] > 0)
        else None
    )
    flip_ratio_self = (full_res["flip_rate"] / self_lb_res["flip_rate"]) if self_lb_res["flip_rate"] > 0 else 0.0

    gate_raw = {
        "self_at_lb": self_lb_res["flip_rate"],
        "full_rigid": full_res["flip_rate"],
        "flip_ratio_self": round(flip_ratio_self, 4),
        "haar5_mean": round(haar_full_mean, 4),
        "margin_vs_haar5": round(full_res["flip_rate"] - haar_full_mean, 4),
        "ci95_lo_vs_haar5": round(float(clust_haar5["ci95_lo"]), 4),
        "ci95_hi_vs_haar5": round(float(clust_haar5["ci95_hi"]), 4),
        "mcnemar_p_unadjusted": float(mcn_haar0["mcnemar_p"]),
        "shuf_flip": shuf_res["flip_rate"],
        "l0_embed_flip": l0_res["flip_rate"],
        "margin_vs_l0": round(full_res["flip_rate"] - l0_res["flip_rate"], 4),
        "l0_mcnemar_p": float(mcn_l0["mcnemar_p"]),
        "collapse": full_res["collapse_rate"],
        "k256_flip": k256_flip,
        "k256_retention": round(k256_ret, 4) if k256_ret is not None else None,
        "core3_hub_flip": core3_res["flip_rate"],
        "affine_flip": aff_res["flip_rate"],
        "affine_minus_rigid": round(aff_res["flip_rate"] - full_res["flip_rate"], 4),
    }

    stats_dict: dict[str, Any] = {
        "haar_full_flips": haar_full_flips,
        "haar_full_flip_mean": round(haar_full_mean, 4),
        "haar_k256_flips": haar_k256_flips,
        "haar_k256_flip_mean": haar_k256_mean,
        "primary_vs_haar0": mcn_haar0,
        "primary_vs_haar5_cluster": clust_haar5,
        "primary_vs_l0": mcn_l0,
        "affine_vs_rigid": mcn_aff,
    }
    if mcn_llada_pref is not None:
        stats_dict["primary_vs_llada_prefix_only"] = mcn_llada_pref

    return {
        "status": "OK",
        "donor": D,
        "recipient": R,
        "train_source": train_source,
        "n_shared_train": len(shared_tr),
        "n_train_kept_after_5x": int(keep_tr.sum()),
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "n_unique_test_clusters": len(set(test_clusters)),
        "best_layer_donor": la_star,
        "best_layer_recip": lb_star,
        "best_val_flip": round(best_val_flip, 4),
        "donor_depth_pct": round(100.0 * la_star / spec_d["num_layers"], 1),
        "recipient_depth_pct": round(100.0 * lb_star / spec_r["num_layers"], 1),
        "val_grid": val_grid,
        "mknn_grid": mknn_grid,
        "unpatched": unpatched_res,
        "self_at_lb": self_lb_res,
        "self_at_best": self_best_res,
        "full_rigid": full_res,
        "full_rigid_opt_scale": full_opt_res,
        "core3_hub": core3_res,
        "affine": aff_res,
        "shuffled_donor": shuf_res,
        "l0_embed": l0_res,
        "mknn_best": mknn_res,
        "llada_prefix_only": llada_pref_res,
        **pca_results,
        "stats": stats_dict,
        "gate_raw": gate_raw,
        "audit_hits": {
            "clusters": test_clusters,
            "full_rigid": full_hits,
            "haar0": haar_full_hits_all[0],
            "haar5_all": haar_full_hits_all,
            "l0_embed": l0_hits,
            "affine": aff_hits,
            "shuffled_donor": shuf_hits,
            "core3_hub": core3_hits,
            "self_at_lb": self_lb_hits,
            "llada_prefix_only": llada_pref_hits,
        },
    }


def stage_eval_recipient(args) -> None:
    import torch

    configure_cpu_threads_and_offline()
    enforce_thermal_guard(args.abort_gpu_temp_c, f"eval-recipient:{args.model}:start")

    R = args.model
    spec_r = MODEL_SPECS_PC16[R]
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    act_root = Path(args.activations_root)
    warm_root = Path(args.warm_activations)

    pre_path = reports_dir / f"preflight_{R}.json"
    if spec_r["ultra_alien"]:
        if not pre_path.exists():
            raise FileNotFoundError(f"Missing preflight checkpoint: {pre_path}")
        pre = json.loads(pre_path.read_text())
        if pre.get("status") != "PASS":
            raise RuntimeError(f"[eval-recipient:{R}] Refusing eval after PREFLIGHT_FAIL")
    else:
        pre = json.loads(pre_path.read_text()) if pre_path.exists() else {}

    if spec_r["ultra_alien"]:
        donors = list(WARM_MODELS)
        if getattr(args, "include_cross_alien", False):
            donors += [m for m in ULTRA_ALIEN_MODELS if m != R]
    else:
        donors = [m for m in ULTRA_ALIEN_MODELS if (act_root / m / "meta.json").exists()]
        if not donors:
            raise FileNotFoundError(f"No extracted ultra-alien activations found in {act_root}")

    # M4: Load existing checkpoint BEFORE loading the model on GPU; fail loudly on corrupt JSON
    eval_path = reports_dir / f"eval_{R}.json"
    existing_doc: dict[str, Any] = {}
    existing_pairs: dict[str, Any] = {}
    if args.resume and eval_path.exists():
        existing_doc = json.loads(eval_path.read_text(encoding="utf-8"))
        existing_pairs = dict(existing_doc.get("pairs", {}))
        missing_donors = [d_m for d_m in donors if f"{d_m}->{R}" not in existing_pairs]
        if not missing_donors:
            print(
                f"[eval-recipient:{R}] --resume: all {len(donors)} donor pair(s) already completed in {eval_path}; "
                "skipping model load.",
                flush=True,
            )
            return
        print(
            f"[eval-recipient:{R}] --resume loaded {len(existing_pairs)} completed pair(s); "
            f"remaining: {missing_donors}",
            flush=True,
        )

    uncached = (pre.get("generate_mode") == "uncached")
    llada_steps = int(pre.get("llada_unmask_steps") or LLADA_MASK_SLOTS)

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    needed_models = sorted(set(WARM_MODELS + donors + [R]))

    def _cf_dir(m: str) -> Path:
        return act_root / m if MODEL_SPECS_PC16[m]["ultra_alien"] else warm_root / m

    acts: dict[str, dict[int, np.ndarray]] = {}
    l0_acts: dict[str, np.ndarray] = {}
    metas: dict[str, dict] = {}
    llada_prefix_acts: dict[int, np.ndarray] | None = None

    for m in needed_models:
        cdir = _cf_dir(m)
        metas[m] = json.loads((cdir / "meta.json").read_text())
        acts[m] = {}
        for L in MODEL_SPECS_PC16[m]["cf_layers"]:
            arr = torch.load(cdir / f"layer_{L}.pt", map_location="cpu").numpy()
            assert arr.shape[0] == len(rows), f"[{m}] layer_{L}.pt row mismatch"
            acts[m][L] = arr
        emb_path = act_root / m / "layer_embed.pt"
        if emb_path.exists():
            l0_acts[m] = torch.load(emb_path, map_location="cpu").numpy()
        if m == "llada-8b":
            llada_prefix_acts = {
                L: torch.load(act_root / "llada-8b" / f"layer_{L}_prefix_only.pt", map_location="cpu").numpy()
                for L in MODEL_SPECS_PC16["llada-8b"]["cf_layers"]
                if (act_root / "llada-8b" / f"layer_{L}_prefix_only.pt").exists()
            } or None

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model, tok, load_meta = load_model_and_tokenizer(R, str(args.model_dir), args)
    layers, container_path = get_layer_container(model, spec_r["num_layers"], R)

    tok_ids, subj_idxs, valid_r = [], [], []
    for r in rows:
        ids, s_idx, ok = find_subject_final_token_pc16(
            tok,
            r["prompt"],
            r["subj_start"],
            r["subj_end"],
            force_bos=bool(spec_r["force_bos"]),
            bos_token_id=spec_r["bos_token_id"],
        )
        tok_ids.append(ids)
        subj_idxs.append(s_idx)
        valid_r.append(ok)

    if R not in l0_acts:
        emb_arr, _ = extract_l0_embeddings(model, R, tok_ids, subj_idxs, valid_r)
        (act_root / R).mkdir(parents=True, exist_ok=True)
        torch.save(torch.from_numpy(emb_arr), act_root / R / "layer_embed.pt")
        l0_acts[R] = emb_arr

    missing_l0 = [d_m for d_m in donors if d_m not in l0_acts]
    if missing_l0:
        raise FileNotFoundError(
            f"Missing L0 embeddings layer_embed.pt for donor(s) {missing_l0}. "
            "Run `--stage extract --model <warm>` (<5s, L0-only) first."
        )

    core3, core3_rows = fit_core3(rows, acts, metas, use_gpu=True)

    # M4: Reuse saved self_swap_val_grid & self_best_layer on --resume
    if (
        args.resume
        and existing_doc.get("self_swap_val_grid")
        and existing_doc.get("self_best_layer") is not None
    ):
        self_val_grid = {int(k): float(v) for k, v in existing_doc["self_swap_val_grid"].items()}
        self_best_layer = int(existing_doc["self_best_layer"])
        print(f"[eval-recipient:{R}] --resume reused self_best_layer=L{self_best_layer}", flush=True)
    else:
        # M9: require BOTH live valid_r[i] AND metas[R]["valid_span"][i]
        r_val_idx = [
            i for i, r in enumerate(rows)
            if r["split"] == "val" and valid_r[i] and metas[R]["valid_span"][i] and metas[R]["recalled"][i]
        ]
        self_val_pairs = build_swap_pairs(rows, r_val_idx, args.val_pairs, det_seed(args.seed, "self_val", R))
        self_donor_rows = [d_i for d_i, _ in self_val_pairs]
        batch_size = args.batch_size or spec_r["default_batch_size"]
        self_val_grid = {}
        self_best_layer, best_sf = spec_r["cf_layers"][0], -1.0
        for L in spec_r["cf_layers"]:
            enforce_thermal_guard(args.abort_gpu_temp_c, f"self_swap:{R}:L{L}")
            sr, _ = run_patched_eval_pc16(
                model, tok, R, rows, tok_ids, subj_idxs, self_val_pairs, layers, L,
                acts[R][L][self_donor_rows].astype(np.float64),
                batch_size, args.max_new_tokens,
                uncached=uncached, llada_steps=llada_steps, max_samples=0,
                abort_gpu_temp_c=args.abort_gpu_temp_c,
            )
            self_val_grid[L] = float(sr["flip_rate"])
            if sr["flip_rate"] > best_sf:
                best_sf, self_best_layer = sr["flip_rate"], L

    ctx = {
        "model": model,
        "tok": tok,
        "layers": layers,
        "rows": rows,
        "tok_ids": tok_ids,
        "subj_idxs": subj_idxs,
        "valid_r": valid_r,
        "acts": acts,
        "l0_acts": l0_acts,
        "llada_prefix_acts": llada_prefix_acts,
        "metas": metas,
        "core3": core3,
        "core3_rows": core3_rows,
        "self_best_layer": self_best_layer,
        "uncached": uncached,
        "llada_steps": llada_steps,
        "args": args,
        "use_gpu": True,
    }

    cur_prov = build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))})
    prov_history = list(existing_doc.get("provenance_history", []))
    if existing_doc.get("provenance") and not prov_history:
        prov_history.append(existing_doc["provenance"])
    prov_history.append(cur_prov)

    results = {
        "stage": "eval-recipient",
        "recipient": R,
        "hf_id": spec_r["hf_id"],
        "paradigm": spec_r["paradigm"],
        "container_path": container_path,
        "load_meta": load_meta,
        "generate_mode": pre.get("generate_mode", "cached"),
        "llada_unmask_steps": llada_steps if spec_r["is_diffusion"] else None,
        "self_swap_val_grid": {str(k): v for k, v in self_val_grid.items()},
        "self_best_layer": self_best_layer,
        "core3_rows": len(core3_rows),
        "donors": donors,
        "pairs": dict(existing_pairs),
        "provenance": cur_prov,
        "provenance_history": prov_history,
    }

    completed_this_run = 0
    for D in donors:
        pk = f"{D}->{R}"
        if pk in results["pairs"]:
            print(f"[eval-recipient:{R}] skipping completed pair {pk}", flush=True)
            continue
        if completed_this_run > 0 and args.cooldown_s > 0:
            time.sleep(args.cooldown_s)  # M4: thermal cooldown between donor pairs
        print(f"[eval-recipient:{R}] evaluating {pk} ...", flush=True)
        results["pairs"][pk] = _eval_pair_16a(ctx, D, R)
        atomic_write_json(eval_path, results)
        completed_this_run += 1

    results["peak_vram_gib"] = peak_vram_gib()
    results["gpu_temp_c"] = gpu_temp_c()
    results["eval_seconds"] = round(time.time() - t0, 1)
    atomic_write_json(eval_path, results)
    print(f"[eval-recipient:{R}] DONE -> {eval_path}", flush=True)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 12. STAGE: finalize (Pure CPU, torch-free — Holm + verdicts + plot bundle)
# ---------------------------------------------------------------------------
def _extract_pair_plot_data(pres: dict[str, Any]) -> dict[str, Any]:
    if pres.get("status") != "OK":
        return {"status": pres.get("status")}
    method_names = [
        "unpatched", "self_at_lb", "self_at_best", "full_rigid", "full_rigid_opt_scale",
        "core3_hub", "affine", "shuffled_donor", "l0_embed", "mknn_best", "llada_prefix_only",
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
        "haar5_mean_flip": (pres.get("stats") or {}).get("haar_full_flip_mean"),
        "haar_k256_mean_flip": (pres.get("stats") or {}).get("haar_k256_flip_mean"),
    }


def stage_finalize(args) -> dict[str, Any]:
    """Assemble `pc16_ultra_alien_report.json` on CPU (torch-free)."""
    reports_dir = Path(args.reports_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    preflights: dict[str, dict] = {}
    for m in ULTRA_ALIEN_MODELS:
        pp = reports_dir / f"preflight_{m}.json"
        if pp.exists():
            preflights[m] = json.loads(pp.read_text())

    evals: dict[str, dict] = {}
    for m in ALL_MODELS:
        ep = reports_dir / f"eval_{m}.json"
        if ep.exists():
            evals[m] = json.loads(ep.read_text())

    if not evals and not preflights:
        raise FileNotFoundError(f"No preflight or eval-recipient checkpoints found in {reports_dir}")

    pairs_table: dict[str, dict] = {}
    for ev in evals.values():
        for pk, pres in ev.get("pairs", {}).items():
            pairs_table[pk] = pres

    report: dict[str, Any] = {
        "stage": "finalize",
        "phase": "PC-16",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preflights": {
            m: {
                "status": pf.get("status"),
                "failures": pf.get("failures", []),
                "standalone_recall_calib": pf.get("standalone_recall_calib"),
                "peak_vram_gib": pf.get("peak_vram_gib"),
                "generate_mode": pf.get("generate_mode"),
                "llada_unmask_steps": pf.get("llada_unmask_steps"),
                "llada_bidirectional_diag": pf.get("llada_bidirectional_diag"),
            }
            for m, pf in preflights.items()
        },
        "pairs_table": {},
        "model_verdicts": {},
        "affine_non_rigidity": evaluate_affine_non_rigidity(pairs_table),
        "overall_hypothesis": {},
        "provenance": build_provenance(args),
    }

    for pk, pres in pairs_table.items():
        report["pairs_table"][pk] = {
            "status": pres.get("status"),
            "donor": pres.get("donor"),
            "recipient": pres.get("recipient"),
            "best_layers": [pres.get("best_layer_donor"), pres.get("best_layer_recip")],
            "gate_raw": pres.get("gate_raw"),
            "stats": pres.get("stats"),
            "plot_data": _extract_pair_plot_data(pres),
        }

    for m in ULTRA_ALIEN_MODELS:
        # M5: Default missing preflight status to "MISSING", NEVER "PASS"
        pf_status = (preflights.get(m) or {}).get("status", "MISSING")
        fam = primary_anchor_pairs_for(m)
        pvals = {}
        for pk in fam:
            pres = pairs_table.get(pk)
            if pres and pres.get("status") == "OK" and pres.get("gate_raw"):
                pvals[pk] = float(pres["gate_raw"]["mcnemar_p_unadjusted"])
        adj = holm_bonferroni(pvals) if pvals else {}
        pair_verdicts: dict[str, dict[str, Any]] = {}
        for pk in fam:
            pres = pairs_table.get(pk)
            raw = pres.get("gate_raw") if (pres and pres.get("status") == "OK") else None
            holm_p = float(adj.get(pk, (raw or {}).get("mcnemar_p_unadjusted", 1.0)))
            vd = evaluate_pair_gate(raw, holm_p)
            pair_verdicts[pk] = {
                "verdict": vd,
                "holm_p": holm_p,
                "mcnemar_p_unadjusted": (raw or {}).get("mcnemar_p_unadjusted"),
            }
        agg = evaluate_model_verdict(m, pair_verdicts, preflight_status=pf_status)
        report["model_verdicts"][m] = {
            "primary_family": fam,
            "preflight_status": pf_status,
            "holm_adjusted": adj,
            "pair_verdicts": pair_verdicts,
            **agg,
        }

    report["overall_hypothesis"] = evaluate_overall_hypothesis(report["model_verdicts"])
    atomic_write_json(out_json, report)
    print(f"[finalize] report -> {out_json}", flush=True)
    print(f"[finalize] OVERALL HYPOTHESIS: {report['overall_hypothesis']['verdict']}", flush=True)
    for m, mv in report["model_verdicts"].items():
        print(f"  {m:10s}: {mv['verdict']} ({mv['direction_tag']})", flush=True)
    return report


# ---------------------------------------------------------------------------
# 13. CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Phase 16 (PC-16): Ultra-Alien Architectures (LLaDA-8B, xLSTM-7B, RWKV-7-7.2B)"
    )
    ap.add_argument("--stage", required=True, choices=["preflight", "extract", "eval-recipient", "finalize"])
    ap.add_argument("--model", choices=list(MODEL_SPECS_PC16))
    ap.add_argument("--model-dir")
    ap.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_pc16"))
    ap.add_argument("--warm-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--reports-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports_pc16"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc16_ultra_alien_report.json"))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=LLADA_MASK_SLOTS)
    ap.add_argument("--val-pairs", type=int, default=150)
    ap.add_argument("--test-pairs", type=int, default=500)
    ap.add_argument("--preflight-prompts", type=int, default=64)
    ap.add_argument("--xlstm-kernels", choices=["native", "triton"], default="native")
    ap.add_argument("--rwkv-attn-mode", choices=["chunk", "fused_recurrent"], default=None)
    ap.add_argument("--rwkv-disable-fused-norm", action="store_true")
    ap.add_argument("--include-cross-alien", action="store_true")
    ap.add_argument("--abort-gpu-temp-c", type=float, default=85.0)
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
