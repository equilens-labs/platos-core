#!/usr/bin/env python3
"""
Phase 9 (PC-09): Large-Scale Core Scaling Law (14B / 30B-A3B MoE / 32B) &
128-Expert Sparse MoE Universality.

Pre-registered plan: docs/phase9-plan.md.

Two pre-registered tracks:
  * Track 9A — Large-Scale Core Scaling Law (0.5B -> 32B Dense + iso-width
    natural experiment 3B [d=2048, 3B] vs 30B-A3B [d=2048, 30.5B] vs
    14B [d=5120, 14.7B] vs 32B [d=5120, 32.5B]):
    - Uncensored PCA rank sweep k in {32, 64, 128, 256, 384, 512, 768, 1024,
      1536, 2048, full} on BOTH all_train and recall-selected joint pools so
      k_85 is never right-censored at d=5120.
    - Formal 4-way pre-registered rank-law classifier distinguishing
      FIXED_TASK_CEILING vs WIDTH_SCALING vs CAPACITY_SCALING.
    - Weak-to-strong (0.5B/3B/7B/8B -> 14B/32B) and strong-to-weak
      (14B/32B -> Llama-8B/Qwen-7B) transfer, frozen 3-way Core_256 hub
      (zero refit), and val-tuned Ridge Affine non-rigid distortion check.

  * Track 9B — 128-Expert Sparse MoE Universality (Qwen3-30B-A3B-Base,
    48L, d=2048, 128 experts / 8 active per token, 30.5B total / 3.3B active):
    - Depth sweep (surface mKNN vs causal val flip rate across 10 layers
      [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]) with within-1SE plateau reporting.
    - Bidirectional transfer vs Llama-3.1-8B, Mistral-7B-v0.3, Qwen2.5-7B
      (plus Qwen2.5-14B / Qwen2.5-32B and iso-width Qwen2.5-3B -> 30B-A3B).
    - Full-rank rigid, uncensored k-sweep + k=256 retention, frozen 3-way
      dense Transformer Core_256 hub (zero refit), val-tuned Ridge Affine,
      5-seed span-preserving & rank-matched Haar nulls, target- & subject-
      disjoint shuffled-donor control (with logged violation/fallback audit),
      8-token coherence degeneracy check (n=40), two-way + one-way cluster
      bootstrap CIs, and Holm-Bonferroni correction.

Systems architecture:
  * BlockStreamingEngine: bit-exact layer-by-layer GPU streaming for 14B–32B
    BF16 weights (28–62 GiB in CPU RAM -> 1 layer at a time on RTX 3090 24 GiB,
    peak VRAM < 6 GiB) with CPU-offloaded per-layer DynamicCache matching
    transformers 5.25.0 Qwen2Model and Qwen3MoeModel line-for-line, plus
    exact prefix pruning during --stage extract and multi-config chunk batching
    during --stage depth-sweep / --stage eval-recipient.

CLI stages:
  --stage extract        --model <key> --model-dir <path>
  --stage depth-sweep    --model <key> --model-dir <path>
  --stage eval-recipient --model <key> --model-dir <path>
  --stage finalize

Hardware target: single 24 GiB GPU (>= 64 GiB CPU RAM for 30B/32B streaming).
Run under OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1 with the built-in --abort-gpu-temp-c thermal guard.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
try:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )
except ImportError:  # pragma: no cover
    transformers = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    DynamicCache = None  # type: ignore
    create_causal_mask = None  # type: ignore
    create_sliding_window_causal_mask = None  # type: ignore

# Ensure sibling scripts in scripts/ are importable regardless of CWD
_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from platos_core import platos_key_math
import wf24_platos_key_phase1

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
    two_way_cluster_bootstrap_diff,
)
from wf24_platos_key_phase1 import (
    build_swap_pairs,
    find_subject_final_token,
    is_collapsed,
    matches_target,
    sha256_file,
)

SEED_DEFAULT = 20261209

# ---------------------------------------------------------------------------
# 1. Model registry & pre-registered experiment matrix
# ---------------------------------------------------------------------------
MODEL_SPECS_PC09: dict[str, dict] = {
    # --- New PC-09 large & sparse MoE models (streamed via BlockStreamingEngine) ---
    "qwen25-14b": {
        "hf_id": "Qwen/Qwen2.5-14B@97e1e76335b7",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 48,
        "hidden_size": 5120,
        "intermediate_size": 13824,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "total_params_b": 14.7,
        "active_params_b": 14.7,
        "cf_layers": [4, 8, 12, 16, 20, 24, 28, 32, 36, 40],  # 8.3% .. 83.3%
        "stream_layers": True,
        "activation_source": "pc09",
        "default_chunk_size": 2048,
        "default_micro_batch": 64,
    },
    "qwen3-30b-a3b-base": {
        "hf_id": "Qwen/Qwen3-30B-A3B-Base@1b75feb79f60",
        "arch": "Qwen3MoeForCausalLM",
        "is_moe": True,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_layers": 48,
        "hidden_size": 2048,
        "intermediate_size": 768,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "total_params_b": 30.5,
        "active_params_b": 3.3,
        "cf_layers": [4, 8, 12, 16, 20, 24, 28, 32, 36, 40],  # 8.3% .. 83.3%
        "stream_layers": True,
        "activation_source": "pc09",
        "default_chunk_size": 2048,
        "default_micro_batch": 64,
    },
    "qwen25-32b": {
        "hf_id": "Qwen/Qwen2.5-32B@1818d35814b8",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 64,
        "hidden_size": 5120,
        "intermediate_size": 27648,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "total_params_b": 32.5,
        "active_params_b": 32.5,
        "cf_layers": [6, 12, 16, 20, 24, 28, 34, 40, 46, 52],  # 9.4% .. 81.2%
        "stream_layers": True,
        "activation_source": "pc09",
        "default_chunk_size": 1536,
        "default_micro_batch": 48,
    },
    # --- Warm Phase 1 anchor models (GPU-resident 7B-8B, cached activations) ---
    "llama31-8b": {
        "hf_id": "NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8",
        "arch": "LlamaForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 32,
        "hidden_size": 4096,
        "total_params_b": 8.0,
        "active_params_b": 8.0,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "stream_layers": False,
        "activation_source": "phase1",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
    "mistral-7b-v03": {
        "hf_id": "mistralai/Mistral-7B-v0.3@caa1feb0e54d",
        "arch": "MistralForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 32,
        "hidden_size": 4096,
        "total_params_b": 7.2,
        "active_params_b": 7.2,
        "cf_layers": [1, 2, 5, 7, 9, 11, 13, 15, 17],
        "stream_layers": False,
        "activation_source": "phase1",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
    "qwen25-7b": {
        "hf_id": "Qwen/Qwen2.5-7B@d14972939875",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 28,
        "hidden_size": 3584,
        "total_params_b": 7.6,
        "active_params_b": 7.6,
        "cf_layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],
        "stream_layers": False,
        "activation_source": "phase1",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
    # --- Warm PC-05 donor-only scale-ladder models (cached activations) ---
    "qwen25-05b": {
        "hf_id": "Qwen/Qwen2.5-0.5B@060db6499f32",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 24,
        "hidden_size": 896,
        "total_params_b": 0.49,
        "active_params_b": 0.49,
        "cf_layers": [1, 2, 3, 5, 7, 9, 10, 12, 14],
        "stream_layers": False,
        "activation_source": "pc05",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
    "qwen25-15b": {
        "hf_id": "Qwen/Qwen2.5-1.5B@8faed761d45a",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 28,
        "hidden_size": 1536,
        "total_params_b": 1.54,
        "active_params_b": 1.54,
        "cf_layers": [1, 2, 4, 6, 8, 10, 12, 14, 16],
        "stream_layers": False,
        "activation_source": "pc05",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
    "qwen25-3b": {
        "hf_id": "Qwen/Qwen2.5-3B@3aab1f1954e9",
        "arch": "Qwen2ForCausalLM",
        "is_moe": False,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "num_layers": 36,
        "hidden_size": 2048,
        "total_params_b": 3.09,
        "active_params_b": 3.09,
        "cf_layers": [1, 2, 5, 8, 10, 13, 15, 18, 21],
        "stream_layers": False,
        "activation_source": "pc05",
        "default_chunk_size": 2048,
        "default_micro_batch": 32,
    },
}

PC09_NEW_MODELS = ["qwen25-14b", "qwen3-30b-a3b-base", "qwen25-32b"]
WARM_HUB_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
SYM_LAYERS = {"qwen25-7b": 12, "llama31-8b": 7, "mistral-7b-v03": 9}

# Uncensored PCA bottleneck sweep (never right-censored at d=5120!)
K_SWEEP_LARGE = [32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048]
AFFINE_LAMBDAS = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
HAAR_SEEDS = 5
COHERENCE_N = 40
COHERENCE_MAX_NEW_TOKENS = 8

# Pre-registered recipient -> donors matrix
RECIPIENT_DONORS: dict[str, list[str]] = {
    # Unified 0.5B -> 32B dense + 30B-A3B MoE ladder into fixed warm anchor Llama-3.1-8B
    "llama31-8b": [
        "qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-7b",
        "qwen25-14b", "qwen25-32b", "qwen3-30b-a3b-base",
    ],
    # Replication ladder into fixed warm anchor Qwen2.5-7B
    "qwen25-7b": [
        "qwen25-05b", "qwen25-15b", "qwen25-3b",
        "qwen25-14b", "qwen25-32b", "qwen3-30b-a3b-base",
    ],
    # Third warm anchor for complete 3-way Sparse MoE outgoing family (+ 14B/32B diagnostic)
    "mistral-7b-v03": [
        "qwen3-30b-a3b-base", "qwen25-14b", "qwen25-32b",
    ],
    # Large dense recipients (weak-to-strong + MoE -> Dense)
    "qwen25-14b": [
        "llama31-8b", "qwen25-7b", "qwen25-3b", "qwen25-05b", "qwen3-30b-a3b-base",
    ],
    "qwen25-32b": [
        "llama31-8b", "qwen25-7b", "qwen25-3b", "qwen25-05b", "qwen3-30b-a3b-base",
    ],
    # 128-expert Sparse MoE recipient (bidirectional warm trio + iso-width 3B + 14B)
    "qwen3-30b-a3b-base": [
        "llama31-8b", "mistral-7b-v03", "qwen25-7b", "qwen25-3b", "qwen25-14b",
    ],
}

# Pairs evaluated on BOTH all_train AND joint conditions (for uncensored k_85 comparison)
BOTH_CONDITION_PAIRS: set[tuple[str, str]] = (
    {(d, "llama31-8b") for d in RECIPIENT_DONORS["llama31-8b"]}
    | {(d, "qwen25-7b") for d in RECIPIENT_DONORS["qwen25-7b"]}
    | {("qwen3-30b-a3b-base", "mistral-7b-v03")}
    | {("llama31-8b", "qwen25-14b"), ("qwen25-3b", "qwen25-14b")}
    | {("llama31-8b", "qwen25-32b"), ("qwen25-3b", "qwen25-32b")}
    | {("llama31-8b", "qwen3-30b-a3b-base"), ("qwen25-3b", "qwen3-30b-a3b-base")}
)

# Pre-registered Holm-Bonferroni primary families
TRACK_9A_PRIMARY_PAIRS = [
    "qwen25-14b->llama31-8b",
    "qwen25-14b->qwen25-7b",
    "llama31-8b->qwen25-14b",
    "qwen25-32b->llama31-8b",
    "qwen25-32b->qwen25-7b",
    "llama31-8b->qwen25-32b",
]
TRACK_9B_PRIMARY_PAIRS = [
    "qwen3-30b-a3b-base->llama31-8b",
    "qwen3-30b-a3b-base->mistral-7b-v03",
    "qwen3-30b-a3b-base->qwen25-7b",
    "llama31-8b->qwen3-30b-a3b-base",
    "mistral-7b-v03->qwen3-30b-a3b-base",
    "qwen25-7b->qwen3-30b-a3b-base",
]

DENSE_LADDER_DONORS_LLAMA = [
    "qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-7b", "qwen25-14b", "qwen25-32b",
]
DENSE_LADDER_DONORS_QWEN7B = [
    "qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-14b", "qwen25-32b",
]


# ---------------------------------------------------------------------------
# 2. Utility helpers (deterministic seeding, bit-packing, atomic IO, thermals)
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


def det_seed(base: int, *parts) -> int:
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def pack_bools(flags) -> dict:
    arr = np.asarray(flags, dtype=bool)
    return {
        "n": int(arr.size),
        "bitorder": "big",
        "hex": np.packbits(arr, bitorder="big").tobytes().hex(),
    }


def unpack_bools(packed: dict) -> np.ndarray:
    raw = bytes.fromhex(packed["hex"])
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder=packed.get("bitorder", "big"))
    return bits[: int(packed["n"])].astype(bool)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    os.replace(tmp, path)


def load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _sha256_of_module(mod) -> str:
    p = Path(mod.__file__)
    return sha256_file(p) if p.exists() else "missing"


def build_provenance(args, extra: dict | None = None) -> dict:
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
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        prov.update(extra)
    return prov


def gpu_temp_c() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


def maybe_abort_on_gpu_temp(abort_c: float | None, tracker: dict) -> None:
    t = gpu_temp_c()
    if t is None:
        return
    prev = tracker.get("gpu_temp_max_c")
    tracker["gpu_temp_max_c"] = t if prev is None else max(prev, t)
    if abort_c is not None and t >= abort_c:
        raise RuntimeError(f"GPU temperature {t:.1f} C reached abort threshold {abort_c:.1f} C")


def peak_vram_gib() -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    return 0.0


def _norm_stats(x: np.ndarray) -> dict:
    nrm = np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1)
    pos = nrm[nrm > 0]
    if pos.size == 0:
        return {
            "median": 0.0, "p99": 0.0, "max": 0.0,
            "threshold_5x_median": 0.0, "n_zero_norm": int((nrm == 0).sum()),
        }
    med = float(np.median(pos))
    return {
        "median": round(med, 4),
        "p99": round(float(np.percentile(pos, 99)), 4),
        "max": round(float(np.max(pos)), 4),
        "threshold_5x_median": round(5.0 * med, 4),
        "n_zero_norm": int((nrm == 0).sum()),
    }


def resolve_activation_dir(args, model_key: str) -> Path:
    src = MODEL_SPECS_PC09[model_key]["activation_source"]
    if src == "pc09":
        return Path(args.activations_root) / model_key
    if src == "phase1":
        return Path(args.warm_activations) / model_key
    if src == "pc05":
        return Path(args.pc05_activations) / model_key
    raise ValueError(f"Unknown activation_source {src!r} for {model_key}")


def load_model_meta_and_acts(args, model_key: str, layers: list[int] | None = None) -> tuple[dict, dict[int, np.ndarray]]:
    adir = resolve_activation_dir(args, model_key)
    meta = json.loads((adir / "meta.json").read_text())
    need = layers if layers is not None else MODEL_SPECS_PC09[model_key]["cf_layers"]
    acts = {}
    for L in need:
        acts[L] = torch.load(adir / f"layer_{L}.pt", map_location="cpu", weights_only=True).numpy()
    return meta, acts


# ---------------------------------------------------------------------------
# 3. BlockStreamingEngine — bit-exact layer-by-layer GPU streaming
# ---------------------------------------------------------------------------
def _move_mask_obj(mask_obj, device: torch.device):
    if mask_obj is None:
        return None
    if isinstance(mask_obj, dict):
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in mask_obj.items()}
    return mask_obj.to(device) if torch.is_tensor(mask_obj) else mask_obj


def _select_layer_mask(mask_obj, config, layer_idx: int, device: torch.device):
    if mask_obj is None:
        return None
    if isinstance(mask_obj, dict):
        layer_types = getattr(config, "layer_types", None)
        ltype = layer_types[layer_idx] if layer_types is not None else "full_attention"
        m = mask_obj.get(ltype, mask_obj.get("full_attention"))
    else:
        m = mask_obj
    return m.to(device) if torch.is_tensor(m) else m


def _move_cache_layer(cache_layer, device: torch.device) -> None:
    """Move a single transformers 5.x DynamicLayer / DynamicSlidingWindowLayer to device."""
    if not getattr(cache_layer, "is_initialized", False):
        return
    if getattr(cache_layer, "keys", None) is not None:
        cache_layer.keys = cache_layer.keys.to(device)
    if getattr(cache_layer, "values", None) is not None:
        cache_layer.values = cache_layer.values.to(device)
    cache_layer.device = device


def compute_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Standard PlatosCore mask-derived position_ids (matches wf24 / pc05 / pc06)."""
    pos = attention_mask.long().cumsum(-1) - 1
    pos.masked_fill_(attention_mask == 0, 1)
    return pos


class BlockStreamingEngine:
    """Bit-exact layer-by-layer GPU streaming engine for large causal LMs
    (Qwen2ForCausalLM, Qwen3MoeForCausalLM, LlamaForCausalLM, MistralForCausalLM).

    When stream_layers=True:
      - Keeps full model weights in CPU RAM (BF16).
      - Moves embed_tokens, each decoder layer L one-at-a-time, and norm+lm_head
        to `device` ONCE per chunk/step, running all mini-batches through layer L
        on GPU at 100% speed before returning layer L to CPU.
      - Maintains per-mini-batch CPU-offloaded transformers 5.25 DynamicCache for
        exact cached multi-token greedy decoding.
      - Computes causal attention masks & rotary position_embeddings ONCE per step
        before layer 0 mutates the cache, guaranteeing bit-exactness with
        standard `model.forward()`.

    When stream_layers=False:
      - Assumes model is already resident on `device` (warm 7B-8B anchors) and runs
        the exact same mask-derived position_ids + forward-hook prefill patching
        without any CPU<->GPU weight transfers.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda:0",
        stream_layers: bool = True,
    ):
        self.model = model
        self.model.eval()
        self.device = torch.device(device)
        self.stream_layers = bool(stream_layers)
        self.backbone = model.model
        self.layers = self.backbone.layers
        self.num_layers = len(self.layers)
        self.config = model.config
        self.hidden_size = int(self.config.hidden_size)
        if self.stream_layers:
            # Ensure everything starts cleanly on CPU RAM
            self.model.to("cpu")

    def _build_step_masks(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache: DynamicCache | None = None,
    ):
        """Construct causal attention masks matching Qwen2Model and Qwen3MoeModel in transformers 5.25."""
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        layer_types = getattr(self.config, "layer_types", None)
        if layer_types is not None:
            mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            has_sliding = bool(getattr(self.backbone, "has_sliding_layers", False)) or (
                "sliding_attention" in layer_types
            )
            if has_sliding:
                mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            return mapping
        sliding_window = getattr(self.config, "sliding_window", None)
        mask_fn = create_causal_mask if sliding_window is None else create_sliding_window_causal_mask
        return mask_fn(**mask_kwargs)

    def _embed_and_prepare_step(
        self,
        mb_input_ids: list[torch.Tensor],
        mb_attn_masks: list[torch.Tensor],
        mb_pos_ids: list[torch.Tensor],
        caches: list[DynamicCache] | None,
    ) -> tuple[list[torch.Tensor], list, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run embed_tokens + rotary_emb + causal mask construction ONCE before layer 0."""
        if self.stream_layers:
            self.backbone.embed_tokens.to(self.device)
            self.backbone.rotary_emb.to(self.device)

        h_cpu_list: list[torch.Tensor] = []
        masks_cpu_list = []
        pos_emb_cpu_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        store_dev = torch.device("cpu") if self.stream_layers else self.device

        for m, ids_m in enumerate(mb_input_ids):
            ids_d = ids_m.to(self.device)
            mask_d = mb_attn_masks[m].to(self.device)
            pos_d = mb_pos_ids[m].to(self.device)
            h_d = self.backbone.embed_tokens(ids_d)
            cache_m = caches[m] if caches is not None else None
            step_masks = self._build_step_masks(h_d, mask_d, pos_d, cache=cache_m)
            cos, sin = self.backbone.rotary_emb(h_d, pos_d)

            h_cpu_list.append(h_d.to(store_dev))
            masks_cpu_list.append(_move_mask_obj(step_masks, store_dev))
            pos_emb_cpu_list.append((cos.to(store_dev), sin.to(store_dev)))

        if self.stream_layers:
            self.backbone.embed_tokens.to("cpu")
            self.backbone.rotary_emb.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return h_cpu_list, masks_cpu_list, pos_emb_cpu_list

    def _stream_through_layers(
        self,
        h_list: list[torch.Tensor],
        masks_list: list,
        mb_pos_ids: list[torch.Tensor],
        pos_emb_list: list[tuple[torch.Tensor, torch.Tensor]],
        caches: list[DynamicCache] | None,
        use_cache: bool,
        extract_layers_set: set[int],
        mb_extract_cols: list[torch.Tensor] | None,
        mb_row_slices: list[tuple[int, int]],
        acts_out: dict[int, torch.Tensor] | None,
        patch_layer: int | None,
        mb_patch_cols: list[torch.Tensor] | None,
        mb_patch_vecs: list[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        """Stream layers 0 .. num_layers-1 one-by-one over all mini-batches in the chunk."""
        store_dev = torch.device("cpu") if self.stream_layers else self.device
        for L in range(self.num_layers):
            layer = self.layers[L]
            if self.stream_layers:
                layer.to(self.device)
            for m in range(len(h_list)):
                h_d = h_list[m].to(self.device)
                pos_d = mb_pos_ids[m].to(self.device)
                layer_mask_d = _select_layer_mask(masks_list[m], self.config, L, self.device)
                cos_m, sin_m = pos_emb_list[m]
                pos_emb_d = (cos_m.to(self.device), sin_m.to(self.device))

                cache_m = caches[m] if (use_cache and caches is not None) else None
                if cache_m is not None and self.stream_layers:
                    _move_cache_layer(cache_m.layers[L], self.device)

                out = layer(
                    h_d,
                    attention_mask=layer_mask_d,
                    position_ids=pos_d,
                    cache=cache_m,
                    use_cache=use_cache,
                    position_embeddings=pos_emb_d,
                )
                h_out = out[0] if isinstance(out, tuple) else out

                if cache_m is not None and self.stream_layers:
                    _move_cache_layer(cache_m.layers[L], torch.device("cpu"))

                # Extract subject-final token activation BEFORE any patch overwrite
                # (matches register_forward_hook extraction order when extracting)
                if L in extract_layers_set and acts_out is not None and mb_extract_cols is not None:
                    b_ar = torch.arange(h_out.shape[0], device=h_out.device)
                    cols_d = mb_extract_cols[m].to(h_out.device)
                    r0, r1 = mb_row_slices[m]
                    acts_out[L][r0:r1] = h_out[b_ar, cols_d, :].detach().to(dtype=torch.float16, device="cpu")

                # Apply causal residual patch AFTER layer L output (exact hook semantics)
                if patch_layer is not None and L == patch_layer and mb_patch_vecs is not None and mb_patch_cols is not None:
                    h_out = h_out.clone()
                    b_ar = torch.arange(h_out.shape[0], device=h_out.device)
                    cols_d = mb_patch_cols[m].to(h_out.device)
                    h_out[b_ar, cols_d, :] = mb_patch_vecs[m].to(dtype=h_out.dtype, device=h_out.device)

                h_list[m] = h_out.to(store_dev)

            if self.stream_layers:
                layer.to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return h_list

    def _norm_and_lm_head(
        self,
        h_list: list[torch.Tensor],
        last_token_only: bool = True,
    ) -> list[torch.Tensor]:
        """Run final RMSNorm + lm_head ONCE over all mini-batches."""
        if self.stream_layers:
            self.backbone.norm.to(self.device)
            self.model.lm_head.to(self.device)
        logits_list: list[torch.Tensor] = []
        for h_m in h_list:
            h_in = h_m[:, -1:, :] if last_token_only else h_m
            h_d = h_in.to(self.device)
            h_norm = self.backbone.norm(h_d)
            logits_d = self.model.lm_head(h_norm).float()
            logits_list.append(logits_d.to("cpu"))
        if self.stream_layers:
            self.backbone.norm.to("cpu")
            self.model.lm_head.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return logits_list

    @torch.no_grad()
    def forward_extract_and_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        extract_layers: list[int] | None = None,
        extract_cols: torch.Tensor | None = None,
        patch_layer: int | None = None,
        patch_cols: torch.Tensor | None = None,
        patch_vecs: torch.Tensor | None = None,
        micro_batch_size: int = 64,
        return_full_logits: bool = False,
    ) -> dict:
        """Single-pass prefill forward (use_cache=False).
        Returns dict with 'acts' ({L: Tensor(N, d) fp16}), 'next_token_logits' (N, V fp32),
        and optionally 'full_logits' (N, S, V fp32).
        """
        n = input_ids.shape[0]
        extract_layers = list(extract_layers or [])
        extract_set = set(extract_layers)
        acts_out = {L: torch.zeros((n, self.hidden_size), dtype=torch.float16) for L in extract_layers}

        pos_ids_all = compute_position_ids(attention_mask)
        mb_ids, mb_masks, mb_pos, mb_slices = [], [], [], []
        mb_ecols = [] if extract_cols is not None else None
        mb_pcols = [] if patch_cols is not None else None
        mb_pvecs = [] if patch_vecs is not None else None

        for s in range(0, n, micro_batch_size):
            e = min(s + micro_batch_size, n)
            mb_ids.append(input_ids[s:e])
            mb_masks.append(attention_mask[s:e])
            mb_pos.append(pos_ids_all[s:e])
            mb_slices.append((s, e))
            if mb_ecols is not None:
                mb_ecols.append(extract_cols[s:e])
            if mb_pcols is not None:
                mb_pcols.append(patch_cols[s:e])
            if mb_pvecs is not None:
                mb_pvecs.append(patch_vecs[s:e])

        h_list, masks_list, pos_emb_list = self._embed_and_prepare_step(
            mb_ids, mb_masks, mb_pos, caches=None
        )
        h_list = self._stream_through_layers(
            h_list=h_list,
            masks_list=masks_list,
            mb_pos_ids=mb_pos,
            pos_emb_list=pos_emb_list,
            caches=None,
            use_cache=False,
            extract_layers_set=extract_set,
            mb_extract_cols=mb_ecols,
            mb_row_slices=mb_slices,
            acts_out=acts_out,
            patch_layer=patch_layer,
            mb_patch_cols=mb_pcols,
            mb_patch_vecs=mb_pvecs,
        )
        logits_mb = self._norm_and_lm_head(h_list, last_token_only=not return_full_logits)
        if return_full_logits:
            full_logits = torch.cat(logits_mb, dim=0)
            next_logits = full_logits[:, -1, :]
        else:
            full_logits = None
            next_logits = torch.cat(logits_mb, dim=0).squeeze(1)
        return {
            "acts": acts_out,
            "next_token_logits": next_logits,
            "full_logits": full_logits,
        }

    @torch.no_grad()
    def _generate_greedy_resident(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        extract_layers: list[int],
        extract_cols: torch.Tensor | None,
        patch_layer: int | None,
        patch_cols: torch.Tensor | None,
        patch_vecs: torch.Tensor | None,
        micro_batch_size: int,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Fast GPU-resident path for warm 7B-8B models (identical semantics to streaming path)."""
        n = input_ids.shape[0]
        acts_out = {L: torch.zeros((n, self.hidden_size), dtype=torch.float16) for L in extract_layers}
        gen_out = torch.zeros((n, max_new_tokens), dtype=torch.long)

        state = {"ecols": None, "pcols": None, "pvecs": None, "slice": (0, 0), "fired_patch": False}
        handles = []
        for L in extract_layers:
            def _make_ext(layer_idx):
                def _hook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] <= 1:
                        return out
                    b_ar = torch.arange(h.shape[0], device=h.device)
                    r0, r1 = state["slice"]
                    acts_out[layer_idx][r0:r1] = h[b_ar, state["ecols"], :].detach().to(torch.float16).cpu()
                    return out
                return _hook
            handles.append(self.layers[L].register_forward_hook(_make_ext(L)))

        if patch_layer is not None and patch_vecs is not None and patch_cols is not None:
            def _patch_hook(mod, inp, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if h.shape[1] <= 1:
                    return out
                h = h.clone()
                b_ar = torch.arange(h.shape[0], device=h.device)
                h[b_ar, state["pcols"], :] = state["pvecs"].to(dtype=h.dtype, device=h.device)
                state["fired_patch"] = True
                return (h,) + out[1:] if is_tup else h
            handles.append(self.layers[patch_layer].register_forward_hook(_patch_hook))

        try:
            for s in range(0, n, micro_batch_size):
                e = min(s + micro_batch_size, n)
                ids_b = input_ids[s:e].to(self.device)
                mask_b = attention_mask[s:e].to(self.device)
                pos_b = compute_position_ids(mask_b)
                state["slice"] = (s, e)
                state["ecols"] = extract_cols[s:e].to(self.device) if extract_cols is not None else None
                state["pcols"] = patch_cols[s:e].to(self.device) if patch_cols is not None else None
                state["pvecs"] = patch_vecs[s:e].to(self.device) if patch_vecs is not None else None
                state["fired_patch"] = False

                cache = DynamicCache(config=self.config) if max_new_tokens > 1 else None
                out = self.model(
                    input_ids=ids_b,
                    attention_mask=mask_b,
                    position_ids=pos_b,
                    cache=cache,
                    use_cache=(max_new_tokens > 1),
                )
                if patch_layer is not None and patch_vecs is not None:
                    assert state["fired_patch"], "Patch hook failed to fire on prefill!"
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_out[s:e, 0] = nxt.squeeze(1).cpu()
                cur_mask = mask_b
                next_pos = pos_b[:, -1:] + 1
                past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                for step in range(1, max_new_tokens):
                    cur_mask = torch.cat(
                        [cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=self.device)],
                        dim=1,
                    )
                    out = self.model(
                        input_ids=nxt,
                        attention_mask=cur_mask,
                        position_ids=next_pos,
                        cache=past,
                        use_cache=True,
                    )
                    past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen_out[s:e, step] = nxt.squeeze(1).cpu()
                    next_pos = next_pos + 1
        finally:
            for h in handles:
                h.remove()
        return gen_out, acts_out

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 6,
        extract_layers: list[int] | None = None,
        extract_cols: torch.Tensor | None = None,
        patch_layer: int | None = None,
        patch_cols: torch.Tensor | None = None,
        patch_vecs: torch.Tensor | None = None,
        chunk_size: int = 2048,
        micro_batch_size: int = 64,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Exact cached multi-token greedy generation with optional prefill extraction and
        post-layer residual patching. Processes inputs in RAM-safe chunks of `chunk_size`.
        """
        extract_layers = list(extract_layers or [])
        if not self.stream_layers:
            return self._generate_greedy_resident(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                extract_layers=extract_layers,
                extract_cols=extract_cols,
                patch_layer=patch_layer,
                patch_cols=patch_cols,
                patch_vecs=patch_vecs,
                micro_batch_size=micro_batch_size,
            )

        n = input_ids.shape[0]
        gen_out = torch.zeros((n, max_new_tokens), dtype=torch.long)
        acts_out = {L: torch.zeros((n, self.hidden_size), dtype=torch.float16) for L in extract_layers}
        extract_set = set(extract_layers)
        use_cache = max_new_tokens > 1

        for c0 in range(0, n, chunk_size):
            c1 = min(c0 + chunk_size, n)
            c_ids = input_ids[c0:c1]
            c_mask = attention_mask[c0:c1]
            c_pos = compute_position_ids(c_mask)

            mb_ids, mb_masks, mb_pos, mb_slices = [], [], [], []
            mb_ecols = [] if extract_cols is not None else None
            mb_pcols = [] if patch_cols is not None else None
            mb_pvecs = [] if patch_vecs is not None else None

            for s in range(0, c1 - c0, micro_batch_size):
                e = min(s + micro_batch_size, c1 - c0)
                mb_ids.append(c_ids[s:e])
                mb_masks.append(c_mask[s:e])
                mb_pos.append(c_pos[s:e])
                mb_slices.append((c0 + s, c0 + e))
                if mb_ecols is not None:
                    mb_ecols.append(extract_cols[c0 + s : c0 + e])
                if mb_pcols is not None:
                    mb_pcols.append(patch_cols[c0 + s : c0 + e])
                if mb_pvecs is not None:
                    mb_pvecs.append(patch_vecs[c0 + s : c0 + e])

            caches = [DynamicCache(config=self.config) for _ in range(len(mb_ids))] if use_cache else None

            # --- Step 0: Prefill (extract + patch + populate per-layer KV caches) ---
            h_list, masks_list, pos_emb_list = self._embed_and_prepare_step(
                mb_ids, mb_masks, mb_pos, caches=caches
            )
            h_list = self._stream_through_layers(
                h_list=h_list,
                masks_list=masks_list,
                mb_pos_ids=mb_pos,
                pos_emb_list=pos_emb_list,
                caches=caches,
                use_cache=use_cache,
                extract_layers_set=extract_set,
                mb_extract_cols=mb_ecols,
                mb_row_slices=mb_slices,
                acts_out=acts_out,
                patch_layer=patch_layer,
                mb_patch_cols=mb_pcols,
                mb_patch_vecs=mb_pvecs,
            )
            logits_mb = self._norm_and_lm_head(h_list, last_token_only=True)
            cur_toks: list[torch.Tensor] = []
            cur_masks = list(mb_masks)
            next_pos = [p[:, -1:] + 1 for p in mb_pos]
            for m, lg in enumerate(logits_mb):
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                r0, r1 = mb_slices[m]
                gen_out[r0:r1, 0] = nxt.squeeze(1)
                cur_toks.append(nxt)

            # --- Steps 1 .. max_new_tokens - 1: Cached 1-token streaming decode ---
            for step in range(1, max_new_tokens):
                cur_masks = [
                    torch.cat([mk, torch.ones((mk.shape[0], 1), dtype=mk.dtype)], dim=1)
                    for mk in cur_masks
                ]
                h_list, masks_list, pos_emb_list = self._embed_and_prepare_step(
                    cur_toks, cur_masks, next_pos, caches=caches
                )
                keep_cache = step < (max_new_tokens - 1)
                h_list = self._stream_through_layers(
                    h_list=h_list,
                    masks_list=masks_list,
                    mb_pos_ids=next_pos,
                    pos_emb_list=pos_emb_list,
                    caches=caches,
                    use_cache=True,
                    extract_layers_set=set(),
                    mb_extract_cols=None,
                    mb_row_slices=mb_slices,
                    acts_out=None,
                    patch_layer=None,
                    mb_patch_cols=None,
                    mb_patch_vecs=None,
                )
                logits_mb = self._norm_and_lm_head(h_list, last_token_only=True)
                next_cur_toks: list[torch.Tensor] = []
                for m, lg in enumerate(logits_mb):
                    nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                    r0, r1 = mb_slices[m]
                    gen_out[r0:r1, step] = nxt.squeeze(1)
                    next_cur_toks.append(nxt)
                cur_toks = next_cur_toks
                next_pos = [p + 1 for p in next_pos]
                if not keep_cache:
                    del caches
                    caches = None

            if caches is not None:
                del caches
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return gen_out, acts_out


# ---------------------------------------------------------------------------
# 4. Exact 1-token prefix pruning for fast, provably bit-exact extraction
# ---------------------------------------------------------------------------
def exact_prefix_prune_decision(tok1_text: str, target_true: str) -> bool | None:
    """Return provably exact matches_target outcome from token 1 alone, or None if
    tokens 2..6 are required to decide.

    Returns:
      * True  : prefix already matches target_true + non-alnum boundary (fixed forever).
      * False : prefix cannot possibly match target_true regardless of appended tokens.
      * None  : undecided (empty/whitespace, UTF-8 replacement char, partial prefix of
                target, or exact-length match needing next char to check word boundary).
    """
    t = target_true.strip().lower()
    if not t:
        return False
    if "\ufffd" in tok1_text:
        return None
    g = tok1_text.lstrip().lower()
    if not g:
        return None
    if g.startswith(t):
        if len(g) == len(t):
            # Need next token to verify alphanumeric word boundary
            return None
        return not g[len(t)].isalnum()
    if t.startswith(g):
        # Partial match of multi-token target -> need more tokens
        return None
    # Diverged before finishing target; guard against 1-char tokenizer merges by requiring len >= 2
    if len(g) < 2:
        return None
    return False


# ---------------------------------------------------------------------------
# 5. Pure math & statistical audit helpers (tested in test_pc09_...)
# ---------------------------------------------------------------------------
def build_deranged_donors_strict(
    rows: list[dict],
    pairs: list[tuple[int, int]],
    seed: int,
) -> tuple[list[int], dict]:
    """Target- AND subject-disjoint shuffled-donor derangement (fixes PC-06 m3).
    Guarantees shuf[i] != d_i, distinct subj_norm vs recipient, and distinct
    target_true vs BOTH original donor and recipient whenever feasible, and logs
    exact fallback and violation counts.
    """
    rng = random.Random(seed)
    donors = [d_i for d_i, _ in pairs]
    n = len(pairs)
    shuf = list(donors)
    fallback_count = 0
    subj_violations = 0
    target_violations = 0

    for i in range(n):
        d_i, r_i = pairs[i]
        d_tgt = rows[d_i]["target_true"].strip().lower()
        r_tgt = rows[r_i]["target_true"].strip().lower()
        r_subj = rows[r_i]["subj_norm"]

        def _valid(cand: int) -> bool:
            c_tgt = rows[cand]["target_true"].strip().lower()
            return (
                cand != d_i
                and rows[cand]["subj_norm"] != r_subj
                and c_tgt != d_tgt
                and c_tgt != r_tgt
            )

        found = None
        for _ in range(60):
            cand = donors[rng.randrange(n)]
            if _valid(cand):
                found = cand
                break
        if found is None:
            for cand in donors:
                if _valid(cand):
                    found = cand
                    break
        if found is None:
            fallback_count += 1
            found = donors[(i + 1) % n]
        shuf[i] = found
        c_tgt = rows[found]["target_true"].strip().lower()
        if rows[found]["subj_norm"] == r_subj:
            subj_violations += 1
        if c_tgt == d_tgt or c_tgt == r_tgt:
            target_violations += 1

    return shuf, {
        "n_pairs": n,
        "fallback_count": fallback_count,
        "subj_violations": subj_violations,
        "target_violations": target_violations,
    }


def compute_k85(
    flip_by_k: dict[int | str, float],
    full_flip: float,
    max_rank: int,
    thresh: float = 0.85,
) -> dict:
    """Pre-registered discrete and log2-linear interpolated k_85 with explicit
    bracketing vs censoring status (resolves PC-05 B1 & N6).
    """
    target = float(thresh * full_flip)
    if full_flip <= 0.0:
        return {
            "target_flip": 0.0,
            "k85_discrete": None,
            "k85_interp": None,
            "k85_bracketed": False,
            "k85_status": "CENSORED",
        }

    pts = sorted((int(k), float(v)) for k, v in flip_by_k.items() if v is not None)
    if not pts:
        return {
            "target_flip": round(target, 4),
            "k85_discrete": None,
            "k85_interp": None,
            "k85_bracketed": False,
            "k85_status": "CENSORED",
        }

    prev_k, prev_v = 1, 0.0
    for k, v in pts:
        if v >= target:
            if v <= prev_v:
                k_interp = float(k)
            else:
                frac = (target - prev_v) / (v - prev_v)
                k_interp = float(prev_k * ((k / prev_k) ** frac))
            return {
                "target_flip": round(target, 4),
                "k85_discrete": int(k),
                "k85_interp": round(k_interp, 2),
                "k85_bracketed": True,
                "k85_status": "BRACKETED",
            }
        prev_k, prev_v = k, v

    # Fallback: interpolate to full-rank endpoint (max_rank, full_flip) if strictly above max k swept
    if max_rank > prev_k and full_flip >= target and full_flip > prev_v:
        frac = (target - prev_v) / (full_flip - prev_v)
        k_interp = float(prev_k * ((max_rank / prev_k) ** frac))
        return {
            "target_flip": round(target, 4),
            "k85_discrete": None,
            "k85_interp": round(k_interp, 2),
            "k85_bracketed": False,
            "k85_status": "ENDPOINT_INTERP",
        }

    return {
        "target_flip": round(target, 4),
        "k85_discrete": None,
        "k85_interp": None,
        "k85_bracketed": False,
        "k85_status": "CENSORED",
    }


def _ols_log_slope_r2(xs: list[float], ys: list[float]) -> tuple[float | None, float | None]:
    if len(xs) < 2:
        return None, None
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    if np.allclose(lx, lx[0]):
        return None, None
    mx, my = lx.mean(), ly.mean()
    ss_xx = float(np.sum((lx - mx) ** 2))
    ss_xy = float(np.sum((lx - mx) * (ly - my)))
    slope = ss_xy / ss_xx
    pred = my + slope * (lx - mx)
    ss_tot = float(np.sum((ly - my) ** 2))
    ss_res = float(np.sum((ly - pred) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return float(slope), float(max(0.0, min(1.0, r2)))


def classify_rank_law(
    dense_rungs: list[dict],
    iso_3b_vs_moe: tuple[float | None, float | None] = (None, None),
    iso_14b_vs_32b: tuple[float | None, float | None] = (None, None),
) -> dict:
    """Pre-registered 4-way rank-law classifier (resolves PC-05 INDETERMINATE).

    Each item in `dense_rungs`:
      {"donor": str, "d_donor": int, "total_params_b": float,
       "k85_interp": float | None, "k85_status": str}

    Decision hierarchy (evaluated strictly in order; never drops censored rungs):
      1. CENSORED_INDETERMINATE : any rung has k85_status == 'CENSORED' or missing k85_interp
      2. FIXED_TASK_CEILING     : max(k85) <= 384 and beta_d < 0.25 and beta_p < 0.15
      3. WIDTH_SCALING          : beta_d >= 0.40 and r2_d >= 0.70 and
                                  (ratio_32_14 is None or 0.70 <= ratio_32_14 <= 1.40)
      4. CAPACITY_SCALING       : beta_p >= 0.20 and r2_p >= 0.70 and
                                  (ratio_32_14 is not None and ratio_32_14 > 1.40)
      5. MIXED_OR_INDETERMINATE : otherwise (all metrics surfaced transparently)
    """
    n_total = len(dense_rungs)
    n_censored = sum(
        1 for r in dense_rungs
        if r.get("k85_status") == "CENSORED" or r.get("k85_interp") is None or r.get("k85_interp", 0.0) <= 0.0
    )
    valid = [
        r for r in dense_rungs
        if r.get("k85_status") != "CENSORED" and r.get("k85_interp") is not None and r["k85_interp"] > 0.0
    ]

    beta_d, r2_d = _ols_log_slope_r2([r["d_donor"] for r in valid], [r["k85_interp"] for r in valid])
    beta_p, r2_p = _ols_log_slope_r2([r["total_params_b"] for r in valid], [r["k85_interp"] for r in valid])

    k3b, kmoe = iso_3b_vs_moe
    ratio_moe_3b = (float(kmoe) / float(k3b)) if (k3b and kmoe and k3b > 0) else None
    k14, k32 = iso_14b_vs_32b
    ratio_32_14 = (float(k32) / float(k14)) if (k14 and k32 and k14 > 0) else None
    width_beats_params = None
    if k14 is not None and kmoe is not None:
        # Qwen2.5-14B (d=5120, 14.7B) vs Qwen3-30B-A3B (d=2048, 30.5B): width vs params discriminator
        width_beats_params = bool(float(k14) > float(kmoe))

    max_k85 = max((float(r["k85_interp"]) for r in valid), default=None)
    ratios_over_d = [float(r["k85_interp"]) / float(r["d_donor"]) for r in valid if r["d_donor"] > 0]
    cv_over_d = (
        float(np.std(ratios_over_d) / np.mean(ratios_over_d))
        if len(ratios_over_d) > 1 and np.mean(ratios_over_d) > 0
        else None
    )

    if n_total < 3 or n_censored > 0:
        verdict = "CENSORED_INDETERMINATE"
    elif (
        max_k85 is not None
        and max_k85 <= 384.0
        and beta_d is not None and beta_d < 0.25
        and beta_p is not None and beta_p < 0.15
    ):
        verdict = "FIXED_TASK_CEILING"
    elif (
        beta_d is not None and beta_d >= 0.40
        and r2_d is not None and r2_d >= 0.70
        and (ratio_32_14 is None or (0.70 <= ratio_32_14 <= 1.40))
    ):
        verdict = "WIDTH_SCALING"
    elif (
        beta_p is not None and beta_p >= 0.20
        and r2_p is not None and r2_p >= 0.70
        and (ratio_32_14 is not None and ratio_32_14 > 1.40)
    ):
        verdict = "CAPACITY_SCALING"
    else:
        verdict = "MIXED_OR_INDETERMINATE"

    return {
        "verdict": verdict,
        "n_rungs": n_total,
        "n_censored": n_censored,
        "max_k85_interp": round(max_k85, 2) if max_k85 is not None else None,
        "beta_width_d": round(beta_d, 4) if beta_d is not None else None,
        "r2_width_d": round(r2_d, 4) if r2_d is not None else None,
        "beta_params_total": round(beta_p, 4) if beta_p is not None else None,
        "r2_params_total": round(r2_p, 4) if r2_p is not None else None,
        "k85_over_d_cv": round(cv_over_d, 4) if cv_over_d is not None else None,
        "iso_width_32b_over_14b_d5120": round(ratio_32_14, 4) if ratio_32_14 is not None else None,
        "iso_width_moe30b_over_3b_d2048": round(ratio_moe_3b, 4) if ratio_moe_3b is not None else None,
        "width_beats_params_14b_gt_30b_moe": width_beats_params,
    }


def summarize_depth_plateau(val_grid: dict[str, float], n_val: int) -> dict:
    """Report argmax (L_A*, L_B*), binomial val SE, and within-1SE donor/recipient plateaus
    (bakes in PC-06 M4 so flat donor plateaus are never misdescribed as sharp peaks).
    """
    valid_items = [(k, float(v)) for k, v in val_grid.items() if v is not None]
    if not valid_items:
        return {
            "best_la": None, "best_lb": None, "best_val_flip": None,
            "val_se": None, "donor_plateau_1se": [], "recipient_plateau_1se": [],
        }
    best_k, best_v = max(valid_items, key=lambda kv: kv[1])
    la_star, lb_star = [int(x) for x in best_k.split("_")]
    se = math.sqrt(max(best_v * (1.0 - best_v), 1e-6) / max(n_val, 1))
    donor_plateau = sorted(
        int(k.split("_")[0])
        for k, v in valid_items
        if int(k.split("_")[1]) == lb_star and v >= best_v - se
    )
    recip_plateau = sorted(
        int(k.split("_")[1])
        for k, v in valid_items
        if int(k.split("_")[0]) == la_star and v >= best_v - se
    )
    return {
        "best_la": la_star,
        "best_lb": lb_star,
        "best_val_flip": round(best_v, 4),
        "val_se": round(se, 4),
        "donor_plateau_1se": donor_plateau,
        "recipient_plateau_1se": recip_plateau,
    }


def evaluate_pair_gate(
    raw: dict | None,
    holm_p: float,
    require_k256: bool = True,
) -> str:
    """Pre-registered PASS / PARTIAL / BOUNDARY gate (fixes PC-05 N11 bugs: enforces
    two-way cluster CI > 0, Holm p < 0.05, shuffled <= 5%, 6-tok collapse <= 2%,
    8-tok degeneracy <= 5%, and optional k=256 >= 75% retention for Track 9B).
    """
    if raw is None:
        return "INSUFFICIENT_DATA"
    ci_lo = raw.get("ci95_lo_2way_vs_haar5")
    if ci_lo is None:
        ci_lo = raw.get("ci95_lo_1way_vs_haar5", -1.0)
    coh8 = raw.get("coherence8_collapse_rate")
    coh8_ok = True if coh8 is None else (coh8 <= 0.05)
    k256_ok = True
    if require_k256:
        k256_ok = raw.get("k256_retention") is not None and raw["k256_retention"] >= 0.75

    is_pass = (
        raw["flip_ratio_self"] >= 0.50
        and raw["margin_vs_haar5"] >= 0.20
        and ci_lo > 0.0
        and holm_p < 0.05
        and raw["shuf_flip"] <= 0.05
        and raw["collapse"] <= 0.02
        and coh8_ok
        and k256_ok
    )
    if is_pass:
        return "PASS"

    is_partial = (
        raw["flip_ratio_self"] >= 0.25
        and raw["margin_vs_haar5"] >= 0.15
        and ci_lo > 0.0
        and holm_p < 0.05
        and raw["collapse"] <= 0.02
    )
    return "PARTIAL" if is_partial else "BOUNDARY"


# ---------------------------------------------------------------------------
# 6. Frozen 3-way Transformer Core_256 hub (zero refit of warm trio)
# ---------------------------------------------------------------------------
def fit_frozen_core3(rows: list[dict], acts: dict, metas: dict, use_gpu: bool = True) -> tuple[CanonicalCore, list[int]]:
    """Frozen Phase-2 3-way Transformer Core_256 at SYM_LAYERS on shared valid warm train rows."""
    idx = [
        i for i, r in enumerate(rows)
        if r["split"] == "train" and all(metas[m]["valid_span"][i] for m in WARM_HUB_MODELS)
    ]
    xs = {m: acts[m][SYM_LAYERS[m]][idx] for m in WARM_HUB_MODELS}
    keep = filter_norm_outliers_multi(xs, 5.0)
    idx_kept = [idx[j] for j in range(len(idx)) if keep[j]]
    xs_clean = {m: acts[m][SYM_LAYERS[m]][idx_kept] for m in WARM_HUB_MODELS}
    core = fit_generalized_procrustes(xs_clean, k=256, use_gpu=use_gpu)
    return core, idx_kept


def attach_node_to_frozen_consensus(
    core3: CanonicalCore,
    name: str,
    x_all: np.ndarray,
    core3_rows: list[int],
    valid_span: list[bool],
    use_gpu: bool = True,
) -> tuple[CanonicalNode, dict]:
    """Attach a new model layer rigidly onto core3's FROZEN 256-D consensus G on the
    exact row-aligned subset of core3_rows (train-only 5x norm outlier filtering).
    Zero refit of Llama/Mistral/Qwen-7B. Returns (node, attach_metrics).
    """
    t0 = time.time()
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
    P = vt[: core3.k].T
    z = ca @ P
    scale = float(np.sqrt(np.sum(z * z) / max(xa.shape[0], 1)))
    u_raw = z / max(scale, 1e-12)
    M = g_sub.T @ u_raw
    U_s, _, Vt_s = np.linalg.svd(M, full_matrices=False)
    R = U_s @ Vt_s

    pred = u_raw @ R.T
    g_var = float(np.sum(g_sub * g_sub))
    r2 = float(1.0 - np.sum((pred - g_sub) ** 2) / max(g_var, 1e-12))
    elapsed = time.time() - t0
    node = CanonicalNode(
        name=name,
        k=core3.k,
        mu=mu,
        P=P,
        R=R,
        scale=scale,
        var_explained=float(np.sum(s[: core3.k] ** 2) / max(tot, 1e-12)),
    )
    return node, {
        "attach_seconds": round(elapsed, 4),
        "r2_to_consensus": round(r2, 4),
        "n_rows_kept": int(xa.shape[0]),
        "var_explained_k256": round(node.var_explained, 4),
    }


def core3_hub_patch(
    core3: CanonicalCore,
    core3_rows: list[int],
    acts: dict,
    metas: dict,
    D: str,
    R: str,
    la_star: int,
    lb_star: int,
    test_donor_rows: list[int],
    use_gpu: bool = True,
) -> tuple[np.ndarray, int, dict]:
    """Translate D -> frozen Core_256 -> R with zero refit of the warm trio."""
    attach_info = {}
    if D in WARM_HUB_MODELS:
        node_d = core3.nodes[D]
        enc_layer = SYM_LAYERS[D]
    else:
        node_d, info_d = attach_node_to_frozen_consensus(
            core3, f"enc_{D}_L{la_star}", acts[D][la_star], core3_rows, metas[D]["valid_span"], use_gpu=use_gpu
        )
        enc_layer = la_star
        attach_info["donor_attach"] = info_d

    if R in WARM_HUB_MODELS:
        node_r = core3.nodes[R]
        patch_layer = SYM_LAYERS[R]
    else:
        node_r, info_r = attach_node_to_frozen_consensus(
            core3, f"dec_{R}_L{lb_star}", acts[R][lb_star], core3_rows, metas[R]["valid_span"], use_gpu=use_gpu
        )
        patch_layer = lb_star
        attach_info["recipient_attach"] = info_r

    u = node_d.encode(acts[D][enc_layer][test_donor_rows])
    return node_r.decode(u), patch_layer, attach_info


# ---------------------------------------------------------------------------
# 7. Model loading & batched evaluation helper
# ---------------------------------------------------------------------------
def load_engine_and_tokenizer(model_key: str, model_dir: str) -> tuple[BlockStreamingEngine, AutoTokenizer]:
    spec = MODEL_SPECS_PC09[model_key]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    stream = bool(spec["stream_layers"])
    load_kwargs = dict(
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if not stream:
        load_kwargs["device_map"] = "cuda:0"
    model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)
    model.eval()
    assert len(model.model.layers) == spec["num_layers"], (
        f"[{model_key}] expected {spec['num_layers']} layers, got {len(model.model.layers)}"
    )
    assert int(model.config.hidden_size) == spec["hidden_size"], (
        f"[{model_key}] expected d={spec['hidden_size']}, got {model.config.hidden_size}"
    )
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    engine = BlockStreamingEngine(model, device=dev, stream_layers=stream)
    return engine, tok


def build_padded_batch(
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    row_indices: list[int],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct left-padded (input_ids, attention_mask, subj_cols) with hard token identity assert."""
    max_len = max(len(tok_ids[r]) for r in row_indices)
    n = len(row_indices)
    input_ids = torch.full((n, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((n, max_len), dtype=torch.long)
    cols = torch.zeros(n, dtype=torch.long)
    for bi, r in enumerate(row_indices):
        ids = tok_ids[r]
        pad = max_len - len(ids)
        input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
        attn_mask[bi, pad:] = 1
        col = pad + subj_idxs[r]
        assert int(input_ids[bi, col].item()) == int(ids[subj_idxs[r]]), "subject column mismatch!"
        cols[bi] = col
    return input_ids, attn_mask, cols


def run_batched_eval_configs(
    engine: BlockStreamingEngine,
    tok,
    rows: list[dict],
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    pairs: list[tuple[int, int]],
    configs: list[dict],
    max_new_tokens: int = 6,
    chunk_size: int = 2048,
    micro_batch_size: int = 64,
    max_samples: int = 6,
) -> dict[str, tuple[dict, list[bool]]]:
    """Evaluate many causal patch configs sharing `pairs` by grouping configs with the
    same `layer_b` into large streaming chunks (eliminates redundant 60 GiB layer loads!).

    Each config dict: {"name": str, "layer_b": int | None, "patch_vectors": np.ndarray | None}.
    Returns {name: (summary_dict, hits_list)}.
    """
    pad_id = tok.pad_token_id
    rec_indices = [r_i for _, r_i in pairs]
    n_pairs = len(pairs)
    base_ids, base_mask, base_cols = build_padded_batch(tok_ids, subj_idxs, rec_indices, pad_id)

    # Group configs by layer_b so all configs patching the same layer share one streaming sweep
    groups: dict[int | None, list[dict]] = {}
    for cfg in configs:
        groups.setdefault(cfg["layer_b"], []).append(cfg)

    outputs: dict[str, tuple[dict, list[bool]]] = {}
    for layer_b, group_cfgs in groups.items():
        t0 = time.time()
        g = len(group_cfgs)
        cat_ids = base_ids.repeat((g, 1))
        cat_mask = base_mask.repeat((g, 1))
        cat_cols = base_cols.repeat((g,))

        if layer_b is not None:
            vecs_list = [
                torch.from_numpy(np.ascontiguousarray(np.asarray(c["patch_vectors"], dtype=np.float32)))
                for c in group_cfgs
            ]
            cat_vecs = torch.cat(vecs_list, dim=0)
        else:
            cat_vecs = None

        gen_ids, _ = engine.generate_greedy(
            input_ids=cat_ids,
            attention_mask=cat_mask,
            max_new_tokens=max_new_tokens,
            patch_layer=layer_b,
            patch_cols=cat_cols if layer_b is not None else None,
            patch_vecs=cat_vecs,
            chunk_size=chunk_size,
            micro_batch_size=micro_batch_size,
        )
        elapsed_group = time.time() - t0
        decoded_all = tok.batch_decode(gen_ids, skip_special_tokens=True)

        for ci, cfg in enumerate(group_cfgs):
            offset = ci * n_pairs
            flips = retains = collapses = 0
            hits: list[bool] = []
            samples = []
            for pi, (d_i, r_i) in enumerate(pairs):
                text = decoded_all[offset + pi]
                is_flip = matches_target(text, rows[d_i]["target_true"])
                is_ret = matches_target(text, rows[r_i]["target_true"])
                is_col = (not is_flip) and (not is_ret) and is_collapsed(text)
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
                        "donor_target": rows[d_i]["target_true"],
                        "recipient_target": rows[r_i]["target_true"],
                        "generated": text,
                        "flip": bool(is_flip),
                        "collapse": bool(is_col),
                    })
            outputs[cfg["name"]] = (
                {
                    "n_pairs": n_pairs,
                    "flip_rate": round(flips / n_pairs, 4) if n_pairs else 0.0,
                    "retain_rate": round(retains / n_pairs, 4) if n_pairs else 0.0,
                    "collapse_rate": round(collapses / n_pairs, 4) if n_pairs else 0.0,
                    "n_flip": flips,
                    "n_retain": retains,
                    "n_collapse": collapses,
                    "group_seconds": round(elapsed_group, 1),
                    "samples": samples,
                },
                hits,
            )
    return outputs


# ---------------------------------------------------------------------------
# 8. STAGE: extract (layer-by-layer streaming extraction + exact 6-tok recall)
# ---------------------------------------------------------------------------
def stage_extract(args) -> None:
    torch.set_num_threads(2)
    t0 = time.time()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    model_key = args.model
    spec = MODEL_SPECS_PC09[model_key]
    out_dir = Path(args.activations_root) / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if args.resume and meta_path.exists() and all((out_dir / f"layer_{L}.pt").exists() for L in spec["cf_layers"]):
        print(f"[extract:{model_key}] --resume found complete activations in {out_dir}; skipping", flush=True)
        return

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    print(f"[extract:{model_key}] loading {args.model_dir} (stream={spec['stream_layers']}) ...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracker = {"gpu_temp_max_c": None}
    engine, tok = load_engine_and_tokenizer(model_key, args.model_dir)

    tok_ids, subj_idxs, valid_list = [], [], []
    for r in rows:
        ids, s_i, ok = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idxs.append(s_i)
        valid_list.append(bool(ok))

    valid_idx = [i for i, ok in enumerate(valid_list) if ok]
    valid_idx.sort(key=lambda i: len(tok_ids[i]))
    n_rows = len(rows)
    cf_layers = spec["cf_layers"]
    acts = {L: torch.zeros((n_rows, spec["hidden_size"]), dtype=torch.float16) for L in cf_layers}
    recalled = [False] * n_rows
    generated = [""] * n_rows

    chunk_size = args.chunk_size or spec["default_chunk_size"]
    micro_bs = args.micro_batch_size or spec["default_micro_batch"]
    pad_id = tok.pad_token_id

    # --- Pass A: Prefill extraction (use_cache=False -> ZERO KV cache RAM) + token-1 logits ---
    print(f"[extract:{model_key}] Pass A: extracting {len(cf_layers)} layers on {len(valid_idx)} valid rows "
          f"(chunk={chunk_size}, micro_bs={micro_bs}, exact_prune={not args.no_exact_prune}) ...", flush=True)
    undecided_rows: list[int] = []
    pass_a_t0 = time.time()
    for c0 in range(0, len(valid_idx), chunk_size):
        b_rows = valid_idx[c0 : c0 + chunk_size]
        input_ids, attn_mask, cols = build_padded_batch(tok_ids, subj_idxs, b_rows, pad_id)
        if not args.no_exact_prune:
            res = engine.forward_extract_and_logits(
                input_ids=input_ids,
                attention_mask=attn_mask,
                extract_layers=cf_layers,
                extract_cols=cols,
                micro_batch_size=micro_bs,
                return_full_logits=False,
            )
            tok1_ids = res["next_token_logits"].argmax(dim=-1)
            tok1_texts = tok.batch_decode(tok1_ids.unsqueeze(1), skip_special_tokens=True)
            row_t = torch.tensor(b_rows, dtype=torch.long)
            for L in cf_layers:
                acts[L][row_t] = res["acts"][L]
            for bi, ri in enumerate(b_rows):
                dec = exact_prefix_prune_decision(tok1_texts[bi], rows[ri]["target_true"])
                if dec is None:
                    undecided_rows.append(ri)
                else:
                    recalled[ri] = bool(dec)
                    generated[ri] = tok1_texts[bi]
        else:
            gen_ids, acts_c = engine.generate_greedy(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=args.max_new_tokens,
                extract_layers=cf_layers,
                extract_cols=cols,
                chunk_size=chunk_size,
                micro_batch_size=micro_bs,
            )
            row_t = torch.tensor(b_rows, dtype=torch.long)
            for L in cf_layers:
                acts[L][row_t] = acts_c[L]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, ri in enumerate(b_rows):
                generated[ri] = texts[bi]
                recalled[ri] = matches_target(texts[bi], rows[ri]["target_true"])
        maybe_abort_on_gpu_temp(args.abort_gpu_temp_c, tracker)
        done = min(c0 + chunk_size, len(valid_idx))
        print(f"[extract:{model_key}] Pass A {done}/{len(valid_idx)} | undecided={len(undecided_rows)} | "
              f"{time.time() - pass_a_t0:.1f}s", flush=True)

    # --- Pass B: Full 6-token greedy generation on exact undecided rows only ---
    if (not args.no_exact_prune) and undecided_rows:
        undecided_rows.sort(key=lambda i: len(tok_ids[i]))
        pass_b_t0 = time.time()
        print(f"[extract:{model_key}] Pass B: exact {args.max_new_tokens}-tok greedy decode on "
              f"{len(undecided_rows)}/{len(valid_idx)} undecided rows "
              f"({100.0 * (1.0 - len(undecided_rows) / max(len(valid_idx), 1)):.1f}% pruned) ...", flush=True)
        for c0 in range(0, len(undecided_rows), chunk_size):
            b_rows = undecided_rows[c0 : c0 + chunk_size]
            input_ids, attn_mask, _ = build_padded_batch(tok_ids, subj_idxs, b_rows, pad_id)
            gen_ids, _ = engine.generate_greedy(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=args.max_new_tokens,
                chunk_size=chunk_size,
                micro_batch_size=micro_bs,
            )
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, ri in enumerate(b_rows):
                generated[ri] = texts[bi]
                recalled[ri] = matches_target(texts[bi], rows[ri]["target_true"])
            maybe_abort_on_gpu_temp(args.abort_gpu_temp_c, tracker)
            done = min(c0 + chunk_size, len(undecided_rows))
            print(f"[extract:{model_key}] Pass B {done}/{len(undecided_rows)} | "
                  f"{time.time() - pass_b_t0:.1f}s", flush=True)

    # Save FP16 layer tensors
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    norm_stats = {}
    for L in cf_layers:
        torch.save(acts[L], out_dir / f"layer_{L}.pt")
        arr = acts[L].numpy()
        norm_stats[str(L)] = {
            "train": _norm_stats(arr[train_idx]),
            "all": _norm_stats(arr),
        }

    rec_by_split, val_by_split, tot_by_split = Counter(), Counter(), Counter()
    for i, r in enumerate(rows):
        tot_by_split[r["split"]] += 1
        if valid_list[i]:
            val_by_split[r["split"]] += 1
            if recalled[i]:
                rec_by_split[r["split"]] += 1

    meta = {
        "stage": "extract",
        "model": model_key,
        "hf_id": spec["hf_id"],
        "arch": spec["arch"],
        "is_moe": spec["is_moe"],
        "num_experts": spec["num_experts"],
        "num_experts_per_tok": spec["num_experts_per_tok"],
        "total_params_b": spec["total_params_b"],
        "active_params_b": spec["active_params_b"],
        "num_layers": spec["num_layers"],
        "d_model": spec["hidden_size"],
        "hidden_size": spec["hidden_size"],
        "cf_layers": cf_layers,
        "num_rows": n_rows,
        "num_valid_spans": len(valid_idx),
        "num_recalled": int(sum(recalled)),
        "recall_rate_valid": round(float(sum(recalled) / max(len(valid_idx), 1)), 4),
        "exact_prune_enabled": bool(not args.no_exact_prune),
        "n_undecided_pass_b": len(undecided_rows),
        "recalled_by_split": dict(rec_by_split),
        "valid_by_split": dict(val_by_split),
        "total_by_split": dict(tot_by_split),
        "norm_stats": norm_stats,
        "valid_span": valid_list,
        "subj_tok_idx": subj_idxs,
        "recalled": recalled,
        "start_utc": start_utc,
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 1),
        "peak_vram_gib": peak_vram_gib(),
        "gpu_temp_max_c": tracker.get("gpu_temp_max_c"),
        "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
    }
    atomic_write_json(meta_path, meta)
    summary = {k: v for k, v in meta.items() if k not in ("valid_span", "subj_tok_idx", "recalled")}
    atomic_write_json(reports_dir / f"extract_{model_key}.json", summary)
    print(f"[extract:{model_key}] DONE in {meta['wall_seconds']}s | recall={meta['num_recalled']}/{len(valid_idx)} "
          f"({100.0 * meta['recall_rate_valid']:.1f}%) | peak_vram={meta['peak_vram_gib']} GiB", flush=True)

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 9. STAGE: depth-sweep (mKNN + val self-swap + val causal layer selection)
# ---------------------------------------------------------------------------
def build_pair_splits(rows: list[dict], meta_a: dict, meta_b: dict, val_pairs_n: int, test_pairs_n: int, seed: int) -> dict:
    """Build strictly subject-disjoint train/val/test pools for BOTH joint and all_train."""
    va, vb = meta_a["valid_span"], meta_b["valid_span"]
    ra, rb = meta_a["recalled"], meta_b["recalled"]
    joint_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and va[i] and vb[i] and ra[i] and rb[i]]
    joint_va = [i for i, r in enumerate(rows) if r["split"] == "val" and va[i] and vb[i] and ra[i] and rb[i]]
    joint_te = [i for i, r in enumerate(rows) if r["split"] == "test" and va[i] and vb[i] and ra[i] and rb[i]]
    all_tr = [i for i, r in enumerate(rows) if r["split"] == "train" and va[i] and vb[i]]
    recip_va = [i for i, r in enumerate(rows) if r["split"] == "val" and va[i] and vb[i] and rb[i]]
    recip_te = [i for i, r in enumerate(rows) if r["split"] == "test" and va[i] and vb[i] and rb[i]]

    out = {
        "joint": {
            "train_idx": joint_tr,
            "val_pairs": build_swap_pairs(rows, joint_va, max_pairs=val_pairs_n, seed=seed + 1),
            "test_pairs": build_swap_pairs(rows, joint_te, max_pairs=test_pairs_n, seed=seed + 2),
        },
        "all_train": {
            "train_idx": all_tr,
            "val_pairs": build_swap_pairs(rows, recip_va, max_pairs=val_pairs_n, seed=seed + 1),
            "test_pairs": build_swap_pairs(rows, recip_te, max_pairs=test_pairs_n, seed=seed + 2),
        },
    }
    for cname, cdef in out.items():
        s_tr = {rows[i]["subj_norm"] for i in cdef["train_idx"]}
        s_va = {rows[i]["subj_norm"] for _, i in cdef["val_pairs"]}
        s_te = {rows[i]["subj_norm"] for _, i in cdef["test_pairs"]}
        assert not (s_tr & s_va), f"{cname}: train/val subject overlap"
        assert not (s_tr & s_te), f"{cname}: train/test subject overlap"
        assert not (s_va & s_te), f"{cname}: val/test subject overlap"
    return out


def stage_depth_sweep(args) -> None:
    torch.set_num_threads(2)
    t0 = time.time()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R = args.model
    spec_r = MODEL_SPECS_PC09[R]
    donors = RECIPIENT_DONORS[R]
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"depth_sweep_{R}.json"

    prev = load_json_if_exists(out_path) if args.resume else None
    done_pairs = dict((prev or {}).get("pairs", {}))

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    metas, acts = {}, {}
    for m in [R] + donors:
        metas[m], acts[m] = load_model_meta_and_acts(args, m)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracker = {"gpu_temp_max_c": None}
    engine, tok = load_engine_and_tokenizer(R, args.model_dir)

    tok_ids, subj_idxs = [], []
    for r in rows:
        ids, s_i, _ = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idxs.append(s_i)

    chunk_size = args.chunk_size or spec_r["default_chunk_size"]
    micro_bs = args.micro_batch_size or spec_r["default_micro_batch"]

    # 1. Recipient self-swap val depth profile (identifies active causal recipient window)
    if prev and "self_swap_val_grid" in prev and "self_best_layer" in prev:
        self_val_grid = prev["self_swap_val_grid"]
        self_best_layer = int(prev["self_best_layer"])
    else:
        r_val_idx = [
            i for i, r in enumerate(rows)
            if r["split"] == "val" and metas[R]["valid_span"][i] and metas[R]["recalled"][i]
        ]
        self_val_pairs = build_swap_pairs(rows, r_val_idx, args.val_pairs, args.seed + 11)
        self_donors = [d_i for d_i, _ in self_val_pairs]
        self_cfgs = [
            {"name": f"L{L}", "layer_b": L, "patch_vectors": acts[R][L][self_donors].astype(np.float64)}
            for L in spec_r["cf_layers"]
        ]
        self_res = run_batched_eval_configs(
            engine, tok, rows, tok_ids, subj_idxs, self_val_pairs, self_cfgs,
            max_new_tokens=args.max_new_tokens, chunk_size=chunk_size, micro_batch_size=micro_bs,
        )
        self_val_grid = {str(L): self_res[f"L{L}"][0]["flip_rate"] for L in spec_r["cf_layers"]}
        self_best_layer = max(spec_r["cf_layers"], key=lambda L: self_val_grid[str(L)])
        maybe_abort_on_gpu_temp(args.abort_gpu_temp_c, tracker)
        print(f"[depth-sweep:{R}] self-swap best L{self_best_layer} ({self_val_grid[str(self_best_layer)]:.3f}) "
              f"| grid={self_val_grid}", flush=True)

    # Top active recipient layers (within 50% of peak self-swap, at least top-4 layers)
    peak_self = max(float(v) for v in self_val_grid.values())
    ranked_lbs = sorted(spec_r["cf_layers"], key=lambda L: -float(self_val_grid[str(L)]))
    active_lbs = sorted(
        {L for L in spec_r["cf_layers"] if float(self_val_grid[str(L)]) >= 0.50 * peak_self}
        | set(ranked_lbs[:4])
    )

    payload = {
        "stage": "depth-sweep",
        "recipient": R,
        "hf_id": spec_r["hf_id"],
        "self_swap_val_grid": self_val_grid,
        "self_best_layer": self_best_layer,
        "active_recipient_layers": active_lbs,
        "pairs": done_pairs,
        "start_utc": start_utc,
        "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
    }

    # 2. Per-donor mKNN (always FULL grid!) + causal val sweep
    # Anchor donor (llama31-8b on streamed models, or ALL donors on GPU-resident warm models) gets FULL L_A x L_B grid;
    # secondary donors on streamed large recipients sweep ALL L_A x active_recipient_layers (val self-swap selected).
    for D in donors:
        pk = f"{D}->{R}"
        if pk in payload["pairs"]:
            print(f"[depth-sweep:{R}] skipping already-completed {pk}", flush=True)
            continue
        t_pair = time.time()
        spec_d = MODEL_SPECS_PC09[D]
        splits = build_pair_splits(rows, metas[D], metas[R], args.val_pairs, args.test_pairs, args.seed)
        use_joint = len(splits["joint"]["train_idx"]) >= args.min_train_rows and len(splits["joint"]["val_pairs"]) >= args.min_val_pairs
        sel_cond = "joint" if use_joint else "all_train"
        tr_idx = splits[sel_cond]["train_idx"]
        val_pairs = splits[sel_cond]["val_pairs"]
        if len(tr_idx) < args.min_train_rows or len(val_pairs) < args.min_val_pairs:
            payload["pairs"][pk] = {"status": "INSUFFICIENT_DATA", "selection_condition": sel_cond}
            atomic_write_json(out_path, payload)
            continue

        val_donor_rows = [d_i for d_i, _ in val_pairs]
        # Full surface mKNN grid on val rows (CPU, fast)
        va_unique = sorted({r_i for _, r_i in val_pairs})[:1000]
        if len(va_unique) <= 10:
            va_unique = [i for i, r in enumerate(rows) if r["split"] == "val" and metas[D]["valid_span"][i] and metas[R]["valid_span"][i]][:1000]
        mknn_grid = {}
        for la in spec_d["cf_layers"]:
            for lb in spec_r["cf_layers"]:
                v = compute_mknn(acts[D][la][va_unique], acts[R][lb][va_unique], k=10)
                mknn_grid[f"{la}_{lb}"] = round(float(v), 4)
        best_mk_key, best_mk_val = max(mknn_grid.items(), key=lambda kv: kv[1])
        ma_mk, mb_mk = [int(x) for x in best_mk_key.split("_")]

        # Causal val grid (batch all L_A per L_B in a single streaming sweep!)
        full_grid_pair = (not spec_r["stream_layers"]) or (D == "llama31-8b") or args.full_depth_grid
        lb_grid = spec_r["cf_layers"] if full_grid_pair else active_lbs
        val_grid = {}
        cfgs = []
        for lb in lb_grid:
            xb_tr = acts[R][lb][tr_idx]
            for la in spec_d["cf_layers"]:
                xa_tr = acts[D][la][tr_idx]
                keep = filter_norm_outliers(xa_tr, xb_tr, 5.0)
                if int(keep.sum()) < args.min_train_rows:
                    val_grid[f"{la}_{lb}"] = None
                    continue
                rmap = fit_procrustes(xa_tr[keep], xb_tr[keep], use_gpu=torch.cuda.is_available())
                pv = rmap.transform(acts[D][la][val_donor_rows])
                cfgs.append({"name": f"{la}_{lb}", "layer_b": lb, "patch_vectors": pv})

        res_map = run_batched_eval_configs(
            engine, tok, rows, tok_ids, subj_idxs, val_pairs, cfgs,
            max_new_tokens=args.max_new_tokens, chunk_size=chunk_size, micro_batch_size=micro_bs,
        )
        for name, (res_d, _) in res_map.items():
            val_grid[name] = res_d["flip_rate"]

        plateau = summarize_depth_plateau(val_grid, len(val_pairs))
        payload["pairs"][pk] = {
            "status": "OK",
            "donor": D,
            "recipient": R,
            "selection_condition": sel_cond,
            "full_grid_swept": bool(full_grid_pair),
            "n_val_pairs": len(val_pairs),
            "best_layer_donor": plateau["best_la"],
            "best_layer_recip": plateau["best_lb"],
            "donor_depth_pct": round(100.0 * plateau["best_la"] / spec_d["num_layers"], 1),
            "recipient_depth_pct": round(100.0 * plateau["best_lb"] / spec_r["num_layers"], 1),
            "plateau_summary": plateau,
            "mknn_grid": mknn_grid,
            "mknn_best_sel": {"value": best_mk_val, "layers": [ma_mk, mb_mk]},
            "val_grid": val_grid,
            "elapsed_s": round(time.time() - t_pair, 1),
        }
        payload["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["wall_seconds"] = round(time.time() - t0, 1)
        payload["peak_vram_gib"] = peak_vram_gib()
        payload["gpu_temp_max_c"] = tracker.get("gpu_temp_max_c")
        atomic_write_json(out_path, payload)
        maybe_abort_on_gpu_temp(args.abort_gpu_temp_c, tracker)
        print(f"[depth-sweep:{R}] {pk} -> L{plateau['best_la']}->L{plateau['best_lb']} "
              f"(val={plateau['best_val_flip']:.3f} ± {plateau['val_se']:.3f}, "
              f"donor_1se={plateau['donor_plateau_1se']}, mKNN_best={best_mk_val:.3f}@L{ma_mk}->L{mb_mk}) "
              f"in {payload['pairs'][pk]['elapsed_s']}s", flush=True)

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 10. STAGE: eval-recipient (held-out test battery + uncensored k-sweep)
# ---------------------------------------------------------------------------
def eval_condition_on_test(
    engine: BlockStreamingEngine,
    tok,
    rows: list[dict],
    tok_ids: list[list[int]],
    subj_idxs: list[int],
    acts: dict,
    metas: dict,
    core3: CanonicalCore,
    core3_rows: list[int],
    D: str,
    R: str,
    la_star: int,
    lb_star: int,
    self_best_layer: int,
    mknn_best_sel: dict,
    cdef: dict,
    cond_name: str,
    args,
    chunk_size: int,
    micro_bs: int,
) -> dict:
    """Evaluate ONE condition (all_train or joint) on held-out test pairs with:
      - unpatched, self_at_lb, self_at_best
      - full_rigid (scale_norm) & full_rigid_opt_scale (scale_opt)
      - uncensored K_SWEEP_LARGE (up to 2048)
      - frozen 3-way Core_256 hub (zero refit, with attach_seconds & r2_to_consensus)
      - val-tuned Ridge Affine (selected strictly on val_pairs)
      - 5-seed span-preserving (Full) & rank-matched (k=256) Haar nulls
      - target- & subject-disjoint shuffled-donor control (with logged audit)
      - mKNN-best layer control (stored under mknn_best_eval, never overwriting mknn_best_sel)
      - 8-token coherence degeneracy check on n=40 prompts
      - two-way + one-way cluster bootstrap CIs and exact McNemar stats
    """
    tr_idx = cdef["train_idx"]
    val_pairs = cdef["val_pairs"]
    test_pairs = cdef["test_pairs"]
    if len(tr_idx) < args.min_train_rows or len(val_pairs) < args.min_val_pairs or len(test_pairs) < args.min_test_pairs:
        return {
            "status": "INSUFFICIENT_DATA",
            "condition": cond_name,
            "n_train": len(tr_idx),
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
        }

    use_gpu = torch.cuda.is_available()
    seed = args.seed
    val_donor_rows = [d_i for d_i, _ in val_pairs]
    test_donor_rows = [d_i for d_i, _ in test_pairs]
    test_recip_rows = [r_i for _, r_i in test_pairs]

    # Train-only 5x norm outlier filter
    xa_tr_raw = acts[D][la_star][tr_idx]
    xb_tr_raw = acts[R][lb_star][tr_idx]
    keep = filter_norm_outliers(xa_tr_raw, xb_tr_raw, 5.0)
    xa_f, xb_f = xa_tr_raw[keep], xb_tr_raw[keep]
    n_train_clean = int(keep.sum())
    max_rank = int(min(n_train_clean - 1, xa_f.shape[1], xb_f.shape[1]))

    # Train-only sink guard threshold (Qwen BOS-less attention sinks)
    na_raw = np.linalg.norm(np.asarray(xa_tr_raw, dtype=np.float64), axis=1)
    thresh_a = float(5.0 * np.median(na_raw[na_raw > 0])) if np.any(na_raw > 0) else float("inf")
    xa_te = acts[D][la_star][test_donor_rows]
    xb_te_native = acts[R][lb_star][test_recip_rows]
    ok_te = np.linalg.norm(np.asarray(xa_te, dtype=np.float64), axis=1) <= thresh_a

    def guarded(vecs: np.ndarray) -> np.ndarray:
        out = np.asarray(vecs, dtype=np.float64).copy()
        out[~ok_te] = xb_te_native[~ok_te]
        return out

    # Fit rigid Procrustes, uncensored PCA sweep, and Ridge Affine sweep strictly on train
    rmap_full = fit_procrustes(xa_f, xb_f, use_gpu=use_gpu)
    ks_avail = [k for k in K_SWEEP_LARGE if k <= max_rank]
    pca_maps = fit_pca_procrustes(xa_f, xb_f, ks_avail, use_gpu=use_gpu)
    aff_maps = fit_ridge_affine_sweep(xa_f, xb_f, AFFINE_LAMBDAS, use_gpu=use_gpu)

    # Val-only Ridge Affine (lambda, match_spread) selection (batched in one streaming sweep!)
    aff_val_cfgs = []
    for lam in AFFINE_LAMBDAS:
        for ms in (False, True):
            pv = aff_maps[lam].transform(acts[D][la_star][val_donor_rows], match_spread=ms)
            aff_val_cfgs.append({"name": f"lam{lam}_ms{int(ms)}", "layer_b": lb_star, "patch_vectors": pv})
    aff_val_res = run_batched_eval_configs(
        engine, tok, rows, tok_ids, subj_idxs, val_pairs, aff_val_cfgs,
        max_new_tokens=args.max_new_tokens, chunk_size=chunk_size, micro_batch_size=micro_bs, max_samples=0,
    )
    best_lam, best_ms, best_aff_val = AFFINE_LAMBDAS[0], False, -1.0
    for lam in AFFINE_LAMBDAS:
        for ms in (False, True):
            v = aff_val_res[f"lam{lam}_ms{int(ms)}"][0]["flip_rate"]
            if v > best_aff_val:
                best_aff_val, best_lam, best_ms = v, lam, ms
    aff_best = aff_maps[best_lam]

    # Build all test configs and run grouped by layer_b
    test_cfgs: list[dict] = [
        {"name": "unpatched", "layer_b": None, "patch_vectors": None},
        {"name": "self_at_lb", "layer_b": lb_star, "patch_vectors": acts[R][lb_star][test_donor_rows].astype(np.float64)},
        {"name": "self_at_best", "layer_b": self_best_layer, "patch_vectors": acts[R][self_best_layer][test_donor_rows].astype(np.float64)},
        {"name": "full_rigid", "layer_b": lb_star, "patch_vectors": guarded(rmap_full.transform(xa_te))},
        {"name": "full_rigid_opt_scale", "layer_b": lb_star, "patch_vectors": guarded(rmap_full.transform(xa_te, use_opt_scale=True))},
        {"name": "affine", "layer_b": lb_star, "patch_vectors": guarded(aff_best.transform(xa_te, match_spread=best_ms))},
    ]

    for k in sorted(pca_maps.keys()):
        test_cfgs.append({
            "name": f"pca_k{k}",
            "layer_b": lb_star,
            "patch_vectors": guarded(pca_maps[k].transform(xa_te)),
        })

    # Frozen 3-way Transformer Core_256 hub (zero refit!)
    hub_meta = {}
    try:
        patch_hub, layer_hub, attach_info = core3_hub_patch(
            core3, core3_rows, acts, metas, D, R, la_star, lb_star, test_donor_rows, use_gpu=use_gpu
        )
        test_cfgs.append({"name": "core3_hub", "layer_b": layer_hub, "patch_vectors": guarded(patch_hub)})
        hub_meta = {"patch_layer": layer_hub, **attach_info}
    except Exception as e:  # noqa: BLE001
        hub_meta = {"error": str(e)}

    # 5-seed span-preserving (Full) and rank-matched (k=256) Haar nulls
    for s in range(HAAR_SEEDS):
        sp_map = random_span_preserving_map(rmap_full, xb_f, seed=det_seed(seed, "haar_full", D, R, cond_name, s), use_gpu=use_gpu)
        test_cfgs.append({
            "name": f"haar_full_s{s}",
            "layer_b": lb_star,
            "patch_vectors": guarded(sp_map.transform(xa_te)),
        })
        if 256 in pca_maps:
            sp_k = random_pca_span_map(pca_maps[256], seed=det_seed(seed, "haar_k256", D, R, cond_name, s))
            test_cfgs.append({
                "name": f"haar_k256_s{s}",
                "layer_b": lb_star,
                "patch_vectors": guarded(sp_k.transform(xa_te)),
            })

    # Target- & subject-disjoint shuffled-donor control (with violation audit!)
    shuf_donors, derange_audit = build_deranged_donors_strict(rows, test_pairs, det_seed(seed, "shuf", D, R, cond_name))
    xa_shuf = acts[D][la_star][shuf_donors]
    ok_shuf = np.linalg.norm(np.asarray(xa_shuf, dtype=np.float64), axis=1) <= thresh_a
    pv_shuf = np.asarray(rmap_full.transform(xa_shuf), dtype=np.float64)
    pv_shuf[~ok_shuf] = xb_te_native[~ok_shuf]
    test_cfgs.append({"name": "shuffled_donor", "layer_b": lb_star, "patch_vectors": pv_shuf})

    # mKNN-best surface-similarity control (never overwrites mknn_best_sel!)
    ma_mk, mb_mk = mknn_best_sel["layers"]
    xa_mk = acts[D][ma_mk][tr_idx]
    xb_mk = acts[R][mb_mk][tr_idx]
    keep_mk = filter_norm_outliers(xa_mk, xb_mk, 5.0)
    if int(keep_mk.sum()) >= args.min_train_rows:
        rmap_mk = fit_procrustes(xa_mk[keep_mk], xb_mk[keep_mk], use_gpu=use_gpu)
        test_cfgs.append({
            "name": "mknn_best_eval",
            "layer_b": mb_mk,
            "patch_vectors": rmap_mk.transform(acts[D][ma_mk][test_donor_rows]),
        })

    # Run ALL test configs (6-token greedy, matching Phases 1-6)
    test_res = run_batched_eval_configs(
        engine, tok, rows, tok_ids, subj_idxs, test_pairs, test_cfgs,
        max_new_tokens=args.max_new_tokens, chunk_size=chunk_size, micro_batch_size=micro_bs,
    )

    # 8-token coherence / degeneracy check on n=40 prompts for headline configs
    coh_n = min(COHERENCE_N, len(test_pairs))
    coh_pairs = test_pairs[:coh_n]
    coh_names = ["unpatched", "self_at_lb", "full_rigid", "pca_k256", "core3_hub", "affine", "haar_full_s0", "shuffled_donor"]
    cfg_by_name = {c["name"]: c for c in test_cfgs}
    coh_cfgs = []
    for nm in coh_names:
        if nm in cfg_by_name:
            c = cfg_by_name[nm]
            pv = None if c["patch_vectors"] is None else c["patch_vectors"][:coh_n]
            coh_cfgs.append({"name": nm, "layer_b": c["layer_b"], "patch_vectors": pv})
    coh_res = run_batched_eval_configs(
        engine, tok, rows, tok_ids, subj_idxs, coh_pairs, coh_cfgs,
        max_new_tokens=COHERENCE_MAX_NEW_TOKENS, chunk_size=chunk_size, micro_batch_size=micro_bs, max_samples=4,
    )

    # Statistics: two-way (donor x recipient) + one-way (recipient) cluster bootstrap & exact McNemar
    donor_clusters = [rows[d_i]["subj_norm"] for d_i, _ in test_pairs]
    recip_clusters = [rows[r_i]["subj_norm"] for _, r_i in test_pairs]
    hits_full = np.asarray(test_res["full_rigid"][1], dtype=bool)
    hits_aff = np.asarray(test_res["affine"][1], dtype=bool)
    hits_haar0 = np.asarray(test_res["haar_full_s0"][1], dtype=bool)
    haar_full_flips = [test_res[f"haar_full_s{s}"][0]["flip_rate"] for s in range(HAAR_SEEDS)]
    haar5_mean_hits = np.mean([np.asarray(test_res[f"haar_full_s{s}"][1], dtype=np.float64) for s in range(HAAR_SEEDS)], axis=0)
    haar_k256_flips = [
        test_res[f"haar_k256_s{s}"][0]["flip_rate"]
        for s in range(HAAR_SEEDS) if f"haar_k256_s{s}" in test_res
    ]

    mc_main = mcnemar_and_bootstrap(hits_full, hits_haar0, seed=det_seed(seed, "mc_main", D, R, cond_name))
    cb1_main = cluster_bootstrap_diff(hits_full.astype(np.float64), haar5_mean_hits, recip_clusters, seed=det_seed(seed, "cb1", D, R, cond_name))
    cb2_main = two_way_cluster_bootstrap_diff(hits_full.astype(np.float64), haar5_mean_hits, donor_clusters, recip_clusters, seed=det_seed(seed, "cb2", D, R, cond_name))
    mc_aff = mcnemar_and_bootstrap(hits_aff, hits_full, seed=det_seed(seed, "mc_aff", D, R, cond_name))
    cb2_aff = two_way_cluster_bootstrap_diff(hits_aff.astype(np.float64), hits_full.astype(np.float64), donor_clusters, recip_clusters, seed=det_seed(seed, "cb2_aff", D, R, cond_name))

    flip_full = test_res["full_rigid"][0]["flip_rate"]
    self_lb = test_res["self_at_lb"][0]["flip_rate"]
    haar_mean = float(np.mean(haar_full_flips))
    margin_haar5 = flip_full - haar_mean

    flip_by_k = {
        str(k): test_res[f"pca_k{k}"][0]["flip_rate"]
        for k in sorted(pca_maps.keys()) if f"pca_k{k}" in test_res
    }
    var_by_k = {
        str(k): {
            "var_donor": round(pca_maps[k].var_explained_a, 4),
            "var_recip": round(pca_maps[k].var_explained_b, 4),
        }
        for k in sorted(pca_maps.keys())
    }
    k85_info = compute_k85(flip_by_k, flip_full, max_rank=max_rank, thresh=0.85)
    k256_flip = flip_by_k.get("256")
    k256_ret = (float(k256_flip) / flip_full) if (k256_flip is not None and flip_full > 0.0) else None

    methods_summary = {}
    hits_packed = {}
    for name, (res_d, hits_l) in test_res.items():
        methods_summary[name] = {
            k: res_d[k] for k in ("n_pairs", "flip_rate", "retain_rate", "collapse_rate", "n_flip", "n_collapse")
        }
        hits_packed[name] = pack_bools(hits_l)

    coherence8_summary = {
        nm: {
            "n_prompts": coh_res[nm][0]["n_pairs"],
            "collapse_rate": coh_res[nm][0]["collapse_rate"],
            "flip_rate": coh_res[nm][0]["flip_rate"],
            "samples": coh_res[nm][0]["samples"],
        }
        for nm in coh_res
    }

    gate_raw = {
        "flip_rate": flip_full,
        "self_at_lb": self_lb,
        "flip_ratio_self": round(flip_full / self_lb, 4) if self_lb > 0 else 0.0,
        "margin_vs_haar5": round(margin_haar5, 4),
        "ci95_lo_2way_vs_haar5": round(cb2_main["ci95_lo"], 4),
        "ci95_hi_2way_vs_haar5": round(cb2_main["ci95_hi"], 4),
        "ci95_lo_1way_vs_haar5": round(cb1_main["ci95_lo"], 4),
        "mcnemar_p_unadjusted": mc_main["mcnemar_p"],
        "shuf_flip": test_res["shuffled_donor"][0]["flip_rate"],
        "collapse": test_res["full_rigid"][0]["collapse_rate"],
        "coherence8_collapse_rate": coherence8_summary.get("full_rigid", {}).get("collapse_rate"),
        "k256_retention": round(k256_ret, 4) if k256_ret is not None else None,
        "affine_minus_rigid_pp": round(100.0 * (test_res["affine"][0]["flip_rate"] - flip_full), 2),
        "affine_mcnemar_p_unadjusted": mc_aff["mcnemar_p"],
    }

    return {
        "status": "OK",
        "condition": cond_name,
        "n_train_raw": len(tr_idx),
        "n_train_clean": n_train_clean,
        "train_outliers_dropped": int((~keep).sum()),
        "n_guarded_test_rows": int((~ok_te).sum()),
        "max_rank": max_rank,
        "n_over_d_donor": round(n_train_clean / max(xa_f.shape[1], 1), 3),
        "scale_norm": round(float(rmap_full.scale_norm), 4),
        "scale_opt": round(float(rmap_full.scale_opt), 4),
        "affine_cfg": {"lambda": best_lam, "match_spread": best_ms, "val_flip": best_aff_val},
        "core3_hub_meta": hub_meta,
        "derangement_audit": derange_audit,
        "mknn_best_sel": mknn_best_sel,
        "methods": methods_summary,
        "flip_by_k": flip_by_k,
        "var_by_k": var_by_k,
        "k85": k85_info,
        "coherence_8tok": coherence8_summary,
        "stats": {
            "mcnemar_primary_vs_haar0": mc_main,
            "two_way_cluster_boot_primary_vs_haar5": cb2_main,
            "one_way_cluster_boot_primary_vs_haar5": cb1_main,
            "mcnemar_affine_vs_rigid": mc_aff,
            "two_way_cluster_boot_affine_vs_rigid": cb2_aff,
            "haar_full_flip_mean": round(haar_mean, 4),
            "haar_full_per_seed": haar_full_flips,
            "haar_k256_flip_mean": round(float(np.mean(haar_k256_flips)), 4) if haar_k256_flips else None,
            "k256_retention": round(k256_ret, 4) if k256_ret is not None else None,
        },
        "gate_raw": gate_raw,
        "hits_packed": hits_packed,
    }


def stage_eval_recipient(args) -> None:
    torch.set_num_threads(2)
    t0 = time.time()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R = args.model
    spec_r = MODEL_SPECS_PC09[R]
    donors = RECIPIENT_DONORS[R]
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ds_path = reports_dir / f"depth_sweep_{R}.json"
    if not ds_path.exists():
        raise FileNotFoundError(f"Missing depth sweep checkpoint: {ds_path} (run --stage depth-sweep first)")
    depth_sweep = json.loads(ds_path.read_text())

    out_path = reports_dir / f"eval_{R}.json"
    prev = load_json_if_exists(out_path) if args.resume else None
    existing_pairs = dict((prev or {}).get("pairs", {}))

    rows = [json.loads(ln) for ln in Path(args.dataset).read_text().splitlines()]
    need_models = sorted(set([R] + donors + WARM_HUB_MODELS))
    metas, acts = {}, {}
    for m in need_models:
        metas[m], acts[m] = load_model_meta_and_acts(args, m)

    print(f"[eval-recipient:{R}] fitting frozen 3-way Transformer Core_256 hub ...", flush=True)
    core3, core3_rows = fit_frozen_core3(rows, acts, metas, use_gpu=torch.cuda.is_available())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracker = {"gpu_temp_max_c": None}
    engine, tok = load_engine_and_tokenizer(R, args.model_dir)

    tok_ids, subj_idxs = [], []
    for r in rows:
        ids, s_i, _ = find_subject_final_token(tok, r["prompt"], r["subj_start"], r["subj_end"])
        tok_ids.append(ids)
        subj_idxs.append(s_i)

    chunk_size = args.chunk_size or spec_r["default_chunk_size"]
    micro_bs = args.micro_batch_size or spec_r["default_micro_batch"]
    self_best_layer = int(depth_sweep["self_best_layer"])

    payload = {
        "stage": "eval-recipient",
        "recipient": R,
        "hf_id": spec_r["hf_id"],
        "self_best_layer": self_best_layer,
        "self_swap_val_grid": depth_sweep["self_swap_val_grid"],
        "core3_rows": len(core3_rows),
        "donors": donors,
        "pairs": existing_pairs,
        "start_utc": start_utc,
        "resumed_from": (prev or {}).get("end_utc") if prev else None,
        "provenance": build_provenance(args, {"dataset_sha256": sha256_file(Path(args.dataset))}),
    }

    for D in donors:
        pk = f"{D}->{R}"
        if pk in payload["pairs"]:
            print(f"[eval-recipient:{R}] skipping already-completed {pk}", flush=True)
            continue
        ds_pair = depth_sweep.get("pairs", {}).get(pk)
        if not ds_pair or ds_pair.get("status") != "OK":
            payload["pairs"][pk] = {"status": "INSUFFICIENT_DATA", "reason": "depth_sweep_not_ok"}
            atomic_write_json(out_path, payload)
            continue

        t_pair = time.time()
        la_star = int(ds_pair["best_layer_donor"])
        lb_star = int(ds_pair["best_layer_recip"])
        mknn_best_sel = ds_pair["mknn_best_sel"]
        splits = build_pair_splits(rows, metas[D], metas[R], args.val_pairs, args.test_pairs, args.seed)

        if args.conditions == "both" or (args.conditions == "auto" and (D, R) in BOTH_CONDITION_PAIRS):
            cond_list = ["all_train", "joint"]
        else:
            # Primary condition: joint when sufficient, else all_train (e.g. 0.5B extreme weak-to-strong)
            if len(splits["joint"]["train_idx"]) >= args.min_train_rows and len(splits["joint"]["test_pairs"]) >= args.min_test_pairs:
                cond_list = ["joint"]
            else:
                cond_list = ["all_train"]

        cond_results = {}
        for cname in cond_list:
            print(f"[eval-recipient:{R}] {pk} | cond={cname} | L{la_star}->L{lb_star} ...", flush=True)
            cond_results[cname] = eval_condition_on_test(
                engine=engine, tok=tok, rows=rows, tok_ids=tok_ids, subj_idxs=subj_idxs,
                acts=acts, metas=metas, core3=core3, core3_rows=core3_rows,
                D=D, R=R, la_star=la_star, lb_star=lb_star, self_best_layer=self_best_layer,
                mknn_best_sel=mknn_best_sel, cdef=splits[cname], cond_name=cname,
                args=args, chunk_size=chunk_size, micro_bs=micro_bs,
            )
            maybe_abort_on_gpu_temp(args.abort_gpu_temp_c, tracker)

        # Primary condition pointer for gate evaluation: prefer joint for Track 9B/standard pairs, all_train fallback
        primary_cond = "joint" if ("joint" in cond_results and cond_results["joint"].get("status") == "OK") else (
            "all_train" if ("all_train" in cond_results and cond_results["all_train"].get("status") == "OK") else None
        )

        payload["pairs"][pk] = {
            "status": "OK" if primary_cond is not None else "INSUFFICIENT_DATA",
            "donor": D,
            "recipient": R,
            "donor_d_model": MODEL_SPECS_PC09[D]["hidden_size"],
            "recipient_d_model": spec_r["hidden_size"],
            "donor_total_params_b": MODEL_SPECS_PC09[D]["total_params_b"],
            "donor_active_params_b": MODEL_SPECS_PC09[D]["active_params_b"],
            "donor_is_moe": MODEL_SPECS_PC09[D]["is_moe"],
            "recipient_is_moe": spec_r["is_moe"],
            "best_layer_donor": la_star,
            "best_layer_recip": lb_star,
            "donor_depth_pct": ds_pair["donor_depth_pct"],
            "recipient_depth_pct": ds_pair["recipient_depth_pct"],
            "plateau_summary": ds_pair["plateau_summary"],
            "mknn_grid": ds_pair["mknn_grid"],
            "val_grid": ds_pair["val_grid"],
            "mknn_best_sel": mknn_best_sel,
            "primary_condition": primary_cond,
            "conditions": cond_results,
            "elapsed_s": round(time.time() - t_pair, 1),
        }
        payload["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["wall_seconds"] = round(time.time() - t0, 1)
        payload["peak_vram_gib"] = peak_vram_gib()
        payload["gpu_temp_max_c"] = tracker.get("gpu_temp_max_c")
        atomic_write_json(out_path, payload)

        if primary_cond:
            gr = cond_results[primary_cond]["gate_raw"]
            k85 = cond_results[primary_cond]["k85"]
            print(f"[eval-recipient:{R}] {pk} [{primary_cond}] flip={100*gr['flip_rate']:.1f}% "
                  f"(self={100*gr['self_at_lb']:.1f}%, {100*gr['flip_ratio_self']:.1f}% of self) "
                  f"| k85={k85['k85_interp']} ({k85['k85_status']}) | affΔ={gr['affine_minus_rigid_pp']:+.1f}pp "
                  f"| {payload['pairs'][pk]['elapsed_s']}s", flush=True)

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(args.cooldown_s)


# ---------------------------------------------------------------------------
# 11. STAGE: finalize (Holm-Bonferroni + Rank-Law Classifier + Verdicts)
# ---------------------------------------------------------------------------
def _compact_condition_for_report(cr: dict) -> dict:
    """Strip packed hit bit-vectors for the compact aggregated report while preserving all metrics."""
    if cr.get("status") != "OK":
        return cr
    return {k: v for k, v in cr.items() if k != "hits_packed"}


def _aggregate_family_verdict(pair_verdicts: dict[str, dict]) -> str:
    vs = [v["verdict"] for v in pair_verdicts.values()]
    if not vs or all(v == "INSUFFICIENT_DATA" for v in vs):
        return "INSUFFICIENT_DATA"
    if all(v == "PASS" for v in vs):
        return "PASS"
    n_ok = sum(1 for v in vs if v in ("PASS", "PARTIAL"))
    if n_ok >= math.ceil(0.66 * len(vs)) and all(v != "INSUFFICIENT_DATA" for v in vs):
        return "PARTIAL"
    return "BOUNDARY"


def stage_finalize(args) -> None:
    torch.set_num_threads(2)
    reports_dir = Path(args.reports_dir)
    out_json = Path(args.out_json)

    evals = {}
    for m in RECIPIENT_DONORS:
        ev = load_json_if_exists(reports_dir / f"eval_{m}.json")
        if ev is not None:
            evals[m] = ev
    if not evals:
        raise FileNotFoundError(f"No eval_<model>.json checkpoints found in {reports_dir}")

    pairs_all: dict[str, dict] = {}
    for m, ev in evals.items():
        for pk, pres in ev.get("pairs", {}).items():
            pairs_all[pk] = pres

    # Helper to fetch gate_raw for a pair (primary condition)
    def _pair_primary_cond(pk: str) -> tuple[str | None, dict | None]:
        pres = pairs_all.get(pk)
        if not pres or pres.get("status") != "OK":
            return None, None
        pc = pres.get("primary_condition")
        if not pc or pc not in pres.get("conditions", {}):
            return None, None
        return pc, pres["conditions"][pc]

    # --- Holm-Bonferroni on Track 9A primary family (m=6; k256 not gated since rank scaling is tested!) ---
    pvals_9a = {}
    for pk in TRACK_9A_PRIMARY_PAIRS:
        _, cr = _pair_primary_cond(pk)
        if cr and cr.get("gate_raw"):
            pvals_9a[pk] = float(cr["gate_raw"]["mcnemar_p_unadjusted"])
    holm_9a = holm_bonferroni(pvals_9a) if pvals_9a else {}
    verdicts_9a = {}
    for pk in TRACK_9A_PRIMARY_PAIRS:
        pc, cr = _pair_primary_cond(pk)
        raw = cr.get("gate_raw") if cr else None
        hp = holm_9a.get(pk, 1.0)
        verdicts_9a[pk] = {
            "condition": pc,
            "verdict": evaluate_pair_gate(raw, hp, require_k256=False),
            "holm_p": hp,
            "mcnemar_p_unadjusted": (raw or {}).get("mcnemar_p_unadjusted"),
        }

    # --- Holm-Bonferroni on Track 9B primary Sparse MoE family (m=6; k256 retention >= 75% gated!) ---
    pvals_9b = {}
    for pk in TRACK_9B_PRIMARY_PAIRS:
        _, cr = _pair_primary_cond(pk)
        if cr and cr.get("gate_raw"):
            pvals_9b[pk] = float(cr["gate_raw"]["mcnemar_p_unadjusted"])
    holm_9b = holm_bonferroni(pvals_9b) if pvals_9b else {}
    verdicts_9b = {}
    for pk in TRACK_9B_PRIMARY_PAIRS:
        pc, cr = _pair_primary_cond(pk)
        raw = cr.get("gate_raw") if cr else None
        hp = holm_9b.get(pk, 1.0)
        verdicts_9b[pk] = {
            "condition": pc,
            "verdict": evaluate_pair_gate(raw, hp, require_k256=True),
            "holm_p": hp,
            "mcnemar_p_unadjusted": (raw or {}).get("mcnemar_p_unadjusted"),
        }

    # --- Holm-Bonferroni across ALL pairs for Affine - Rigid non-rigid distortion check ---
    aff_pvals = {}
    for pk in pairs_all:
        _, cr = _pair_primary_cond(pk)
        if cr and cr.get("gate_raw"):
            aff_pvals[pk] = float(cr["gate_raw"]["affine_mcnemar_p_unadjusted"])
    holm_aff = holm_bonferroni(aff_pvals) if aff_pvals else {}

    # --- Track 9A Rank-Law Classification (all_train primary + joint companion, Llama & Qwen-7B ladders) ---
    def _build_ladder(recip: str, donors_seq: list[str], cond_name: str) -> dict:
        rungs = []
        for dk in donors_seq:
            pk = f"{dk}->{recip}"
            pres = pairs_all.get(pk)
            cr = (pres or {}).get("conditions", {}).get(cond_name)
            if cr and cr.get("status") == "OK":
                k85 = cr["k85"]
                rungs.append({
                    "pair": pk,
                    "donor": dk,
                    "d_donor": MODEL_SPECS_PC09[dk]["hidden_size"],
                    "total_params_b": MODEL_SPECS_PC09[dk]["total_params_b"],
                    "active_params_b": MODEL_SPECS_PC09[dk]["active_params_b"],
                    "n_train_clean": cr["n_train_clean"],
                    "full_rigid": cr["gate_raw"]["flip_rate"],
                    "k256_retention": cr["gate_raw"]["k256_retention"],
                    "k85_discrete": k85["k85_discrete"],
                    "k85_interp": k85["k85_interp"],
                    "k85_status": k85["k85_status"],
                    "k85_bracketed": k85["k85_bracketed"],
                })
        # Extract iso-width contrasts on the exact same recipient & condition
        def _get_k85(dk: str) -> float | None:
            cr = (pairs_all.get(f"{dk}->{recip}") or {}).get("conditions", {}).get(cond_name)
            if cr and cr.get("status") == "OK":
                return cr["k85"]["k85_interp"]
            return None

        cls = classify_rank_law(
            rungs,
            iso_3b_vs_moe=(_get_k85("qwen25-3b"), _get_k85("qwen3-30b-a3b-base")),
            iso_14b_vs_32b=(_get_k85("qwen25-14b"), _get_k85("qwen25-32b")),
        )
        return {"recipient": recip, "condition": cond_name, "rungs": rungs, "classification": cls}

    rank_law = {
        "llama31_8b_all_train": _build_ladder("llama31-8b", DENSE_LADDER_DONORS_LLAMA, "all_train"),
        "llama31_8b_joint": _build_ladder("llama31-8b", DENSE_LADDER_DONORS_LLAMA, "joint"),
        "qwen25_7b_all_train": _build_ladder("qwen25-7b", DENSE_LADDER_DONORS_QWEN7B, "all_train"),
        "qwen25_7b_joint": _build_ladder("qwen25-7b", DENSE_LADDER_DONORS_QWEN7B, "joint"),
    }

    # --- Track 9B Head-to-Head Iso-Width MoE vs Dense (d=2048: Qwen3-30B-A3B vs Qwen2.5-3B) ---
    moe_vs_dense_d2048 = {}
    for recip in ("llama31-8b", "qwen25-7b"):
        comp = {}
        for cond_name in ("all_train", "joint"):
            c_moe = (pairs_all.get(f"qwen3-30b-a3b-base->{recip}") or {}).get("conditions", {}).get(cond_name)
            c_3b = (pairs_all.get(f"qwen25-3b->{recip}") or {}).get("conditions", {}).get(cond_name)
            if c_moe and c_3b and c_moe.get("status") == "OK" and c_3b.get("status") == "OK":
                comp[cond_name] = {
                    "moe_full_rigid": c_moe["gate_raw"]["flip_rate"],
                    "dense3b_full_rigid": c_3b["gate_raw"]["flip_rate"],
                    "moe_k256_retention": c_moe["gate_raw"]["k256_retention"],
                    "dense3b_k256_retention": c_3b["gate_raw"]["k256_retention"],
                    "moe_k85": c_moe["k85"]["k85_interp"],
                    "dense3b_k85": c_3b["k85"]["k85_interp"],
                    "moe_core3_hub": c_moe["methods"].get("core3_hub", {}).get("flip_rate"),
                    "dense3b_core3_hub": c_3b["methods"].get("core3_hub", {}).get("flip_rate"),
                    "moe_attach_r2": c_moe.get("core3_hub_meta", {}).get("donor_attach", {}).get("r2_to_consensus"),
                    "dense3b_attach_r2": c_3b.get("core3_hub_meta", {}).get("donor_attach", {}).get("r2_to_consensus"),
                }
        moe_vs_dense_d2048[recip] = comp

    # Compact pairs table for plotting & results reporting
    pairs_compact = {}
    for pk, pres in sorted(pairs_all.items()):
        pairs_compact[pk] = {
            k: v for k, v in pres.items() if k != "conditions"
        }
        pairs_compact[pk]["conditions"] = {
            cn: _compact_condition_for_report(cr)
            for cn, cr in pres.get("conditions", {}).items()
        }
        pairs_compact[pk]["affine_holm_p"] = holm_aff.get(pk)

    extract_summaries = {}
    for m in PC09_NEW_MODELS:
        ex = load_json_if_exists(reports_dir / f"extract_{m}.json")
        if ex is not None:
            extract_summaries[m] = ex

    report = {
        "schema_version": "pc09_report_v1",
        "stage": "finalize",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "docs/phase9-plan.md",
        "extract_summaries": extract_summaries,
        "pairs_table": pairs_compact,
        "track_9a": {
            "primary_family": TRACK_9A_PRIMARY_PAIRS,
            "pair_verdicts": verdicts_9a,
            "transfer_verdict": _aggregate_family_verdict(verdicts_9a),
            "rank_law": rank_law,
            "primary_rank_law_verdict": rank_law["llama31_8b_all_train"]["classification"]["verdict"],
        },
        "track_9b_sparse_moe": {
            "primary_family": TRACK_9B_PRIMARY_PAIRS,
            "pair_verdicts": verdicts_9b,
            "verdict": _aggregate_family_verdict(verdicts_9b),
            "moe_vs_dense_d2048": moe_vs_dense_d2048,
        },
        "affine_distortion_holm_p": holm_aff,
        "recipient_resources": {
            m: {
                "wall_seconds": ev.get("wall_seconds"),
                "peak_vram_gib": ev.get("peak_vram_gib"),
                "gpu_temp_max_c": ev.get("gpu_temp_max_c"),
                "start_utc": ev.get("start_utc"),
                "end_utc": ev.get("end_utc"),
            }
            for m, ev in evals.items()
        },
        "provenance": build_provenance(args),
    }
    atomic_write_json(out_json, report)
    print(f"[finalize] wrote {out_json}", flush=True)
    print(f"[finalize] Track 9A Transfer = {report['track_9a']['transfer_verdict']} | "
          f"Rank Law = {report['track_9a']['primary_rank_law_verdict']}", flush=True)
    print(f"[finalize] Track 9B 128-Expert MoE = {report['track_9b_sparse_moe']['verdict']}", flush=True)


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Phase 9 (PC-09): Large-Scale Core Scaling Law (14B/30B-MoE/32B) & Sparse MoE Universality"
    )
    ap.add_argument("--stage", required=True, choices=["extract", "depth-sweep", "eval-recipient", "finalize"])
    ap.add_argument("--model", choices=list(MODEL_SPECS_PC09))
    ap.add_argument("--model-dir", help="Local directory containing model weights & tokenizer")
    ap.add_argument("--dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--activations-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_pc09"))
    ap.add_argument("--warm-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--pc05-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations_pc05"))
    ap.add_argument("--reports-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports_pc09"))
    ap.add_argument("--out-json", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc09_report.json"))
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=6)
    ap.add_argument("--val-pairs", type=int, default=150)
    ap.add_argument("--test-pairs", type=int, default=500)
    ap.add_argument("--min-train-rows", type=int, default=200)
    ap.add_argument("--min-val-pairs", type=int, default=60)
    ap.add_argument("--min-test-pairs", type=int, default=100)
    ap.add_argument("--conditions", choices=["auto", "both", "primary"], default="auto")
    ap.add_argument("--full-depth-grid", action="store_true", help="Force full L_A x L_B grid for all donors on streamed recipients")
    ap.add_argument("--no-exact-prune", action="store_true", help="Disable exact 1-token prefix pruning in --stage extract")
    ap.add_argument("--abort-gpu-temp-c", type=float, default=85.0)
    ap.add_argument("--cooldown-s", type=int, default=15)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--git-hash", default="unknown")
    return ap.parse_args()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(2)
    args = parse_args()

    if args.stage in ("extract", "depth-sweep", "eval-recipient"):
        if not args.model or not args.model_dir:
            raise SystemExit(f"--model and --model-dir are required for --stage {args.stage}")
        if args.stage in ("depth-sweep", "eval-recipient") and args.model not in RECIPIENT_DONORS:
            raise SystemExit(f"Model {args.model!r} is not a configured recipient ({sorted(RECIPIENT_DONORS)})")

    if args.stage == "extract":
        stage_extract(args)
    elif args.stage == "depth-sweep":
        stage_depth_sweep(args)
    elif args.stage == "eval-recipient":
        stage_eval_recipient(args)
    elif args.stage == "finalize":
        stage_finalize(args)


if __name__ == "__main__":
    main()
