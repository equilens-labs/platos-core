#!/usr/bin/env python3
"""Phase 17 (PC-17 / WF-24B): Cross-Paradigm Sheaf Alignment & Zero-Text Symbolic
Knowledge Graph Node.

Pre-registered plan: docs/phase17-plan.md (upgrading docs/proposals/Symbolic.md with
all 5 review upgrades + independent pre-run audit fixes B1-B5 / M1-M7):
  1. Connection Laplacian (L_F) Symbolic Participation Norm Gate (p_{S,m} >= 0.125)
     preventing 3-clique neural-only modes from inflating r_core.
  2. Relation/type-stratified permutation null (C_perm_strat) + within-relation CSLS
     retrieval preventing coarse entity-type clusters from masquerading as entity
     isomorphism.
  3. Exact centered subspace-preserving causal patching (zero mu_B double-counting) +
     paired val-tuned Ridge Affine arm (lam x match_spread) separating spectral stretch
     from non-isomorphism.
  4. Zero new neural extraction for Phases 0-3 (reuses cached CounterFact SYM_LAYER
     activations) + Regime B held-out CounterFact-relation ablation (anti-lookup-table) +
     bounded mega-hub subgraph construction (<= max_entities, <= max_triples).
  5. Self-contained zero-bloat symbolic embeddings (deterministic float64 HMT
     randomized SVD SPPMI S_Spec + pure-PyTorch complex unit-circle RotatE with L2-scaled
     init, zero pykeen/R720).

Subcommands (--stage):
  build-kg    : Anchor CounterFact subjects to Wikidata5M QIDs (deterministic triple
                disambiguation), strip ALL text immediately, build bounded Regime A
                (full_kg) and Regime B (no_cf_rel) integer subgraphs + 1,000 LP triples.
  train-kge   : Compute deterministic S_Spec (SPPMI HMT-SVD) and 3-seed S_RotatE for
                Regime A and Regime B; enforce LP sanity gate (MRR>=0.25, Hits@10>=0.40).
  sheaf-diag  : Pure-CPU float64 rank sweep k in {32, 64, 128, 256}: pairwise O(k) &
                val-tuned Ridge Affine, full & within-relation CSLS (val + test), val-only
                selected_k, triangle holonomy & eigenangles, L_F spectrum & symbolic
                participation norm p_{S,m}, and geometric feasibility halt gate.
  eval-causal : GPU causal patching gate (one warm BF16 LLM at a time) across
                all 6 arms (+ affine paired arms + Regime B) using exact centered
                subspace-preserving patching, mid-loop thermal abort, and atomic --resume.
  finalize    : CPU aggregation, exact paired McNemar + two-way cluster bootstrap +
                Holm-Bonferroni (m=3), 4-tier falsification decision matrix, and
                wf24b_causal_table.md (with 20 qualitative generation diffs).
"""
from __future__ import annotations

import os

# CRITICAL: Set single-thread BLAS/OMP caps ABOVE `import numpy` to prevent
# OpenBLAS thread contention / CPU thermal spikes!
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import gc
import hashlib
import io
import json
import math
import random
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from platos_core.platos_key_math import (
    filter_norm_outliers_multi,
    fit_generalized_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    holm_bonferroni,
    mcnemar_and_bootstrap,
    two_way_cluster_bootstrap_diff,
)
from pc_sheaf_holonomy_diagnostic import (
    MODEL_CACHE,
    build_connection_laplacian,
    fit_pca_coords,
    haar_holonomy_null,
    holonomy_metrics,
    pairwise_orthogonal_procrustes,
)

try:
    from scipy import sparse as sp_sparse
except ImportError:  # pragma: no cover
    sp_sparse = None  # type: ignore

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


# ---------------------------------------------------------------------------
# 1. Pre-Registered Constants & Model Specifications
# ---------------------------------------------------------------------------

CORE_NEURAL_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
EXTRA_ARCH_MODELS = ["gemma2-9b", "falcon-mamba-7b"]

CORE_SYM_LAYERS = {
    "llama31-8b": 7,
    "mistral-7b-v03": 9,
    "qwen25-7b": 12,
    "gemma2-9b": 22,
    "falcon-mamba-7b": 20,
}

# Paired neural donor for Arm 1 (Neural-to-Neural ceiling) per recipient
NEURAL_CEILING_DONOR = {
    "llama31-8b": "mistral-7b-v03",
    "mistral-7b-v03": "llama31-8b",
    "qwen25-7b": "llama31-8b",
}

RANK_SWEEP_KS = (32, 64, 128, 256)
DEFAULT_SEEDS = (42, 43, 44)
AFFINE_LAMBDAS = [1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]
ALPHA_GRID = (0.8, 1.0, 1.2)
PARTICIPATION_MIN = 0.125  # >= 50% of uniform 4-node participation (1/4 = 0.25)
LP_MIN_MRR = 0.25
LP_MIN_HITS10 = 0.40
FEASIBILITY_MIN_DELTA_R5 = 0.05  # +5 pp within-relation CSLS R@5 over C_perm_strat
VAL_SWAP_PAIRS_N = 150
TEST_SWAP_PAIRS_N = 500
MIN_MATCHED_ANCHORS = 1500
MIN_SPLIT_ANCHORS = {"train": 1000, "val": 200, "test": 200}
DEFAULT_MAX_ENTITIES = 80_000
DEFAULT_MAX_TRIPLES = 250_000
DEFAULT_MAX_OUT_PER_ANCHOR = 64
DEFAULT_MAX_IN_PER_ANCHOR = 32
ANGLE_CDF_GRID_DEG = tuple(float(x) for x in range(0, 185, 5))  # 0, 5, ..., 180

_ABORT_GPU_TEMP_C = 85.0


# ---------------------------------------------------------------------------
# 2. Thermal Guard, Atomic I/O & Deterministic Seed Helpers
# ---------------------------------------------------------------------------

def det_seed(base: int, *parts: Any) -> int:
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def check_thermal_abort(label: str, abort_temp_c: float | None = None) -> float | None:
    thresh = _ABORT_GPU_TEMP_C if abort_temp_c is None else float(abort_temp_c)
    t = gpu_temp_c()
    if t is not None and t >= thresh:
        raise RuntimeError(
            f"[PC-17 THERMAL ABORT] GPU temp {t:.1f} C >= abort threshold {thresh:.1f} C at {label}!"
        )
    return t


def cooldown_wait(seconds: int, label: str, abort_temp_c: float | None = None) -> None:
    if seconds > 0:
        t = check_thermal_abort(f"pre-cooldown:{label}", abort_temp_c=abort_temp_c)
        print(f"[PC-17] Cooldown {seconds}s ({label}) | gpu_temp={t} C", flush=True)
        time.sleep(seconds)
        check_thermal_abort(f"post-cooldown:{label}", abort_temp_c=abort_temp_c)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_bools(arr: np.ndarray | list[bool]) -> dict[str, Any]:
    """Pack boolean array identically to eval_common.pack_bools."""
    a = np.asarray(arr, dtype=bool)
    return {"n": int(a.size), "bitorder": "big", "hex": np.packbits(a, bitorder="big").tobytes().hex()}


def unpack_bools(val: dict[str, Any] | str | list[bool] | np.ndarray) -> np.ndarray:
    """Decode eval_common.pack_bools dict, legacy '0101...' strings, or bool sequences."""
    if isinstance(val, dict):
        n = int(val["n"])
        bitorder = str(val.get("bitorder", "big"))
        if n == 0:
            return np.zeros(0, dtype=bool)
        raw = bytes.fromhex(str(val["hex"]))
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder=bitorder)[:n].astype(bool)
    if isinstance(val, str):
        return np.array([ch == "1" for ch in val], dtype=bool)
    return np.asarray(val, dtype=bool)


def load_cf_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# 3. Wikidata5M Single-Pass Streaming Readers, QID Anchoring & Bounded Subgraphs
# ---------------------------------------------------------------------------

def _iter_lines_from_dir_or_tar(
    wikidata_dir: Path,
    txt_candidates: tuple[str, ...],
    tar_name: str,
    preferred_member_names: set[str],
    fallback_member_names: set[str] | None = None,
) -> Iterator[str]:
    """Stream UTF-8 lines from extracted `.txt` files or single-pass `tarfile(..., 'r|gz')`.

    Avoids `getmembers()` seeks (M3) and never double-reads `all_triplet` + transductive splits.
    """
    found_txts: list[Path] = []
    for name in txt_candidates:
        direct = wikidata_dir / name
        if direct.exists():
            found_txts.append(direct)
        else:
            for sub in sorted(wikidata_dir.glob(f"**/{name}")):
                if sub.is_file():
                    found_txts.append(sub)
                    break
    if found_txts:
        for p in found_txts:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    yield line
        return

    tar_path = wikidata_dir / tar_name
    if not tar_path.exists():
        raise FileNotFoundError(
            f"Neither extracted {txt_candidates} nor archive {tar_path} found in {wikidata_dir}"
        )

    # Single-pass streaming mode ("r|gz"): zero full-archive seek/scan!
    yielded_preferred = False
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bname = Path(m.name).name
            if bname in preferred_member_names:
                yielded_preferred = True
                raw = tf.extractfile(m)
                if raw is None:
                    continue
                for raw_line in raw:
                    yield raw_line.decode("utf-8", errors="replace")
    if yielded_preferred:
        return

    if fallback_member_names:
        yielded_fallback = False
        with tarfile.open(tar_path, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                bname = Path(m.name).name
                if bname in fallback_member_names:
                    yielded_fallback = True
                    raw = tf.extractfile(m)
                    if raw is None:
                        continue
                    for raw_line in raw:
                        yield raw_line.decode("utf-8", errors="replace")
        if yielded_fallback:
            return

    raise RuntimeError(f"No matching members ({preferred_member_names}) inside {tar_path}")


def iter_wikidata_aliases(wikidata_dir: Path) -> Iterator[tuple[str, list[str]]]:
    """Yield (qid, [alias_1, alias_2, ...]) from wikidata5m_entity.txt or wikidata5m_alias.tar.gz."""
    lines = _iter_lines_from_dir_or_tar(
        wikidata_dir,
        txt_candidates=("wikidata5m_entity.txt",),
        tar_name="wikidata5m_alias.tar.gz",
        preferred_member_names={"wikidata5m_entity.txt"},
    )
    for line in lines:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 2:
            continue
        qid = parts[0].strip()
        if not qid.startswith("Q"):
            continue
        aliases = [a.strip() for a in parts[1:] if a.strip()]
        if aliases:
            yield qid, aliases


def iter_wikidata_triples(wikidata_dir: Path) -> Iterator[tuple[str, str, str]]:
    """Yield (h_qid, r_pid, t_qid) triples from Wikidata5M transductive files or tar.gz.

    M3 guard: prefers transductive split files if present; falls back to `wikidata5m_all_triplet.txt`
    only when transductive split files are absent (zero double-counting).
    """
    trans_names = (
        "wikidata5m_transductive_train.txt",
        "wikidata5m_transductive_valid.txt",
        "wikidata5m_transductive_test.txt",
    )
    has_trans = any(
        (wikidata_dir / nm).exists() or any(wikidata_dir.glob(f"**/{nm}"))
        for nm in trans_names
    )
    chosen = trans_names if has_trans else ("wikidata5m_all_triplet.txt",)
    lines = _iter_lines_from_dir_or_tar(
        wikidata_dir,
        txt_candidates=chosen,
        tar_name="wikidata5m_transductive.tar.gz",
        preferred_member_names=set(trans_names),
        fallback_member_names={"wikidata5m_all_triplet.txt"},
    )
    for line in lines:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 3:
            continue
        h, r, t = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if h.startswith("Q") and r.startswith("P") and t.startswith("Q"):
            yield h, r, t


def anchor_counterfact_to_wikidata(
    cf_rows: list[dict[str, Any]],
    alias_iter: Iterator[tuple[str, list[str]]],
    triple_pass1_iter: Iterator[tuple[str, str, str]],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministically match CounterFact `subj_norm` -> exact Wikidata QID.

    Disambiguation rules (strictly deterministic, zero manual scraping):
      1. Unique alias match -> accept (`unique_alias`).
      2. Ambiguous (>1 QID share surface alias): score candidates by verifying exact
         CounterFact triples `(q_subj, relation_id, q_target)` present in Wikidata5M.
         - If max triple hits == 0 -> reject as ambiguous (NEVER guess by popularity!).
         - If unique argmax -> accept (`triple_verified`).
         - If tied at max_hits >= 1 -> tie-break by exact primary-alias match, then strictly
           unique maximum Wikidata5M degree (`triple_verified_tiebreak`); else reject.
    """
    subj_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    needed_surfaces: set[str] = set()
    for r in cf_rows:
        sn = str(r.get("subj_norm") or r["subject"].strip().lower())
        tn = str(r["target_true"]).strip().lower()
        subj_to_rows[sn].append(r)
        needed_surfaces.add(sn)
        needed_surfaces.add(tn)

    primary_to_qids: dict[str, set[str]] = defaultdict(set)
    alias_to_qids: dict[str, set[str]] = defaultdict(set)
    for qid, aliases in alias_iter:
        if not aliases:
            continue
        p0 = aliases[0].strip().lower()
        if p0 in needed_surfaces:
            primary_to_qids[p0].add(qid)
        for a in aliases:
            an = a.strip().lower()
            if an in needed_surfaces:
                alias_to_qids[an].add(qid)

    subj_to_qid: dict[str, str] = {}
    ambiguous_subjs: dict[str, set[str]] = {}
    ambig_cand_qids: set[str] = set()
    ambig_expected: dict[tuple[str, str], set[str]] = defaultdict(set)

    n_unmatched = 0
    n_unique = 0
    for sn, srows in sorted(subj_to_rows.items()):
        cands = alias_to_qids.get(sn, set())
        if not cands:
            n_unmatched += 1
        elif len(cands) == 1:
            subj_to_qid[sn] = next(iter(cands))
            n_unique += 1
        else:
            ambiguous_subjs[sn] = cands
            ambig_cand_qids.update(cands)
            for r in srows:
                rel_id = str(r["relation_id"])
                tn = str(r["target_true"]).strip().lower()
                t_cands = alias_to_qids.get(tn, set())
                if t_cands:
                    for cq in cands:
                        ambig_expected[(cq, rel_id)].update(t_cands)

    cand_hits: Counter[str] = Counter()
    cand_deg: Counter[str] = Counter()
    if ambig_cand_qids:
        for h, r, t in triple_pass1_iter:
            if h in ambig_cand_qids:
                cand_deg[h] += 1
                exp_t = ambig_expected.get((h, r))
                if exp_t and t in exp_t:
                    cand_hits[h] += 1
            if t in ambig_cand_qids:
                cand_deg[t] += 1

    n_triple_verified = 0
    n_triple_tiebreak = 0
    n_ambig_rejected = 0
    for sn, cands in sorted(ambiguous_subjs.items()):
        best_hits = max(cand_hits[q] for q in cands)
        if best_hits <= 0:
            n_ambig_rejected += 1
            continue
        top = [q for q in sorted(cands) if cand_hits[q] == best_hits]
        if len(top) == 1:
            subj_to_qid[sn] = top[0]
            n_triple_verified += 1
            continue
        prim = primary_to_qids.get(sn, set())
        top_prim = [q for q in top if q in prim]
        if len(top_prim) == 1:
            subj_to_qid[sn] = top_prim[0]
            n_triple_tiebreak += 1
            continue
        pool = top_prim if top_prim else top
        max_d = max(cand_deg[q] for q in pool)
        top_deg = [q for q in pool if cand_deg[q] == max_d]
        if len(top_deg) == 1:
            subj_to_qid[sn] = top_deg[0]
            n_triple_tiebreak += 1
        else:
            n_ambig_rejected += 1

    qid_to_splits: dict[str, set[str]] = defaultdict(set)
    for r in cf_rows:
        sn = str(r.get("subj_norm") or r["subject"].strip().lower())
        q = subj_to_qid.get(sn)
        if q is not None:
            qid_to_splits[q].add(str(r["split"]))
    cross_split_qids = {q for q, sps in qid_to_splits.items() if len(sps) > 1}
    if cross_split_qids:
        subj_to_qid = {sn: q for sn, q in subj_to_qid.items() if q not in cross_split_qids}

    telemetry = {
        "n_cf_unique_subjects": len(subj_to_rows),
        "n_unique_alias": int(n_unique),
        "n_triple_verified": int(n_triple_verified),
        "n_triple_tiebreak": int(n_triple_tiebreak),
        "n_ambiguous_rejected": int(n_ambig_rejected),
        "n_unmatched": int(n_unmatched),
        "n_cross_split_qid_dropped": int(len(cross_split_qids)),
        "n_matched_subjects": int(len(subj_to_qid)),
    }
    return subj_to_qid, telemetry


def build_zero_text_subgraphs(
    cf_rows: list[dict[str, Any]],
    subj_to_qid: dict[str, str],
    triples_iter_factory,
    max_triples: int = DEFAULT_MAX_TRIPLES,
    max_neighbors: int = 40_000,
    max_entities: int = DEFAULT_MAX_ENTITIES,
    max_out_per_anchor: int = DEFAULT_MAX_OUT_PER_ANCHOR,
    max_in_per_anchor: int = DEFAULT_MAX_IN_PER_ANCHOR,
    min_anchor_degree: int = 2,
    n_lp_eval: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Construct bounded, opaque integer-only Regime A (full_kg) and Regime B (no_cf_rel) subgraphs.

    B3 Mega-Hub Protection (enforces hard caps `num_entities <= max_entities` and
    `total_triples <= max_triples`, preventing Wikidata mega-hubs like Q30/Q142/Q90 from
    exploding to 3M-8M triples & 1.5M-3M entities):
      1. Pass A (counts only): compute raw anchor degrees and non-anchor bridge link counts
         (how many anchor edges touch each non-anchor neighbor). Select top-bridging
         neighbors up to `min(max_neighbors, max_entities - len(kept_anchor_qids))`.
      2. Pass B (strictly inside `allowed_nodes`):
         - Keep 100% of anchor-to-anchor triples (`h in A and t in A`).
         - Cap per-anchor non-anchor fan-out (`max_out_per_anchor`) and fan-in
           (`max_in_per_anchor`), prioritizing shared bridge neighbors (`links >= 2`).
         - Fill remaining `max_triples` budget with 2-hop bridges among `kept_neighbors`.
      3. Enforce hard caps `len(all_triples_a_str) <= max_triples` and
         `len(all_qids) <= max_entities`, verifying every kept anchor retains
         degree `>= min_anchor_degree`.
    """
    anchor_qids: set[str] = set(subj_to_qid.values())
    cf_rel_pids: set[str] = {str(r["relation_id"]) for r in cf_rows}

    # Pass A: lightweight counts ONLY (never stores millions of mega-hub leaf triples!)
    anchor_deg_raw: Counter[str] = Counter()
    neighbor_anchor_links: Counter[str] = Counter()
    for h, _, t in triples_iter_factory():
        h_in = h in anchor_qids
        t_in = t in anchor_qids
        if h_in or t_in:
            if h_in:
                anchor_deg_raw[h] += 1
            else:
                neighbor_anchor_links[h] += 1
            if t_in:
                anchor_deg_raw[t] += 1
            else:
                neighbor_anchor_links[t] += 1

    kept_anchor_qids = {q for q in anchor_qids if anchor_deg_raw[q] >= min_anchor_degree}
    if len(kept_anchor_qids) > max_entities:
        top_anc = sorted(kept_anchor_qids, key=lambda q: (-anchor_deg_raw[q], q))[:max_entities]
        kept_anchor_qids = set(top_anc)

    nb_budget = max(0, min(int(max_neighbors), int(max_entities) - len(kept_anchor_qids)))
    ranked_neighbors = sorted(
        neighbor_anchor_links.items(),
        key=lambda kv: (-kv[1], kv[0]),
    )
    kept_neighbors = {q for q, _ in ranked_neighbors[:nb_budget]}
    allowed_nodes = kept_anchor_qids | kept_neighbors

    # Pass B: collect bounded triples strictly inside `allowed_nodes`
    anchor_to_anchor: set[tuple[str, str, str]] = set()
    anchor_out_nb: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    anchor_in_nb: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    hop2_set: set[tuple[str, str, str]] = set()

    for h, r, t in triples_iter_factory():
        if h not in allowed_nodes or t not in allowed_nodes:
            continue
        h_a = h in kept_anchor_qids
        t_a = t in kept_anchor_qids
        tri = (h, r, t)
        if h_a and t_a:
            anchor_to_anchor.add(tri)
        elif h_a:
            anchor_out_nb[h].add(tri)
        elif t_a:
            anchor_in_nb[t].add(tri)
        else:
            hop2_set.add(tri)

    # Cap per-anchor non-anchor fan-out / fan-in, prioritizing shared structural bridges (links >= 2)
    hop1_non_aa: set[tuple[str, str, str]] = set()
    for a in sorted(kept_anchor_qids):
        outs = sorted(
            anchor_out_nb.get(a, ()),
            key=lambda tr: (-neighbor_anchor_links[tr[2]], tr[1], tr[2]),
        )
        for tr in outs[: max(0, int(max_out_per_anchor))]:
            hop1_non_aa.add(tr)
        ins = sorted(
            anchor_in_nb.get(a, ()),
            key=lambda tr: (-neighbor_anchor_links[tr[0]], tr[1], tr[0]),
        )
        for tr in ins[: max(0, int(max_in_per_anchor))]:
            hop1_non_aa.add(tr)

    aa_sorted = sorted(anchor_to_anchor)
    non_aa_sorted = sorted(
        hop1_non_aa,
        key=lambda tr: (
            -(neighbor_anchor_links[tr[2]] if tr[0] in kept_anchor_qids else neighbor_anchor_links[tr[0]]),
            tr[0], tr[1], tr[2],
        ),
    )

    # Enforce hard `max_triples` cap while preserving anchor-to-anchor & anchor connectivity first
    if len(aa_sorted) >= max_triples:
        rng_aa = np.random.default_rng(det_seed(seed, "aa_subsample"))
        pick = np.sort(rng_aa.choice(len(aa_sorted), size=max_triples, replace=False))
        hop1_kept = [aa_sorted[i] for i in pick.tolist()]
    elif len(aa_sorted) + len(non_aa_sorted) <= max_triples:
        hop1_kept = aa_sorted + non_aa_sorted
    else:
        rem = max_triples - len(aa_sorted)
        # First guarantee up to `min_anchor_degree` edges per anchor before global priority fill
        cur_deg: Counter[str] = Counter()
        for h, _, t in aa_sorted:
            cur_deg[h] += 1
            cur_deg[t] += 1
        essential: list[tuple[str, str, str]] = []
        extra: list[tuple[str, str, str]] = []
        for tr in non_aa_sorted:
            anc = tr[0] if tr[0] in kept_anchor_qids else tr[2]
            if cur_deg[anc] < min_anchor_degree:
                essential.append(tr)
                cur_deg[anc] += 1
            else:
                extra.append(tr)
        if len(essential) >= rem:
            hop1_kept = aa_sorted + essential[:rem]
        else:
            hop1_kept = aa_sorted + essential + extra[: rem - len(essential)]

    # Fill any remaining budget with 2-hop bridge triples among `kept_neighbors`
    remaining_budget = max(0, max_triples - len(hop1_kept))
    hop2_candidates = sorted(hop2_set)
    if remaining_budget == 0:
        hop2_kept: list[tuple[str, str, str]] = []
    elif len(hop2_candidates) > remaining_budget:
        rng = np.random.default_rng(det_seed(seed, "hop2_subsample"))
        pick = np.sort(rng.choice(len(hop2_candidates), size=remaining_budget, replace=False))
        hop2_kept = [hop2_candidates[i] for i in pick.tolist()]
    else:
        hop2_kept = hop2_candidates

    all_triples_a_str = hop1_kept + hop2_kept
    assert len(all_triples_a_str) <= max_triples, (
        f"Exceeded max_triples: {len(all_triples_a_str)} > {max_triples}"
    )

    # Recompute final retained anchor degree & drop any anchor that fell below `min_anchor_degree`
    final_deg_str: Counter[str] = Counter()
    for h, _, t in all_triples_a_str:
        final_deg_str[h] += 1
        final_deg_str[t] += 1
    kept_anchor_qids = {q for q in kept_anchor_qids if final_deg_str[q] >= min_anchor_degree}

    # Build opaque integer ID tables (sorted deterministically; strings discarded right after!)
    all_qids = sorted(
        kept_anchor_qids
        | {tri[0] for tri in all_triples_a_str}
        | {tri[2] for tri in all_triples_a_str}
    )
    assert len(all_qids) <= max_entities, (
        f"Exceeded max_entities: {len(all_qids)} > {max_entities}"
    )
    all_pids = sorted({tri[1] for tri in all_triples_a_str})
    qid_to_int = {q: i for i, q in enumerate(all_qids)}
    pid_to_int = {p: i for i, p in enumerate(all_pids)}
    cf_rel_int_ids = {pid_to_int[p] for p in cf_rel_pids if p in pid_to_int}

    triples_a = (
        np.array(
            [[qid_to_int[h], pid_to_int[r], qid_to_int[t]] for h, r, t in all_triples_a_str],
            dtype=np.int32,
        )
        if all_triples_a_str
        else np.zeros((0, 3), dtype=np.int32)
    )

    # Regime B: delete 100% of CounterFact relations BEFORE splitting or training!
    if len(triples_a) > 0:
        if cf_rel_int_ids:
            cf_rel_arr = np.array(sorted(cf_rel_int_ids), dtype=np.int32)
            keep_b = ~np.isin(triples_a[:, 1], cf_rel_arr)
        else:
            keep_b = np.ones(len(triples_a), dtype=bool)
        triples_b = triples_a[keep_b].copy()
    else:
        triples_b = np.zeros((0, 3), dtype=np.int32)

    if len(triples_b) > 0:
        rem_rels_b = set(triples_b[:, 1].tolist())
        assert len(rem_rels_b & cf_rel_int_ids) == 0, "CounterFact relation leaked into Regime B!"

    train_a, lp_a = split_lp_eval_triples(triples_a, n_eval=n_lp_eval, seed=det_seed(seed, "lp_a"))
    train_b, lp_b = split_lp_eval_triples(
        triples_b,
        n_eval=min(n_lp_eval, max(1, len(triples_b) // 10)) if len(triples_b) > 0 else 0,
        seed=det_seed(seed, "lp_b"),
    )

    deg_a = np.zeros(len(all_qids), dtype=np.int32)
    if len(train_a) > 0:
        np.add.at(deg_a, train_a[:, 0], 1)
        np.add.at(deg_a, train_a[:, 2], 1)
    deg_b = np.zeros(len(all_qids), dtype=np.int32)
    if len(train_b) > 0:
        np.add.at(deg_b, train_b[:, 0], 1)
        np.add.at(deg_b, train_b[:, 2], 1)

    # Build ZERO-TEXT anchor mapping (row_idx -> opaque integer entity_int_id ONLY!)
    anchors: list[dict[str, Any]] = []
    split_eids: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for idx, r in enumerate(cf_rows):
        sn = str(r.get("subj_norm") or r["subject"].strip().lower())
        q = subj_to_qid.get(sn)
        if q is None or q not in kept_anchor_qids:
            continue
        eid = int(qid_to_int[q])
        sp = str(r["split"])
        if sp in split_eids:
            split_eids[sp].add(eid)
        anchors.append({
            "row_idx": int(idx),
            "entity_int_id": eid,
            "split": sp,
            "relation_id": str(r["relation_id"]),
            "kg_degree_a": int(deg_a[eid]),
            "kg_degree_b": int(deg_b[eid]),
        })

    assert len(split_eids["train"] & split_eids["val"]) == 0, "Entity overlap train/val!"
    assert len(split_eids["train"] & split_eids["test"]) == 0, "Entity overlap train/test!"
    assert len(split_eids["val"] & split_eids["test"]) == 0, "Entity overlap val/test!"

    forbidden_keys = {"subject", "subj_norm", "prompt", "target_true", "alias", "aliases", "description", "text", "qid"}
    for a in anchors:
        assert not (set(a.keys()) & forbidden_keys), f"Text field leaked into anchors: {a.keys()}"

    stats = {
        "num_entities": int(len(all_qids)),
        "num_relations": int(len(all_pids)),
        "max_entities_cap": int(max_entities),
        "max_triples_cap": int(max_triples),
        "max_out_per_anchor": int(max_out_per_anchor),
        "max_in_per_anchor": int(max_in_per_anchor),
        "num_cf_relations_in_kg": int(len(cf_rel_int_ids)),
        "cf_relation_int_ids": sorted(int(x) for x in cf_rel_int_ids),
        "n_anchor_to_anchor_triples": int(len(aa_sorted)),
        "n_hop1_triples": int(len(hop1_kept)),
        "n_hop2_triples": int(len(hop2_kept)),
        "regime_a_total_triples": int(len(triples_a)),
        "regime_a_train_triples": int(len(train_a)),
        "regime_a_lp_eval_triples": int(len(lp_a)),
        "regime_b_train_triples": int(len(train_b)),
        "regime_b_lp_eval_triples": int(len(lp_b)),
        "regime_b_cf_relations_remaining": 0,
        "n_anchor_rows": int(len(anchors)),
        "n_anchor_entities_by_split": {k: int(len(v)) for k, v in split_eids.items()},
        "n_anchor_rows_by_split": dict(Counter(a["split"] for a in anchors)),
        "n_anchor_entities_with_deg_b_ge_1": int(
            len({a["entity_int_id"] for a in anchors if a["kg_degree_b"] >= 1})
        ),
        "zero_text_verified": True,
    }
    return {
        "anchors": anchors,
        "regime_a_train": train_a,
        "regime_a_lp": lp_a,
        "regime_b_train": train_b,
        "regime_b_lp": lp_b,
        "stats": stats,
    }


def split_lp_eval_triples(
    triples: np.ndarray,
    n_eval: int = 1000,
    seed: int = 20261209,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically carve out `<= n_eval` held-out KG triples without isolating any endpoint."""
    m = len(triples)
    if m == 0 or n_eval <= 0:
        return triples.copy(), np.zeros((0, 3), dtype=np.int32)
    max_e = int(max(triples[:, 0].max(), triples[:, 2].max())) + 1
    deg = np.zeros(max_e, dtype=np.int32)
    np.add.at(deg, triples[:, 0], 1)
    np.add.at(deg, triples[:, 2], 1)

    rng = np.random.default_rng(seed)
    order = rng.permutation(m)
    eval_mask = np.zeros(m, dtype=bool)
    picked = 0
    for idx in order:
        h, _, t = int(triples[idx, 0]), int(triples[idx, 1]), int(triples[idx, 2])
        min_req = 3 if h == t else 2
        if deg[h] >= min_req and deg[t] >= min_req:
            eval_mask[idx] = True
            deg[h] -= 1
            deg[t] -= 1
            picked += 1
            if picked >= n_eval:
                break
    return triples[~eval_mask].copy(), triples[eval_mask].copy()


# ---------------------------------------------------------------------------
# 4. Zero-Bloat Symbolic Embeddings: S_Spec (SPPMI HMT-SVD) & S_RotatE
# ---------------------------------------------------------------------------

def _randomized_sparse_svd(
    M,
    k: int,
    oversample: int = 32,
    n_power_iter: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic float64 Halko-Martinsson-Tropp (2011) randomized SVD with QR
    subspace-iteration stabilization (M2: fast, exact, zero ARPACK convergence risk!).
    """
    n_rows, n_cols = M.shape
    min_dim = min(n_rows, n_cols)
    k_eff = min(int(k), min_dim)
    if min_dim <= 128 or k_eff >= min_dim:
        U_full, s_full, _ = np.linalg.svd(M.toarray(), full_matrices=False)
        return U_full[:, :k_eff], s_full[:k_eff]

    l = min(min_dim, k_eff + int(oversample))
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((n_cols, l))
    Y = np.asarray(M @ Omega, dtype=np.float64)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(int(n_power_iter)):
        Z = np.asarray(M.T @ Q, dtype=np.float64)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = np.asarray(M @ Qz, dtype=np.float64)
        Q, _ = np.linalg.qr(Y, mode="reduced")

    B = np.asarray(Q.T @ M, dtype=np.float64)  # (l, n_cols)
    Ub, s_b, _ = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :k_eff]
    return U.astype(np.float64), s_b[:k_eff].astype(np.float64)


def compute_spectral_kge(
    triples: np.ndarray,
    num_entities: int,
    num_relations: int,
    dim: int = 256,
    pmi_shift: float = 1.0,
    rel_profile_weight: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Parameter-free spectral KGE (`S_Spec`): sparse SPPMI + deterministic float64 HMT-SVD.

    Builds sparse entity-by-context matrix combining:
      - Outgoing typed contexts `(r, t)`
      - Incoming typed contexts `(r + R, h)`
      - Entity-by-relation profile columns (`out_r`, `in_r`, weighted `rel_profile_weight`)
    Applies exact Shifted Positive PMI (`SPPMI`) and deterministic randomized/exact SVD
    in `float64`. Zero SGD, zero text, zero ARPACK non-convergence risk.
    """
    if sp_sparse is None:
        raise ImportError("scipy.sparse is required for S_Spec")
    if num_entities == 0 or len(triples) == 0:
        return np.zeros((num_entities, dim), dtype=np.float64)

    tri = np.asarray(triples, dtype=np.int64)
    h = tri[:, 0]
    r = tri[:, 1]
    t = tri[:, 2]

    out_ctx_keys = r * num_entities + t
    in_ctx_keys = (r + num_relations) * num_entities + h
    all_ctx_keys = np.concatenate([out_ctx_keys, in_ctx_keys])
    _, ctx_col_ids = np.unique(all_ctx_keys, return_inverse=True)
    n_ctx_cols = int(ctx_col_ids.max()) + 1 if len(ctx_col_ids) > 0 else 0

    rows_list = [h, t, h, t]
    cols_list = [
        ctx_col_ids[: len(h)],
        ctx_col_ids[len(h) :],
        n_ctx_cols + r,
        n_ctx_cols + num_relations + r,
    ]
    vals_list = [
        np.ones(len(h), dtype=np.float64),
        np.ones(len(t), dtype=np.float64),
        np.full(len(h), float(rel_profile_weight), dtype=np.float64),
        np.full(len(t), float(rel_profile_weight), dtype=np.float64),
    ]

    n_total_cols = n_ctx_cols + 2 * max(num_relations, 1)
    C = sp_sparse.coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(num_entities, n_total_cols),
        dtype=np.float64,
    ).tocsr()
    C.sum_duplicates()

    total = float(C.data.sum())
    if total <= 0.0:
        return np.zeros((num_entities, dim), dtype=np.float64)
    row_sum = np.asarray(C.sum(axis=1)).ravel()
    col_sum = np.asarray(C.sum(axis=0)).ravel()
    C_coo = C.tocoo()
    denom = np.maximum(row_sum[C_coo.row] * col_sum[C_coo.col], 1e-12)
    pmi = np.log(np.maximum(C_coo.data * total / denom, 1e-12)) - math.log(max(pmi_shift, 1e-12))
    pos = pmi > 0.0
    if not np.any(pos):
        sppmi_data = np.log1p(C_coo.data)
        M = sp_sparse.csr_matrix((sppmi_data, (C_coo.row, C_coo.col)), shape=C.shape, dtype=np.float64)
    else:
        M = sp_sparse.csr_matrix(
            (pmi[pos], (C_coo.row[pos], C_coo.col[pos])), shape=C.shape, dtype=np.float64
        )

    U, s = _randomized_sparse_svd(
        M,
        k=int(dim),
        oversample=32,
        n_power_iter=4,
        seed=det_seed(seed, "sppmi_hmt_svd", num_entities, len(triples)),
    )

    # Canonical deterministic column sign (largest |entry| positive)
    for j in range(U.shape[1]):
        idx_max = int(np.argmax(np.abs(U[:, j])))
        if U[idx_max, j] < 0.0:
            U[:, j] *= -1.0

    emb = U * np.sqrt(np.maximum(s, 0.0))[None, :]
    if emb.shape[1] < dim:
        pad = np.zeros((num_entities, dim - emb.shape[1]), dtype=np.float64)
        emb = np.concatenate([emb, pad], axis=1)
    return emb.astype(np.float64)


if nn is not None:
    class RotatEModel(nn.Module):
        """Clean self-contained complex unit-circle RotatE (Sun et al., ICLR 2019).

        Entities live in C^{d_complex} (realified R^{2*d_complex}); relations are unit-modulus
        complex rotations exp(i * theta_r) acting as exact block-2x2 orthogonal rotations.
        M1 fix: L2 Euclidean distance scales as sqrt(4/3 * d_complex) * eps, so initializing
        with eps = 0.7 * (gamma + 2.0) / sqrt(d_complex) places d_init ~ gamma (unsaturated!).
        """

        def __init__(
            self,
            num_entities: int,
            num_relations: int,
            d_complex: int = 256,
            gamma: float = 9.0,
        ) -> None:
            super().__init__()
            self.num_entities = int(num_entities)
            self.num_relations = int(num_relations)
            self.d_complex = int(d_complex)
            self.gamma = float(gamma)
            # M1 fix: L2-matched initialization scale so E[d_init] ~ gamma (never saturates pos_loss!)
            eps = 0.7 * (self.gamma + 2.0) / math.sqrt(float(self.d_complex))

            self.entity_re = nn.Embedding(self.num_entities, self.d_complex)
            self.entity_im = nn.Embedding(self.num_entities, self.d_complex)
            self.rel_phase = nn.Embedding(self.num_relations, self.d_complex)

            nn.init.uniform_(self.entity_re.weight, -eps, eps)
            nn.init.uniform_(self.entity_im.weight, -eps, eps)
            nn.init.uniform_(self.rel_phase.weight, -math.pi, math.pi)

        def distance(self, h_idx: torch.Tensor, r_idx: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
            """L2 complex rotation distance ||h * exp(i * theta_r) - t||_2."""
            h_re = self.entity_re(h_idx)
            h_im = self.entity_im(h_idx)
            t_re = self.entity_re(t_idx)
            t_im = self.entity_im(t_idx)
            phase = self.rel_phase(r_idx)
            r_re = torch.cos(phase)
            r_im = torch.sin(phase)

            rot_re = h_re * r_re - h_im * r_im
            rot_im = h_re * r_im + h_im * r_re
            diff_re = rot_re - t_re
            diff_im = rot_im - t_im
            return torch.sqrt((diff_re * diff_re + diff_im * diff_im).sum(dim=-1) + 1e-9)

        def realified_embeddings(self) -> np.ndarray:
            with torch.inference_mode():
                re = self.entity_re.weight.detach().cpu().numpy().astype(np.float64)
                im = self.entity_im.weight.detach().cpu().numpy().astype(np.float64)
            return np.concatenate([re, im], axis=1)


def evaluate_link_prediction(
    model: "RotatEModel",
    eval_triples: np.ndarray,
    all_known_triples: np.ndarray,
    n_neg_eval: int = 500,
    seed: int = 20261209,
    device: str = "cpu",
) -> dict[str, Any]:
    """Filtered/sampled link-prediction sanity check (MRR, Hits@1/3/10) on held-out KG triples."""
    if len(eval_triples) == 0:
        return {
            "n_eval": 0,
            "mrr": 0.0,
            "hits1": 0.0,
            "hits3": 0.0,
            "hits10": 0.0,
            "passed_sanity": False,
        }
    known_tails: dict[tuple[int, int], set[int]] = defaultdict(set)
    known_heads: dict[tuple[int, int], set[int]] = defaultdict(set)
    for row in all_known_triples:
        hh, rr, tt = int(row[0]), int(row[1]), int(row[2])
        known_tails[(hh, rr)].add(tt)
        known_heads[(rr, tt)].add(hh)

    num_e = model.num_entities
    rng = np.random.default_rng(seed)
    ranks: list[float] = []
    model.eval()
    n_neg = min(int(n_neg_eval), max(1, num_e - 1))

    with torch.inference_mode():
        for h, r, t in eval_triples:
            hh, rr, tt = int(h), int(r), int(t)
            filt_t = known_tails.get((hh, rr), set())
            neg_t = rng.integers(0, num_e, size=n_neg + 32)
            neg_t = [int(x) for x in neg_t if int(x) != tt and int(x) not in filt_t][:n_neg]
            if not neg_t:
                neg_t = [(tt + 1) % num_e]
            cand_t = torch.tensor([tt] + neg_t, dtype=torch.long, device=device)
            h_rep = torch.full_like(cand_t, hh)
            r_rep = torch.full_like(cand_t, rr)
            d_t = model.distance(h_rep, r_rep, cand_t)
            pos_d = float(d_t[0].item())
            rank_t = 1.0 + float((d_t[1:] < pos_d).sum().item()) + 0.5 * float((d_t[1:] == pos_d).sum().item())
            ranks.append(rank_t)

            filt_h = known_heads.get((rr, tt), set())
            neg_h = rng.integers(0, num_e, size=n_neg + 32)
            neg_h = [int(x) for x in neg_h if int(x) != hh and int(x) not in filt_h][:n_neg]
            if not neg_h:
                neg_h = [(hh + 1) % num_e]
            cand_h = torch.tensor([hh] + neg_h, dtype=torch.long, device=device)
            r_rep2 = torch.full_like(cand_h, rr)
            t_rep = torch.full_like(cand_h, tt)
            d_h = model.distance(cand_h, r_rep2, t_rep)
            pos_dh = float(d_h[0].item())
            rank_h = 1.0 + float((d_h[1:] < pos_dh).sum().item()) + 0.5 * float((d_h[1:] == pos_dh).sum().item())
            ranks.append(rank_h)

    r_arr = np.asarray(ranks, dtype=np.float64)
    mrr = float(np.mean(1.0 / r_arr))
    hits1 = float(np.mean(r_arr <= 1.0))
    hits3 = float(np.mean(r_arr <= 3.0))
    hits10 = float(np.mean(r_arr <= 10.0))
    return {
        "n_eval": int(len(eval_triples)),
        "n_queries": int(len(ranks)),
        "n_neg_eval": int(n_neg),
        "mrr": round(mrr, 6),
        "hits1": round(hits1, 6),
        "hits3": round(hits3, 6),
        "hits10": round(hits10, 6),
        "passed_sanity": bool(mrr >= LP_MIN_MRR and hits10 >= LP_MIN_HITS10),
    }


def train_rotate_kge(
    train_triples: np.ndarray,
    eval_triples: np.ndarray,
    num_entities: int,
    num_relations: int,
    d_complex: int = 256,
    epochs: int = 120,
    batch_size: int = 2048,
    neg_size: int = 64,
    lr: float = 1e-3,
    gamma: float = 9.0,
    adv_temp: float = 1.0,
    seed: int = 42,
    device: str | None = None,
    abort_temp_c: float = 85.0,
    n_neg_eval: int = 500,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train self-contained pure-PyTorch RotatE on opaque integer triples."""
    if torch is None:
        raise ImportError("torch is required for train_rotate_kge")
    t0 = time.time()
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = RotatEModel(
        num_entities=num_entities,
        num_relations=num_relations,
        d_complex=d_complex,
        gamma=gamma,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    tri_t = torch.from_numpy(np.asarray(train_triples, dtype=np.int64)).to(dev)
    n_tri = int(tri_t.shape[0])
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    loss_history: list[float] = []
    if n_tri > 0:
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tri, generator=gen, device=dev)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_tri, batch_size):
                idx = perm[start : start + batch_size]
                batch = tri_t[idx]
                B = int(batch.shape[0])
                h = batch[:, 0]
                r = batch[:, 1]
                t = batch[:, 2]

                pos_d = model.distance(h, r, t)
                pos_loss = -F.logsigmoid(gamma - pos_d).mean()

                neg_e = torch.randint(0, num_entities, (B, neg_size), generator=gen, device=dev)
                corrupt_tail = torch.rand((B, 1), generator=gen, device=dev) < 0.5
                h_neg = torch.where(corrupt_tail, h.unsqueeze(1).expand(-1, neg_size), neg_e)
                t_neg = torch.where(corrupt_tail, neg_e, t.unsqueeze(1).expand(-1, neg_size))
                r_neg = r.unsqueeze(1).expand(-1, neg_size)

                neg_d = model.distance(h_neg, r_neg, t_neg)
                with torch.no_grad():
                    adv_w = F.softmax(adv_temp * (gamma - neg_d), dim=-1)
                neg_loss = -(adv_w * F.logsigmoid(neg_d - gamma)).sum(dim=-1).mean()

                loss = 0.5 * (pos_loss + neg_loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                ep_loss += float(loss.item())
                n_batches += 1

            sched.step()
            avg_loss = ep_loss / max(n_batches, 1)
            loss_history.append(round(avg_loss, 6))
            if ep % 20 == 0 or ep == epochs:
                if dev.startswith("cuda"):
                    check_thermal_abort(f"rotate_ep{ep}_seed{seed}", abort_temp_c=abort_temp_c)

    all_known = (
        np.concatenate([train_triples, eval_triples], axis=0)
        if len(eval_triples) > 0
        else train_triples
    )
    lp_metrics = evaluate_link_prediction(
        model,
        eval_triples=eval_triples,
        all_known_triples=all_known,
        n_neg_eval=n_neg_eval,
        seed=det_seed(seed, "lp_eval"),
        device=dev,
    )
    emb = model.realified_embeddings()
    info = {
        "seed": int(seed),
        "device": dev,
        "num_entities": int(num_entities),
        "num_relations": int(num_relations),
        "d_complex": int(d_complex),
        "realified_dim": int(emb.shape[1]),
        "epochs": int(epochs),
        "n_train_triples": int(n_tri),
        "loss_first": loss_history[0] if loss_history else None,
        "loss_last": loss_history[-1] if loss_history else None,
        "link_prediction": lp_metrics,
        "wall_seconds": round(time.time() - t0, 2),
    }
    del model, opt, sched, tri_t
    gc.collect()
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb, info


# ---------------------------------------------------------------------------
# 5. Mandatory Controls (Upgrade #2: C_perm_strat) & CSLS Retrieval
# ---------------------------------------------------------------------------

def _derange_indices(indices: list[int], rng: np.random.Generator) -> list[int]:
    """Random derangement of `indices` (zero fixed points whenever len >= 2)."""
    n = len(indices)
    if n <= 1:
        return list(indices)
    if n == 2:
        return [indices[1], indices[0]]
    arr = list(indices)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def stratified_entity_permutation(
    relation_ids: list[str],
    degrees: np.ndarray | list[int] | None = None,
    seed: int = 42,
    min_subbucket: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Upgrade #2 (`C_perm_strat`): Permute entity positions strictly within CounterFact
    `(relation_id, degree_quartile)` buckets (falling back to `relation_id` when a
    sub-bucket has `< min_subbucket` items). Guarantees 0 fixed points whenever a bucket
    has size >= 2.
    """
    n = len(relation_ids)
    rng = np.random.default_rng(seed)
    perm = np.arange(n, dtype=np.int64)

    rel_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, rid in enumerate(relation_ids):
        rel_to_idx[str(rid)].append(i)

    deg_arr = None if degrees is None else np.asarray(degrees, dtype=np.float64)
    n_deg_stratified = 0
    n_rel_only_fallback = 0
    n_singleton_rels = 0

    for rid in sorted(rel_to_idx.keys()):
        idxs = rel_to_idx[rid]
        if len(idxs) <= 1:
            n_singleton_rels += 1
            continue
        used_deg = False
        if deg_arr is not None and len(idxs) >= 4 * min_subbucket:
            sub_degs = deg_arr[idxs]
            qs = np.percentile(sub_degs, [25.0, 50.0, 75.0])
            bins = np.digitize(sub_degs, qs, right=False)
            bmap: dict[int, list[int]] = defaultdict(list)
            for local_i, b in zip(idxs, bins.tolist()):
                bmap[int(b)].append(local_i)
            if all(len(v) >= min_subbucket for v in bmap.values()):
                used_deg = True
                for b in sorted(bmap.keys()):
                    bucket = bmap[b]
                    der = _derange_indices(bucket, rng)
                    for src_i, dst_i in zip(bucket, der):
                        perm[src_i] = dst_i
                n_deg_stratified += len(idxs)
        if not used_deg:
            der = _derange_indices(idxs, rng)
            for src_i, dst_i in zip(idxs, der):
                perm[src_i] = dst_i
            n_rel_only_fallback += len(idxs)

    same_rel = sum(relation_ids[i] == relation_ids[int(perm[i])] for i in range(n))
    fixed_pts = int(np.sum(perm == np.arange(n)))
    audit = {
        "n": int(n),
        "within_relation_rate": round(float(same_rel / max(n, 1)), 6),
        "n_deg_quartile_stratified": int(n_deg_stratified),
        "n_rel_only_fallback": int(n_rel_only_fallback),
        "n_singleton_relations": int(n_singleton_rels),
        "n_fixed_points": int(fixed_pts),
    }
    return perm, audit


def build_control_embeddings(
    S_tr: np.ndarray,
    S_te: np.ndarray,
    rel_tr: list[str],
    rel_te: list[str],
    deg_tr: np.ndarray | None = None,
    deg_te: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct C_perm, C_perm_strat (primary null), and C_iso strictly per split."""
    rng_p = np.random.default_rng(det_seed(seed, "c_perm"))
    perm_tr = np.array(_derange_indices(list(range(len(S_tr))), rng_p), dtype=np.int64)
    perm_te = np.array(_derange_indices(list(range(len(S_te))), rng_p), dtype=np.int64)

    sperm_tr, audit_tr = stratified_entity_permutation(rel_tr, degrees=deg_tr, seed=det_seed(seed, "c_perm_strat_tr"))
    sperm_te, audit_te = stratified_entity_permutation(rel_te, degrees=deg_te, seed=det_seed(seed, "c_perm_strat_te"))

    rng_iso = np.random.default_rng(det_seed(seed, "c_iso"))
    iso_tr = rng_iso.standard_normal(S_tr.shape)
    iso_te = rng_iso.standard_normal(S_te.shape)
    rms_s = float(np.sqrt(np.mean(np.sum(S_tr * S_tr, axis=1)))) if len(S_tr) > 0 else 1.0
    rms_i = float(np.sqrt(np.mean(np.sum(iso_tr * iso_tr, axis=1)))) if len(iso_tr) > 0 else 1.0
    scale_iso = rms_s / max(rms_i, 1e-12)

    return {
        "C_perm": (S_tr[perm_tr].copy(), S_te[perm_te].copy()),
        "C_perm_strat": (S_tr[sperm_tr].copy(), S_te[sperm_te].copy()),
        "C_iso": (iso_tr * scale_iso, iso_te * scale_iso),
        "c_perm_strat_audit": {"train": audit_tr, "test": audit_te},
    }


def compute_cos_and_r2(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Exact O(N*k) mean cosine and R^2 matching compute_csls_retrieval bit-for-bit."""
    X = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    if len(X) < 2:
        return 0.0, 0.0
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    mean_cos = float(np.mean(np.sum(Xn * Yn, axis=1)))
    ss_res = float(np.sum((Y - X) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return round(mean_cos, 6), round(r2, 6)


def _fit_pca_coords_fast(
    X_tr: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit top-k train PCA (exact match to fit_pca_coords), using CUDA float64 when available."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    if torch is not None and torch.cuda.is_available() and Xtr.shape[0] >= Xtr.shape[1] and Xtr.shape[1] >= 256:
        with torch.inference_mode():
            t_tr = torch.from_numpy(Xtr).to(device="cuda:0", dtype=torch.float64)
            mu_t = t_tr.mean(dim=0)
            xc = t_tr - mu_t
            evals, evecs = torch.linalg.eigh(xc.T @ xc)
            order = torch.argsort(evals, descending=True)
            P_t = evecs[:, order[:k]]
            z_raw = xc @ P_t
            sc = max(float(torch.sqrt((z_raw * z_raw).sum(dim=1).mean()).item()), 1e-12)
            ztr = (z_raw / sc).cpu().numpy().astype(np.float64)
            mu = mu_t.cpu().numpy().astype(np.float64)
            P = P_t.cpu().numpy().astype(np.float64)
            del t_tr, mu_t, xc, evals, evecs, order, P_t, z_raw
            torch.cuda.empty_cache()
        return ztr, mu, P, sc
    ztr, _, mu, P, sc, _ = fit_pca_coords(Xtr, Xtr[:1], k)
    return ztr, mu, P, sc


def _fit_pca_raw_max(
    X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray, k_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-k_max unnormalized PCA coordinates once (exact float64 match to fit_pca_coords;
    uses CUDA float64 Gram-eigh when available to avoid Ryzen single-core AVX-512 heating)."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xva = np.asarray(X_va, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    if torch is not None and torch.cuda.is_available() and Xtr.shape[0] >= Xtr.shape[1] and Xtr.shape[1] >= 256:
        with torch.inference_mode():
            t_tr = torch.from_numpy(Xtr).to(device="cuda:0", dtype=torch.float64)
            mu_t = t_tr.mean(dim=0)
            xc = t_tr - mu_t
            cov = xc.T @ xc
            evals, evecs = torch.linalg.eigh(cov)
            order = torch.argsort(evals, descending=True)
            P_t = evecs[:, order[:k_max]]
            raw_tr = (xc @ P_t).cpu().numpy().astype(np.float64)
            t_va = torch.from_numpy(Xva).to(device="cuda:0", dtype=torch.float64)
            raw_va = ((t_va - mu_t) @ P_t).cpu().numpy().astype(np.float64)
            t_te = torch.from_numpy(Xte).to(device="cuda:0", dtype=torch.float64)
            raw_te = ((t_te - mu_t) @ P_t).cpu().numpy().astype(np.float64)
            del t_tr, mu_t, xc, cov, evals, evecs, order, P_t, t_va, t_te
            torch.cuda.empty_cache()
        return raw_tr, raw_va, raw_te
    ztr, zte, mu, P, scale, _ = fit_pca_coords(Xtr, Xte, k_max)
    raw_tr = ztr * scale
    raw_va = (Xva - mu) @ P
    raw_te = zte * scale
    return raw_tr, raw_va, raw_te


def _slice_pca_coords(
    raw_triple: tuple[np.ndarray, np.ndarray, np.ndarray], k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice first k PCA coords and apply exact train RMS scale (matches fit_pca_coords(..., k))."""
    raw_tr, raw_va, raw_te = raw_triple
    rtr = raw_tr[:, :k]
    scale = max(float(np.sqrt(np.mean(np.sum(rtr * rtr, axis=1)))), 1e-12)
    return rtr / scale, raw_va[:, :k] / scale, raw_te[:, :k] / scale


def compute_csls_retrieval(
    pred: np.ndarray,
    target: np.ndarray,
    k_csls: int = 10,
) -> dict[str, float]:
    """Held-out CSLS retrieval (`R@1`, `R@5`, `MRR`), mean cosine, and explained variance R^2."""
    X = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    n = len(X)
    if n < 2:
        return {"n": int(n), "r1": 0.0, "r5": 0.0, "mrr": 0.0, "mean_cos": 0.0, "r2": 0.0}

    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)

    mean_cos = float(np.mean(np.sum(Xn * Yn, axis=1)))
    ss_res = float(np.sum((Y - X) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    kc = min(int(k_csls), n)
    if torch is not None and torch.cuda.is_available() and n >= 512:
        with torch.inference_mode():
            tx = torch.from_numpy(Xn).to(device="cuda:0", dtype=torch.float64)
            ty = torch.from_numpy(Yn).to(device="cuda:0", dtype=torch.float64)
            sim_t = tx @ ty.T
            r_t = torch.topk(sim_t, k=kc, dim=1, largest=True, sorted=False).values.mean(dim=1)
            r_s = torch.topk(sim_t, k=kc, dim=0, largest=True, sorted=False).values.mean(dim=0)
            csls_t = 2.0 * sim_t - r_t[:, None] - r_s[None, :]
            diag_t = torch.diagonal(csls_t)
            gt_t = (csls_t > diag_t[:, None]).sum(dim=1).to(torch.float64)
            eq_t = ((csls_t == diag_t[:, None]).sum(dim=1) - 1).clamp_min(0).to(torch.float64)
            ranks_t = 1.0 + gt_t + 0.5 * eq_t
            r1 = float((ranks_t <= 1.0).to(torch.float64).mean().item())
            r5 = float((ranks_t <= 5.0).to(torch.float64).mean().item())
            mrr = float((1.0 / ranks_t).mean().item())
            del tx, ty, sim_t, r_t, r_s, csls_t, diag_t, gt_t, eq_t, ranks_t
        return {
            "n": int(n),
            "r1": round(r1, 6),
            "r5": round(r5, 6),
            "mrr": round(mrr, 6),
            "mean_cos": round(mean_cos, 6),
            "r2": round(r2, 6),
        }

    sim = Xn @ Yn.T
    r_t = np.mean(np.partition(sim, n - kc, axis=1)[:, n - kc :], axis=1)
    r_s = np.mean(np.partition(sim, n - kc, axis=0)[n - kc :, :], axis=0)
    csls = 2.0 * sim - r_t[:, None] - r_s[None, :]

    diag = np.diag(csls)
    gt = np.sum(csls > diag[:, None], axis=1)
    eq = np.sum(csls == diag[:, None], axis=1) - 1
    ranks = 1.0 + gt.astype(np.float64) + 0.5 * np.maximum(eq, 0).astype(np.float64)

    return {
        "n": int(n),
        "r1": round(float(np.mean(ranks <= 1.0)), 6),
        "r5": round(float(np.mean(ranks <= 5.0)), 6),
        "mrr": round(float(np.mean(1.0 / ranks)), 6),
        "mean_cos": round(mean_cos, 6),
        "r2": round(r2, 6),
    }


def compute_within_relation_csls(
    pred: np.ndarray,
    target: np.ndarray,
    relation_ids: list[str],
    k_csls: int = 10,
    min_bucket_size: int = 6,
) -> dict[str, float]:
    """Upgrade #2 metric: evaluate CSLS strictly among entities sharing the SAME
    CounterFact `relation_id` so coarse entity-type clusters contribute zero inflation!
    """
    by_rel: dict[str, list[int]] = defaultdict(list)
    for i, rid in enumerate(relation_ids):
        by_rel[str(rid)].append(i)

    r1_num, r5_num, mrr_num, tot_n = 0.0, 0.0, 0.0, 0
    macro_r5: list[float] = []
    for rid in sorted(by_rel.keys()):
        idxs = by_rel[rid]
        if len(idxs) < min_bucket_size:
            continue
        res = compute_csls_retrieval(pred[idxs], target[idxs], k_csls=min(k_csls, len(idxs)))
        w = len(idxs)
        r1_num += res["r1"] * w
        r5_num += res["r5"] * w
        mrr_num += res["mrr"] * w
        tot_n += w
        macro_r5.append(res["r5"])

    if tot_n == 0:
        return {"n": 0, "n_relations": 0, "r1": 0.0, "r5": 0.0, "mrr": 0.0, "macro_r5": 0.0}
    return {
        "n": int(tot_n),
        "n_relations": int(len(macro_r5)),
        "r1": round(float(r1_num / tot_n), 6),
        "r5": round(float(r5_num / tot_n), 6),
        "mrr": round(float(mrr_num / tot_n), 6),
        "macro_r5": round(float(np.mean(macro_r5)), 6),
    }


# ---------------------------------------------------------------------------
# 6. Upgrade #1: Holonomy Eigenangles & Connection Laplacian Participation Norm
# ---------------------------------------------------------------------------

def holonomy_metrics_extended(
    R_ab: np.ndarray,
    R_bc: np.ndarray,
    R_ca: np.ndarray,
    Za_te: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extend `pc_sheaf_holonomy_diagnostic.holonomy_metrics` with p10 eigenangle,
    frac_below_15_deg, and 37-point angle CDF curve for sub-bundle diagnostics.
    """
    base = holonomy_metrics(R_ab, R_bc, R_ca, Za_te=Za_te)
    H = R_ca @ R_bc @ R_ab
    angles_deg = np.degrees(np.abs(np.angle(np.linalg.eigvals(H))))
    cdf = [round(float(np.mean(angles_deg <= g)), 5) for g in ANGLE_CDF_GRID_DEG]
    base["p10_angle_deg"] = round(float(np.percentile(angles_deg, 10)), 4)
    base["frac_below_15_deg"] = round(float(np.mean(angles_deg < 15.0)), 6)
    base["angle_cdf_grid_deg"] = list(ANGLE_CDF_GRID_DEG)
    base["angle_cdf_vals"] = cdf
    return base


def build_weighted_connection_laplacian(
    model_names: list[str],
    pairwise_R: dict[tuple[str, str], np.ndarray],
    edge_weights: dict[tuple[str, str], float] | None = None,
) -> np.ndarray:
    """Normalized symmetric block Connection Laplacian:
      L_F = I_{Mk} - D^{-1/2} A_F D^{-1/2}
    Matches `build_connection_laplacian` identically when `edge_weights is None` (w_uv = 1).
    """
    if edge_weights is None:
        return build_connection_laplacian(model_names, pairwise_R)

    M = len(model_names)
    if M < 2:
        raise ValueError("Need at least 2 models for Connection Laplacian")
    k = int(next(iter(pairwise_R.values())).shape[0])
    A = np.zeros((M * k, M * k), dtype=np.float64)
    deg = np.zeros(M, dtype=np.float64)
    for i, mi in enumerate(model_names):
        for j, mj in enumerate(model_names):
            if i == j:
                continue
            w = float(edge_weights.get((mi, mj), edge_weights.get((mj, mi), 1.0)))
            w = max(w, 1e-6)
            deg[i] += w
            R_j_to_i = pairwise_R[(mj, mi)] if (mj, mi) in pairwise_R else pairwise_R[(mi, mj)].T
            A[i * k : (i + 1) * k, j * k : (j + 1) * k] = w * R_j_to_i

    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L_norm = np.eye(M * k, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            blk = A[i * k : (i + 1) * k, j * k : (j + 1) * k]
            L_norm[i * k : (i + 1) * k, j * k : (j + 1) * k] = -(inv_sqrt_d[i] * inv_sqrt_d[j]) * blk
    return 0.5 * (L_norm + L_norm.T)


def connection_laplacian_with_participation(
    model_names: list[str],
    pairwise_R: dict[tuple[str, str], np.ndarray],
    symbolic_node: str | None = None,
    edge_weights: dict[tuple[str, str], float] | None = None,
    participation_min: float = PARTICIPATION_MIN,
    tau_null_all: float | None = None,
    tau_null_participating: float | None = None,
) -> dict[str, Any]:
    """Upgrade #1: Compute L_F spectrum AND symbolic node participation norm p_{S,m} = ||v_{m,S}||_2^2.

    Separates genuine 4-way cross-paradigm global sections (low lambda_m AND p_{S,m} >= 0.125)
    from spurious 3-clique neural-only modes (low lambda_m but p_{S,m} ~ 0)!
    """
    M = len(model_names)
    k = int(next(iter(pairwise_R.values())).shape[0])
    L_F = build_weighted_connection_laplacian(model_names, pairwise_R, edge_weights=edge_weights)
    if torch is not None and torch.cuda.is_available() and L_F.shape[0] >= 256:
        with torch.inference_mode():
            tL = torch.from_numpy(L_F).to(device="cuda:0", dtype=torch.float64)
            ev_t, evec_t = torch.linalg.eigh(tL)
            evals = ev_t.cpu().numpy().astype(np.float64)
            evecs = evec_t.cpu().numpy().astype(np.float64)
            del tL, ev_t, evec_t
    else:
        evals, evecs = np.linalg.eigh(L_F)
    evals = np.maximum(evals, 0.0)

    sym_idx = model_names.index(symbolic_node) if (symbolic_node is not None and symbolic_node in model_names) else None
    if sym_idx is not None:
        sym_blk = evecs[sym_idx * k : (sym_idx + 1) * k, :]
        p_sym = np.sum(sym_blk * sym_blk, axis=0)
    else:
        p_sym = np.full(M * k, 1.0 / float(M), dtype=np.float64)

    participating_mask = p_sym >= float(participation_min)
    part_evals = evals[participating_mask]

    own_p01_all = float(np.percentile(evals[:k], 1.0)) if k > 0 else 1.0
    if len(part_evals) >= 10:
        own_p01_part = float(np.percentile(part_evals, 1.0))
    elif len(part_evals) > 0:
        own_p01_part = float(np.min(part_evals))
    else:
        own_p01_part = 1.0

    r_core_raw = None
    r_core_participating = None
    part_core_indices: list[int] = []
    if tau_null_all is not None:
        r_core_raw = int(np.sum(evals < float(tau_null_all)))
    if tau_null_participating is not None:
        eff_tau = min(float(tau_null_participating), 0.50)
        core_mask = (evals < eff_tau) & participating_mask
        part_core_indices = np.where(core_mask)[0].tolist()
        r_core_participating = int(len(part_core_indices))

    all_part_indices = np.where(participating_mask)[0].tolist()
    top_k_indices = list(range(k))

    return {
        "n_models": int(M),
        "models": list(model_names),
        "symbolic_node": symbolic_node,
        "k": int(k),
        "participation_min": float(participation_min),
        "uniform_participation": round(1.0 / float(M), 6),
        "evals": evals,
        "evecs": evecs,
        "p_sym": p_sym,
        "own_p01_all": round(own_p01_all, 6),
        "own_p01_participating": round(own_p01_part, 6),
        "r_core_raw": r_core_raw,
        "r_core_participating": r_core_participating,
        "part_core_indices": part_core_indices,
        "all_part_indices": all_part_indices,
        "summary": {
            "lambda_min_all": round(float(evals[0]), 6),
            "lambda_median_top_k": round(float(np.median(evals[:k])), 6),
            "lambda_k_max": round(float(evals[k - 1]), 6),
            "lambda_k_plus_1": round(float(evals[k]), 6) if len(evals) > k else None,
            "lambda_min_participating": round(float(part_evals[0]), 6) if len(part_evals) > 0 else None,
            "lambda_median_participating": round(float(np.median(part_evals[:k])), 6) if len(part_evals) > 0 else None,
            "n_participating_in_top_k": int(np.sum(participating_mask[:k])),
            "mean_p_sym_top_k": round(float(np.mean(p_sym[top_k_indices])), 6),
            "mean_p_sym_in_core": (
                round(float(np.mean(p_sym[part_core_indices])), 6) if part_core_indices else 0.0
            ),
            "min_p_sym_in_core": (
                round(float(np.min(p_sym[part_core_indices])), 6) if part_core_indices else 0.0
            ),
            "own_p01_all": round(own_p01_all, 6),
            "own_p01_participating": round(own_p01_part, 6),
            "r_core_raw": r_core_raw,
            "r_core_participating": r_core_participating,
            "evals_curve": [round(float(x), 5) for x in evals[: min(len(evals), 2 * k)]],
            "p_sym_curve": [round(float(x), 5) for x in p_sym[: min(len(p_sym), 2 * k)]],
        },
    }


def extract_sheaf_stiefel_frames(
    model_names: list[str],
    evecs: np.ndarray,
    k: int,
    mode_indices: list[int],
) -> dict[str, np.ndarray]:
    """Stack selected L_F eigenvectors and polar-project each node's (k, r) block onto
    the Stiefel manifold V_r(R^k) (G_v.T @ G_v = I_r).
    """
    M = len(model_names)
    r = len(mode_indices)
    if r == 0 or r > k:
        raise ValueError(f"Invalid mode count r={r} for k={k}")
    V_sel = evecs[:, mode_indices]
    frames: dict[str, np.ndarray] = {}
    for i, m in enumerate(model_names):
        blk = V_sel[i * k : (i + 1) * k, :] * math.sqrt(float(M))
        U_b, _, Vt_b = np.linalg.svd(blk, full_matrices=False)
        frames[m] = U_b @ Vt_b
    return frames


# ---------------------------------------------------------------------------
# 7. Upgrade #3: Exact Centered Subspace-Preserving Causal Patching
# ---------------------------------------------------------------------------

def apply_centered_subspace_patch(
    h_recipient: np.ndarray,
    mu_b: np.ndarray,
    basis_b: np.ndarray,
    sigma_b: float,
    z_target_hat: np.ndarray | None,
    alpha: float = 1.0,
) -> np.ndarray:
    """Exact centered subspace-preserving residual patch (Upgrade #3 — zero mu_B double-count!).

      c_A     = h_recipient - mu_b
      c_A_par = (c_A @ basis_b) @ basis_b.T
      c_A_prp = c_A - c_A_par
      h_out   = mu_b + c_A_prp + alpha * sigma_b * (z_target_hat @ basis_b.T)
    """
    h_rec = np.asarray(h_recipient, dtype=np.float64)
    mu = np.asarray(mu_b, dtype=np.float64)
    B = np.asarray(basis_b, dtype=np.float64)
    c_a = h_rec - mu
    c_par = (c_a @ B) @ B.T
    c_perp = c_a - c_par
    if z_target_hat is None:
        return mu + c_perp
    z_hat = np.asarray(z_target_hat, dtype=np.float64)
    delta_par = (float(alpha) * float(sigma_b)) * (z_hat @ B.T)
    return mu + c_perp + delta_par


# ---------------------------------------------------------------------------
# 8. Pre-Registered Geometric Feasibility Halt Gate & 4-Tier Decision Matrix
# ---------------------------------------------------------------------------

def evaluate_geometric_feasibility_gate(geometry_report: dict[str, Any]) -> dict[str, Any]:
    """Fast feasibility gate before Phase 4 GPU causal patching:
    Check whether S_RotatE (or S_Spec) beats C_perm_strat on within-relation CSLS R@5
    by >= +5 pp (+0.05) on at least one (k, neural_node) cell in Regime A.
    """
    by_k = (geometry_report.get("regime_a") or {}).get("by_k") or {}
    best_rotate_delta = -1.0
    best_spec_delta = -1.0
    best_rotate_cell = None
    best_spec_cell = None

    for k_str, kd in by_k.items():
        pw = kd.get("pairwise_retrieval") or {}
        null_strat = pw.get("C_perm_strat") or {}
        for sym_key, is_rot in (("S_RotatE", True), ("S_Spec", False)):
            s_dict = pw.get(sym_key) or {}
            for m, metrics in s_dict.items():
                null_m = null_strat.get(m) or {}
                r5_s = float((metrics.get("rigid_within_rel") or {}).get("r5", 0.0))
                r5_n = float((null_m.get("rigid_within_rel") or {}).get("r5", 0.0))
                delta = r5_s - r5_n
                if is_rot and delta > best_rotate_delta:
                    best_rotate_delta = delta
                    best_rotate_cell = {"k": int(k_str), "neural_node": m, "r5_sym": r5_s, "r5_null": r5_n}
                if (not is_rot) and delta > best_spec_delta:
                    best_spec_delta = delta
                    best_spec_cell = {"k": int(k_str), "neural_node": m, "r5_sym": r5_s, "r5_null": r5_n}

    best_any = max(best_rotate_delta, best_spec_delta)
    feasibility_pass = bool(best_any >= FEASIBILITY_MIN_DELTA_R5)
    return {
        "feasibility_pass": feasibility_pass,
        "threshold_delta_within_rel_r5": FEASIBILITY_MIN_DELTA_R5,
        "best_s_rotate_delta_within_rel_r5": round(best_rotate_delta, 6),
        "best_s_rotate_cell": best_rotate_cell,
        "best_s_spec_delta_within_rel_r5": round(best_spec_delta, 6),
        "best_s_spec_cell": best_spec_cell,
        "status": "PROCEED_TO_PHASE4" if feasibility_pass else "HALTED_GEOMETRIC_FEASIBILITY",
    }


def evaluate_pc17_decision_matrix(
    geometry_summary: dict[str, Any],
    causal_by_model: dict[str, dict[str, Any]] | None = None,
    feasibility_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pre-registered 4-Tier Falsification & Decision Matrix (docs/phase17-plan.md §5).

    M6 fix: aligns `geo_any_signal` across all k with `feasibility_gate` and distinguishes
    `HALTED_GEOMETRIC_FEASIBILITY` from `PENDING_CAUSAL_PHASE4` and `TIER_4_FALSIFIED`.
    """
    g = geometry_summary
    eps_n = float(g.get("neural_holonomy_eps", 1.0))
    eps_s = float(g.get("s_rotate_holonomy_eps", 1.0))
    eps_null = float(g.get("c_perm_strat_holonomy_eps", 1.0))
    frac15_s = float(g.get("s_rotate_frac_lt_15", 0.0))
    frac15_null = float(g.get("c_perm_strat_frac_lt_15", 0.0))
    r_part = int(g.get("r_core_participating", 0))
    full_r5 = float(g.get("s_rotate_full_csls_r5", 0.0))
    wrel_rot = float(g.get("s_rotate_within_rel_r5", 0.0))
    wrel_spec = float(g.get("s_spec_within_rel_r5", 0.0))
    wrel_null = float(g.get("c_perm_strat_within_rel_r5", 0.0))

    hol_margin = eps_null - eps_s
    wrel_margin_rot = wrel_rot - wrel_null
    wrel_margin_sel_k = max(wrel_rot, wrel_spec) - wrel_null
    if feasibility_gate is not None:
        wrel_margin_all_k = max(
            wrel_margin_sel_k,
            float(feasibility_gate.get("best_s_rotate_delta_within_rel_r5", -1.0)),
            float(feasibility_gate.get("best_s_spec_delta_within_rel_r5", -1.0)),
        )
    else:
        wrel_margin_all_k = wrel_margin_sel_k
    frac15_margin = frac15_s - frac15_null

    geo_tier1 = (
        (eps_s <= 1.35 * max(eps_n, 1e-6))
        and (hol_margin >= 0.10)
        and (r_part >= 24)
        and (full_r5 > 0.40)
        and (wrel_margin_rot >= 0.10)
    )
    geo_tier2 = (r_part >= 16) and (frac15_margin >= 0.08)
    geo_any_signal = (wrel_margin_all_k >= FEASIBILITY_MIN_DELTA_R5) or (r_part >= 8) or (hol_margin >= 0.10)

    geo_checks = {
        "geo_tier1": geo_tier1,
        "geo_tier2": geo_tier2,
        "geo_any_signal": geo_any_signal,
        "hol_margin": round(hol_margin, 6),
        "wrel_margin_selected_k": round(wrel_margin_sel_k, 6),
        "wrel_margin_any": round(wrel_margin_all_k, 6),
        "r_core_participating": r_part,
        "frac15_margin": round(frac15_margin, 6),
    }

    if not geo_any_signal:
        return {
            "tier": "TIER_4_FALSIFIED",
            "reason": "Neither S_RotatE nor S_Spec exceeded C_perm_strat on within-relation CSLS R@5 (+5 pp across all k), L_F participating rank (>=8), or triangle holonomy (-0.10).",
            "geometry_checks": geo_checks,
            "causal_checks": None,
            "affine_rescue_detected": False,
        }

    causal_models = causal_by_model or {}
    if not causal_models:
        if feasibility_gate is not None and not feasibility_gate.get("feasibility_pass", True):
            return {
                "tier": "HALTED_GEOMETRIC_FEASIBILITY",
                "reason": (
                    "Phase 4 GPU causal patching was halted by the geometric feasibility gate "
                    "(within-relation CSLS R@5 margin < +5 pp across all k), despite secondary holonomy/L_F signal. "
                    "Re-run Phase 4 with --force-causal to resolve Tier 2/3 vs Tier 4."
                ),
                "geometry_checks": geo_checks,
                "causal_checks": None,
                "affine_rescue_detected": False,
            }
        return {
            "tier": "PENDING_CAUSAL_PHASE4",
            "reason": "Geometric signal passed feasibility gate; Phase 4 GPU causal patching not yet completed.",
            "geometry_checks": geo_checks,
            "causal_checks": None,
            "affine_rescue_detected": False,
        }

    m_keys = sorted(causal_models.keys())
    p2a_strat = holm_bonferroni({m: float(causal_models[m]["p_arm2a_vs_strat"]) for m in m_keys})
    p2a_mean = holm_bonferroni({m: float(causal_models[m]["p_arm2a_vs_mean"]) for m in m_keys})
    p3_strat = holm_bonferroni({m: float(causal_models[m]["p_arm3_vs_strat"]) for m in m_keys})
    p3_mean = holm_bonferroni({m: float(causal_models[m]["p_arm3_vs_mean"]) for m in m_keys})

    n_tier1_causal = 0
    n_tier2_causal = 0
    n_affine_rescue = 0
    per_model_causal: dict[str, Any] = {}

    for m in m_keys:
        cm = causal_models[m]
        a1 = float(cm["arm1_flip"])
        a2a = float(cm["arm2a_flip"])
        a2b = float(cm.get("arm2b_affine_flip", a2a))
        a3 = float(cm["arm3_flip"])
        a4b = float(cm["arm4b_c_perm_strat_flip"])
        col2a = float(cm.get("arm2a_collapse", 0.0))
        col3 = float(cm.get("arm3_collapse", 0.0))

        use_arm3 = a3 >= a2a
        best_sym = a3 if use_arm3 else a2a
        best_p_strat = p3_strat[m] if use_arm3 else p2a_strat[m]
        best_p_mean = p3_mean[m] if use_arm3 else p2a_mean[m]
        best_col = col3 if use_arm3 else col2a

        t1_ok = (
            (a1 > 0.0)
            and (best_sym >= 0.50 * a1)
            and (best_sym > 5.0 * max(a4b, 0.01))
            and (best_p_strat < 0.05)
            and (best_p_mean < 0.05)
            and (best_col <= 0.05)
        )
        t2_ok = (
            (a3 - a2a >= 0.05)
            and (a3 >= 0.10)
            and (p3_strat[m] < 0.05)
            and (col3 <= 0.05)
        )
        aff_rescue = (a2b - a2a) >= 0.05
        if t1_ok:
            n_tier1_causal += 1
        if t2_ok:
            n_tier2_causal += 1
        if aff_rescue:
            n_affine_rescue += 1

        per_model_causal[m] = {
            "tier1_causal_ok": t1_ok,
            "tier2_causal_ok": t2_ok,
            "affine_rescue": aff_rescue,
            "best_sym_flip": round(best_sym, 6),
            "ratio_to_arm1": round(best_sym / max(a1, 1e-12), 6),
            "holm_p_arm2a_vs_strat": p2a_strat[m],
            "holm_p_arm2a_vs_mean": p2a_mean[m],
            "holm_p_arm3_vs_strat": p3_strat[m],
            "holm_p_arm3_vs_mean": p3_mean[m],
            "affine_minus_rigid": round(a2b - a2a, 6),
        }

    majority = max(1, (len(m_keys) + 1) // 2) if len(m_keys) < 3 else 2
    affine_rescue_detected = n_affine_rescue >= majority

    if geo_tier1 and n_tier1_causal >= majority:
        tier = "TIER_1_STRONG_CROSS_PARADIGM_CORE"
        reason = (
            f"Full-space sheaf holonomy, participating L_F core (r={r_part}), CSLS retrieval, "
            f"and causal patching ({n_tier1_causal}/{len(m_keys)} warm LLMs >=50% Arm 1 ceiling & >5x C_perm_strat) all passed."
        )
    elif geo_tier2 and n_tier2_causal >= majority:
        tier = "TIER_2_FLAT_SUBBUNDLE_ONLY"
        reason = (
            f"Participating flat sub-bundle (r={r_part}) isolated; sheaf-filtered Arm 3 outperformed "
            f"unfiltered Arm 2a by >=+5 pp on {n_tier2_causal}/{len(m_keys)} warm LLMs."
        )
    else:
        tier = "TIER_3_GEOMETRIC_MIRAGE"
        reason = (
            f"Held-out geometry exceeded C_perm_strat (within-rel R@5 margin={wrel_margin_all_k:+.3f}, "
            f"r_core_participating={r_part}), but strict O(k) causal patching failed Tier 1/2 gates "
            f"(affine_rescue_detected={affine_rescue_detected})."
        )

    return {
        "tier": tier,
        "reason": reason,
        "geometry_checks": geo_checks,
        "causal_checks": {
            "n_models": len(m_keys),
            "majority_threshold": majority,
            "n_tier1_causal": n_tier1_causal,
            "n_tier2_causal": n_tier2_causal,
            "n_affine_rescue": n_affine_rescue,
            "per_model": per_model_causal,
        },
        "affine_rescue_detected": affine_rescue_detected,
    }


# ---------------------------------------------------------------------------
# 9. Stage 1: build-kg (CPU)
# ---------------------------------------------------------------------------

def cmd_build_kg(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cf_path = Path(args.dataset)
    wd_dir = Path(args.wikidata_dir)

    print(f"[PC-17 build-kg] Loading CounterFact from {cf_path}...", flush=True)
    cf_rows = load_cf_rows(cf_path)
    cf_sha = sha256_path(cf_path)

    print(f"[PC-17 build-kg] Anchoring subjects to Wikidata5M in {wd_dir}...", flush=True)
    subj_to_qid, anchor_tel = anchor_counterfact_to_wikidata(
        cf_rows,
        alias_iter=iter_wikidata_aliases(wd_dir),
        triple_pass1_iter=iter_wikidata_triples(wd_dir),
    )
    print(f"[PC-17 build-kg] Anchor telemetry: {json.dumps(anchor_tel)}", flush=True)

    print("[PC-17 build-kg] Building bounded zero-text Regime A & Regime B subgraphs...", flush=True)
    built = build_zero_text_subgraphs(
        cf_rows=cf_rows,
        subj_to_qid=subj_to_qid,
        triples_iter_factory=lambda: iter_wikidata_triples(wd_dir),
        max_triples=args.max_triples,
        max_neighbors=args.max_neighbors,
        max_entities=args.max_entities,
        max_out_per_anchor=args.max_out_per_anchor,
        max_in_per_anchor=args.max_in_per_anchor,
        min_anchor_degree=args.min_anchor_degree,
        n_lp_eval=args.n_lp_eval,
        seed=args.seed,
    )
    del subj_to_qid
    gc.collect()

    by_sp = built["stats"]["n_anchor_entities_by_split"]
    n_matched_total = sum(by_sp.values())
    if not args.allow_small_kg:
        if n_matched_total < MIN_MATCHED_ANCHORS:
            raise RuntimeError(
                f"[PC-17 build-kg ABORT] Only {n_matched_total} matched anchors < {MIN_MATCHED_ANCHORS} gate!"
            )
        for sp_k, min_req in MIN_SPLIT_ANCHORS.items():
            if int(by_sp.get(sp_k, 0)) < min_req:
                raise RuntimeError(
                    f"[PC-17 build-kg ABORT] Split '{sp_k}' has only {by_sp.get(sp_k, 0)} anchors < {min_req} gate!"
                )

    atomic_save_npy(out_dir / "regime_a_train.npy", built["regime_a_train"])
    atomic_save_npy(out_dir / "regime_a_lp.npy", built["regime_a_lp"])
    atomic_save_npy(out_dir / "regime_b_train.npy", built["regime_b_train"])
    atomic_save_npy(out_dir / "regime_b_lp.npy", built["regime_b_lp"])
    atomic_write_json(out_dir / "anchors.json", {"anchors": built["anchors"]})

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "build-kg",
        "dataset_path": str(cf_path),
        "dataset_sha256": cf_sha,
        "wikidata_dir": str(wd_dir),
        "seed": int(args.seed),
        "anchor_telemetry": anchor_tel,
        "subgraph_stats": built["stats"],
        "wall_seconds": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "kg_manifest.json", manifest)
    print(f"[PC-17 build-kg] Done in {manifest['wall_seconds']}s -> {out_dir / 'kg_manifest.json'}", flush=True)


# ---------------------------------------------------------------------------
# 10. Stage 2: train-kge (CPU S_Spec HMT-SVD + GPU/CPU 3-seed S_RotatE)
# ---------------------------------------------------------------------------

def cmd_train_kge(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    manifest = json.loads((out_dir / "kg_manifest.json").read_text(encoding="utf-8"))
    st = manifest["subgraph_stats"]
    num_e = int(st["num_entities"])
    num_r = int(st["num_relations"])
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    spec_dim = min(int(args.kge_dim), max(RANK_SWEEP_KS))

    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "kge_train_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.exists())
        else {"regimes": {}, "seeds": seeds}
    )

    for reg_key, tr_name, lp_name in (
        ("regime_a", "regime_a_train.npy", "regime_a_lp.npy"),
        ("regime_b", "regime_b_train.npy", "regime_b_lp.npy"),
    ):
        tri_tr = np.load(out_dir / tr_name)
        tri_lp = np.load(out_dir / lp_name)
        reg_out = summary["regimes"].setdefault(reg_key, {"s_spec": {}, "s_rotate": {}})

        # 1) Parameter-free S_Spec (deterministic HMT randomized SVD, dim <= 256)
        spec_path = emb_dir / f"s_spec_{reg_key}.npy"
        if args.resume and spec_path.exists() and reg_out.get("s_spec"):
            print(f"[PC-17 train-kge] Resuming existing {spec_path}", flush=True)
        else:
            ts = time.time()
            print(f"[PC-17 train-kge] Computing S_Spec ({reg_key}, E={num_e}, M={len(tri_tr)}, dim={spec_dim})...", flush=True)
            s_spec = compute_spectral_kge(tri_tr, num_entities=num_e, num_relations=num_r, dim=spec_dim)
            atomic_save_npy(spec_path, s_spec)
            reg_out["s_spec"] = {
                "path": str(spec_path),
                "shape": list(s_spec.shape),
                "wall_seconds": round(time.time() - ts, 2),
                "mean_l2_norm": round(float(np.mean(np.linalg.norm(s_spec, axis=1))), 6),
            }
            atomic_write_json(summary_path, summary)

        # 2) Self-contained PyTorch S_RotatE across 3 seeds
        for sd in seeds:
            sd_key = str(sd)
            rot_path = emb_dir / f"s_rotate_{reg_key}_seed{sd}.npy"
            if args.resume and rot_path.exists() and sd_key in reg_out["s_rotate"]:
                print(f"[PC-17 train-kge] Resuming existing {rot_path}", flush=True)
                continue
            print(f"[PC-17 train-kge] Training S_RotatE ({reg_key}, seed={sd}, epochs={args.epochs})...", flush=True)
            check_thermal_abort(f"pre-rotate-{reg_key}-seed{sd}", abort_temp_c=args.abort_gpu_temp_c)
            emb_rot, info = train_rotate_kge(
                train_triples=tri_tr,
                eval_triples=tri_lp,
                num_entities=num_e,
                num_relations=num_r,
                d_complex=args.kge_dim // 2,
                epochs=args.epochs,
                batch_size=args.batch_size,
                neg_size=args.neg_size,
                lr=args.lr,
                gamma=args.gamma,
                seed=sd,
                abort_temp_c=args.abort_gpu_temp_c,
            )
            atomic_save_npy(rot_path, emb_rot)
            info["path"] = str(rot_path)
            reg_out["s_rotate"][sd_key] = info
            atomic_write_json(summary_path, summary)
            lp = info["link_prediction"]
            print(
                f"  -> {reg_key} seed={sd}: MRR={lp['mrr']:.4f} Hits@10={lp['hits10']:.4f} "
                f"sanity={lp['passed_sanity']} ({info['wall_seconds']}s)",
                flush=True,
            )
            if reg_key == "regime_a" and not lp["passed_sanity"] and not args.allow_low_lp:
                raise RuntimeError(
                    f"[PC-17 KGE_DEGENERATE_FAIL] Regime A seed={sd} failed LP sanity gate: "
                    f"MRR={lp['mrr']:.4f} (<{LP_MIN_MRR}) or Hits@10={lp['hits10']:.4f} (<{LP_MIN_HITS10})"
                )
            cooldown_wait(args.cooldown_s, f"post-rotate-{reg_key}-seed{sd}", abort_temp_c=args.abort_gpu_temp_c)

    summary["generated_utc"] = datetime.now(timezone.utc).isoformat()
    summary["wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(summary_path, summary)
    print(f"[PC-17 train-kge] Complete in {summary['wall_seconds']}s -> {summary_path}", flush=True)


# ---------------------------------------------------------------------------
# 11. Stage 3: sheaf-diag (Pure-CPU float64 Geometry & Participation Diagnostics)
# ---------------------------------------------------------------------------

def _load_cached_neural_layer(model_key: str) -> tuple[np.ndarray, np.ndarray]:
    if torch is None:
        raise ImportError("torch is required to load cached .pt activations")
    torch.set_num_threads(2)
    cdir, layer, _, _, _ = MODEL_CACHE[model_key]
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    acts = torch.load(cdir / f"layer_{layer}.pt", map_location="cpu", weights_only=True).float().numpy()
    valid = np.asarray(meta["valid_span"], dtype=bool)
    return acts, valid


def run_sheaf_diagnostics_core(
    neural_tr: dict[str, np.ndarray],
    neural_va: dict[str, np.ndarray],
    neural_te: dict[str, np.ndarray],
    sym_sets_tr: dict[str, np.ndarray],
    sym_sets_va: dict[str, np.ndarray],
    sym_sets_te: dict[str, np.ndarray],
    rel_tr: list[str],
    rel_va: list[str],
    rel_te: list[str],
    deg_tr: np.ndarray | None = None,
    deg_va: np.ndarray | None = None,
    deg_te: np.ndarray | None = None,
    ks: tuple[int, ...] = RANK_SWEEP_KS,
    seed: int = 42,
    precomputed_neural_pca: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Pure-NumPy float64 sheaf diagnostic core for ONE regime & ONE seed (unit-testable!).

    Computes across k in `ks`:
      - Pairwise O(k) Procrustes + val-tuned Ridge Affine (lam x match_spread) on BOTH val and test
      - Full-pool & within-relation CSLS on val (for leakage-free k selection) and blind test
      - Triangle holonomy (Neural-Only vs S_RotatE vs S_Spec vs C_perm_strat vs C_perm vs C_iso)
      - Connection Laplacian L_F (uniform & val-cosine weighted) + symbolic participation norm p_{S,m}
    """
    neural_names = list(neural_tr.keys())
    assert len(neural_names) >= 3, "Need at least 3 neural nodes"
    n1, n2, n3 = neural_names[0], neural_names[1], neural_names[2]

    ref_sym_key = "S_RotatE" if "S_RotatE" in sym_sets_tr else next(iter(sym_sets_tr.keys()))
    ctrls = build_control_embeddings(
        sym_sets_tr[ref_sym_key],
        sym_sets_te[ref_sym_key],
        rel_tr=rel_tr,
        rel_te=rel_te,
        deg_tr=deg_tr,
        deg_te=deg_te,
        seed=seed,
    )
    ctrls_va = build_control_embeddings(
        sym_sets_tr[ref_sym_key],
        sym_sets_va[ref_sym_key],
        rel_tr=rel_tr,
        rel_te=rel_va,
        deg_tr=deg_tr,
        deg_te=deg_va,
        seed=det_seed(seed, "val_ctrls"),
    )

    all_sym_tr = dict(sym_sets_tr)
    all_sym_va = dict(sym_sets_va)
    all_sym_te = dict(sym_sets_te)
    for ck in ("C_perm", "C_perm_strat", "C_iso"):
        all_sym_tr[ck] = ctrls[ck][0]
        all_sym_va[ck] = ctrls_va[ck][1]
        all_sym_te[ck] = ctrls[ck][1]

    min_dim = min(
        min(arr.shape[0], arr.shape[1])
        for arr in list(neural_tr.values()) + list(all_sym_tr.values())
    )
    valid_ks = [int(k) for k in ks if int(k) <= min_dim]
    k_max = max(valid_ks) if valid_ks else 0

    raw_pca_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if k_max > 0:
        for m in neural_names:
            if precomputed_neural_pca is not None and m in precomputed_neural_pca and precomputed_neural_pca[m][0].shape[1] >= k_max:
                raw_pca_cache[m] = precomputed_neural_pca[m]
            else:
                raw_pca_cache[m] = _fit_pca_raw_max(neural_tr[m], neural_va[m], neural_te[m], k_max)
        for sk in all_sym_tr:
            raw_pca_cache[sk] = _fit_pca_raw_max(all_sym_tr[sk], all_sym_va[sk], all_sym_te[sk], k_max)

    by_k: dict[str, Any] = {}
    for k in valid_ks:
        Z_tr: dict[str, np.ndarray] = {}
        Z_va: dict[str, np.ndarray] = {}
        Z_te: dict[str, np.ndarray] = {}
        for m in neural_names:
            Z_tr[m], Z_va[m], Z_te[m] = _slice_pca_coords(raw_pca_cache[m], k)
        for sk in all_sym_tr:
            Z_tr[sk], Z_va[sk], Z_te[sk] = _slice_pca_coords(raw_pca_cache[sk], k)

        R_nn: dict[tuple[str, str], np.ndarray] = {}
        val_cos_nn: dict[tuple[str, str], float] = {}
        for i, mi in enumerate(neural_names):
            for j in range(i + 1, len(neural_names)):
                mj = neural_names[j]
                Rij = pairwise_orthogonal_procrustes(Z_tr[mi], Z_tr[mj])
                R_nn[(mi, mj)] = Rij
                R_nn[(mj, mi)] = Rij.T
                p_va = Z_va[mi] @ Rij.T
                vc, _ = compute_cos_and_r2(p_va, Z_va[mj])
                val_cos_nn[(mi, mj)] = max(vc, 0.05)
                val_cos_nn[(mj, mi)] = max(vc, 0.05)

        hol_neural = holonomy_metrics_extended(
            R_nn[(n1, n2)], R_nn[(n2, n3)], R_nn[(n3, n1)], Za_te=Z_te[n1]
        )
        lf_neural = connection_laplacian_with_participation(
            neural_names[:3], R_nn, symbolic_node=None
        )["summary"]

        R_by_sym: dict[str, dict[tuple[str, str], np.ndarray]] = {}
        w_by_sym: dict[str, dict[tuple[str, str], float]] = {}
        pairwise_ret: dict[str, dict[str, Any]] = {}
        hol_by_sym: dict[str, Any] = {"neural_only": hol_neural}

        for sk in list(sym_sets_tr.keys()) + ["C_perm_strat", "C_perm", "C_iso"]:
            R_graph = dict(R_nn)
            w_graph = dict(val_cos_nn)
            pairwise_ret[sk] = {}
            for m in neural_names:
                R_sm = pairwise_orthogonal_procrustes(Z_tr[sk], Z_tr[m])
                R_graph[(sk, m)] = R_sm
                R_graph[(m, sk)] = R_sm.T

                pred_rig_va = Z_va[sk] @ R_sm.T
                pred_rig_te = Z_te[sk] @ R_sm.T
                val_rig_full = compute_csls_retrieval(pred_rig_va, Z_va[m], k_csls=10)
                val_rig_wrel = compute_within_relation_csls(pred_rig_va, Z_va[m], rel_va, k_csls=10)
                w_graph[(sk, m)] = max(val_rig_full["mean_cos"], 0.05)
                w_graph[(m, sk)] = max(val_rig_full["mean_cos"], 0.05)

                rig_full = compute_csls_retrieval(pred_rig_te, Z_te[m], k_csls=10)
                rig_wrel = compute_within_relation_csls(pred_rig_te, Z_te[m], rel_te, k_csls=10)

                # Paired val-tuned Ridge Affine over AFFINE_LAMBDAS x (False, True) (B5)
                aff_maps = fit_ridge_affine_sweep(Z_tr[sk], Z_tr[m], AFFINE_LAMBDAS, use_gpu=False)
                best_lam = AFFINE_LAMBDAS[0]
                best_ms = False
                best_val_score = (-1e9, -1e9)
                for lam, amap in aff_maps.items():
                    for ms in (False, True):
                        pv = amap.transform(Z_va[sk], match_spread=ms)
                        v_cos, v_r2 = compute_cos_and_r2(pv, Z_va[m])
                        # Prefer higher val cosine; tie-break by higher R^2 (sensitive to spread match!)
                        sc = (round(v_cos, 5), v_r2)
                        if sc > best_val_score:
                            best_val_score = sc
                            best_lam = float(lam)
                            best_ms = bool(ms)
                pred_aff_va = aff_maps[best_lam].transform(Z_va[sk], match_spread=best_ms)
                pred_aff_te = aff_maps[best_lam].transform(Z_te[sk], match_spread=best_ms)
                val_aff_wrel = compute_within_relation_csls(pred_aff_va, Z_va[m], rel_va, k_csls=10)
                aff_full = compute_csls_retrieval(pred_aff_te, Z_te[m], k_csls=10)
                aff_wrel = compute_within_relation_csls(pred_aff_te, Z_te[m], rel_te, k_csls=10)

                pairwise_ret[sk][m] = {
                    "val_rigid_full": val_rig_full,
                    "val_rigid_within_rel": val_rig_wrel,
                    "val_affine_within_rel": val_aff_wrel,
                    "rigid_full": rig_full,
                    "rigid_within_rel": rig_wrel,
                    "affine_best_lam": float(best_lam),
                    "affine_best_match_spread": bool(best_ms),
                    "affine_full": aff_full,
                    "affine_within_rel": aff_wrel,
                    "affine_minus_rigid_r5_within_rel": round(aff_wrel["r5"] - rig_wrel["r5"], 6),
                }
            R_by_sym[sk] = R_graph
            w_by_sym[sk] = w_graph

            hol_by_sym[sk] = holonomy_metrics_extended(
                R_graph[(n1, n2)], R_graph[(n2, sk)], R_graph[(sk, n1)], Za_te=Z_te[n1]
            )

        pairwise_ret["neural_baseline"] = {}
        for dst in neural_names[:3]:
            src = NEURAL_CEILING_DONOR.get(dst, n1 if dst != n1 else n2)
            pred_nn_va = Z_va[src] @ R_nn[(src, dst)].T
            pred_nn_te = Z_te[src] @ R_nn[(src, dst)].T
            pairwise_ret["neural_baseline"][dst] = {
                "donor": src,
                "val_rigid_within_rel": compute_within_relation_csls(pred_nn_va, Z_va[dst], rel_va, k_csls=10),
                "rigid_full": compute_csls_retrieval(pred_nn_te, Z_te[dst], k_csls=10),
                "rigid_within_rel": compute_within_relation_csls(pred_nn_te, Z_te[dst], rel_te, k_csls=10),
            }

        lf_null_u = connection_laplacian_with_participation(
            neural_names[:3] + ["C_perm_strat"],
            R_by_sym["C_perm_strat"],
            symbolic_node="C_perm_strat",
            edge_weights=None,
        )
        lf_null_w = connection_laplacian_with_participation(
            neural_names[:3] + ["C_perm_strat"],
            R_by_sym["C_perm_strat"],
            symbolic_node="C_perm_strat",
            edge_weights=w_by_sym["C_perm_strat"],
        )
        tau_all_u = float(lf_null_u["own_p01_all"])
        tau_part_u = min(float(lf_null_u["own_p01_participating"]), 0.50)
        tau_all_w = float(lf_null_w["own_p01_all"])
        tau_part_w = min(float(lf_null_w["own_p01_participating"]), 0.50)

        lf_by_sym: dict[str, Any] = {
            "neural_only": lf_neural,
            "tau_null_uniform": {"tau_all": round(tau_all_u, 6), "tau_participating": round(tau_part_u, 6)},
            "tau_null_val_weighted": {"tau_all": round(tau_all_w, 6), "tau_participating": round(tau_part_w, 6)},
        }
        for sk in list(sym_sets_tr.keys()) + ["C_perm_strat", "C_perm", "C_iso"]:
            res_u = connection_laplacian_with_participation(
                neural_names[:3] + [sk],
                R_by_sym[sk],
                symbolic_node=sk,
                edge_weights=None,
                tau_null_all=tau_all_u,
                tau_null_participating=tau_part_u,
            )
            res_w = connection_laplacian_with_participation(
                neural_names[:3] + [sk],
                R_by_sym[sk],
                symbolic_node=sk,
                edge_weights=w_by_sym[sk],
                tau_null_all=tau_all_w,
                tau_null_participating=tau_part_w,
            )
            lf_by_sym[sk] = {
                "uniform": res_u["summary"],
                "val_weighted": res_w["summary"],
            }

        by_k[str(k)] = {
            "k": int(k),
            "haar_holonomy_null": haar_holonomy_null(k, n_seeds=20, seed_base=det_seed(seed, "haar", k)),
            "pairwise_retrieval": pairwise_ret,
            "triangle_holonomy": hol_by_sym,
            "connection_laplacian": lf_by_sym,
        }

    return {
        "seed": int(seed),
        "neural_nodes": neural_names,
        "c_perm_strat_audit": ctrls["c_perm_strat_audit"],
        "by_k": by_k,
    }


def _aggregate_seed_geometry(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 3-seed sheaf diagnostic runs (mean + std across seeds), preserving
    val retrieval metrics (B4), affine_best_lam / match_spread (B5), and averaged angle CDFs.
    """
    if not seed_runs:
        return {"n_seeds": 0, "by_k": {}}
    ref = seed_runs[0]
    ks_present = sorted(ref["by_k"].keys(), key=int)
    agg_by_k: dict[str, Any] = {}

    for k_str in ks_present:
        k_ref = ref["by_k"][k_str]
        pw_agg: dict[str, Any] = {}
        for sk, m_dict in k_ref["pairwise_retrieval"].items():
            pw_agg[sk] = {}
            for m, metrics in m_dict.items():
                if sk == "neural_baseline":
                    pw_agg[sk][m] = metrics
                    continue
                entry: dict[str, Any] = {}
                for subk in (
                    "val_rigid_full",
                    "val_rigid_within_rel",
                    "val_affine_within_rel",
                    "rigid_full",
                    "rigid_within_rel",
                    "affine_full",
                    "affine_within_rel",
                ):
                    if subk not in metrics:
                        continue
                    entry[subk] = {}
                    for stat in ("r1", "r5", "mrr", "mean_cos", "r2", "macro_r5"):
                        vals = [
                            float(sr["by_k"][k_str]["pairwise_retrieval"][sk][m][subk][stat])
                            for sr in seed_runs
                            if subk in sr["by_k"][k_str]["pairwise_retrieval"][sk][m]
                            and stat in sr["by_k"][k_str]["pairwise_retrieval"][sk][m][subk]
                        ]
                        if vals:
                            entry[subk][stat] = round(float(np.mean(vals)), 6)
                            entry[subk][f"{stat}_sd"] = round(float(np.std(vals)), 6)
                # B5 fix: preserve affine_best_lam, affine_best_match_spread, and delta across seeds!
                lams_all = [
                    float(sr["by_k"][k_str]["pairwise_retrieval"][sk][m]["affine_best_lam"])
                    for sr in seed_runs
                    if "affine_best_lam" in sr["by_k"][k_str]["pairwise_retrieval"][sk][m]
                ]
                ms_all = [
                    bool(sr["by_k"][k_str]["pairwise_retrieval"][sk][m]["affine_best_match_spread"])
                    for sr in seed_runs
                    if "affine_best_match_spread" in sr["by_k"][k_str]["pairwise_retrieval"][sk][m]
                ]
                deltas_all = [
                    float(sr["by_k"][k_str]["pairwise_retrieval"][sk][m]["affine_minus_rigid_r5_within_rel"])
                    for sr in seed_runs
                    if "affine_minus_rigid_r5_within_rel" in sr["by_k"][k_str]["pairwise_retrieval"][sk][m]
                ]
                if lams_all:
                    entry["affine_best_lam"] = lams_all[0]
                    entry["affine_best_lams_per_seed"] = lams_all
                if ms_all:
                    entry["affine_best_match_spread"] = ms_all[0]
                    entry["affine_best_match_spreads_per_seed"] = ms_all
                if deltas_all:
                    entry["affine_minus_rigid_r5_within_rel"] = round(float(np.mean(deltas_all)), 6)
                    entry["affine_minus_rigid_r5_within_rel_sd"] = round(float(np.std(deltas_all)), 6)
                pw_agg[sk][m] = entry

        hol_agg: dict[str, Any] = {}
        for hk, h_ref in k_ref["triangle_holonomy"].items():
            he = dict(h_ref)
            for stat in ("rel_frob_vs_haar", "mean_angle_deg", "median_angle_deg", "p10_angle_deg", "frac_below_15_deg", "test_roundtrip_cos"):
                vals = [
                    float(sr["by_k"][k_str]["triangle_holonomy"][hk][stat])
                    for sr in seed_runs
                    if stat in sr["by_k"][k_str]["triangle_holonomy"][hk]
                ]
                if vals:
                    he[stat] = round(float(np.mean(vals)), 6)
                    he[f"{stat}_sd"] = round(float(np.std(vals)), 6)
            # Minor 4: average angle_cdf_vals across seeds!
            cdfs = [
                sr["by_k"][k_str]["triangle_holonomy"][hk].get("angle_cdf_vals")
                for sr in seed_runs
            ]
            cdfs = [c for c in cdfs if c is not None]
            if cdfs:
                he["angle_cdf_vals"] = [round(float(x), 5) for x in np.mean(np.asarray(cdfs, dtype=np.float64), axis=0)]
            hol_agg[hk] = he

        lf_agg: dict[str, Any] = {
            "neural_only": k_ref["connection_laplacian"]["neural_only"],
            "tau_null_uniform": {
                "tau_all": round(float(np.mean([sr["by_k"][k_str]["connection_laplacian"]["tau_null_uniform"]["tau_all"] for sr in seed_runs])), 6),
                "tau_participating": round(float(np.mean([sr["by_k"][k_str]["connection_laplacian"]["tau_null_uniform"]["tau_participating"] for sr in seed_runs])), 6),
            },
            "tau_null_val_weighted": {
                "tau_all": round(float(np.mean([sr["by_k"][k_str]["connection_laplacian"]["tau_null_val_weighted"]["tau_all"] for sr in seed_runs])), 6),
                "tau_participating": round(float(np.mean([sr["by_k"][k_str]["connection_laplacian"]["tau_null_val_weighted"]["tau_participating"] for sr in seed_runs])), 6),
            },
        }
        for sk in k_ref["connection_laplacian"]:
            if sk in ("neural_only", "tau_null_uniform", "tau_null_val_weighted"):
                continue
            lf_agg[sk] = {}
            for wmode in ("uniform", "val_weighted"):
                w_ref = dict(k_ref["connection_laplacian"][sk][wmode])
                for stat in ("r_core_raw", "r_core_participating", "mean_p_sym_top_k", "mean_p_sym_in_core", "lambda_min_participating"):
                    vals = [
                        sr["by_k"][k_str]["connection_laplacian"][sk][wmode].get(stat)
                        for sr in seed_runs
                    ]
                    vals = [float(v) for v in vals if v is not None]
                    if vals:
                        w_ref[stat] = int(round(float(np.mean(vals)))) if stat.startswith("r_core") else round(float(np.mean(vals)), 6)
                        w_ref[f"{stat}_sd"] = round(float(np.std(vals)), 6)
                lf_agg[sk][wmode] = w_ref

        agg_by_k[k_str] = {
            "k": int(k_str),
            "haar_holonomy_null": k_ref["haar_holonomy_null"],
            "pairwise_retrieval": pw_agg,
            "triangle_holonomy": hol_agg,
            "connection_laplacian": lf_agg,
        }

    return {
        "n_seeds": len(seed_runs),
        "seeds": [sr["seed"] for sr in seed_runs],
        "neural_nodes": ref["neural_nodes"],
        "c_perm_strat_audit": ref["c_perm_strat_audit"],
        "by_k": agg_by_k,
    }


def select_best_k_on_val(regime_a_agg: dict[str, Any]) -> int:
    """B4 fix: select k* strictly on VAL within-relation CSLS R@5 (NEVER test!)."""
    best_k = 256
    best_score = -1.0
    for k_str, kd in sorted((regime_a_agg.get("by_k") or {}).items(), key=lambda kv: int(kv[0])):
        pw = (kd.get("pairwise_retrieval") or {}).get("S_RotatE") or {}
        vals = [
            float((v.get("val_rigid_within_rel") or {}).get("r5", -1.0))
            for v in pw.values()
            if "val_rigid_within_rel" in v
        ]
        sc = float(np.mean(vals)) if vals else -1.0
        if sc > best_score:
            best_score = sc
            best_k = int(k_str)
    return best_k


def cmd_sheaf_diag(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    emb_dir = out_dir / "embeddings"
    anchors_data = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))
    anchors = anchors_data["anchors"]
    kge_summary = json.loads((out_dir / "kge_train_summary.json").read_text(encoding="utf-8"))
    seeds = list(kge_summary["seeds"])

    neural_models = list(CORE_NEURAL_MODELS)
    if args.include_extra_arch:
        neural_models.extend(EXTRA_ARCH_MODELS)

    print(f"[PC-17 sheaf-diag] Loading cached neural layers: {neural_models}...", flush=True)
    cache = {m: _load_cached_neural_layer(m) for m in neural_models}

    valid_anchors_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_eids: set[int] = set()
    for a in anchors:
        ri = int(a["row_idx"])
        eid = int(a["entity_int_id"])
        if eid in seen_eids:
            continue
        if not all(bool(cache[m][1][ri]) for m in neural_models):
            continue
        sp = str(a["split"])
        if sp in valid_anchors_by_split:
            valid_anchors_by_split[sp].append(a)
            seen_eids.add(eid)

    tr_anc = valid_anchors_by_split["train"]
    va_anc = valid_anchors_by_split["val"]
    te_anc = valid_anchors_by_split["test"]
    tr_ridx = np.array([a["row_idx"] for a in tr_anc], dtype=np.int64)
    va_ridx = np.array([a["row_idx"] for a in va_anc], dtype=np.int64)
    te_ridx = np.array([a["row_idx"] for a in te_anc], dtype=np.int64)

    tr_n_raw = {m: cache[m][0][tr_ridx].astype(np.float64) for m in neural_models}
    keep_tr = filter_norm_outliers_multi(tr_n_raw, max_med_ratio=5.0)
    tr_anc = [a for a, k in zip(tr_anc, keep_tr) if k]
    tr_ridx = tr_ridx[keep_tr]

    ok_va = np.ones(len(va_ridx), dtype=bool)
    ok_te = np.ones(len(te_ridx), dtype=bool)
    for m in neural_models:
        med = float(np.median(np.linalg.norm(cache[m][0][tr_ridx], axis=1)))
        ok_va &= np.linalg.norm(cache[m][0][va_ridx], axis=1) <= 5.0 * med
        ok_te &= np.linalg.norm(cache[m][0][te_ridx], axis=1) <= 5.0 * med
    va_anc = [a for a, k in zip(va_anc, ok_va) if k]
    te_anc = [a for a, k in zip(te_anc, ok_te) if k]
    va_ridx = va_ridx[ok_va]
    te_ridx = te_ridx[ok_te]

    neural_tr = {m: cache[m][0][tr_ridx].astype(np.float64) for m in neural_models}
    neural_va = {m: cache[m][0][va_ridx].astype(np.float64) for m in neural_models}
    neural_te = {m: cache[m][0][te_ridx].astype(np.float64) for m in neural_models}

    tr_eids = np.array([a["entity_int_id"] for a in tr_anc], dtype=np.int64)
    va_eids = np.array([a["entity_int_id"] for a in va_anc], dtype=np.int64)
    te_eids = np.array([a["entity_int_id"] for a in te_anc], dtype=np.int64)
    rel_tr = [a["relation_id"] for a in tr_anc]
    rel_va = [a["relation_id"] for a in va_anc]
    rel_te = [a["relation_id"] for a in te_anc]
    degs_by_regime = {
        "regime_a": (
            np.array([a["kg_degree_a"] for a in tr_anc], dtype=np.int32),
            np.array([a["kg_degree_a"] for a in va_anc], dtype=np.int32),
            np.array([a["kg_degree_a"] for a in te_anc], dtype=np.int32),
        ),
        "regime_b": (
            np.array([a["kg_degree_b"] for a in tr_anc], dtype=np.int32),
            np.array([a["kg_degree_b"] for a in va_anc], dtype=np.int32),
            np.array([a["kg_degree_b"] for a in te_anc], dtype=np.int32),
        ),
    }

    print(
        f"[PC-17 sheaf-diag] Clean entity counts: train={len(tr_anc)}, val={len(va_anc)}, test={len(te_anc)}",
        flush=True,
    )

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "sheaf-diag",
        "neural_models": neural_models,
        "sym_layers": {m: CORE_SYM_LAYERS[m] for m in neural_models},
        "entity_counts": {"train": len(tr_anc), "val": len(va_anc), "test": len(te_anc)},
    }

    k_max_neural = min(
        max(RANK_SWEEP_KS),
        min(min(arr.shape[0], arr.shape[1]) for arr in neural_tr.values()),
    )
    print(f"[PC-17 sheaf-diag] Precomputing neural PCA once (k_max={k_max_neural}) for {len(neural_models)} models...", flush=True)
    precomputed_neural_pca = {}
    for m in neural_models:
        t_pca = time.time()
        precomputed_neural_pca[m] = _fit_pca_raw_max(neural_tr[m], neural_va[m], neural_te[m], k_max_neural)
        print(f"  -> PCA cached {m} ({time.time() - t_pca:.2f}s)", flush=True)
        time.sleep(2.0)

    sheaf_ckpt_dir = out_dir / "sheaf_seed_cache"
    sheaf_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for reg_key in ("regime_a", "regime_b"):
        s_spec = np.load(emb_dir / f"s_spec_{reg_key}.npy")
        d_tr, d_va, d_te = degs_by_regime[reg_key]
        seed_runs = []
        for sd in seeds:
            ckpt_p = sheaf_ckpt_dir / f"{reg_key}_seed{sd}.json"
            if args.resume and ckpt_p.exists():
                sr = json.loads(ckpt_p.read_text(encoding="utf-8"))
                seed_runs.append(sr)
                print(f"  -> sheaf-diag {reg_key} seed={sd} resumed from {ckpt_p.name}", flush=True)
                continue
            t_sd = time.time()
            s_rot = np.load(emb_dir / f"s_rotate_{reg_key}_seed{sd}.npy")
            sym_tr = {"S_RotatE": s_rot[tr_eids], "S_Spec": s_spec[tr_eids]}
            sym_va = {"S_RotatE": s_rot[va_eids], "S_Spec": s_spec[va_eids]}
            sym_te = {"S_RotatE": s_rot[te_eids], "S_Spec": s_spec[te_eids]}
            sr = run_sheaf_diagnostics_core(
                neural_tr=neural_tr,
                neural_va=neural_va,
                neural_te=neural_te,
                sym_sets_tr=sym_tr,
                sym_sets_va=sym_va,
                sym_sets_te=sym_te,
                rel_tr=rel_tr,
                rel_va=rel_va,
                rel_te=rel_te,
                deg_tr=d_tr,
                deg_va=d_va,
                deg_te=d_te,
                ks=RANK_SWEEP_KS,
                seed=sd,
                precomputed_neural_pca=precomputed_neural_pca,
            )
            atomic_write_json(ckpt_p, sr)
            seed_runs.append(sr)
            print(f"  -> sheaf-diag {reg_key} seed={sd} done in {time.time() - t_sd:.2f}s", flush=True)
            time.sleep(2.0)
        report[reg_key] = _aggregate_seed_geometry(seed_runs)

    # B4 fix: select k* strictly on VAL within-relation CSLS R@5 (zero test peeking!)
    best_k = select_best_k_on_val(report["regime_a"])
    report["selected_k"] = best_k
    report["selected_k_criterion"] = "val_rigid_within_rel_r5_mean_across_core_llms"
    report["feasibility_gate"] = evaluate_geometric_feasibility_gate(report)
    report["wall_seconds"] = round(time.time() - t0, 2)

    out_path = out_dir / "pc17_geometry_report.json"
    atomic_write_json(out_path, report)
    fg = report["feasibility_gate"]
    print(
        f"[PC-17 sheaf-diag] Done in {report['wall_seconds']}s | selected_k={best_k} (val-only) | "
        f"feasibility={fg['status']} (best S_RotatE within-rel R@5 delta={fg['best_s_rotate_delta_within_rel_r5']:+.4f})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 12. Stage 4: eval-causal (GPU — Exact Centered Subspace Patching)
# ---------------------------------------------------------------------------

def _build_matched_swap_pairs(
    rows: list[dict[str, Any]],
    eligible_row_indices: list[int],
    n_pairs: int,
    seed: int,
) -> list[tuple[int, int]]:
    """B1 fix: call wf24_platos_key_phase1.build_swap_pairs with `max_pairs=n_pairs`."""
    from wf24_platos_key_phase1 import build_swap_pairs
    return build_swap_pairs(rows, eligible_row_indices, max_pairs=n_pairs, seed=seed)


def _build_unique_entity_perm_maps(
    anchors: list[dict[str, Any]],
    split: str,
    seed: int,
) -> tuple[dict[int, int], dict[int, int], dict[str, Any]]:
    """M5 fix: build C_perm and C_perm_strat maps over UNIQUE test anchor entity_int_ids
    (eliminating duplicate-donor collisions when test swap pairs reuse donors).
    """
    seen: set[int] = set()
    eids: list[int] = []
    rels: list[str] = []
    degs: list[int] = []
    for a in anchors:
        if a["split"] != split:
            continue
        eid = int(a["entity_int_id"])
        if eid in seen:
            continue
        seen.add(eid)
        eids.append(eid)
        rels.append(str(a["relation_id"]))
        degs.append(int(a["kg_degree_a"]))

    rng = np.random.default_rng(det_seed(seed, "unique_c_perm", split))
    perm_all_idx = _derange_indices(list(range(len(eids))), rng)
    perm_strat_idx, audit = stratified_entity_permutation(
        rels, degrees=np.array(degs, dtype=np.int32), seed=det_seed(seed, "unique_c_strat", split)
    )
    map_all = {eids[i]: eids[int(perm_all_idx[i])] for i in range(len(eids))}
    map_strat = {eids[i]: eids[int(perm_strat_idx[i])] for i in range(len(eids))}
    return map_all, map_strat, audit


def _check_resume_causal_state(causal_path: Path, resume: bool) -> tuple[str, dict[str, Any] | None]:
    """M5 fix: inspect existing causal_<model>.json BEFORE loading GPU weights.

    Returns:
      - ("SKIP_OK", existing) if resume=True and existing["status"] == "OK"
      - ("RESUME_RUNNING", existing) if resume=True and existing["status"] == "RUNNING"
      - ("FRESH", None) otherwise (including when existing status is HALTED or corrupt)
    """
    if not resume or not causal_path.exists():
        return "FRESH", None
    existing = json.loads(causal_path.read_text(encoding="utf-8"))
    st = existing.get("status")
    if st == "OK":
        return "SKIP_OK", existing
    if st == "RUNNING":
        return "RESUME_RUNNING", existing
    return "FRESH", None


def cmd_eval_causal(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    emb_dir = out_dir / "embeddings"
    model_key = str(args.model)
    if model_key not in CORE_NEURAL_MODELS:
        raise ValueError(f"--model must be one of {CORE_NEURAL_MODELS}, got {model_key!r}")

    causal_path = out_dir / f"causal_{model_key}.json"
    # M5 fix: early-exit BEFORE loading BF16 model onto GPU if already completed!
    resume_mode, existing_state = _check_resume_causal_state(causal_path, resume=bool(args.resume))
    if resume_mode == "SKIP_OK":
        print(f"[PC-17 eval-causal] {model_key} already status=OK in {causal_path}; skipping GPU load.", flush=True)
        return

    geom_report = json.loads((out_dir / "pc17_geometry_report.json").read_text(encoding="utf-8"))
    fg = geom_report["feasibility_gate"]
    if not fg["feasibility_pass"] and not args.force_causal:
        halt_payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "model": model_key,
            "status": "HALTED_GEOMETRIC_FEASIBILITY",
            "feasibility_gate": fg,
            "message": "Halted before Phase 4 GPU patching per pre-registered feasibility gate (use --force-causal to override).",
        }
        atomic_write_json(causal_path, halt_payload)
        print(f"[PC-17 eval-causal] {halt_payload['message']}", flush=True)
        return

    from eval_common import (
        load_model_and_tokenizer,
        run_patched_swap_eval,
        tokenize_cf_rows,
    )

    rows = load_cf_rows(Path(args.dataset))
    anchors = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))["anchors"]
    row_to_eid = {int(a["row_idx"]): int(a["entity_int_id"]) for a in anchors}

    k_sel = int(args.k if args.k is not None else geom_report.get("selected_k", 256))
    seed0 = int(args.seed)
    sym_layer = int(CORE_SYM_LAYERS[model_key])
    donor_model = NEURAL_CEILING_DONOR[model_key]

    cache = {m: _load_cached_neural_layer(m) for m in CORE_NEURAL_MODELS}
    cdir_rec = MODEL_CACHE[model_key][0]
    meta_rec = json.loads((cdir_rec / "meta.json").read_text(encoding="utf-8"))
    recalled_rec = np.asarray(meta_rec.get("recalled", meta_rec["valid_span"]), dtype=bool)

    s_rot_a = np.load(emb_dir / f"s_rotate_regime_a_seed{seed0}.npy")
    s_spec_a = np.load(emb_dir / "s_spec_regime_a.npy")
    s_rot_b = np.load(emb_dir / f"s_rotate_regime_b_seed{seed0}.npy")

    tr_rows, tr_eids, tr_rels, tr_degs = [], [], [], []
    seen_e = set()
    for a in anchors:
        ri, eid = int(a["row_idx"]), int(a["entity_int_id"])
        if a["split"] != "train" or eid in seen_e:
            continue
        if not all(bool(cache[m][1][ri]) for m in CORE_NEURAL_MODELS):
            continue
        seen_e.add(eid)
        tr_rows.append(ri)
        tr_eids.append(eid)
        tr_rels.append(str(a["relation_id"]))
        tr_degs.append(int(a["kg_degree_a"]))
    tr_ridx = np.array(tr_rows, dtype=np.int64)
    tr_eidx = np.array(tr_eids, dtype=np.int64)

    tr_n_map = {m: cache[m][0][tr_ridx].astype(np.float64) for m in CORE_NEURAL_MODELS}
    keep_tr = filter_norm_outliers_multi(tr_n_map, max_med_ratio=5.0)
    tr_ridx = tr_ridx[keep_tr]
    tr_eidx = tr_eidx[keep_tr]
    tr_rels = [r for r, k in zip(tr_rels, keep_tr) if k]
    tr_degs_arr = np.array([d for d, k in zip(tr_degs, keep_tr) if k], dtype=np.int32)

    Z_tr: dict[str, np.ndarray] = {}
    pca_params: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for m in CORE_NEURAL_MODELS:
        xm = cache[m][0][tr_ridx].astype(np.float64)
        ztr, mu, P, sc = _fit_pca_coords_fast(xm, k_sel)
        Z_tr[m] = ztr
        pca_params[m] = (mu, P, sc)

    rng_p = np.random.default_rng(det_seed(seed0, "causal_c_perm"))
    c_perm_tr_idx = np.array(_derange_indices(list(range(len(tr_eidx))), rng_p), dtype=np.int64)
    c_strat_tr_idx, _ = stratified_entity_permutation(tr_rels, degrees=tr_degs_arr, seed=det_seed(seed0, "causal_c_strat_tr"))
    sym_tr_arrays = {
        "S_RotatE": s_rot_a[tr_eidx],
        "S_Spec": s_spec_a[tr_eidx],
        "S_RotatE_no_cf_rel": s_rot_b[tr_eidx],
        "C_perm": s_rot_a[tr_eidx][c_perm_tr_idx],
        "C_perm_strat": s_rot_a[tr_eidx][c_strat_tr_idx],
    }
    for sk, arr in sym_tr_arrays.items():
        ztr, _, mu, P, sc, _ = fit_pca_coords(arr, arr[:1], k_sel)
        Z_tr[sk] = ztr
        pca_params[sk] = (mu, P, sc)

    R_to_rec = {
        src: pairwise_orthogonal_procrustes(Z_tr[src], Z_tr[model_key])
        for src in [donor_model, "S_RotatE", "S_Spec", "S_RotatE_no_cf_rel", "C_perm", "C_perm_strat"]
    }
    ridge_sweeps = {
        src: fit_ridge_affine_sweep(Z_tr[src], Z_tr[model_key], AFFINE_LAMBDAS, use_gpu=False)
        for src in ("S_RotatE", "S_Spec", "S_RotatE_no_cf_rel")
    }

    # Build L_F Stiefel global-section frames (Arm 3) on (N1, N2, N3, S_RotatE)
    R_graph = {}
    nodes_lf = list(CORE_NEURAL_MODELS) + ["S_RotatE"]
    for i, mi in enumerate(nodes_lf):
        for j in range(i + 1, len(nodes_lf)):
            mj = nodes_lf[j]
            Rij = pairwise_orthogonal_procrustes(Z_tr[mi], Z_tr[mj])
            R_graph[(mi, mj)] = Rij
            R_graph[(mj, mi)] = Rij.T
    lf_res = connection_laplacian_with_participation(nodes_lf, R_graph, symbolic_node="S_RotatE")
    r_part_geom = int(
        geom_report["regime_a"]["by_k"][str(k_sel)]["connection_laplacian"]["S_RotatE"]["uniform"].get(
            "r_core_participating", 0
        ) or 0
    )
    arm3_subthreshold_fallback = bool(r_part_geom < 16)
    part_modes = lf_res["all_part_indices"]
    r_bus = r_part_geom if r_part_geom >= 16 else min(k_sel, max(16, min(32, len(part_modes))))
    r_bus = min(r_bus, len(part_modes), k_sel)
    selected_modes = part_modes[:r_bus] if r_bus > 0 else list(range(min(32, k_sel)))
    G_frames = extract_sheaf_stiefel_frames(nodes_lf, lf_res["evecs"], k_sel, selected_modes)

    check_thermal_abort(f"pre-load-{model_key}", abort_temp_c=args.abort_gpu_temp_c)
    model_dir = Path(args.models_root) / model_key
    model, tok = load_model_and_tokenizer(model_dir)
    tok_ids_list, subj_tok_idx_list, valid_tok = tokenize_cf_rows(tok, rows)

    def eligible_split(sp: str) -> list[int]:
        out = []
        for i, r in enumerate(rows):
            if r["split"] != sp or i not in row_to_eid:
                continue
            if not (valid_tok[i] and bool(cache[model_key][1][i]) and bool(cache[donor_model][1][i]) and bool(recalled_rec[i])):
                continue
            out.append(i)
        return out

    val_elig = eligible_split("val")
    test_elig = eligible_split("test")
    # M4 fix: pass VAL_SWAP_PAIRS_N / TEST_SWAP_PAIRS_N directly (no len(elig)//2 halving!)
    val_pairs = _build_matched_swap_pairs(rows, val_elig, n_pairs=VAL_SWAP_PAIRS_N, seed=det_seed(seed0, "val_pairs", model_key))
    test_pairs = _build_matched_swap_pairs(rows, test_elig, n_pairs=TEST_SWAP_PAIRS_N, seed=det_seed(seed0, "test_pairs", model_key))
    assert len(val_pairs) >= 20, f"Too few matched val swap pairs ({len(val_pairs)} < 20) for {model_key}"
    assert len(test_pairs) >= 50, f"Too few matched test swap pairs ({len(test_pairs)} < 50) for {model_key}"

    mu_rec, U_rec, sigma_rec = pca_params[model_key]
    U_rec_bus = U_rec @ G_frames[model_key]

    def encode_sym(sk: str, eids: np.ndarray, raw_mat: np.ndarray) -> np.ndarray:
        mu_s, P_s, sc_s = pca_params[sk]
        return ((raw_mat[eids].astype(np.float64) - mu_s) @ P_s) / sc_s

    def make_patch_vecs(
        pairs: list[tuple[int, int]],
        arm: str,
        alpha: float,
        aff_cfg: dict[str, Any] | None = None,
        eid_perm_map: dict[int, int] | None = None,
    ) -> np.ndarray | None:
        rec_idx = np.array([r_i for _, r_i in pairs], dtype=np.int64)
        don_idx = np.array([d_i for d_i, _ in pairs], dtype=np.int64)
        h_rec = cache[model_key][0][rec_idx].astype(np.float64)
        don_eids = np.array([row_to_eid[int(d_i)] for d_i in don_idx], dtype=np.int64)

        if arm == "arm0_unpatched":
            return None
        if arm == "arm5_mean_ablation":
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, None, alpha=1.0).astype(np.float32)
        if arm == "arm1_neural_ceiling":
            # Minor 3: Arm 1 neural ceiling always uses clean alpha=1.0!
            mu_d, P_d, sc_d = pca_params[donor_model]
            h_don = cache[donor_model][0][don_idx].astype(np.float64)
            z_d = ((h_don - mu_d) @ P_d) / sc_d
            z_hat = z_d @ R_to_rec[donor_model].T
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=1.0).astype(np.float32)
        if arm == "arm2a_s_rotate_rigid":
            z_s = encode_sym("S_RotatE", don_eids, s_rot_a)
            z_hat = z_s @ R_to_rec["S_RotatE"].T
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm2b_s_rotate_affine":
            assert aff_cfg is not None
            z_s = encode_sym("S_RotatE", don_eids, s_rot_a)
            z_hat = ridge_sweeps["S_RotatE"][float(aff_cfg["lam"])].transform(z_s, match_spread=bool(aff_cfg["match_spread"]))
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm2s_s_spec_rigid":
            z_s = encode_sym("S_Spec", don_eids, s_spec_a)
            z_hat = z_s @ R_to_rec["S_Spec"].T
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm2s_s_spec_affine":
            assert aff_cfg is not None
            z_s = encode_sym("S_Spec", don_eids, s_spec_a)
            z_hat = ridge_sweeps["S_Spec"][float(aff_cfg["lam"])].transform(z_s, match_spread=bool(aff_cfg["match_spread"]))
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm2c_s_rotate_no_cf_rel":
            z_s = encode_sym("S_RotatE_no_cf_rel", don_eids, s_rot_b)
            z_hat = z_s @ R_to_rec["S_RotatE_no_cf_rel"].T
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm2c_s_rotate_no_cf_rel_affine":
            assert aff_cfg is not None
            z_s = encode_sym("S_RotatE_no_cf_rel", don_eids, s_rot_b)
            z_hat = ridge_sweeps["S_RotatE_no_cf_rel"][float(aff_cfg["lam"])].transform(z_s, match_spread=bool(aff_cfg["match_spread"]))
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        if arm == "arm3_sheaf_core_bus":
            z_s = encode_sym("S_RotatE", don_eids, s_rot_a)
            z_bus = z_s @ G_frames["S_RotatE"]
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec_bus, sigma_rec, z_bus, alpha=alpha).astype(np.float32)
        if arm in ("arm4a_c_perm", "arm4b_c_perm_strat"):
            sk = "C_perm" if arm == "arm4a_c_perm" else "C_perm_strat"
            assert eid_perm_map is not None
            perm_eids = np.array([eid_perm_map[int(e)] for e in don_eids], dtype=np.int64)
            z_s = encode_sym(sk, perm_eids, s_rot_a)
            z_hat = z_s @ R_to_rec[sk].T
            return apply_centered_subspace_patch(h_rec, mu_rec, U_rec, sigma_rec, z_hat, alpha=alpha).astype(np.float32)
        raise ValueError(f"Unknown causal arm: {arm}")

    # M5 fix: build unique-entity permutation maps over all test anchors (zero duplicate-donor collisions!)
    test_perm_all_map, test_perm_strat_map, test_strat_audit = _build_unique_entity_perm_maps(
        anchors, split="test", seed=det_seed(seed0, "causal_test_perm", model_key)
    )

    if resume_mode == "RESUME_RUNNING" and existing_state is not None:
        result = existing_state
        best_alpha = float(result["locked_alpha"])
        locked_affine_cfgs = dict(result["locked_affine_configs"])
        print(
            f"[PC-17 eval-causal] Resuming RUNNING {model_key} with locked_alpha={best_alpha} "
            f"({len(result.get('arms', {}))} arms already saved).",
            flush=True,
        )
    else:
        # 1) Tune alpha strictly on VAL (never touch test!)
        best_alpha = 1.0
        best_val_flip = -1.0
        val_alpha_curve = {}
        for al in ALPHA_GRID:
            check_thermal_abort(f"val-alpha-{al}-{model_key}", abort_temp_c=args.abort_gpu_temp_c)
            pv = make_patch_vecs(val_pairs, "arm2a_s_rotate_rigid", alpha=al)
            vs, _, _, _ = run_patched_swap_eval(
                model, tok, rows, tok_ids_list, subj_tok_idx_list, val_pairs, sym_layer, pv,
                batch_size=args.eval_batch_size, max_new_tokens=6,
            )
            val_alpha_curve[str(al)] = vs["donor_flip_rate"]
            if vs["donor_flip_rate"] > best_val_flip:
                best_val_flip = vs["donor_flip_rate"]
                best_alpha = al

        # 2) B5 fix: Tune (lam, match_spread) over AFFINE_LAMBDAS x (False, True) strictly on VAL!
        locked_affine_cfgs: dict[str, dict[str, Any]] = {}
        for sk, aff_arm in (
            ("S_RotatE", "arm2b_s_rotate_affine"),
            ("S_Spec", "arm2s_s_spec_affine"),
            ("S_RotatE_no_cf_rel", "arm2c_s_rotate_no_cf_rel_affine"),
        ):
            best_cfg = {"lam": 100.0, "match_spread": True, "val_flip_rate": -1.0}
            for lam in AFFINE_LAMBDAS:
                for ms in (False, True):
                    check_thermal_abort(f"val-aff-{sk}-{lam}-{ms}", abort_temp_c=args.abort_gpu_temp_c)
                    cand_cfg = {"lam": float(lam), "match_spread": bool(ms)}
                    pv = make_patch_vecs(val_pairs, aff_arm, alpha=best_alpha, aff_cfg=cand_cfg)
                    vs, _, _, _ = run_patched_swap_eval(
                        model, tok, rows, tok_ids_list, subj_tok_idx_list, val_pairs, sym_layer, pv,
                        batch_size=args.eval_batch_size, max_new_tokens=6,
                    )
                    fr = float(vs["donor_flip_rate"])
                    # Prefer higher val flip rate; require non-collapsed (<=5%); tie-break by match_spread=True
                    if (vs["collapse_rate"] <= 0.05) and (fr > best_cfg["val_flip_rate"]):
                        best_cfg = {"lam": float(lam), "match_spread": bool(ms), "val_flip_rate": round(fr, 6)}
            if best_cfg["val_flip_rate"] < 0.0:
                best_cfg = {"lam": 100.0, "match_spread": True, "val_flip_rate": 0.0}
            locked_affine_cfgs[sk] = best_cfg

        result = {
            "model": model_key,
            "status": "RUNNING",
            "sym_layer": sym_layer,
            "k": k_sel,
            "r_bus": int(len(selected_modes)),
            "arm3_subthreshold_fallback": arm3_subthreshold_fallback,
            "locked_alpha": float(best_alpha),
            "val_alpha_curve": val_alpha_curve,
            "locked_affine_configs": locked_affine_cfgs,
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
            "test_c_perm_strat_audit": test_strat_audit,
            "donor_clusters": [rows[d_i]["subj_norm"] for d_i, _ in test_pairs],
            "recipient_clusters": [rows[r_i]["subj_norm"] for _, r_i in test_pairs],
            "arms": {},
        }
        atomic_write_json(causal_path, result)

    arm_plan = [
        ("arm0_unpatched", None, None),
        ("arm1_neural_ceiling", None, None),
        ("arm2a_s_rotate_rigid", None, None),
        ("arm2b_s_rotate_affine", locked_affine_cfgs["S_RotatE"], None),
        ("arm2s_s_spec_rigid", None, None),
        ("arm2s_s_spec_affine", locked_affine_cfgs["S_Spec"], None),
        ("arm2c_s_rotate_no_cf_rel", None, None),
        ("arm2c_s_rotate_no_cf_rel_affine", locked_affine_cfgs["S_RotatE_no_cf_rel"], None),
        ("arm3_sheaf_core_bus", None, None),
        ("arm4a_c_perm", None, test_perm_all_map),
        ("arm4b_c_perm_strat", None, test_perm_strat_map),
        ("arm5_mean_ablation", None, None),
    ]

    for arm_name, aff_cfg, perm_map in arm_plan:
        if args.resume and arm_name in result["arms"]:
            print(f"[PC-17 eval-causal] Resuming completed arm {model_key}:{arm_name}", flush=True)
            continue
        check_thermal_abort(f"pre-{model_key}-{arm_name}", abort_temp_c=args.abort_gpu_temp_c)
        pv = make_patch_vecs(test_pairs, arm_name, alpha=best_alpha, aff_cfg=aff_cfg, eid_perm_map=perm_map)
        layer_arg = None if arm_name == "arm0_unpatched" else sym_layer
        summ, _, _, _ = run_patched_swap_eval(
            model, tok, rows, tok_ids_list, subj_tok_idx_list, test_pairs, layer_arg, pv,
            batch_size=args.eval_batch_size, max_new_tokens=6,
        )
        result["arms"][arm_name] = summ
        atomic_write_json(causal_path, result)
        print(
            f"[PC-17 eval-causal] {model_key:14s} {arm_name:30s} "
            f"flip={100*summ['donor_flip_rate']:5.1f}% retain={100*summ['recipient_retain_rate']:5.1f}% "
            f"collapse={100*summ['collapse_rate']:4.1f}%",
            flush=True,
        )

    result["status"] = "OK"
    result["generated_utc"] = datetime.now(timezone.utc).isoformat()
    result["wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(causal_path, result)

    # Minor 1: explicitly release GPU VRAM before cooldown!
    del model
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    cooldown_wait(args.cooldown_s, f"post-eval-{model_key}", abort_temp_c=args.abort_gpu_temp_c)


# ---------------------------------------------------------------------------
# 13. Stage 5: finalize (CPU Aggregation, Holm Stats, 4-Tier Verdict & MD Table)
# ---------------------------------------------------------------------------

def write_causal_table_markdown(
    report: dict[str, Any],
    md_path: Path,
) -> None:
    """Emit wf24b_causal_table.md with per-arm flip rates, stats, 20 qualitative diffs & verdict."""
    dm = report["decision_matrix"]
    lines = [
        "# Phase 17 (`PC-17` / `WF-24B`) — Symbolic-to-Neural Causal Patching & Verdict Table",
        "",
        f"**Verdict:** `{dm['tier']}`  ",
        f"**Summary:** {dm['reason']}",
        "",
        "## 1. Blind Test Causal Patching Results (`n = 500` Matched Swap Pairs)",
        "",
        "| Model | Arm 1 (`N2→N1`) | Arm 2a (`S_RotatE` Rigid) | Arm 2b (`S_RotatE` Affine) | Arm 2s (`S_Spec`) | Arm 2c (Regime B `no_cf_rel`) | Arm 3 (`L_F` Core Bus) | Arm 4b (`C_perm_strat`) | Arm 5 (Mean Abl.) | Collapse (2a / 3) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    causal_models = report.get("causal_models") or {}
    for m in CORE_NEURAL_MODELS:
        cm = causal_models.get(m)
        if not cm or cm.get("status") != "OK":
            st = cm.get("status", "NOT_RUN") if cm else "NOT_RUN"
            lines.append(f"| `{m}` | *{st}* | — | — | — | — | — | — | — | — |")
            continue
        arms = cm["arms"]
        fmt = lambda k: f"{100.0 * arms[k]['donor_flip_rate']:.1f}%" if k in arms else "—"
        col_str = (
            f"{100.0 * arms['arm2a_s_rotate_rigid']['collapse_rate']:.1f}% / "
            f"{100.0 * arms['arm3_sheaf_core_bus']['collapse_rate']:.1f}%"
        )
        lines.append(
            f"| `{m}` | {fmt('arm1_neural_ceiling')} | {fmt('arm2a_s_rotate_rigid')} | "
            f"{fmt('arm2b_s_rotate_affine')} | {fmt('arm2s_s_spec_rigid')} | "
            f"{fmt('arm2c_s_rotate_no_cf_rel')} | {fmt('arm3_sheaf_core_bus')} | "
            f"{fmt('arm4b_c_perm_strat')} | {fmt('arm5_mean_ablation')} | {col_str} |"
        )

    lines.extend(["", "## 2. Sampled Qualitative Generation Diffs (Up to 20 Audits)", ""])
    lines.append("| # | Model | Donor Subject (`target`) | Recipient Target | Unpatched | Arm 1 (`N2→N1`) | Arm 2a (`S_RotatE`) | Arm 3 (`L_F` Bus) | Arm 4b (`C_perm_strat`) |")
    lines.append("|---:|---|---|---|---|---|---|---|---|")
    row_no = 0
    for m in CORE_NEURAL_MODELS:
        cm = causal_models.get(m)
        if not cm or cm.get("status") != "OK":
            continue
        arms = cm["arms"]
        s0 = arms.get("arm0_unpatched", {}).get("samples", [])
        s1 = arms.get("arm1_neural_ceiling", {}).get("samples", [])
        s2a = arms.get("arm2a_s_rotate_rigid", {}).get("samples", [])
        s3 = arms.get("arm3_sheaf_core_bus", {}).get("samples", [])
        s4b = arms.get("arm4b_c_perm_strat", {}).get("samples", [])
        for idx in range(min(len(s0), len(s1), len(s2a), len(s3), len(s4b))):
            if row_no >= 20:
                break
            row_no += 1
            esc = lambda t: str(t).replace("|", "/").replace("\n", " ").strip()[:32]
            lines.append(
                f"| {row_no} | `{m}` | {esc(s0[idx]['donor_subject'])} (`{esc(s0[idx]['donor_target'])}`) | "
                f"`{esc(s0[idx]['recipient_target'])}` | `{esc(s0[idx]['generated'])}` | "
                f"`{esc(s1[idx]['generated'])}` | `{esc(s2a[idx]['generated'])}` | "
                f"`{esc(s3[idx]['generated'])}` | `{esc(s4b[idx]['generated'])}` |"
            )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_finalize(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)
    kg_manifest = json.loads((out_dir / "kg_manifest.json").read_text(encoding="utf-8"))
    kge_summary = json.loads((out_dir / "kge_train_summary.json").read_text(encoding="utf-8"))
    geom = json.loads((out_dir / "pc17_geometry_report.json").read_text(encoding="utf-8"))

    k_sel = str(geom.get("selected_k", 256))
    kd_a = geom["regime_a"]["by_k"][k_sel]
    pw_a = kd_a["pairwise_retrieval"]
    hol_a = kd_a["triangle_holonomy"]
    lf_a = kd_a["connection_laplacian"]

    geom_summary = {
        "selected_k": int(k_sel),
        "neural_holonomy_eps": float(hol_a["neural_only"]["rel_frob_vs_haar"]),
        "s_rotate_holonomy_eps": float(hol_a["S_RotatE"]["rel_frob_vs_haar"]),
        "c_perm_strat_holonomy_eps": float(hol_a["C_perm_strat"]["rel_frob_vs_haar"]),
        "s_rotate_frac_lt_15": float(hol_a["S_RotatE"]["frac_below_15_deg"]),
        "c_perm_strat_frac_lt_15": float(hol_a["C_perm_strat"]["frac_below_15_deg"]),
        "r_core_participating": int(lf_a["S_RotatE"]["uniform"].get("r_core_participating") or 0),
        "s_rotate_full_csls_r5": float(np.mean([v["rigid_full"]["r5"] for v in pw_a["S_RotatE"].values()])),
        "s_rotate_within_rel_r5": float(np.mean([v["rigid_within_rel"]["r5"] for v in pw_a["S_RotatE"].values()])),
        "s_spec_within_rel_r5": float(np.mean([v["rigid_within_rel"]["r5"] for v in pw_a["S_Spec"].values()])),
        "c_perm_strat_within_rel_r5": float(np.mean([v["rigid_within_rel"]["r5"] for v in pw_a["C_perm_strat"].values()])),
    }

    def _unpack_arm(arms_dict: dict[str, Any], key: str) -> np.ndarray:
        arm = arms_dict[key]
        arr = unpack_bools(arm["flip_bits"])
        assert len(arr) == int(arm["n"]), f"Arm {key} unpacked len {len(arr)} != n={arm['n']}"
        return arr

    causal_models: dict[str, Any] = {}
    causal_for_matrix: dict[str, dict[str, Any]] = {}
    for m in CORE_NEURAL_MODELS:
        cp = out_dir / f"causal_{m}.json"
        if not cp.exists():
            continue
        cm = json.loads(cp.read_text(encoding="utf-8"))
        causal_models[m] = cm
        if cm.get("status") != "OK":
            continue
        arms = cm["arms"]
        f2a = _unpack_arm(arms, "arm2a_s_rotate_rigid")
        f2b = _unpack_arm(arms, "arm2b_s_rotate_affine")
        f2s = _unpack_arm(arms, "arm2s_s_spec_rigid")
        f2c = _unpack_arm(arms, "arm2c_s_rotate_no_cf_rel")
        f3 = _unpack_arm(arms, "arm3_sheaf_core_bus")
        f4b = _unpack_arm(arms, "arm4b_c_perm_strat")
        f5 = _unpack_arm(arms, "arm5_mean_ablation")
        d_cl = cm.get("donor_clusters") or list(range(len(f2a)))
        r_cl = cm.get("recipient_clusters") or list(range(len(f2a)))

        # Minor 3: full McNemar + two-way cluster bootstrap across arm2a, arm2b, arm2s, arm2c, arm3!
        paired_stats: dict[str, Any] = {}
        for idx_a, (aname, farr) in enumerate([
            ("arm2a", f2a),
            ("arm2b", f2b),
            ("arm2s", f2s),
            ("arm2c", f2c),
            ("arm3", f3),
        ]):
            base_s = 20261209 + 100 * idx_a
            paired_stats[f"{aname}_vs_c_perm_strat"] = mcnemar_and_bootstrap(farr, f4b, n_boot=1000, seed=base_s)
            paired_stats[f"{aname}_vs_mean_ablation"] = mcnemar_and_bootstrap(farr, f5, n_boot=1000, seed=base_s + 1)
            paired_stats[f"{aname}_vs_c_perm_strat_two_way"] = two_way_cluster_bootstrap_diff(farr, f4b, d_cl, r_cl, n_boot=1000, seed=base_s + 2)
            paired_stats[f"{aname}_vs_mean_ablation_two_way"] = two_way_cluster_bootstrap_diff(farr, f5, d_cl, r_cl, n_boot=1000, seed=base_s + 3)
        paired_stats["arm2b_affine_vs_arm2a_rigid"] = mcnemar_and_bootstrap(f2b, f2a, n_boot=1000, seed=20261299)
        cm["paired_stats"] = paired_stats

        causal_for_matrix[m] = {
            "arm1_flip": arms["arm1_neural_ceiling"]["donor_flip_rate"],
            "arm2a_flip": arms["arm2a_s_rotate_rigid"]["donor_flip_rate"],
            "arm2b_affine_flip": arms["arm2b_s_rotate_affine"]["donor_flip_rate"],
            "arm2c_regime_b_flip": arms["arm2c_s_rotate_no_cf_rel"]["donor_flip_rate"],
            "arm3_flip": arms["arm3_sheaf_core_bus"]["donor_flip_rate"],
            "arm4b_c_perm_strat_flip": arms["arm4b_c_perm_strat"]["donor_flip_rate"],
            "arm5_mean_ablation_flip": arms["arm5_mean_ablation"]["donor_flip_rate"],
            "arm2a_collapse": arms["arm2a_s_rotate_rigid"]["collapse_rate"],
            "arm3_collapse": arms["arm3_sheaf_core_bus"]["collapse_rate"],
            "p_arm2a_vs_strat": paired_stats["arm2a_vs_c_perm_strat"]["mcnemar_p"],
            "p_arm2a_vs_mean": paired_stats["arm2a_vs_mean_ablation"]["mcnemar_p"],
            "p_arm3_vs_strat": paired_stats["arm3_vs_c_perm_strat"]["mcnemar_p"],
            "p_arm3_vs_mean": paired_stats["arm3_vs_mean_ablation"]["mcnemar_p"],
        }

    decision = evaluate_pc17_decision_matrix(
        geom_summary,
        causal_for_matrix,
        feasibility_gate=geom.get("feasibility_gate"),
    )
    final_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "PC-17 / WF-24B",
        "kg_manifest": kg_manifest,
        "kge_train_summary": kge_summary,
        "geometry_report": geom,
        "geometry_summary": geom_summary,
        "causal_models": causal_models,
        "decision_matrix": decision,
    }
    atomic_write_json(report_path, final_report)

    md_path = report_path.parent / "wf24b_causal_table.md"
    write_causal_table_markdown(final_report, md_path)
    print(f"[PC-17 finalize] Verdict={decision['tier']} | wrote {report_path} & {md_path}", flush=True)


# ---------------------------------------------------------------------------
# 14. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 17 (PC-17 / WF-24B): Cross-Paradigm Symbolic KG Node")
    ap.add_argument("--stage", required=True, choices=["build-kg", "train-kge", "sheaf-diag", "eval-causal", "finalize"])
    ap.add_argument("--wikidata-dir", type=str, default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/wikidata5m"))
    ap.add_argument("--dataset", type=str, default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--models-root", type=str, default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--out-dir", type=str, default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "pc17_symbolic"))
    ap.add_argument("--report", type=str, default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc17_symbolic_kg_report.json"))
    ap.add_argument("--model", type=str, default="llama31-8b")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kge-dim", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--neg-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=9.0)
    ap.add_argument("--max-triples", type=int, default=DEFAULT_MAX_TRIPLES)
    ap.add_argument("--max-neighbors", type=int, default=40_000)
    ap.add_argument("--max-entities", type=int, default=DEFAULT_MAX_ENTITIES)
    ap.add_argument("--max-out-per-anchor", type=int, default=DEFAULT_MAX_OUT_PER_ANCHOR)
    ap.add_argument("--max-in-per-anchor", type=int, default=DEFAULT_MAX_IN_PER_ANCHOR)
    ap.add_argument("--min-anchor-degree", type=int, default=2)
    ap.add_argument("--n-lp-eval", type=int, default=1000)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--include-extra-arch", action="store_true")
    ap.add_argument("--force-causal", action="store_true")
    ap.add_argument("--allow-small-kg", action="store_true")
    ap.add_argument("--allow-low-lp", action="store_true")
    ap.add_argument("--abort-gpu-temp-c", type=float, default=85.0)
    ap.add_argument("--cooldown-s", type=int, default=15)
    ap.add_argument("--resume", action="store_true")
    return ap


def main() -> None:
    global _ABORT_GPU_TEMP_C
    args = build_arg_parser().parse_args()
    _ABORT_GPU_TEMP_C = float(args.abort_gpu_temp_c)
    if torch is not None:
        torch.set_num_threads(2)

    if args.stage == "build-kg":
        cmd_build_kg(args)
    elif args.stage == "train-kge":
        cmd_train_kge(args)
    elif args.stage == "sheaf-diag":
        cmd_sheaf_diag(args)
    elif args.stage == "eval-causal":
        cmd_eval_causal(args)
    elif args.stage == "finalize":
        cmd_finalize(args)


if __name__ == "__main__":
    main()
