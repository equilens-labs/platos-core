#!/usr/bin/env python3
"""
Pure-CPU, torch-free unit test suite for Phase 16 (`PC-16`) — Ultra-Alien Architectures
(`LLaDA-8B-Base`, `xLSTM-7B`, `RWKV-7-7.2B`).

Tests:
  1. Torch-free importability of pc16_ultra_alien_architectures
  2. LLaDA masked-prompt span alignment, right-padding RoPE invariance & zero-leakage assertions
  3. LLaDA iterative greedy confidence unmasking schedule & immutability
  4. LLaDA bidirectional contamination metrics (`masked_suffix` vs `subject_prefix_only`)
  5. Tokenizer span alignment across fast offset_mapping, xLSTM forced-BOS shift, & RWKV-7 char_to_token
  6. Fail-closed preflight gate (VRAM, recall, valid-span, hooks, NaNs, LLaDA zero-leakage)
  7. Pair gates (PASS / PARTIAL / BOUNDARY / INSUFFICIENT_DATA), Holm-Bonferroni, L0, Haar, collapse
  8. Affine vs Rigid Holm-corrected non-rigidity flag (>= +5 pp)
  9. Frozen 3-way Transformer Core_256 zero-refit attach & recovery on synthetic rotated manifolds
 10. Target-disjoint shuffled-donor derangement audit
 11. Per-model verdicts (incl. PREFLIGHT_FAIL & directional PARTIAL) + all 4 overall hypothesis branches
 12. Depth-sweep selection & deterministic tie-breaking
 13. Provenance hashing & pinned SHA assertions
 14. End-to-end mock `stage_finalize` + `pc16_plot_visuals.render_all` PNG generation

Run:
  pytest tests/test_pc16_ultra_alien_architectures.py -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = _REPO_ROOT / "experiments"
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pc16_plot_visuals
import pc16_ultra_alien_architectures as pc16


# ---------------------------------------------------------------------------
# Mock tokenizers (pure Python, zero transformers dependency)
# ---------------------------------------------------------------------------
class _FastMockTokenizer:
    """Whitespace-splitting fast tokenizer exposing offset_mapping."""

    def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = True):
        ids, offsets = [], []
        idx = 0
        for part in text.split(" "):
            start = text.find(part, idx)
            end = start + len(part)
            ids.append(100 + (abs(hash(part)) % 5000))
            offsets.append((start, end))
            idx = end
        res = {"input_ids": ids}
        if return_offsets_mapping:
            res["offset_mapping"] = offsets
        return res

    def encode(self, text: str, add_special_tokens: bool = True):
        return self(text)["input_ids"]


class _CharToTokenEncoding(dict):
    def __init__(self, ids, offsets):
        super().__init__(input_ids=ids)
        self._offsets = offsets

    def char_to_token(self, char_index: int):
        for i, (a, b) in enumerate(self._offsets):
            if a <= char_index < b:
                return i
        return None


class _SlowRwkvMockTokenizer:
    """Simulates Rwkv7Tokenizer (no return_offsets_mapping, implements char_to_token)."""

    def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = True):
        if return_offsets_mapping:
            raise NotImplementedError("Slow tokenizer has no fast offset_mapping")
        ids, offsets = [], []
        idx = 0
        for part in text.split(" "):
            start = text.find(part, idx)
            end = start + len(part)
            ids.append(200 + (abs(hash(part)) % 5000))
            offsets.append((start, end))
            idx = end
        return _CharToTokenEncoding(ids, offsets)

    def encode(self, text: str, add_special_tokens: bool = True):
        return self(text)["input_ids"]


class _SwallowSuffixTokenizer:
    """Simulates a BPE token swallowing non-space suffix punctuation/letters AND also
    provides .encode() to verify M9 (Path 3 must NOT override Path 1's rejection)."""

    def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = True):
        return {"input_ids": [42], "offset_mapping": [(0, len(text))]}

    def encode(self, text: str, add_special_tokens: bool = True):
        return [10, 20, 30][: max(1, len(text.split()))]


# ---------------------------------------------------------------------------
# Helpers for synthetic gate/report fixtures
# ---------------------------------------------------------------------------
def _make_gate_raw(**overrides) -> dict:
    base = {
        "self_at_lb": 0.56,
        "full_rigid": 0.44,
        "flip_ratio_self": round(0.44 / 0.56, 4),
        "haar5_mean": 0.02,
        "margin_vs_haar5": 0.42,
        "ci95_lo_vs_haar5": 0.36,
        "ci95_hi_vs_haar5": 0.48,
        "mcnemar_p_unadjusted": 1e-40,
        "shuf_flip": 0.018,
        "l0_embed_flip": 0.04,
        "margin_vs_l0": 0.40,
        "l0_mcnemar_p": 1e-35,
        "collapse": 0.004,
        "k256_flip": 0.39,
        "k256_retention": round(0.39 / 0.44, 4),
        "core3_hub_flip": 0.38,
        "affine_flip": 0.455,
        "affine_minus_rigid": 0.015,
    }
    base.update(overrides)
    return base


def _make_mock_pair_result(donor: str, recip: str, full_flip: float = 0.44, affine_delta: float = 0.015,
                           affine_p: float = 0.25, mcn_p: float = 1e-40) -> dict:
    self_lb = 0.56
    haar5 = 0.02
    l0 = 0.04
    k256 = round(full_flip * 0.88, 4)
    aff = round(full_flip + affine_delta, 4)
    val_grid = {}
    mknn_grid = {}
    d_layers = pc16.MODEL_SPECS_PC16[donor]["cf_layers"]
    r_layers = pc16.MODEL_SPECS_PC16[recip]["cf_layers"]
    for i, la in enumerate(d_layers):
        for j, lb in enumerate(r_layers):
            val_grid[f"{la}_{lb}"] = round(max(0.02, full_flip - 0.03 * abs(i - 2) - 0.04 * abs(j - 2)), 4)
            mknn_grid[f"{la}_{lb}"] = round(0.25 + 0.04 * i + 0.03 * j, 4)
    best_la, best_lb, best_vf = pc16.select_best_depth_pair(val_grid)
    raw = _make_gate_raw(
        self_at_lb=self_lb,
        full_rigid=full_flip,
        flip_ratio_self=round(full_flip / self_lb, 4),
        haar5_mean=haar5,
        margin_vs_haar5=round(full_flip - haar5, 4),
        ci95_lo_vs_haar5=round(full_flip - haar5 - 0.05, 4),
        ci95_hi_vs_haar5=round(full_flip - haar5 + 0.05, 4),
        mcnemar_p_unadjusted=mcn_p,
        l0_embed_flip=l0,
        margin_vs_l0=round(full_flip - l0, 4),
        l0_mcnemar_p=1e-30 if full_flip > 0.25 else 0.50,
        k256_flip=k256,
        k256_retention=round(k256 / full_flip, 4) if full_flip > 0 else 0.0,
        core3_hub_flip=round(full_flip * 0.85, 4),
        affine_flip=aff,
        affine_minus_rigid=round(affine_delta, 4),
    )
    out = {
        "status": "OK",
        "donor": donor,
        "recipient": recip,
        "best_layer_donor": best_la,
        "best_layer_recip": best_lb,
        "best_val_flip": best_vf,
        "donor_depth_pct": round(100.0 * best_la / pc16.MODEL_SPECS_PC16[donor]["num_layers"], 1),
        "recipient_depth_pct": round(100.0 * best_lb / pc16.MODEL_SPECS_PC16[recip]["num_layers"], 1),
        "val_grid": val_grid,
        "mknn_grid": mknn_grid,
        "unpatched": {"flip_rate": 0.0},
        "self_at_lb": {"flip_rate": self_lb},
        "self_at_best": {"flip_rate": 0.60},
        "full_rigid": {"flip_rate": full_flip, "collapse_rate": 0.004},
        "full_rigid_opt_scale": {"flip_rate": round(full_flip * 0.95, 4)},
        "core3_hub": {"flip_rate": round(full_flip * 0.85, 4)},
        "affine": {"flip_rate": aff},
        "shuffled_donor": {"flip_rate": 0.018},
        "l0_embed": {"flip_rate": l0},
        "mknn_best": {"flip_rate": 0.05, "layers": [d_layers[-1], r_layers[-1]]},
        "llada_prefix_only": {"flip_rate": round(full_flip * 0.94, 4)} if donor == "llada-8b" else None,
        "pca_k32": {"flip_rate": round(full_flip * 0.32, 4)},
        "pca_k64": {"flip_rate": round(full_flip * 0.55, 4)},
        "pca_k128": {"flip_rate": round(full_flip * 0.74, 4)},
        "pca_k256": {"flip_rate": k256},
        "pca_k512": {"flip_rate": round(full_flip * 0.96, 4)},
        "pca_k1024": {"flip_rate": round(full_flip * 0.99, 4)},
        "stats": {
            "haar_full_flip_mean": haar5,
            "haar_k256_flip_mean": 0.022,
            "affine_vs_rigid": {"diff": round(affine_delta, 4), "mcnemar_p": affine_p},
        },
        "gate_raw": raw,
    }
    return out


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------
class TestPC16TorchFreeImport(unittest.TestCase):
    def test_torch_and_transformers_free_import_in_subprocess(self):
        """Prove pc16_ultra_alien_architectures imports and runs cleanly even when
        torch and transformers are completely unavailable (blocked via sys.modules=None)."""
        import subprocess
        code = (
            "import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None; "
            f"sys.path.insert(0, {str(_SRC_DIR)!r}); sys.path.insert(0, {str(_SCRIPT_DIR)!r}); "
            "import pc16_ultra_alien_architectures as m; "
            "assert m.LLADA_MASK_TOKEN_ID == 126336; "
            "assert m.COUNTERFACT_SPLIT_SEED == 20261202; "
            "assert m.evaluate_overall_hypothesis({'llada-8b': {'verdict': 'PASS'}, "
            "'xlstm-7b': {'verdict': 'PASS'}, 'rwkv7-7b': {'verdict': 'BOUNDARY'}})['verdict'] "
            "== 'UNIVERSAL_BEYOND_AUTOREGRESSION'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Torch-free import failed:\n{proc.stderr}")
        self.assertNotIn("transformers", sys.modules)


class TestLLaDAProtocol(unittest.TestCase):
    def test_masked_batch_right_padding_and_zero_leakage(self):
        prompts = [
            [11, 12, 13, 14, 15],        # P=5, subj_idx=2 (tok=13)
            [21, 22, 23, 24, 25, 26, 27, 28],  # P=8, subj_idx=4 (tok=25)
        ]
        s_idxs = [2, 4]
        batch = pc16.build_llada_masked_batch(
            prompts, s_idxs, mask_token_id=126336, pad_token_id=126081, n_mask_slots=6
        )
        ids = batch["input_ids"]
        msk = batch["attention_mask"]
        self.assertEqual(ids.shape, (2, 14))  # max(5+6, 8+6) = 14
        # Right-padding invariant: subj_cols == s_idxs exactly
        self.assertEqual(batch["subj_cols"].tolist(), [2, 4])
        self.assertEqual(ids[0, 2], 13)
        self.assertEqual(ids[1, 4], 25)
        # Zero leakage: slots [P .. P+K-1] strictly MASK, right padding strictly PAD with mask=0
        self.assertTrue(np.all(ids[0, 5:11] == 126336))
        self.assertTrue(np.all(ids[0, 11:] == 126081))
        self.assertTrue(np.all(msk[0, :11] == 1))
        self.assertTrue(np.all(msk[0, 11:] == 0))
        self.assertTrue(np.all(ids[1, 8:14] == 126336))
        self.assertTrue(np.all(msk[1, :14] == 1))

    def test_masked_batch_rejects_mask_in_prompt_and_bad_idx(self):
        with self.assertRaises(AssertionError):
            pc16.build_llada_masked_batch([[10, 126336, 12]], [1])
        with self.assertRaises(AssertionError):
            pc16.build_llada_masked_batch([[10, 11, 12]], [3])

    def test_prefix_only_batch_strips_suffix_and_masks(self):
        prompts = [[10, 20, 30, 40, 50], [1, 2, 3, 4]]
        s_idxs = [1, 2]
        bp = pc16.build_llada_prefix_only_batch(prompts, s_idxs, pad_token_id=126081)
        self.assertEqual(bp["input_ids"].shape, (2, 3))
        self.assertEqual(bp["input_ids"][0].tolist(), [10, 20, 126081])
        self.assertEqual(bp["attention_mask"][0].tolist(), [1, 1, 0])
        self.assertEqual(bp["input_ids"][1].tolist(), [1, 2, 3])
        self.assertEqual(bp["attention_mask"][1].tolist(), [1, 1, 1])
        self.assertFalse(np.any(bp["input_ids"] == pc16.LLADA_MASK_TOKEN_ID))

    def test_unmask_schedule_and_greedy_confidence_immutability(self):
        self.assertEqual(pc16.llada_unmask_schedule(6, 1), [6])
        self.assertEqual(pc16.llada_unmask_schedule(6, 4), [2, 2, 1, 1])
        self.assertEqual(pc16.llada_unmask_schedule(6, 6), [1, 1, 1, 1, 1, 1])

        mask = pc16.LLADA_MASK_TOKEN_ID
        cur = np.full((1, 4), mask, dtype=np.int64)
        pred1 = np.array([[50, 60, 70, 80]], dtype=np.int64)
        conf1 = np.array([[0.2, 0.9, 0.7, 0.1]], dtype=np.float64)
        cur = pc16.llada_select_unmask_positions(cur, pred1, conf1, n_to_unmask=2, mask_token_id=mask)
        # Slots 1 and 2 must be committed; slots 0 and 3 remain MASK
        self.assertEqual(cur[0].tolist(), [mask, 60, 70, mask])

        # Second step tries to overwrite slot 1 with higher confidence — must stay immutable!
        pred2 = np.array([[55, 999, 888, 85]], dtype=np.int64)
        conf2 = np.array([[0.6, 0.99, 0.99, 0.8]], dtype=np.float64)
        cur = pc16.llada_select_unmask_positions(cur, pred2, conf2, n_to_unmask=2, mask_token_id=mask)
        self.assertEqual(cur[0].tolist(), [55, 60, 70, 85])

    def test_bidirectional_shift_metrics(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(40, 16))
        ident = pc16.compute_bidirectional_shift_metrics(x, x)
        self.assertAlmostEqual(ident["mean_cosine"], 1.0, places=4)
        self.assertAlmostEqual(ident["mean_rel_l2_shift"], 0.0, places=4)
        self.assertAlmostEqual(ident["procrustes_r2"], 1.0, places=4)

        # Pure orthogonal rotation: low raw cosine possible, but Procrustes R^2 == 1.0
        q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        rot = pc16.compute_bidirectional_shift_metrics(x @ q, x)
        self.assertGreater(rot["procrustes_r2"], 0.999)
        self.assertGreater(rot["mean_rel_l2_shift"], 0.1)


class TestSpanAlignment(unittest.TestCase):
    def test_fast_xlstm_bos_and_rwkv_slow_alignment(self):
        prompt = "The Eiffel Tower is located in"
        subj = "Eiffel Tower"
        s0 = prompt.index(subj)
        s1 = s0 + len(subj)

        fast = _FastMockTokenizer()
        ids, idx, ok = pc16.find_subject_final_token_pc16(fast, prompt, s0, s1)
        self.assertTrue(ok)
        self.assertEqual(idx, 2)  # ["The", "Eiffel", "Tower", ...]

        # xLSTM forced BOS prepending shifts index +1
        ids_b, idx_b, ok_b = pc16.find_subject_final_token_pc16(
            fast, prompt, s0, s1, force_bos=True, bos_token_id=0
        )
        self.assertTrue(ok_b)
        self.assertEqual(ids_b[0], 0)
        self.assertEqual(idx_b, 3)
        self.assertEqual(ids_b[idx_b], ids[idx])

        # Slow Rwkv7Tokenizer char_to_token path
        slow = _SlowRwkvMockTokenizer()
        ids_s, idx_s, ok_s = pc16.find_subject_final_token_pc16(slow, prompt, s0, s1)
        self.assertTrue(ok_s)
        self.assertEqual(idx_s, 2)

        # Suffix-swallowing token must be rejected
        sw = _SwallowSuffixTokenizer()
        _, _, ok_sw = pc16.find_subject_final_token_pc16(sw, prompt, s0, s1)
        self.assertFalse(ok_sw)


class TestGatesAndVerdicts(unittest.TestCase):
    def test_preflight_gate_pass_and_fail_modes(self):
        good = {
            "expected_layer_count": 32,
            "resolved_layer_count": 32,
            "peak_vram_gib": 17.8,
            "standalone_recall_calib": 0.24,
            "valid_span_rate": 0.98,
            "hook_prefill_fired": True,
            "self_patch_hook_fired": True,
            "n_nan_hidden": 0,
            "n_inf_hidden": 0,
            "is_diffusion": True,
            "llada_zero_leakage_verified": True,
            "llada_bidirectional_diag": {"L16": {"mean_cosine": 0.91}},
        }
        self.assertEqual(pc16.evaluate_preflight_gate(good)["status"], "PASS")

        for mut in (
            {"peak_vram_gib": 22.5},
            {"standalone_recall_calib": 0.05},
            {"valid_span_rate": 0.72},
            {"n_nan_hidden": 1},
            {"hook_prefill_fired": False},
            {"llada_zero_leakage_verified": False},
            {"resolved_layer_count": 31},
        ):
            bad = dict(good, **mut)
            res = pc16.evaluate_preflight_gate(bad)
            self.assertEqual(res["status"], "PREFLIGHT_FAIL", f"Expected fail for {mut}")

    def test_pair_gate_all_branches(self):
        raw_pass = _make_gate_raw()
        self.assertEqual(pc16.evaluate_pair_gate(raw_pass, holm_p=1e-20), "PASS")

        # Drop k256 retention below 0.75 -> drops from PASS to PARTIAL
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(k256_retention=0.65), holm_p=1e-20), "PARTIAL")
        # Drop self_ratio to 0.35 -> PARTIAL
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(flip_ratio_self=0.35), holm_p=1e-20), "PARTIAL")
        # High collapse (> 5%) -> BOUNDARY
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(collapse=0.06), holm_p=1e-20), "BOUNDARY")
        # Non-significant Holm p -> BOUNDARY
        self.assertEqual(pc16.evaluate_pair_gate(raw_pass, holm_p=0.08), "BOUNDARY")
        # Fails L0 embedding margin -> BOUNDARY
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(margin_vs_l0=0.05), holm_p=1e-20), "BOUNDARY")
        # Fails L0 significance while meeting PARTIAL margin -> PARTIAL
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(l0_mcnemar_p=0.12), holm_p=1e-20), "PARTIAL")
        # High shuffled floor -> drops from PASS to PARTIAL
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(shuf_flip=0.08), holm_p=1e-20), "PARTIAL")
        # Insufficient self ceiling or None -> INSUFFICIENT_DATA
        self.assertEqual(pc16.evaluate_pair_gate(None, holm_p=1.0), "INSUFFICIENT_DATA")
        self.assertEqual(pc16.evaluate_pair_gate(_make_gate_raw(self_at_lb=0.02), holm_p=1e-20), "INSUFFICIENT_DATA")

    def test_affine_non_rigidity_holm_flag(self):
        # Sorted raw p-values: 0.001 (*3 = 0.003 < 0.05), 0.03 (*2 = 0.06 >= 0.05), 0.20 (*1 = 0.20)
        pairs = {
            "llada-8b->llama31-8b": _make_mock_pair_result("llada-8b", "llama31-8b", affine_delta=0.045, affine_p=0.20),
            "xlstm-7b->llama31-8b": _make_mock_pair_result("xlstm-7b", "llama31-8b", affine_delta=0.072, affine_p=0.001),
            "rwkv7-7b->llama31-8b": _make_mock_pair_result("rwkv7-7b", "llama31-8b", affine_delta=0.065, affine_p=0.03),
        }
        nr = pc16.evaluate_affine_non_rigidity(pairs)
        self.assertTrue(nr["any_non_rigid_detected"])
        self.assertEqual(nr["flagged_pairs"], ["xlstm-7b->llama31-8b"])
        # +4.5 pp is below +5 pp threshold
        self.assertFalse(nr["per_pair"]["llada-8b->llama31-8b"]["non_rigid_flag"])
        # +6.5 pp with raw p=0.03 fails Holm (0.03 * 2 = 0.06 >= 0.05)
        self.assertFalse(nr["per_pair"]["rwkv7-7b->llama31-8b"]["non_rigid_flag"])
        self.assertGreaterEqual(nr["per_pair"]["rwkv7-7b->llama31-8b"]["holm_p"], 0.05)
        self.assertLess(nr["per_pair"]["xlstm-7b->llama31-8b"]["holm_p"], 0.05)

    def test_four_way_overall_hypothesis_matrix(self):
        # 1) UNIVERSAL_BEYOND_AUTOREGRESSION
        h1 = pc16.evaluate_overall_hypothesis({
            "llada-8b": {"verdict": "PASS"},
            "xlstm-7b": {"verdict": "PASS"},
            "rwkv7-7b": {"verdict": "BOUNDARY"},
        })
        self.assertEqual(h1["verdict"], "UNIVERSAL_BEYOND_AUTOREGRESSION")

        # 2) AUTOREGRESSIVE_ONLY_BOUNDARY
        h2 = pc16.evaluate_overall_hypothesis({
            "llada-8b": {"verdict": "BOUNDARY"},
            "xlstm-7b": {"verdict": "BOUNDARY"},
            "rwkv7-7b": {"verdict": "PASS"},
        })
        self.assertEqual(h2["verdict"], "AUTOREGRESSIVE_ONLY_BOUNDARY")

        # 3) TRANSFORMER_SSM_ONLY
        h3 = pc16.evaluate_overall_hypothesis({
            "llada-8b": {"verdict": "BOUNDARY"},
            "xlstm-7b": {"verdict": "BOUNDARY"},
            "rwkv7-7b": {"verdict": "BOUNDARY"},
        })
        self.assertEqual(h3["verdict"], "TRANSFORMER_SSM_ONLY")

        # 4) MIXED/PARTIAL (multiple subcases)
        for mv in (
            {"llada-8b": {"verdict": "PARTIAL"}, "xlstm-7b": {"verdict": "PASS"}, "rwkv7-7b": {"verdict": "PASS"}},
            {"llada-8b": {"verdict": "PREFLIGHT_FAIL"}, "xlstm-7b": {"verdict": "PASS"}, "rwkv7-7b": {"verdict": "PASS"}},
            {"llada-8b": {"verdict": "PASS"}, "xlstm-7b": {"verdict": "BOUNDARY"}, "rwkv7-7b": {"verdict": "BOUNDARY"}},
        ):
            self.assertEqual(pc16.evaluate_overall_hypothesis(mv)["verdict"], "MIXED/PARTIAL")

    def test_model_verdict_directional_and_preflight_fail(self):
        fam = pc16.primary_anchor_pairs_for("llada-8b")
        out_only = {pk: {"verdict": "PASS" if pk.startswith("llada-8b->") else "BOUNDARY"} for pk in fam}
        mv = pc16.evaluate_model_verdict("llada-8b", out_only, preflight_status="PASS")
        self.assertEqual(mv["verdict"], "PARTIAL")
        self.assertEqual(mv["direction_tag"], "OUTGOING_ONLY")

        mv_pf = pc16.evaluate_model_verdict("llada-8b", out_only, preflight_status="PREFLIGHT_FAIL")
        self.assertEqual(mv_pf["verdict"], "PREFLIGHT_FAIL")


class TestMathCoreDepthAndDerangement(unittest.TestCase):
    def test_select_best_depth_pair_and_tie_break(self):
        grid = {"10_7": 0.42, "7_7": 0.42, "13_9": 0.35, "4_11": 0.41}
        la, lb, score = pc16.select_best_depth_pair(grid)
        self.assertEqual((la, lb, score), (7, 7, 0.42))

    def test_derange_donor_rows_strict_disjointness(self):
        rows = [
            {"subj_norm": f"subj_{i}", "target_true": f"tgt_{i % 10}"}
            for i in range(40)
        ]
        donors = list(range(0, 20))
        recips = list(range(20, 40))
        shuf, collisions = pc16.derange_donor_rows(rows, donors, recips, seed=12345)
        self.assertEqual(collisions, 0)
        # Strict no-replacement permutation (M2)
        self.assertEqual(sorted(shuf), sorted(donors))
        for p in range(len(donors)):
            self.assertNotEqual(shuf[p], donors[p])
            self.assertNotEqual(rows[shuf[p]]["subj_norm"], rows[recips[p]]["subj_norm"])
            self.assertNotEqual(rows[shuf[p]]["target_true"].lower(), rows[recips[p]]["target_true"].lower())
            # M2: Also disjoint from ORIGINAL donor's subj_norm and target_true!
            self.assertNotEqual(rows[shuf[p]]["subj_norm"], rows[donors[p]]["subj_norm"])
            self.assertNotEqual(rows[shuf[p]]["target_true"].lower(), rows[donors[p]]["target_true"].lower())

    def test_frozen_core3_zero_refit_attach_recovery(self):
        rng = np.random.default_rng(2026)
        n = 320
        k_true = 16
        d_m = 32
        z = rng.normal(size=(n, k_true))
        rows = [{"split": "train"} for _ in range(n)]
        acts = {}
        metas = {}
        # Build 3 warm models + 1 ultra-alien as orthogonal rotations of latent z
        for m in pc16.WARM_MODELS + ["llada-8b"]:
            q, _ = np.linalg.qr(rng.normal(size=(d_m, k_true)))
            x = z @ q.T + 0.005 * rng.normal(size=(n, d_m))
            L = pc16.SYM_LAYERS.get(m, 10)
            acts[m] = {L: x.astype(np.float32)}
            metas[m] = {"valid_span": [True] * n}

        # Use k=16 for tiny synthetic manifold via direct fit_generalized_procrustes
        xs = {m: acts[m][pc16.SYM_LAYERS[m]] for m in pc16.WARM_MODELS}
        core3 = pc16.fit_generalized_procrustes(xs, k=k_true, use_gpu=False)
        llama_R_before = core3.nodes["llama31-8b"].R.copy()

        node_alien = pc16.attach_node_to_frozen_consensus(
            core3, "enc_llada_L10", acts["llada-8b"][10], list(range(n)), metas["llada-8b"]["valid_span"], use_gpu=False
        )
        # Verify ZERO mutation of warm hub nodes
        np.testing.assert_array_equal(core3.nodes["llama31-8b"].R, llama_R_before)

        # Decode alien -> Llama through frozen consensus and check R^2 > 0.99
        u = node_alien.encode(acts["llada-8b"][10])
        recon_llama = core3.nodes["llama31-8b"].decode(u)
        true_llama = acts["llama31-8b"][pc16.SYM_LAYERS["llama31-8b"]]
        r2 = 1.0 - np.sum((true_llama - recon_llama) ** 2) / np.sum((true_llama - true_llama.mean(0)) ** 2)
        self.assertGreater(r2, 0.99)

    def test_provenance_hashes(self):
        args = SimpleNamespace(git_hash="deadbeef", seed=pc16.SEED_DEFAULT, abort_gpu_temp_c=85.0)
        prov = pc16.build_provenance(args)
        for key in ("script_sha256", "math_lib_sha256", "wf24_sha256"):
            self.assertEqual(len(prov[key]), 64, f"Expected 64-hex SHA256 for {key}")
        self.assertIn("GSAI-ML/LLaDA-8B-Base@0f2787f2d87e", prov["pinned_revisions"]["llada-8b"])
        self.assertIn("NX-AI/xLSTM-7b@9dc507bd0939", prov["pinned_revisions"]["xlstm-7b"])
        self.assertIn("fla-hub/RWKV7-G1j-7.2B-20260831@018fa2a2434f", prov["pinned_revisions"]["rwkv7-7b"])


class TestEndToEndMockFinalizeAndPlots(unittest.TestCase):
    def test_mock_finalize_and_render_all_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            rep_dir = tmp_p / "reports_pc16"
            rep_dir.mkdir(parents=True)
            out_json = tmp_p / "pc16_ultra_alien_report.json"
            fig_dir = tmp_p / "figs"

            # Write mock passing preflights for all 3 ultra-aliens
            for m in pc16.ULTRA_ALIEN_MODELS:
                pf = {
                    "stage": "preflight",
                    "model": m,
                    "status": "PASS",
                    "failures": [],
                    "standalone_recall_calib": 0.28,
                    "peak_vram_gib": 16.4,
                    "generate_mode": "masked_diffusion" if m == "llada-8b" else "uncached",
                    "llada_unmask_steps": 6 if m == "llada-8b" else None,
                    "llada_bidirectional_diag": (
                        {f"L{L}": {"mean_cosine": round(0.95 - 0.015 * i, 4),
                                   "procrustes_r2": round(0.98 - 0.01 * i, 4),
                                   "mean_rel_l2_shift": round(0.12 + 0.03 * i, 4)}
                         for i, L in enumerate(pc16.MODEL_SPECS_PC16["llada-8b"]["cf_layers"])}
                        if m == "llada-8b" else None
                    ),
                }
                (rep_dir / f"preflight_{m}.json").write_text(json.dumps(pf, indent=2))

            # Mock scenario: xlstm-7b & rwkv7-7b PASS all 6, llada-8b PASS all 6 -> UNIVERSAL_BEYOND_AUTOREGRESSION
            by_recip: dict[str, dict] = {m: {} for m in pc16.ALL_MODELS}
            for alien, base_flip in (("llada-8b", 0.42), ("xlstm-7b", 0.46), ("rwkv7-7b", 0.45)):
                for w in pc16.WARM_MODELS:
                    by_recip[w][f"{alien}->{w}"] = _make_mock_pair_result(alien, w, full_flip=base_flip)
                    by_recip[alien][f"{w}->{alien}"] = _make_mock_pair_result(w, alien, full_flip=base_flip - 0.02)

            for r_m, pairs in by_recip.items():
                (rep_dir / f"eval_{r_m}.json").write_text(
                    json.dumps({"stage": "eval-recipient", "recipient": r_m, "pairs": pairs}, indent=2)
                )

            args = SimpleNamespace(
                reports_dir=str(rep_dir),
                out_json=str(out_json),
                git_hash="testsha",
                seed=pc16.SEED_DEFAULT,
                abort_gpu_temp_c=85.0,
            )
            report = pc16.stage_finalize(args)
            self.assertTrue(out_json.exists())
            self.assertEqual(len(report["pairs_table"]), 18)
            self.assertEqual(report["overall_hypothesis"]["verdict"], "UNIVERSAL_BEYOND_AUTOREGRESSION")
            for m in pc16.ULTRA_ALIEN_MODELS:
                self.assertEqual(report["model_verdicts"][m]["verdict"], "PASS")
                self.assertEqual(report["model_verdicts"][m]["n_pass"], 6)
            self.assertFalse(report["affine_non_rigidity"]["any_non_rigid_detected"])

            # Render all 3 figures and check valid PNG magic bytes
            written = pc16_plot_visuals.render_all(out_json, fig_dir)
            self.assertEqual(len(written), 3)
            for p in written:
                self.assertTrue(p.exists())
                raw_bytes = p.read_bytes()
                self.assertTrue(raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG: {p}")
                self.assertGreater(len(raw_bytes), 10_000)


class TestPreRunAuditRegressions(unittest.TestCase):
    """Regression tests for all Pre-Run Audit findings (B1-B7, M1-M9, Minor 1-6)."""

    def test_b5_llada_mask_token_logit_suppression(self):
        # Even if mask_token_id has logit +1000.0 (OOD Haar patch), it must get prob 0 and never be chosen
        mask_id = 5
        raw_logits = np.array([[[1.0, 2.0, 0.5, 0.2, 0.1, 1000.0, 3.0, -1.0]]], dtype=np.float64)
        suppressed = pc16.suppress_mask_token_logits_np(raw_logits, mask_token_id=mask_id)
        self.assertEqual(suppressed[0, 0, mask_id], -np.inf)
        shifted = suppressed - np.max(suppressed, axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        self.assertEqual(probs[0, 0, mask_id], 0.0)
        self.assertEqual(int(np.argmax(probs[0, 0])), 6)

    def test_b4b_get_input_embedding_module_fallback_on_not_implemented(self):
        class _DummyEmb:
            weight = np.zeros((10, 4))

        class _MockBackbone:
            embedding = _DummyEmb()

        class _MockModel:
            backbone = _MockBackbone()

            def get_input_embeddings(self):
                raise NotImplementedError("LLaDA/custom model raises NotImplementedError")

        emb, path = pc16.get_input_embedding_module(_MockModel(), "xlstm-7b")
        self.assertIs(emb, _MockModel.backbone.embedding)
        self.assertEqual(path, "backbone.embedding")

    def test_b6a_exact_length_bucketing_zero_pad_and_order_preservation(self):
        # Mixed lengths across 10 items; batch_size=3
        lengths = [7, 5, 7, 9, 5, 7, 7, 5, 9, 5]
        positions = list(range(len(lengths)))
        batches = pc16.group_exact_length_batches(positions, lengths, batch_size=3)
        seen = []
        outputs = [None] * len(lengths)
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            # Zero padding: every element in a batch has identical length!
            self.assertEqual(len({lengths[p] for p in batch}), 1)
            for p in batch:
                seen.append(p)
                outputs[p] = f"item_{p}_len_{lengths[p]}"
        self.assertEqual(sorted(seen), positions)
        self.assertEqual(outputs, [f"item_{p}_len_{lengths[p]}" for p in positions])

    def test_m5_missing_preflight_and_m6_empty_verdict(self):
        # M6: empty pair_verdicts -> INSUFFICIENT_DATA (never BOUNDARY)
        mv_empty = pc16.evaluate_model_verdict("llada-8b", {}, preflight_status="PASS")
        self.assertEqual(mv_empty["verdict"], "INSUFFICIENT_DATA")

        # M5: stage_finalize defaults missing preflight to "MISSING", NOT "PASS"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            rep_dir = tmp_p / "reports"
            rep_dir.mkdir()
            out_json = tmp_p / "rep.json"
            # Write ONLY eval_llama31-8b.json (no preflight_*.json at all!)
            (rep_dir / "eval_llama31-8b.json").write_text(
                json.dumps({
                    "stage": "eval-recipient",
                    "recipient": "llama31-8b",
                    "pairs": {"llada-8b->llama31-8b": _make_mock_pair_result("llada-8b", "llama31-8b")},
                })
            )
            args = SimpleNamespace(
                reports_dir=str(rep_dir), out_json=str(out_json),
                git_hash="t", seed=pc16.SEED_DEFAULT, abort_gpu_temp_c=85.0,
            )
            rep = pc16.stage_finalize(args)
            for m in pc16.ULTRA_ALIEN_MODELS:
                self.assertEqual(rep["model_verdicts"][m]["preflight_status"], "MISSING")

    def test_b1_b2_b3_real_eval_pair_16a_math_pipeline(self):
        """Exercise the REAL _eval_pair_16a with real fit_procrustes, fit_pca_procrustes,
        fit_ridge_affine_sweep, random_span_preserving_map, random_pca_span_map, fit_core3,
        attach_node_to_frozen_consensus, derange_donor_rows, and paired stats on CPU."""
        rng = np.random.default_rng(20261209)
        n_tr, n_va, n_te = 120, 48, 48
        n = n_tr + n_va + n_te
        d = 24
        k_lat = 8
        z = rng.normal(size=(n, k_lat))

        rows = []
        for i in range(n):
            sp = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
            rows.append({
                "id": i,
                "split": sp,
                "relation_id": f"P{i % 3}",
                "subj_norm": f"ent_{i}",
                "target_true": f"ans_{i % 12}",
                "prompt": f"Entity ent_{i} relates to",
                "subj_start": 7,
                "subj_end": 7 + len(f"ent_{i}"),
            })

        # Build orthogonally rotated activations for warm trio + llada-8b
        acts = {}
        l0_acts = {}
        metas = {}
        llada_prefix_acts = {}
        for m in pc16.WARM_MODELS + ["llada-8b"]:
            acts[m] = {}
            q_base, _ = np.linalg.qr(rng.normal(size=(d, k_lat)))
            layers_m = [pc16.SYM_LAYERS[m]] if m in pc16.SYM_LAYERS else [7, 10]
            if m == "llama31-8b":
                layers_m = [5, 7]
            for L in layers_m:
                noise = 0.02 if L in (7, 9, 12) else 0.15
                acts[m][L] = (z @ q_base.T + noise * rng.normal(size=(n, d))).astype(np.float32)
            l0_acts[m] = rng.normal(size=(n, d)).astype(np.float32)  # random L0 -> low transfer
            metas[m] = {"valid_span": [True] * n, "recalled": [True] * n}
            if m == "llada-8b":
                for L in layers_m:
                    llada_prefix_acts[L] = (acts[m][L] + 0.03 * rng.normal(size=(n, d))).astype(np.float32)

        core3, core3_rows = pc16.fit_core3(rows, acts, metas, use_gpu=False, k=k_lat)
        target_mat = acts["llama31-8b"][7].astype(np.float64)

        # Deterministic cosine-proximity mock evaluator (no torch!)
        def mock_eval_fn(pairs_list, layer_idx, vecs, max_s):
            if layer_idx is None or vecs is None:
                hits = [False] * len(pairs_list)
            else:
                hits = []
                for bi, (d_i, _r_i) in enumerate(pairs_list):
                    v = np.asarray(vecs[bi], dtype=np.float64)
                    t = target_mat[d_i]
                    cos = float(np.dot(v, t) / max(np.linalg.norm(v) * np.linalg.norm(t), 1e-12))
                    hits.append(cos > 0.75)
            n_p = len(pairs_list)
            nf = int(sum(hits))
            return {
                "n_pairs": n_p,
                "flip_rate": round(nf / n_p, 4) if n_p else 0.0,
                "retain_rate": 0.0,
                "collapse_rate": 0.0,
                "n_flip": nf,
                "n_retain": 0,
                "n_collapse": 0,
                "seconds": 0.0,
                "samples": [],
            }, hits

        args = SimpleNamespace(
            val_pairs=30, test_pairs=30, seed=pc16.SEED_DEFAULT,
            abort_gpu_temp_c=85.0, batch_size=8, max_new_tokens=6,
        )
        ctx = {
            "rows": rows,
            "valid_r": [True] * n,
            "acts": acts,
            "l0_acts": l0_acts,
            "llada_prefix_acts": llada_prefix_acts,
            "metas": metas,
            "core3": core3,
            "core3_rows": core3_rows,
            "self_best_layer": 7,
            "args": args,
            "use_gpu": False,
            "eval_fn": mock_eval_fn,
            "donor_layers": [7, 10],
            "recip_layers": [5, 7],
            "k_sweep": [4, 8],  # tests real fit_pca_procrustes + random_pca_span_map on synthetic dim=24
        }
        res = pc16._eval_pair_16a(ctx, "llada-8b", "llama31-8b")
        self.assertEqual(res["status"], "OK")
        self.assertGreater(res["full_rigid"]["flip_rate"], 0.85)
        self.assertGreater(res["core3_hub"]["flip_rate"], 0.85)
        self.assertLess(res["l0_embed"]["flip_rate"], 0.25)
        self.assertLess(res["stats"]["haar_full_flip_mean"], 0.30)
        self.assertEqual(res["shuffled_donor"]["derangement_collisions"], 0)
        self.assertIn("primary_vs_llada_prefix_only", res["stats"])
        self.assertIsNotNone(res["stats"]["haar_k256_flip_mean"])
        self.assertFalse(np.isnan(res["stats"]["haar_k256_flip_mean"]))
        # Also verify B3 empty haar_k256 case (when k_sweep has only 256 > d=24) emits None, never NaN!
        ctx["k_sweep"] = [256]
        res_nok = pc16._eval_pair_16a(ctx, "llada-8b", "llama31-8b")
        self.assertIsNone(res_nok["stats"]["haar_k256_flip_mean"])

    def test_m7_m8_plot_visuals_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            rep_json = tmp_p / "edge_report.json"
            fig_dir = tmp_p / "figs"
            # Missing llama31-8b pairs (fallback to mistral-7b-v03), mean_rel_l2_shift > 1.08,
            # missing llada_prefix_only on one pair, missing k=1024 in pca_sweep.
            p_llada = _make_mock_pair_result("llada-8b", "mistral-7b-v03", full_flip=0.42)
            p_llada["llada_prefix_only"] = None
            p_llada.pop("pca_k1024", None)
            rep = {
                "stage": "finalize",
                "preflights": {
                    "llada-8b": {
                        "status": "PASS",
                        "llada_bidirectional_diag": {
                            "L4": {"mean_cosine": 0.90, "procrustes_r2": 0.95, "mean_rel_l2_shift": 0.45},
                            "L16": {"mean_cosine": 0.55, "procrustes_r2": 0.78, "mean_rel_l2_shift": 2.40},
                        },
                    }
                },
                "pairs_table": {
                    "llada-8b->mistral-7b-v03": {
                        "status": "OK",
                        "plot_data": pc16._extract_pair_plot_data(p_llada),
                    }
                },
                "model_verdicts": {
                    "llada-8b": {"verdict": "PARTIAL", "pair_verdicts": {"llada-8b->mistral-7b-v03": {"verdict": "PASS"}}}
                },
                "affine_non_rigidity": {"per_pair": {}},
                "overall_hypothesis": {"verdict": "MIXED/PARTIAL"},
            }
            rep_json.write_text(json.dumps(rep, indent=2))
            written = pc16_plot_visuals.render_all(rep_json, fig_dir)
            self.assertEqual(len(written), 3)
            for p in written:
                self.assertTrue(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
