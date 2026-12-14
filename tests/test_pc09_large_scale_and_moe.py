#!/usr/bin/env python3
"""
Unit tests for Phase 9 (PC-09): BlockStreamingEngine bit-exactness (Qwen2ForCausalLM
AND Qwen3MoeForCausalLM), exact prefix pruning, uncensored k_85 interpolation,
4-way rank-law classifier, pre-registered gates, derangement audit, depth plateau,
frozen Core_256 zero-refit attach, and train-only outlier filtering.

Runs strictly on CPU (no GPU, no large model downloads).
Usage:
  pytest tests/test_pc09_large_scale_and_moe.py -v
  # or:
  python3 -m unittest tests/test_pc09_large_scale_and_moe.py -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
try:
    import torch
    from transformers import (
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )
    from transformers.cache_utils import DynamicCache
    _HAS_TRANSFORMERS_QWEN3 = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    Qwen2Config = Qwen2ForCausalLM = Qwen3MoeConfig = Qwen3MoeForCausalLM = DynamicCache = None  # type: ignore
    _HAS_TRANSFORMERS_QWEN3 = False

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pc09_large_scale_and_moe import (
    BlockStreamingEngine,
    attach_node_to_frozen_consensus,
    build_deranged_donors_strict,
    classify_rank_law,
    compute_k85,
    compute_position_ids,
    evaluate_pair_gate,
    exact_prefix_prune_decision,
    pack_bools,
    summarize_depth_plateau,
    unpack_bools,
)
from platos_core.platos_key_math import filter_norm_outliers, fit_generalized_procrustes
from wf24_platos_key_phase1 import matches_target


def _make_tiny_qwen2(dtype=None, tie_word_embeddings: bool = False, seed: int = 42):
    if dtype is None:
        dtype = torch.float32
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie_word_embeddings,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def _make_tiny_qwen3_moe(dtype=None, seed: int = 123):
    if dtype is None:
        dtype = torch.float32
    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3MoeForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def _make_left_padded_batch(batch_size: int = 5, seq_len: int = 9, vocab_size: int = 128, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    pad_id = 0
    input_ids = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
    cols = torch.zeros(batch_size, dtype=torch.long)
    lengths = [5, 6, 7, 8, 9][:batch_size]
    for i, ln in enumerate(lengths):
        pad = seq_len - ln
        input_ids[i, pad:] = torch.randint(1, vocab_size, (ln,), generator=g)
        attn_mask[i, pad:] = 1
        cols[i] = pad + (ln // 2)
    return input_ids, attn_mask, cols


def _reference_forward_and_generate(
    model,
    input_ids,
    attention_mask,
    extract_layers: list[int],
    extract_cols,
    patch_layer: int | None = None,
    patch_cols=None,
    patch_vecs=None,
    max_new_tokens: int = 6,
):
    """Ground-truth standard model.forward() with forward hooks + DynamicCache greedy decode."""
    with torch.no_grad():
        return _reference_forward_and_generate_impl(
            model, input_ids, attention_mask, extract_layers, extract_cols,
            patch_layer, patch_cols, patch_vecs, max_new_tokens,
        )


def _reference_forward_and_generate_impl(
    model,
    input_ids,
    attention_mask,
    extract_layers: list[int],
    extract_cols,
    patch_layer: int | None = None,
    patch_cols=None,
    patch_vecs=None,
    max_new_tokens: int = 6,
):
    acts = {}
    handles = []

    for L in extract_layers:
        def _mk_ext(layer_idx):
            def _hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] <= 1:
                    return out
                b_ar = torch.arange(h.shape[0], device=h.device)
                acts[layer_idx] = h[b_ar, extract_cols, :].detach().to(torch.float16).clone()
                return out
            return _hook
        handles.append(model.model.layers[L].register_forward_hook(_mk_ext(L)))

    if patch_layer is not None and patch_vecs is not None and patch_cols is not None:
        def _patch_hook(mod, inp, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if h.shape[1] <= 1:
                return out
            h = h.clone()
            b_ar = torch.arange(h.shape[0], device=h.device)
            h[b_ar, patch_cols, :] = patch_vecs.to(dtype=h.dtype, device=h.device)
            return (h,) + out[1:] if is_tup else h
        handles.append(model.model.layers[patch_layer].register_forward_hook(_patch_hook))

    try:
        pos_ids = compute_position_ids(attention_mask)
        cache = DynamicCache(config=model.config)
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=pos_ids,
            cache=cache,
            use_cache=True,
        )
        full_logits = out.logits.float().clone()
        nxt = full_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [nxt]
        cur_mask = attention_mask
        next_pos = pos_ids[:, -1:] + 1
        past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        for _ in range(1, max_new_tokens):
            cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype)], dim=1)
            out = model(
                input_ids=nxt,
                attention_mask=cur_mask,
                position_ids=next_pos,
                cache=past,
                use_cache=True,
            )
            past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            nxt = out.logits.float()[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(nxt)
            next_pos = next_pos + 1
    finally:
        for h in handles:
            h.remove()

    return full_logits, torch.cat(gen, dim=1), acts


@unittest.skipUnless(_HAS_TRANSFORMERS_QWEN3, "Requires torch>=2.5 and transformers>=4.48 with Qwen3Moe")
class TestBlockStreamingEngineExactness(unittest.TestCase):
    def _verify_model_exactness(self, model, dtype, tol: float, label: str):
        input_ids, attn_mask, cols = _make_left_padded_batch(batch_size=5, seq_len=9)
        extract_layers = [0, 1, 2]
        torch.manual_seed(999)
        patch_vecs = torch.randn((5, model.config.hidden_size), dtype=torch.float32) * 0.5

        # 1. Unpatched forward extraction & logits
        ref_logits, ref_gen, ref_acts = _reference_forward_and_generate(
            model, input_ids, attn_mask, extract_layers, cols, max_new_tokens=6
        )
        engine = BlockStreamingEngine(model, device="cpu", stream_layers=True)
        res = engine.forward_extract_and_logits(
            input_ids, attn_mask, extract_layers=extract_layers, extract_cols=cols,
            micro_batch_size=2, return_full_logits=True,
        )
        max_logit_diff = float((res["full_logits"] - ref_logits).abs().max().item())
        self.assertLess(max_logit_diff, tol, f"[{label}] unpatched full_logits diff={max_logit_diff}")
        self.assertTrue(
            torch.equal(res["next_token_logits"].argmax(dim=-1), ref_logits[:, -1, :].argmax(dim=-1)),
            f"[{label}] unpatched argmax mismatch",
        )
        for L in extract_layers:
            act_diff = float((res["acts"][L].float() - ref_acts[L].float()).abs().max().item())
            self.assertLess(act_diff, tol, f"[{label}] layer {L} extracted act diff={act_diff}")

        # 2. Unpatched multi-token cached greedy generation across multiple chunks & micro-batches
        gen_stream, acts_stream = engine.generate_greedy(
            input_ids, attn_mask, max_new_tokens=6,
            extract_layers=extract_layers, extract_cols=cols,
            chunk_size=3, micro_batch_size=2,
        )
        self.assertTrue(torch.equal(gen_stream, ref_gen), f"[{label}] unpatched 6-tok gen mismatch")
        for L in extract_layers:
            act_diff = float((acts_stream[L].float() - ref_acts[L].float()).abs().max().item())
            self.assertLess(act_diff, tol, f"[{label}] generate_greedy layer {L} act diff={act_diff}")

        # 3. Patched causal intervention at layer 1 (logits + 6-token greedy generation)
        ref_p_logits, ref_p_gen, _ = _reference_forward_and_generate(
            model, input_ids, attn_mask, extract_layers=[], extract_cols=cols,
            patch_layer=1, patch_cols=cols, patch_vecs=patch_vecs, max_new_tokens=6,
        )
        res_p = engine.forward_extract_and_logits(
            input_ids, attn_mask, patch_layer=1, patch_cols=cols, patch_vecs=patch_vecs,
            micro_batch_size=2, return_full_logits=True,
        )
        max_p_diff = float((res_p["full_logits"] - ref_p_logits).abs().max().item())
        self.assertLess(max_p_diff, tol, f"[{label}] patched full_logits diff={max_p_diff}")
        self.assertTrue(
            torch.equal(res_p["next_token_logits"].argmax(dim=-1), ref_p_logits[:, -1, :].argmax(dim=-1)),
            f"[{label}] patched argmax mismatch",
        )
        # Confirm patch actually altered outputs vs unpatched
        patch_effect = float((res_p["next_token_logits"] - res["next_token_logits"]).abs().max().item())
        self.assertGreater(patch_effect, 1e-2, f"[{label}] patch had no effect!")

        gen_p_stream, _ = engine.generate_greedy(
            input_ids, attn_mask, max_new_tokens=6,
            patch_layer=1, patch_cols=cols, patch_vecs=patch_vecs,
            chunk_size=3, micro_batch_size=2,
        )
        self.assertTrue(torch.equal(gen_p_stream, ref_p_gen), f"[{label}] patched 6-tok gen mismatch")

        # 4. Also verify resident (stream_layers=False) path matches streaming path identically
        eng_res = BlockStreamingEngine(model, device="cpu", stream_layers=False)
        gen_p_res, _ = eng_res.generate_greedy(
            input_ids, attn_mask, max_new_tokens=6,
            patch_layer=1, patch_cols=cols, patch_vecs=patch_vecs,
            micro_batch_size=2,
        )
        self.assertTrue(torch.equal(gen_p_res, ref_p_gen), f"[{label}] resident patched 6-tok gen mismatch")

    def test_qwen2_fp32_untied(self):
        model = _make_tiny_qwen2(dtype=torch.float32, tie_word_embeddings=False)
        self._verify_model_exactness(model, torch.float32, tol=1e-4, label="Qwen2-FP32-untied")

    def test_qwen2_fp32_tied(self):
        model = _make_tiny_qwen2(dtype=torch.float32, tie_word_embeddings=True)
        self._verify_model_exactness(model, torch.float32, tol=1e-4, label="Qwen2-FP32-tied")

    def test_qwen2_bf16(self):
        model = _make_tiny_qwen2(dtype=torch.bfloat16, tie_word_embeddings=False)
        self._verify_model_exactness(model, torch.bfloat16, tol=1e-2, label="Qwen2-BF16")

    def test_qwen3_moe_fp32(self):
        model = _make_tiny_qwen3_moe(dtype=torch.float32)
        self._verify_model_exactness(model, torch.float32, tol=1e-4, label="Qwen3Moe-FP32")

    def test_qwen3_moe_bf16(self):
        model = _make_tiny_qwen3_moe(dtype=torch.bfloat16)
        self._verify_model_exactness(model, torch.bfloat16, tol=1e-2, label="Qwen3Moe-BF16")


class TestExactPrefixPruning(unittest.TestCase):
    def test_pruning_soundness(self):
        cases = [
            # (tok1_text, rest_text, target_true, expected_prune_decision)
            (" Paris,", " France", "Paris", True),
            (" Paris.", " is", "Paris", True),
            (" Paris", " is the capital", "Paris", None),        # exact len -> must check next token boundary
            (" Paris", "ian museum", "Paris", None),             # "Parisian" is NOT a match!
            (" United", " States", "United States", None),       # partial prefix of multi-token target
            (" Germany", " is in Europe", "France", False),      # impossible mismatch
            ("   ", "France", "France", None),                   # whitespace only
            (" \ufffd", "ance", "France", None),                 # broken UTF-8 byte -> must not prune
            (" X", "yz", "France", None),                        # 1-char guard -> keep undecided
        ]
        for tok1, rest, target, expected in cases:
            dec = exact_prefix_prune_decision(tok1, target)
            self.assertEqual(dec, expected, f"Failed on tok1={tok1!r}, target={target!r}")
            if dec is not None:
                # Provable equivalence with full 6-token matches_target
                self.assertEqual(dec, matches_target(tok1 + rest, target))


class TestK85AndRankLawClassifier(unittest.TestCase):
    def test_k85_bracketed_and_censored(self):
        flip_by_k = {"32": 0.10, "64": 0.25, "128": 0.40, "256": 0.48, "512": 0.50}
        res = compute_k85(flip_by_k, full_flip=0.50, max_rank=2048, thresh=0.85)
        # target = 0.425 sits between k=128 (0.40) and k=256 (0.48)
        self.assertEqual(res["k85_status"], "BRACKETED")
        self.assertTrue(res["k85_bracketed"])
        self.assertEqual(res["k85_discrete"], 256)
        self.assertGreater(res["k85_interp"], 128.0)
        self.assertLess(res["k85_interp"], 256.0)

        # Endpoint interpolation when max swept k < target but full_flip >= target
        res_end = compute_k85({"32": 0.10, "64": 0.20}, full_flip=0.50, max_rank=2048)
        self.assertEqual(res_end["k85_status"], "ENDPOINT_INTERP")
        self.assertFalse(res_end["k85_bracketed"])
        self.assertIsNone(res_end["k85_discrete"])

        # Censored when full_flip == 0
        res_cen = compute_k85({"32": 0.0}, full_flip=0.0, max_rank=2048)
        self.assertEqual(res_cen["k85_status"], "CENSORED")
        self.assertIsNone(res_cen["k85_interp"])

    def test_rank_law_fixed_task_ceiling(self):
        rungs = [
            {"donor": "0.5b", "d_donor": 896, "total_params_b": 0.49, "k85_interp": 180.0, "k85_status": "BRACKETED"},
            {"donor": "1.5b", "d_donor": 1536, "total_params_b": 1.54, "k85_interp": 200.0, "k85_status": "BRACKETED"},
            {"donor": "3b", "d_donor": 2048, "total_params_b": 3.09, "k85_interp": 210.0, "k85_status": "BRACKETED"},
            {"donor": "7b", "d_donor": 3584, "total_params_b": 7.6, "k85_interp": 225.0, "k85_status": "BRACKETED"},
            {"donor": "14b", "d_donor": 5120, "total_params_b": 14.7, "k85_interp": 230.0, "k85_status": "BRACKETED"},
            {"donor": "32b", "d_donor": 5120, "total_params_b": 32.5, "k85_interp": 240.0, "k85_status": "BRACKETED"},
        ]
        cls = classify_rank_law(rungs, iso_3b_vs_moe=(210.0, 215.0), iso_14b_vs_32b=(230.0, 240.0))
        self.assertEqual(cls["verdict"], "FIXED_TASK_CEILING")
        self.assertEqual(cls["n_censored"], 0)

    def test_rank_law_width_scaling(self):
        rungs = [
            {"donor": "0.5b", "d_donor": 896, "total_params_b": 0.49, "k85_interp": 110.0, "k85_status": "BRACKETED"},
            {"donor": "1.5b", "d_donor": 1536, "total_params_b": 1.54, "k85_interp": 180.0, "k85_status": "BRACKETED"},
            {"donor": "3b", "d_donor": 2048, "total_params_b": 3.09, "k85_interp": 240.0, "k85_status": "BRACKETED"},
            {"donor": "7b", "d_donor": 3584, "total_params_b": 7.6, "k85_interp": 420.0, "k85_status": "BRACKETED"},
            {"donor": "14b", "d_donor": 5120, "total_params_b": 14.7, "k85_interp": 610.0, "k85_status": "BRACKETED"},
            {"donor": "32b", "d_donor": 5120, "total_params_b": 32.5, "k85_interp": 640.0, "k85_status": "BRACKETED"},
        ]
        cls = classify_rank_law(rungs, iso_3b_vs_moe=(240.0, 260.0), iso_14b_vs_32b=(610.0, 640.0))
        self.assertEqual(cls["verdict"], "WIDTH_SCALING")
        self.assertTrue(cls["width_beats_params_14b_gt_30b_moe"])
        self.assertGreater(cls["beta_width_d"], 0.90)

    def test_rank_law_capacity_scaling(self):
        # k_85 keeps growing strongly even at constant d=5120 (14B -> 32B jumps 480 -> 900)
        rungs = [
            {"donor": "0.5b", "d_donor": 896, "total_params_b": 0.49, "k85_interp": 100.0, "k85_status": "BRACKETED"},
            {"donor": "1.5b", "d_donor": 1536, "total_params_b": 1.54, "k85_interp": 160.0, "k85_status": "BRACKETED"},
            {"donor": "3b", "d_donor": 2048, "total_params_b": 3.09, "k85_interp": 220.0, "k85_status": "BRACKETED"},
            {"donor": "7b", "d_donor": 3584, "total_params_b": 7.6, "k85_interp": 340.0, "k85_status": "BRACKETED"},
            {"donor": "14b", "d_donor": 5120, "total_params_b": 14.7, "k85_interp": 480.0, "k85_status": "BRACKETED"},
            {"donor": "32b", "d_donor": 5120, "total_params_b": 32.5, "k85_interp": 900.0, "k85_status": "BRACKETED"},
        ]
        cls = classify_rank_law(rungs, iso_3b_vs_moe=(220.0, 750.0), iso_14b_vs_32b=(480.0, 900.0))
        self.assertEqual(cls["verdict"], "CAPACITY_SCALING")
        self.assertFalse(cls["width_beats_params_14b_gt_30b_moe"])

    def test_rank_law_censored_never_dropped(self):
        rungs = [
            {"donor": "0.5b", "d_donor": 896, "total_params_b": 0.49, "k85_interp": 110.0, "k85_status": "BRACKETED"},
            {"donor": "1.5b", "d_donor": 1536, "total_params_b": 1.54, "k85_interp": 180.0, "k85_status": "BRACKETED"},
            {"donor": "32b", "d_donor": 5120, "total_params_b": 32.5, "k85_interp": None, "k85_status": "CENSORED"},
        ]
        cls = classify_rank_law(rungs)
        self.assertEqual(cls["verdict"], "CENSORED_INDETERMINATE")
        self.assertEqual(cls["n_censored"], 1)


class TestGatesDerangementPlateauAndOutliers(unittest.TestCase):
    def test_evaluate_pair_gate(self):
        good = {
            "flip_ratio_self": 0.80,
            "margin_vs_haar5": 0.40,
            "ci95_lo_2way_vs_haar5": 0.32,
            "shuf_flip": 0.02,
            "collapse": 0.0,
            "coherence8_collapse_rate": 0.025,
            "k256_retention": 0.85,
        }
        self.assertEqual(evaluate_pair_gate(good, holm_p=1e-10, require_k256=True), "PASS")
        # Low k256 retention fails Track 9B (require_k256=True) to PARTIAL, but passes Track 9A (require_k256=False)
        low_k256 = dict(good, k256_retention=0.60)
        self.assertEqual(evaluate_pair_gate(low_k256, holm_p=1e-10, require_k256=True), "PARTIAL")
        self.assertEqual(evaluate_pair_gate(low_k256, holm_p=1e-10, require_k256=False), "PASS")
        # Two-way CI <= 0 MUST fail to BOUNDARY (fixes PC-05 N11!)
        bad_ci = dict(good, ci95_lo_2way_vs_haar5=-0.01)
        self.assertEqual(evaluate_pair_gate(bad_ci, holm_p=1e-10, require_k256=False), "BOUNDARY")
        # 8-token coherence breach > 5% downgrades PASS -> PARTIAL
        bad_coh = dict(good, coherence8_collapse_rate=0.075)
        self.assertEqual(evaluate_pair_gate(bad_coh, holm_p=1e-10, require_k256=False), "PARTIAL")
        self.assertEqual(evaluate_pair_gate(None, holm_p=1.0), "INSUFFICIENT_DATA")

    def test_derangement_audit(self):
        rows = [
            {"subj_norm": f"subj_{i}", "target_true": f"tgt_{i % 6}"}
            for i in range(30)
        ]
        pairs = [(i, (i + 1) % 30) for i in range(30)]
        shuf, audit = build_deranged_donors_strict(rows, pairs, seed=20261209)
        self.assertEqual(len(shuf), 30)
        self.assertEqual(audit["fallback_count"], 0)
        self.assertEqual(audit["subj_violations"], 0)
        self.assertEqual(audit["target_violations"], 0)

    def test_depth_plateau_1se(self):
        grid = {"4_12": 0.20, "12_12": 0.43, "16_12": 0.45, "20_12": 0.44, "24_12": 0.42, "16_24": 0.05}
        plat = summarize_depth_plateau(grid, n_val=150)
        self.assertEqual(plat["best_la"], 16)
        self.assertEqual(plat["best_lb"], 12)
        # SE at p=0.45, n=150 is ~0.0406 -> 12, 16, 20, 24 are all within 1 SE of 0.45
        self.assertEqual(plat["donor_plateau_1se"], [12, 16, 20, 24])
        self.assertEqual(plat["recipient_plateau_1se"], [12])

    def test_frozen_core_attach_and_outlier_filter(self):
        rng = np.random.default_rng(2026)
        N, d, k = 120, 32, 8
        Z = rng.standard_normal((N, k))
        Qa, _ = np.linalg.qr(rng.standard_normal((d, k)))
        Qb, _ = np.linalg.qr(rng.standard_normal((d, k)))
        Qc, _ = np.linalg.qr(rng.standard_normal((d, k)))
        Qd, _ = np.linalg.qr(rng.standard_normal((d, k)))
        xs = {"a": Z @ Qa.T, "b": Z @ Qb.T, "c": Z @ Qc.T}
        core = fit_generalized_procrustes(xs, k=k, use_gpu=False)
        consensus_before = core.consensus.copy()

        # Inject a massive BOS-less attention-sink outlier in row 0 of new model 'd'
        xd = Z @ Qd.T
        xd_with_spike = xd.copy()
        xd_with_spike[0] *= 200.0
        # Verify filter_norm_outliers catches the spike cleanly
        keep = filter_norm_outliers(xd_with_spike, xs["a"], max_med_ratio=5.0)
        self.assertFalse(bool(keep[0]))
        self.assertGreater(int(keep.sum()), N - 5)

        node_d, info = attach_node_to_frozen_consensus(
            core, "d", xd_with_spike, core3_rows=list(range(N)), valid_span=[True] * N, use_gpu=False
        )
        # Zero refit: frozen consensus unchanged bit-for-bit
        np.testing.assert_array_equal(core.consensus, consensus_before)
        self.assertGreater(info["r2_to_consensus"], 0.999)
        self.assertEqual(info["n_rows_kept"], N - 1)
        self.assertEqual(node_d.k, k)

    def test_bit_packing_roundtrip(self):
        arr = np.array([True, False, True, True, False, False, True, False, True], dtype=bool)
        packed = pack_bools(arr)
        np.testing.assert_array_equal(unpack_bools(packed), arr)

    def test_plot_visuals_smoke_all_four_figures(self):
        import json
        import tempfile
        import pc09_plot_visuals

        def _mk_cond(full=0.45, self_lb=0.52, k85=240.0, aff_d=0.8):
            return {
                "status": "OK",
                "n_train_clean": 4000,
                "methods": {
                    "full_rigid": {"n_pairs": 500, "flip_rate": full},
                    "self_at_lb": {"n_pairs": 500, "flip_rate": self_lb},
                    "core3_hub": {"n_pairs": 500, "flip_rate": full * 0.92},
                    "shuffled_donor": {"n_pairs": 500, "flip_rate": 0.01},
                },
                "flip_by_k": {"32": full * 0.3, "64": full * 0.5, "128": full * 0.72, "256": full * 0.88,
                              "512": full * 0.96, "1024": full * 0.99, "2048": full},
                "k85": {"k85_interp": k85, "k85_status": "BRACKETED"},
                "stats": {"haar_full_flip_mean": 0.015},
                "gate_raw": {
                    "flip_rate": full, "self_at_lb": self_lb, "flip_ratio_self": full / self_lb,
                    "affine_minus_rigid_pp": aff_d, "k256_retention": 0.88,
                },
            }

        def _mk_pair(full=0.45, k85=240.0, aff_d=0.8):
            return {
                "status": "OK",
                "primary_condition": "joint",
                "best_layer_donor": 16,
                "best_layer_recip": 12,
                "plateau_summary": {"best_val_flip": 0.46, "val_se": 0.04, "donor_plateau_1se": [12, 16, 20]},
                "mknn_grid": {"8_8": 0.30, "16_12": 0.45, "24_20": 0.62},
                "val_grid": {"8_8": 0.25, "16_12": 0.46, "24_20": 0.04},
                "mknn_best_sel": {"value": 0.62, "layers": [24, 20]},
                "conditions": {"all_train": _mk_cond(full, 0.52, k85, aff_d), "joint": _mk_cond(full, 0.52, k85 * 0.7, aff_d)},
            }

        pairs_table = {
            "qwen25-05b->llama31-8b": _mk_pair(0.22, 115.0, 0.4),
            "qwen25-3b->llama31-8b": _mk_pair(0.41, 220.0, 0.6),
            "qwen25-14b->llama31-8b": _mk_pair(0.48, 520.0, 1.1),
            "qwen25-32b->llama31-8b": _mk_pair(0.50, 560.0, 0.9),
            "qwen3-30b-a3b-base->llama31-8b": _mk_pair(0.47, 235.0, 1.4),
            "llama31-8b->qwen25-14b": _mk_pair(0.46, 310.0, 0.5),
            "llama31-8b->qwen3-30b-a3b-base": _mk_pair(0.44, 210.0, 1.2),
            "llama31-8b->qwen25-32b": _mk_pair(0.49, 340.0, -0.3),
        }
        rep = {
            "pairs_table": pairs_table,
            "track_9a": {
                "transfer_verdict": "PASS",
                "primary_family": ["qwen25-14b->llama31-8b", "qwen25-32b->llama31-8b", "llama31-8b->qwen25-14b", "llama31-8b->qwen25-32b"],
                "pair_verdicts": {k: {"verdict": "PASS"} for k in ("qwen25-14b->llama31-8b", "qwen25-32b->llama31-8b")},
                "rank_law": {
                    "llama31_8b_all_train": {
                        "rungs": [
                            {"donor": "qwen25-05b", "d_donor": 896, "k85_interp": 115.0},
                            {"donor": "qwen25-3b", "d_donor": 2048, "k85_interp": 220.0},
                            {"donor": "qwen25-14b", "d_donor": 5120, "k85_interp": 520.0},
                            {"donor": "qwen25-32b", "d_donor": 5120, "k85_interp": 560.0},
                        ],
                        "classification": {"verdict": "WIDTH_SCALING", "beta_width_d": 0.89, "r2_width_d": 0.99, "iso_width_32b_over_14b_d5120": 1.077},
                    },
                    "llama31_8b_joint": {"rungs": [], "classification": {}},
                    "qwen25_7b_all_train": {"rungs": [], "classification": {}},
                    "qwen25_7b_joint": {"rungs": [], "classification": {}},
                },
            },
            "track_9b_sparse_moe": {
                "verdict": "PASS",
                "primary_family": ["qwen3-30b-a3b-base->llama31-8b", "llama31-8b->qwen3-30b-a3b-base"],
                "pair_verdicts": {
                    "qwen3-30b-a3b-base->llama31-8b": {"verdict": "PASS"},
                    "llama31-8b->qwen3-30b-a3b-base": {"verdict": "PASS"},
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            pc09_plot_visuals.plot_fig1_scale_ladder(rep, out_dir)
            pc09_plot_visuals.plot_fig2_rank_law(rep, out_dir)
            pc09_plot_visuals.plot_fig3_sparse_moe(rep, out_dir)
            pc09_plot_visuals.plot_fig4_depth_profiles(rep, out_dir)
            expected = [
                "fig1_scale_ladder_and_moe.png",
                "fig2_uncensored_rank_law.png",
                "fig3_sparse_moe_universality.png",
                "fig4_depth_profiles_14b_moe_32b.png",
            ]
            for fn in expected:
                p = out_dir / fn
                self.assertTrue(p.exists(), f"Missing generated plot: {fn}")
                self.assertGreater(p.stat().st_size, 10_000, f"Plot too small: {fn}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
