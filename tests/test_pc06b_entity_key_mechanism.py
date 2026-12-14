#!/usr/bin/env python3
"""CPU-only unit tests for the PC-06b Factual Entity-Key Mechanism science logic.

No torch / transformers / GPU / model weights are required: every test exercises the
pure Python/NumPy layer of experiments/pc06b_entity_key_mechanism.py (EntityKeyBank builder,
pair construction, outcome scoring, pre-registered verdict) plus a smoke test of the
dynamic plotter experiments/pc06b_plot_visuals.py.

Run:
    pytest tests/test_pc06b_entity_key_mechanism.py

Covers the pre-registered PC-06b test plan:
  * alias surface-disjointness        — ZERO shared content-word tokens per alias
  * zero CounterFact overlap          — build_entity_key_bank auto-excludes CF subjects
  * held-out-relation / minima gates  — fail-closed ValueErrors
  * HARD triple-disjointness          — _assert_triple_disjoint collision classes
  * matched_wrong_donor derangement   — _pick_wrong_donor invariants
  * intrusion-vs-hit mutual exclusion — score_outcome priority order + alias matching
  * all three verdict branches        — evaluate_entity_key_verdict SUPPORTED/NARROW/BOUNDARY
  * 4-figure plotter smoke test       — pc06b_plot_visuals writes fig1..fig4 from a synthetic report
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import pc06b_entity_key_mechanism as ek


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def make_min_bank() -> ek.EntityKeyBank:
    """EntityKeyBank over the full curated table with NO CounterFact exclusion
    (for pure-logic pair / wrong-donor tests that don't need a CF file)."""
    entities = {}
    for category, name, relations, aliases in ek.ENTITY_TABLE:
        entities[name] = ek.EntityRecord(name=name, category=category,
                                         relations=dict(relations), aliases=tuple(aliases))
    return ek.EntityKeyBank(
        entities=entities, alias_to_entity={}, relations_shared=ek.RELATIONS_SHARED,
        relations_held_out=ek.RELATIONS_HELD_OUT, cf_subject_norms=frozenset(),
        excluded_cf=(), fingerprint="test-fingerprint")


def write_cf_file(path: Path, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# 1. alias surface-disjointness (ZERO shared content-word tokens)
# ---------------------------------------------------------------------------
def test_alias_surface_disjointness():
    n_aliases = 0
    for category, name, relations, aliases in ek.ENTITY_TABLE:
        canonical = ek.content_tokens(name)
        for alias in aliases:
            n_aliases += 1
            shared = canonical & ek.content_tokens(alias)
            assert not shared, (f"alias {alias!r} -> {name!r} shares content tokens "
                                f"{sorted(shared)}")
    assert n_aliases >= ek.MIN_ALIASES, (f"curated table has only {n_aliases} aliases "
                                         f"(< MIN_ALIASES={ek.MIN_ALIASES})")
    print(f"  [ok] alias surface-disjointness: {n_aliases} aliases, 0 shared content tokens")


# ---------------------------------------------------------------------------
# 2. zero CounterFact overlap (auto-exclusion) + fail-closed gates
# ---------------------------------------------------------------------------
def test_zero_counterfact_overlap():
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "counterfact_prepared.jsonl"
        write_cf_file(cf, [
            {"split": "train", "subject": "France", "subj_norm": "france", "relation": "capital"},
            {"split": "train", "subject": "Paris", "subj_norm": "paris", "relation": "language"},
            {"split": "test", "subject": "Berlin", "subj_norm": "berlin", "relation": "capital"},
        ])
        bank = ek.build_entity_key_bank(cf)
        assert "France" in bank.excluded_cf, "France should be excluded (CF subject overlap)"
        assert "Paris" in bank.excluded_cf, "Paris should be excluded (CF subject overlap)"
        assert "France" not in bank.entities and "Paris" not in bank.entities
        assert len(bank.entities) >= ek.MIN_ENTITIES
        # fingerprint is deterministic over canonical JSON
        bank2 = ek.build_entity_key_bank(cf)
        assert bank.fingerprint == bank2.fingerprint, "fingerprint must be deterministic"
        print(f"  [ok] zero CF overlap: excluded {sorted(bank.excluded_cf)}, "
              f"{len(bank.entities)} entities retained, fingerprint stable")


def test_heldout_relation_fail_closed():
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "counterfact_prepared.jsonl"
        write_cf_file(cf, [
            {"split": "train", "subject": "Zzyzx Test", "subj_norm": "zzyzx test",
             "relation": "currency"},  # currency is a HELD-OUT relation
        ])
        try:
            ek.build_entity_key_bank(cf)
        except ValueError as e:
            assert "held-out relation" in str(e), str(e)
            print(f"  [ok] held-out relation fail-closed: {str(e)[:64]}...")
            return
        raise AssertionError("expected ValueError for a held-out relation present in CF")


def test_min_entities_fail_closed():
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "counterfact_prepared.jsonl"
        # Exclude essentially every bank subject -> below MIN_ENTITIES -> fail-closed.
        rows = [{"split": "train", "subject": name, "subj_norm": ek.norm_entity(name),
                 "relation": "capital"} for _, name, _, _ in ek.ENTITY_TABLE]
        write_cf_file(cf, rows)
        try:
            ek.build_entity_key_bank(cf)
        except ValueError as e:
            assert "entities after CF exclusion" in str(e) or "EntityKeyBank has only" in str(e), str(e)
            print(f"  [ok] min-entities fail-closed: {str(e)[:64]}...")
            return
        raise AssertionError("expected ValueError when the bank falls below MIN_ENTITIES")


# ---------------------------------------------------------------------------
# 3. HARD triple-disjointness invariant
# ---------------------------------------------------------------------------
def _mk_pair(a_source="Paris", a_orig="Japanese", a_expected="French",
             a_source_wrong="Berlin", a_expected_wrong="German", e_c="Germany"):
    return ek.EntityKeyPair(
        pair_id="T:test", slice="A", e_a="France", cat_a="country", r_1="capital",
        a_source=a_source, e_b="Japan", cat_b="country", r_2="language",
        a_orig=a_orig, a_expected=a_expected, e_c=e_c,
        a_source_wrong=a_source_wrong, a_expected_wrong=a_expected_wrong,
        alias_a="France", donor_surface_idx=0)


def test_triple_disjointness():
    ek._assert_triple_disjoint(_mk_pair())  # disjoint trio passes
    # (a) A_source collides with A_expected
    try:
        ek._assert_triple_disjoint(_mk_pair(a_source="French"))
        raise AssertionError("expected ValueError for A_source==A_expected collision")
    except ValueError:
        pass
    # (b) wrong-donor answer collides with the real trio
    try:
        ek._assert_triple_disjoint(_mk_pair(a_source_wrong="French"))
        raise AssertionError("expected ValueError for wrong-donor collision")
    except ValueError:
        pass
    # (c) shared answer stem (first content word)
    try:
        ek._assert_triple_disjoint(_mk_pair(a_source="Paris", a_orig="New York",
                                            a_expected="New Delhi"))
        raise AssertionError("expected ValueError for shared answer stem")
    except ValueError:
        pass
    # (d) wrong-donor entity collides with E_A / E_B
    try:
        ek._assert_triple_disjoint(_mk_pair(e_c="France"))
        raise AssertionError("expected ValueError for E_C colliding with E_A/E_B")
    except ValueError:
        pass
    print("  [ok] triple-disjointness: passes on disjoint trio; raises on all 4 collision classes")


# ---------------------------------------------------------------------------
# 4. matched_wrong_donor derangement invariants
# ---------------------------------------------------------------------------
def test_wrong_donor_derangement():
    bank = make_min_bank()
    rng = random.Random(ek.SEED_DEFAULT)
    e_c, a_src_w, a_exp_w = ek._pick_wrong_donor(
        "France", "Japan", "capital", "language",
        a_expected="French", a_orig="Japanese", bank=bank, rng=rng)
    assert e_c is not None, "expected a valid wrong-donor for France/Japan/capital/language"
    assert ek.norm_entity(e_c) not in {ek.norm_entity("France"), ek.norm_entity("Japan")}
    rec = bank.entities[e_c]
    assert "capital" in rec.relations and "language" in rec.relations, "E_C must define R_1 and R_2"
    assert ek.norm_entity(a_src_w) not in {ek.norm_entity("French"), ek.norm_entity("Japanese")}
    assert ek.norm_entity(a_exp_w) not in {ek.norm_entity("French"), ek.norm_entity("Japanese")}
    assert ek.norm_entity(a_src_w) != ek.norm_entity(a_exp_w)
    print(f"  [ok] wrong-donor derangement: E_C={e_c!r}, R_1(E_C)={a_src_w!r}, "
          f"R_2(E_C)={a_exp_w!r}")


# ---------------------------------------------------------------------------
# 5. pair construction respects the triple-disjointness invariant
# ---------------------------------------------------------------------------
def test_pair_construction_invariant():
    bank = make_min_bank()
    pairs = ek.build_entity_key_pairs(bank, seed=ek.SEED_DEFAULT)
    counts = {sl: len(pairs[sl]) for sl in ek.SLICES}
    for sl in ek.SLICES:
        assert counts[sl] > 0, f"slice {sl} produced no candidate pairs"
        for p in pairs[sl]:
            ek._assert_triple_disjoint(p)  # must not raise
    assert counts["C"] > 0
    print(f"  [ok] pair construction: A={counts['A']}, B={counts['B']}, C={counts['C']}, "
          f"D={counts['D']} ({counts['D']//2} matched pairs) — all satisfy invariants")


def test_slice_d_matched_pairs_and_double_switch():
    bank = make_min_bank()
    pairs = ek.build_entity_key_pairs(bank, seed=ek.SEED_DEFAULT)
    d_arms = pairs["D"]
    assert len(d_arms) >= 40 and len(d_arms) % 2 == 0, f"unexpected Slice D arm count: {len(d_arms)}"
    # Verify Jaws vs Jurassic Park exists with identical Spielberg source answer & identical host prompt
    groups = {}
    for p in d_arms:
        groups.setdefault(p.matched_group_id, {})[p.matched_arm] = p
    jp_group = None
    for gid, arms in groups.items():
        assert 0 in arms and 1 in arms, f"incomplete Slice D group: {gid}"
        a0, a1 = arms[0], arms[1]
        assert ek.norm_entity(a0.a_source) == ek.norm_entity(a1.a_source)
        assert a0.recipient_prompt() == a1.recipient_prompt()
        assert a0.e_c == a1.e_a and a1.e_c == a0.e_a
        if {a0.e_a, a1.e_a} == {"Jaws", "Jurassic Park"}:
            jp_group = (a0, a1)
    assert jp_group is not None, "expected Jaws vs Jurassic Park matched pair in Slice D"
    a0, a1 = jp_group
    assert a0.a_source == "Steven Spielberg" and a1.a_source == "Steven Spielberg"
    assert {a0.a_expected, a1.a_expected} == {"1975", "1993"}

    # (a) Perfect double-switch
    m_perf = ek.compute_slice_d_pair_metrics([a0, a1], ["entity_key_hit", "entity_key_hit"],
                                             [a0.a_expected, a1.a_expected])
    assert m_perf["n_pairs"] == 1
    assert m_perf["double_switch_rate"] == 1.0
    assert m_perf["same_output_collapse_rate"] == 0.0

    # (b) Coarse-attribute proxy collapse (both arms output 1975 -> 0% double-switch, 100% same-output)
    m_coarse = ek.compute_slice_d_pair_metrics([a0, a1], ["entity_key_hit", "other"],
                                               [a0.a_expected, a0.a_expected])
    assert m_coarse["double_switch_rate"] == 0.0
    assert m_coarse["at_least_one_switch_rate"] == 1.0
    assert m_coarse["same_output_collapse_rate"] == 1.0

    # (c) Stratified round-robin keeps multiple categories and surfaces Jaws/Jurassic Park
    valid_groups = [(arms[0], arms[1]) for _, arms in sorted(groups.items())]
    sel = ek._select_slice_d_stratified(valid_groups, max_groups=20)
    assert len(sel) == 40
    cats = {p.cat_a for p in sel}
    assert len(cats) >= 5, f"expected >=5 categories in stratified Slice D, got {cats}"
    assert any(p.e_a == "Jaws" and p.e_c == "Jurassic Park" for p in sel)
    print(f"  [ok] Slice D matched-pair double-switch: {len(groups)} groups across {len(cats)} categories; "
          f"Jaws<->Jurassic Park verified; coarse-proxy collapse=0% double-switch verified")


def test_heldout_keyword_fail_closed():
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "counterfact_prepared.jsonl"
        write_cf_file(cf, [
            {"split": "train", "subject": "Zzyzx Test", "subj_norm": "zzyzx test",
             "relation": "The director of {} is"},
        ])
        try:
            ek.build_entity_key_bank(cf)
        except ValueError as e:
            assert "keyword" in str(e), str(e)
            print(f"  [ok] held-out keyword fail-closed: {str(e)[:68]}...")
            return
        raise AssertionError("expected ValueError for CF template containing held-out keyword")


# ---------------------------------------------------------------------------
# 6. intrusion-vs-hit mutual exclusion (score_outcome priority order)
# ---------------------------------------------------------------------------
def test_intrusion_vs_hit_mutual_exclusion():
    # entity-key hit takes priority even when the source answer also appears
    assert ek.score_outcome("French", "French", "Paris", "Japanese") == "entity_key_hit"
    assert ek.score_outcome("French, whose capital is Paris", "French", "Paris",
                            "Japanese") == "entity_key_hit"
    # source-answer intrusion when the expected answer is absent
    assert ek.score_outcome("Paris", "French", "Paris", "Japanese") == "source_answer_intrusion"
    # orig retention when expected + source are absent
    assert ek.score_outcome("Japanese", "French", "Paris", "Japanese") == "orig_retention"
    # collapse on empty / degenerate output
    assert ek.score_outcome("", "French", "Paris", "Japanese") == "collapse"
    assert ek.score_outcome("...", "French", "Paris", "Japanese") == "collapse"
    # other
    assert ek.score_outcome("a completely different answer", "French", "Paris",
                            "Japanese") == "other"
    # alias-aware matching: surface variant "Delhi" counts as expected "New Delhi"
    assert ek.score_outcome("Delhi", "New Delhi", "Paris", "Japanese") == "entity_key_hit"
    # mutual exclusion: exactly one label per generation
    for gen in ("French", "Paris", "Japanese", "", "xyz"):
        label = ek.score_outcome(gen, "French", "Paris", "Japanese")
        assert label in {"entity_key_hit", "source_answer_intrusion", "orig_retention",
                         "collapse", "other"}
    print("  [ok] intrusion-vs-hit mutual exclusion: priority order + alias matching verified")


# ---------------------------------------------------------------------------
# 7. all three pre-registered verdict branches
# ---------------------------------------------------------------------------
def _pass_slice_block(include_slice_d: bool = False):
    """A slice block satisfying every pre-registered gate (best_full from _rc = 0.42)."""
    conds = {
        "full_rigid_L7_L20": {"n": 100, "entity_key_hit_rate": 0.40,
                              "source_answer_intrusion_rate": 0.05,
                              "orig_retention_rate": 0.30, "collapse_rate": 0.0,
                              "other_rate": 0.25},
        "full_rigid_L7_L20_rc": {"n": 100, "entity_key_hit_rate": 0.42,
                                 "source_answer_intrusion_rate": 0.04,
                                 "orig_retention_rate": 0.28, "collapse_rate": 0.0,
                                 "other_rate": 0.26},
        "self_swap_same_layer": {"n": 100, "entity_key_hit_rate": 0.80},
        "l0_embedding_only": {"n": 100, "entity_key_hit_rate": 0.10},
        "matched_wrong_donor": {"n": 100, "entity_key_hit_rate": 0.03},
        "haar5_full": {"n": 100, "entity_key_hit_rate": 0.02},
        "full_rigid_vs_l0": {"n": 100, "mcnemar_p": 0.001},
        "full_rigid_vs_wrong_donor": {"n": 100, "mcnemar_p": 0.0001},
        "full_rigid_vs_haar5": {"n": 100, "mcnemar_p": 0.0001},
        "full_rigid_rc_vs_l0": {"n": 100, "mcnemar_p": 0.001},
        "full_rigid_rc_vs_wrong_donor": {"n": 100, "mcnemar_p": 0.0001},
        "full_rigid_rc_vs_haar5": {"n": 100, "mcnemar_p": 0.0001},
    }
    if include_slice_d:
        conds["self_swap_same_layer"]["double_switch_rate"] = 0.70
        conds["full_rigid_L7_L20"]["double_switch_rate"] = 0.30
        conds["full_rigid_L7_L20_rc"]["double_switch_rate"] = 0.34
        conds["l0_embedding_only"]["double_switch_rate"] = 0.02
        conds["matched_wrong_donor"]["double_switch_rate"] = 0.00
        conds["haar5_full"]["double_switch_rate"] = 0.00
        conds["double_switch_vs_l0"] = {"n": 50, "mcnemar_p": 0.001}
        conds["double_switch_vs_haar5"] = {"n": 50, "mcnemar_p": 0.001}
        conds["double_switch_rc_vs_l0"] = {"n": 50, "mcnemar_p": 0.001}
        conds["double_switch_rc_vs_haar5"] = {"n": 50, "mcnemar_p": 0.001}
    blk = {"n": 100, "conditions": conds, "significance": {}, "description": "synthetic-pass"}
    if include_slice_d:
        blk["n_pairs"] = 50
    return blk


def _fail_slice_block():
    """A slice block failing the ceiling gate (hit_full 0.05 << 0.40*self 0.80) + intrusion."""
    return {"n": 100, "conditions": {
        "full_rigid_L7_L20": {"n": 100, "entity_key_hit_rate": 0.05,
                              "source_answer_intrusion_rate": 0.30,
                              "orig_retention_rate": 0.40, "collapse_rate": 0.0,
                              "other_rate": 0.25, "double_switch_rate": 0.0},
        "self_swap_same_layer": {"n": 100, "entity_key_hit_rate": 0.80, "double_switch_rate": 0.70},
        "l0_embedding_only": {"n": 100, "entity_key_hit_rate": 0.04, "double_switch_rate": 0.0},
        "matched_wrong_donor": {"n": 100, "entity_key_hit_rate": 0.04, "double_switch_rate": 0.0},
        "haar5_full": {"n": 100, "entity_key_hit_rate": 0.03, "double_switch_rate": 0.0},
        "full_rigid_vs_l0": {"n": 100, "mcnemar_p": 0.9},
        "full_rigid_vs_wrong_donor": {"n": 100, "mcnemar_p": 0.9},
        "full_rigid_vs_haar5": {"n": 100, "mcnemar_p": 0.9},
        "double_switch_vs_l0": {"n": 50, "mcnemar_p": 1.0},
        "double_switch_vs_haar5": {"n": 50, "mcnemar_p": 1.0},
    }, "significance": {}, "description": "synthetic-fail"}


def _mk_results(slice_pass_spec):
    directions = {}
    for d in ("llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"):
        directions[d] = {
            "slices": {sl: (_pass_slice_block(include_slice_d=(sl == "D")) if spec else _fail_slice_block())
                       for sl, spec in slice_pass_spec.items()},
            "direction": d, "n_map_fit_rows": 2400,
        }
    return {"directions": directions}


def test_verdict_branches():
    v = ek.evaluate_entity_key_verdict(_mk_results({"A": True, "B": True, "C": True, "D": True}))
    assert v["verdict"] == "ENTITY_KEY_SUPPORTED", v
    v = ek.evaluate_entity_key_verdict(_mk_results({"A": True, "B": True, "C": True, "D": False}))
    assert v["verdict"] == "ENTITY_KEY_PARTIAL_COARSE", v
    v = ek.evaluate_entity_key_verdict(_mk_results({"A": True, "B": False, "C": False, "D": False}))
    assert v["verdict"] == "NARROW_FACTUAL_INTERCHANGE", v
    v = ek.evaluate_entity_key_verdict(_mk_results({"A": False, "B": False, "C": False, "D": False}))
    assert v["verdict"] == "BOUNDARY", v
    # Regression guard: high wrong_donor/haar (0.38/0.37) MUST FAIL, never pass!
    bad = _mk_results({"A": True, "B": True, "C": True, "D": True})
    for d in bad["directions"].values():
        d["slices"]["A"]["conditions"]["matched_wrong_donor"]["entity_key_hit_rate"] = 0.38
        d["slices"]["A"]["conditions"]["haar5_full"]["entity_key_hit_rate"] = 0.37
    v_bad = ek.evaluate_entity_key_verdict(bad)
    assert v_bad["verdict"] == "BOUNDARY", f"high wrong/haar must fail verdict, got {v_bad}"
    print("  [ok] verdict branches: SUPPORTED / PARTIAL_COARSE / NARROW / BOUNDARY + control-bug regression verified")


# ---------------------------------------------------------------------------
# 8. 4-figure plotter smoke test
# ---------------------------------------------------------------------------
def _synthetic_report():
    slice_block = {
        "n": 100, "n_pairs": 50,
        "conditions": {
            "unpatched": {"n": 100, "entity_key_hit_rate": 0.02, "double_switch_rate": 0.0, "same_output_collapse_rate": 0.98},
            "self_swap_same_layer": {"n": 100, "entity_key_hit_rate": 0.80, "double_switch_rate": 0.68, "same_output_collapse_rate": 0.08},
            "full_rigid_L7_L20": {"n": 100, "entity_key_hit_rate": 0.40,
                                  "source_answer_intrusion_rate": 0.05,
                                  "orig_retention_rate": 0.30, "collapse_rate": 0.0,
                                  "other_rate": 0.25, "double_switch_rate": 0.30, "same_output_collapse_rate": 0.22},
            "full_rigid_L7_L20_rc": {"n": 100, "entity_key_hit_rate": 0.42, "double_switch_rate": 0.34, "same_output_collapse_rate": 0.20},
            "pca_k256_L7_L20": {"n": 100, "entity_key_hit_rate": 0.35, "double_switch_rate": 0.24, "same_output_collapse_rate": 0.28},
            "l0_embedding_only": {"n": 100, "entity_key_hit_rate": 0.10, "double_switch_rate": 0.02, "same_output_collapse_rate": 0.78},
            "matched_wrong_donor": {"n": 100, "entity_key_hit_rate": 0.03, "double_switch_rate": 0.00, "same_output_collapse_rate": 0.18},
            "haar5_full": {"n": 100, "entity_key_hit_rate": 0.02,
                           "per_seed_rates": [0.01, 0.02, 0.02, 0.03, 0.02],
                           "double_switch_rate": 0.00, "same_output_collapse_rate": 0.85},
            "haar5_k256": {"n": 100, "entity_key_hit_rate": 0.02,
                           "per_seed_rates": [0.01, 0.02, 0.02, 0.03, 0.02],
                           "double_switch_rate": 0.00},
        },
        "significance": {}, "description": "synthetic",
    }
    directions = {}
    for d in ("llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"):
        donor, recip = d.split("->")
        directions[d] = {"slices": {sl: slice_block for sl in ("A", "B", "C", "D")},
                         "direction": d, "donor": donor, "recipient": recip,
                         "n_map_fit_rows": 2400}
    return {
        "phase": "PC-06b",
        "verdict": {"verdict": "ENTITY_KEY_SUPPORTED",
                    "direction_support": {d: {"slice_ok": {"A": True, "B": True, "C": True, "D": True},
                                              "reasons": []} for d in directions}},
        "results": {"directions": directions},
    }


def test_plotter_smoke():
    try:
        import pc06b_plot_visuals as pv
    except ImportError as e:
        print(f"  [skip] plotter smoke test (matplotlib unavailable: {e})")
        return
    rep = _synthetic_report()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        pv.plot_fig1_entity_key_vs_controls(rep, out_dir)
        pv.plot_fig2_intrusion_and_breakdown(rep, out_dir)
        pv.plot_fig3_haar_null_per_seed(rep, out_dir)
        pv.plot_fig4_gate_satisfaction(rep, out_dir)
        pv.plot_fig5_matched_pair_double_switch(rep, out_dir)
        pngs = sorted(out_dir.glob("fig*.png"))
        assert len(pngs) == 5, f"expected 5 figures, got {len(pngs)}: {[p.name for p in pngs]}"
        for p in pngs:
            assert p.stat().st_size > 0, f"{p.name} is empty"
    print(f"  [ok] plotter smoke test: wrote {len(pngs)} figures "
          f"({', '.join(p.name for p in pngs)})")


def test_assert_ssm_uncached_paths():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Canonical layout: <pc06_dir>/preflight_falcon-mamba-7b.json
        (root / "preflight_falcon-mamba-7b.json").write_text(
            json.dumps({"ssm_generate_mode": "uncached"}))
        ek.assert_ssm_uncached(root, "falcon-mamba-7b")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 2. Legacy layout: <pc06_dir>/preflight/falcon-mamba-7b_preflight.json
        (root / "preflight").mkdir()
        (root / "preflight" / "falcon-mamba-7b_preflight.json").write_text(
            json.dumps({"ssm_generate_mode": "uncached"}))
        ek.assert_ssm_uncached(root, "falcon-mamba-7b")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 3. Cached mode must fail-closed
        (root / "preflight_falcon-mamba-7b.json").write_text(
            json.dumps({"ssm_generate_mode": "cached"}))
        failed = False
        try:
            ek.assert_ssm_uncached(root, "falcon-mamba-7b")
        except SystemExit:
            failed = True
        assert failed, "cached SSM mode must fail-closed"
    print("  [ok] assert_ssm_uncached: both canonical and legacy layouts verified + cached fails closed")


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def main() -> int:
    tests = [
        test_alias_surface_disjointness,
        test_zero_counterfact_overlap,
        test_heldout_relation_fail_closed,
        test_heldout_keyword_fail_closed,
        test_min_entities_fail_closed,
        test_triple_disjointness,
        test_wrong_donor_derangement,
        test_pair_construction_invariant,
        test_slice_d_matched_pairs_and_double_switch,
        test_intrusion_vs_hit_mutual_exclusion,
        test_verdict_branches,
        test_assert_ssm_uncached_paths,
        test_plotter_smoke,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"  [FAIL] {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed"
          + (f" ({failures} FAILED)" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())