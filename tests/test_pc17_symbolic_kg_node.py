#!/usr/bin/env python3
"""Comprehensive CPU unit tests for Phase 17 (PC-17 / WF-24B):
  - Deterministic QID anchoring, triple-verified disambiguation & Zero-Text stripping
  - Tar.gz & plain-txt Wikidata5M streaming readers
  - Regime A vs. Regime B (100% CounterFact relation removal) & disjoint LP eval split
  - Parameter-free S_Spec (SPPMI-SVD) & pure-PyTorch S_RotatE + LP sanity gate
  - Upgrade #2: C_perm_strat within-relation/degree-quartile permutation & within-rel CSLS
  - Upgrade #1: Connection Laplacian L_F symbolic participation norm catching fake 3-clique
    neural modes while passing true 4-way flat sub-bundles + Stiefel frame orthonormality
  - Upgrade #3: Exact centered subspace-preserving patching (zero mu_B double-counting)
  - 4-Tier Falsification Decision Matrix (all 4 tiers + affine rescue + geometric halt gate)
  - Upstream signature compatibility checks (eval_common, platos_core.platos_key_math, pc_sheaf_holonomy_diagnostic)
  - End-to-end mock finalize + wf24b_causal_table.md + 4-PNG dark-theme plotting
"""
from __future__ import annotations

import ast
import inspect
import io
import json
import os
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP_DIR = str(_REPO_ROOT / "experiments")
_SRC_DIR = str(_REPO_ROOT / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pc17_symbolic_kg_node as pc17
import pc17_plot_visuals as pc17_plot
import eval_common
from platos_core import platos_key_math as pkm
import pc_sheaf_holonomy_diagnostic as sheaf_diag


class TestQIDAnchoringAndZeroText(unittest.TestCase):
    """Tests deterministic disambiguation, tar.gz streaming, zero-text stripping & Regime B."""

    def _make_mock_cf_and_kg(self):
        cf_rows = [
            # Unique alias match
            {"id": 0, "split": "train", "subject": "France", "subj_norm": "france", "relation_id": "P36", "target_true": "Paris"},
            # Ambiguous alias ("Paris" = Q90 city vs Q8301836 person) -> disambiguated by (Q90, P17, Q142)
            {"id": 1, "split": "val", "subject": "Paris", "subj_norm": "paris", "relation_id": "P17", "target_true": "France"},
            # Ambiguous alias with ZERO triple match -> MUST be rejected (never guess!)
            {"id": 2, "split": "test", "subject": "Mercury", "subj_norm": "mercury", "relation_id": "P17", "target_true": "Nowhere"},
            # Unique alias match in test split
            {"id": 3, "split": "test", "subject": "Japan", "subj_norm": "japan", "relation_id": "P36", "target_true": "Tokyo"},
        ]
        aliases = [
            ("Q142", ["France", "French Republic"]),
            ("Q90", ["Paris", "City of Light"]),
            ("Q8301836", ["Paris", "Paris (mythology)"]),
            ("Q308", ["Mercury", "Planet Mercury"]),
            ("Q925", ["Mercury", "Element Mercury"]),
            ("Q17", ["Japan"]),
            ("Q1490", ["Tokyo"]),
            ("Q46", ["Europe"]),
            ("Q48", ["Asia"]),
        ]
        # Includes CounterFact relations (P36, P17) AND non-CF structural relations (P30, P47, P530)
        triples = [
            ("Q142", "P36", "Q90"),   # CF rel
            ("Q90", "P17", "Q142"),   # CF rel (disambiguates Q90 over Q8301836!)
            ("Q17", "P36", "Q1490"),  # CF rel
            ("Q142", "P30", "Q46"),   # non-CF rel
            ("Q90", "P30", "Q46"),    # non-CF rel
            ("Q17", "P30", "Q48"),    # non-CF rel
            ("Q1490", "P30", "Q48"),  # non-CF rel
            ("Q142", "P530", "Q17"),  # non-CF rel (diplomatic relation)
            ("Q17", "P530", "Q142"),  # non-CF rel
            ("Q46", "P47", "Q48"),    # 2-hop bridge non-CF rel
            ("Q8301836", "P30", "Q46"),  # decoy QID with extra edges
            ("Q8301836", "P530", "Q142"),
        ]
        return cf_rows, aliases, triples

    def test_deterministic_disambiguation_and_regime_b_removal(self):
        cf_rows, aliases, triples = self._make_mock_cf_and_kg()
        subj_to_qid, tel = pc17.anchor_counterfact_to_wikidata(
            cf_rows, iter(aliases), iter(triples)
        )
        self.assertEqual(subj_to_qid["france"], "Q142")
        self.assertEqual(subj_to_qid["paris"], "Q90")  # triple-verified over Q8301836!
        self.assertEqual(subj_to_qid["japan"], "Q17")
        self.assertNotIn("mercury", subj_to_qid)       # ambiguous w/ 0 hits rejected!
        self.assertEqual(tel["n_unique_alias"], 2)
        self.assertEqual(tel["n_triple_verified"], 1)
        self.assertEqual(tel["n_ambiguous_rejected"], 1)

        built = pc17.build_zero_text_subgraphs(
            cf_rows=cf_rows,
            subj_to_qid=subj_to_qid,
            triples_iter_factory=lambda: iter(triples),
            max_triples=100,
            min_anchor_degree=2,
            n_lp_eval=2,
            seed=42,
        )
        # Hard Zero-Text assertions
        self.assertTrue(built["stats"]["zero_text_verified"])
        self.assertEqual(built["regime_a_train"].dtype, np.int32)
        self.assertEqual(built["regime_b_train"].dtype, np.int32)
        forbidden = {"subject", "subj_norm", "prompt", "target_true", "alias", "text", "qid"}
        for a in built["anchors"]:
            self.assertFalse(set(a.keys()) & forbidden)
            self.assertIsInstance(a["entity_int_id"], int)

        # Hard Regime B anti-lookup-table assertion: ZERO CF relations remain!
        cf_rel_ints = set(built["stats"]["cf_relation_int_ids"])
        self.assertGreater(len(cf_rel_ints), 0)
        rem_b = set(built["regime_b_train"][:, 1].tolist())
        self.assertEqual(len(rem_b & cf_rel_ints), 0)
        self.assertGreater(len(built["regime_b_train"]), 0)
        self.assertEqual(built["stats"]["regime_b_cf_relations_remaining"], 0)

        # LP eval triples strictly disjoint from train triples
        tr_set = {tuple(x) for x in built["regime_a_train"].tolist()}
        lp_set = {tuple(x) for x in built["regime_a_lp"].tolist()}
        self.assertEqual(len(tr_set & lp_set), 0)

    def test_tar_gz_streaming_readers(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            # Create wikidata5m_alias.tar.gz and wikidata5m_transductive.tar.gz
            with tarfile.open(wd / "wikidata5m_alias.tar.gz", "w:gz") as tf:
                payload = b"Q1\tUniverse\tCosmos\nQ2\tEarth\n"
                info = tarfile.TarInfo(name="wikidata5m_entity.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            with tarfile.open(wd / "wikidata5m_transductive.tar.gz", "w:gz") as tf:
                payload = b"Q2\tP361\tQ1\n"
                info = tarfile.TarInfo(name="wikidata5m_transductive_train.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            al = list(pc17.iter_wikidata_aliases(wd))
            tr = list(pc17.iter_wikidata_triples(wd))
            self.assertEqual(al, [("Q1", ["Universe", "Cosmos"]), ("Q2", ["Earth"])])
            self.assertEqual(tr, [("Q2", "P361", "Q1")])

            # M3 regression: when both transductive splits and all_triplet coexist, zero double-counting!
            (wd / "wikidata5m_transductive_train.txt").write_text("Q2\tP361\tQ1\n", encoding="utf-8")
            (wd / "wikidata5m_all_triplet.txt").write_text("Q2\tP361\tQ1\nQ9\tP361\tQ1\n", encoding="utf-8")
            tr_txt = list(pc17.iter_wikidata_triples(wd))
            self.assertEqual(tr_txt, [("Q2", "P361", "Q1")])

    def test_b3_megahub_hard_caps_entities_and_triples(self):
        # B3 regression: simulate Wikidata mega-hub (Q1) with 400 degree-1 leaves + shared bridges + anchor-anchor edges
        cf_rows = [
            {"id": i, "split": "train" if i < 6 else ("val" if i < 8 else "test"),
             "subject": f"Ent{i}", "subj_norm": f"ent{i}", "relation_id": "P36", "target_true": f"Tgt{i}"}
            for i in range(10)
        ]
        subj_to_qid = {f"ent{i}": f"Q{i + 1}" for i in range(10)}
        triples = []
        # 1) High-value anchor-to-anchor edges (must be 100% preserved!)
        for i in range(9):
            triples.append((f"Q{i + 1}", "P530", f"Q{i + 2}"))
        triples.append(("Q10", "P530", "Q1"))
        # 2) 5 shared bridge neighbors linked to ALL 10 anchors (must beat degree-1 leaves!)
        for b in range(5):
            bq = f"Q900{b}"
            for i in range(10):
                triples.append((f"Q{i + 1}", "P30", bq))
        # 3) 400 mega-hub degree-1 leaves attached to Q1 (would explode uncapped!)
        for leaf in range(400):
            triples.append(("Q1", "P131", f"Q50000{leaf}"))
            triples.append((f"Q60000{leaf}", "P17", "Q1"))

        built = pc17.build_zero_text_subgraphs(
            cf_rows=cf_rows,
            subj_to_qid=subj_to_qid,
            triples_iter_factory=lambda: iter(triples),
            max_triples=90,
            max_neighbors=25,
            max_entities=30,
            max_out_per_anchor=12,
            max_in_per_anchor=6,
            min_anchor_degree=2,
            n_lp_eval=5,
            seed=42,
        )
        st = built["stats"]
        self.assertLessEqual(st["num_entities"], 30)
        self.assertLessEqual(st["regime_a_total_triples"], 90)
        self.assertEqual(st["n_anchor_to_anchor_triples"], 10)
        self.assertEqual(sum(st["n_anchor_entities_by_split"].values()), 10)
        # All kept anchors retain >= min_anchor_degree in full Regime A before LP holdout
        self.assertTrue(all(a["kg_degree_a"] >= 1 for a in built["anchors"]))


class TestSymbolicEmbeddingsAndControls(unittest.TestCase):
    """Tests S_Spec SPPMI-SVD, pure-PyTorch S_RotatE, and Upgrade #2 C_perm_strat."""

    def _make_synthetic_kg(self, n_clusters: int = 4, per_cluster: int = 12):
        # Structured synthetic KG with clear relational regularities (learnable by both S_Spec & RotatE)
        triples = []
        n_ent = n_clusters * per_cluster
        # Relation 0: ring within cluster; Relation 1: cluster hub link; Relation 2: cross-cluster shift
        for c in range(n_clusters):
            base = c * per_cluster
            hub = base
            for i in range(per_cluster):
                u = base + i
                v = base + ((i + 1) % per_cluster)
                v2 = base + ((i + 2) % per_cluster)
                triples.append((u, 0, v))
                triples.append((u, 3, v2))
                if u != hub:
                    triples.append((u, 1, hub))
                    triples.append((hub, 2, u))
            # Shared deterministic relation across cluster pairs
            nxt = ((c + 1) % n_clusters) * per_cluster
            for i in range(per_cluster):
                triples.append((base + i, 4, nxt + i))
        return np.array(triples, dtype=np.int32), n_ent, 5

    def test_s_spec_ppmi_svd_deterministic_and_structured(self):
        tri, n_e, n_r = self._make_synthetic_kg()
        emb1 = pc17.compute_spectral_kge(tri, num_entities=n_e, num_relations=n_r, dim=32, seed=42)
        emb2 = pc17.compute_spectral_kge(tri, num_entities=n_e, num_relations=n_r, dim=32, seed=42)
        self.assertEqual(emb1.shape, (n_e, 32))
        self.assertEqual(emb1.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(emb1)))
        np.testing.assert_allclose(emb1, emb2, atol=1e-12)
        # Compact low-rank spectral basis (dim=6 on 4-cluster graph) cleanly groups same-cluster entities
        emb_low = pc17.compute_spectral_kge(tri, num_entities=n_e, num_relations=n_r, dim=6, seed=42)
        nrm = emb_low / np.maximum(np.linalg.norm(emb_low, axis=1, keepdims=True), 1e-12)
        sim = nrm @ nrm.T
        same_c = np.mean([sim[1, 2], sim[1, 3], sim[2, 3], sim[4, 5]])
        diff_c = np.mean([sim[1, 14], sim[1, 26], sim[2, 38], sim[4, 28]])
        self.assertGreater(same_c, diff_c)

        # M2 regression: large sparse matrix (> 128) uses HMT randomized SVD and matches exact dense SVD
        rng = np.random.default_rng(77)
        U0, _ = np.linalg.qr(rng.standard_normal((180, 12)))
        V0, _ = np.linalg.qr(rng.standard_normal((220, 12)))
        s0 = np.linspace(20.0, 5.0, 12)
        M_dense = (U0 * s0[None, :]) @ V0.T
        M_sp = pc17.sp_sparse.csr_matrix(M_dense)
        _, s_hmt = pc17._randomized_sparse_svd(M_sp, k=12, oversample=16, n_power_iter=4, seed=42)
        np.testing.assert_allclose(s_hmt, s0, rtol=1e-4, atol=1e-4)

    @unittest.skipUnless(pc17.torch is not None, "requires optional torch")
    def test_m1_rotate_default_init_distance_unsaturated(self):
        # M1 regression: default d_complex=256, gamma=9.0 must give E[d_init] ~ gamma (NOT ~0.79!)
        import torch
        torch.manual_seed(42)
        m = pc17.RotatEModel(num_entities=128, num_relations=16, d_complex=256, gamma=9.0)
        h = torch.arange(0, 64, dtype=torch.long)
        r = torch.arange(0, 64, dtype=torch.long) % 16
        t = torch.arange(64, 128, dtype=torch.long)
        with torch.inference_mode():
            d_init = float(m.distance(h, r, t).mean().item())
        self.assertGreater(d_init, 5.0)
        self.assertLess(d_init, 12.5)

    @unittest.skipUnless(pc17.torch is not None, "requires optional torch")
    def test_s_rotate_trains_and_passes_lp_sanity(self):
        tri, n_e, n_r = self._make_synthetic_kg(n_clusters=3, per_cluster=10)
        tr_tri, lp_tri = pc17.split_lp_eval_triples(tri, n_eval=15, seed=7)
        # Untrained random RotatE must fail LP sanity gate
        untrained = pc17.RotatEModel(n_e, n_r, d_complex=32, gamma=6.0)
        lp_rand = pc17.evaluate_link_prediction(untrained, lp_tri, tri, n_neg_eval=25, seed=99, device="cpu")
        self.assertFalse(lp_rand["passed_sanity"])

        emb, info = pc17.train_rotate_kge(
            train_triples=tr_tri,
            eval_triples=lp_tri,
            num_entities=n_e,
            num_relations=n_r,
            d_complex=32,
            epochs=160,
            batch_size=64,
            neg_size=16,
            lr=2e-2,
            gamma=6.0,
            seed=42,
            device="cpu",
            n_neg_eval=25,
        )
        self.assertEqual(emb.shape, (n_e, 64))
        self.assertTrue(np.all(np.isfinite(emb)))
        self.assertLess(info["loss_last"], info["loss_first"])
        self.assertGreaterEqual(info["link_prediction"]["mrr"], 0.25)
        self.assertGreaterEqual(info["link_prediction"]["hits10"], 0.40)
        self.assertTrue(info["link_prediction"]["passed_sanity"])

    def test_c_perm_strat_within_relation_and_destroys_entity_match(self):
        rng = np.random.default_rng(123)
        n_rels = 4
        per_rel_tr, per_rel_te = 32, 24
        n_tr, n_te = n_rels * per_rel_tr, n_rels * per_rel_te
        rels_tr = [f"P{10 + r}" for r in range(n_rels) for _ in range(per_rel_tr)]
        rels_te = [f"P{10 + r}" for r in range(n_rels) for _ in range(per_rel_te)]
        degs_tr = np.array([(i % per_rel_tr) + 2 for i in range(n_tr)], dtype=np.int32)
        degs_te = np.array([(i % per_rel_te) + 2 for i in range(n_te)], dtype=np.int32)

        perm_tr, audit_tr = pc17.stratified_entity_permutation(rels_tr, degrees=degs_tr, seed=42)
        perm_te, audit_te = pc17.stratified_entity_permutation(rels_te, degrees=degs_te, seed=43)
        self.assertEqual(audit_te["within_relation_rate"], 1.0)
        self.assertEqual(audit_te["n_fixed_points"], 0)
        self.assertEqual(audit_te["n_deg_quartile_stratified"], n_te)
        for i in range(n_te):
            self.assertEqual(rels_te[i], rels_te[int(perm_te[i])])
            self.assertNotEqual(i, int(perm_te[i]))

        # Coarse cluster + fine entity structure (strict train/test split!)
        centers = rng.standard_normal((n_rels, 32)) * 5.0
        X_tr = np.vstack([centers[r] + 0.5 * rng.standard_normal((per_rel_tr, 32)) for r in range(n_rels)])
        X_te = np.vstack([centers[r] + 0.5 * rng.standard_normal((per_rel_te, 32)) for r in range(n_rels)])
        Q = pkm._haar_orthogonal(32, seed=99)
        Y_tr = X_tr @ Q.T
        Y_te = X_te @ Q.T

        # True rotated match -> perfect held-out within-relation retrieval
        R_true = pc17.pairwise_orthogonal_procrustes(X_tr, Y_tr)
        wrel_true = pc17.compute_within_relation_csls(X_te @ R_true.T, Y_te, rels_te)
        self.assertAlmostEqual(wrel_true["r1"], 1.0, places=5)
        self.assertAlmostEqual(wrel_true["r5"], 1.0, places=5)

        # Stratified permutation -> held-out within-relation R@1 & R@5 collapse to chance (~1/24, ~5/24)
        R_strat = pc17.pairwise_orthogonal_procrustes(X_tr[perm_tr], Y_tr)
        wrel_strat = pc17.compute_within_relation_csls(X_te[perm_te] @ R_strat.T, Y_te, rels_te)
        self.assertLess(wrel_strat["r1"], 0.15)
        self.assertLess(wrel_strat["r5"], 0.35)


class TestConnectionLaplacianParticipationAndPatching(unittest.TestCase):
    """Tests Upgrade #1 (L_F participation norm) & Upgrade #3 (centered subspace patch)."""

    def test_upgrade1_catches_fake_3clique_and_passes_true_4way_subbundle(self):
        k = 32
        names = ["N1", "N2", "N3", "S"]
        I_k = np.eye(k, dtype=np.float64)

        # Case A: FAKE 3-CLIQUE TRAP — N1, N2, N3 are flat (I_k), while S is completely random O(k)
        R_fake: dict[tuple[str, str], np.ndarray] = {}
        for i, a in enumerate(["N1", "N2", "N3"]):
            for j in range(i + 1, 3):
                b = ["N1", "N2", "N3"][j]
                R_fake[(a, b)] = I_k
                R_fake[(b, a)] = I_k
        for idx, m in enumerate(["N1", "N2", "N3"]):
            Q_rand = pkm._haar_orthogonal(k, seed=700 + idx)
            R_fake[(m, "S")] = Q_rand
            R_fake[("S", m)] = Q_rand.T

        # Case A1: FAKE 3-CLIQUE TRAP (val-weighted L_F where N1-N2-N3 have strong edges w=0.90
        # and random S has weak edges w=0.05): unguarded L_F has ALL k=32 modes at lambda ~ 0.03,
        # while Upgrade #1 participation norm p_S ~ 0.001 < 0.125 catches EVERY SINGLE ONE!
        w_fake = {}
        for a in ["N1", "N2", "N3"]:
            for b in ["N1", "N2", "N3"]:
                if a != b:
                    w_fake[(a, b)] = 0.90
            w_fake[(a, "S")] = 0.05
            w_fake[("S", a)] = 0.05
        lf_fake_w = pc17.connection_laplacian_with_participation(
            names, R_fake, symbolic_node="S", edge_weights=w_fake,
            tau_null_all=0.20, tau_null_participating=0.20,
        )
        # Unguarded r_core_raw gets fooled by ALL 32 neural-only 3-clique modes!
        self.assertEqual(lf_fake_w["r_core_raw"], k)
        # Upgrade #1 participation norm catches 100% of them -> r_core_participating == 0!
        self.assertEqual(lf_fake_w["r_core_participating"], 0)
        self.assertLess(lf_fake_w["summary"]["mean_p_sym_top_k"], 0.05)

        # Case A2: Uniform-weighted L_F on random S vs empirical tau_null_participating
        lf_fake_u = pc17.connection_laplacian_with_participation(
            names, R_fake, symbolic_node="S", edge_weights=None
        )
        tau_null_part_u = lf_fake_u["own_p01_participating"]
        lf_fake_u_gated = pc17.connection_laplacian_with_participation(
            names, R_fake, symbolic_node="S", edge_weights=None,
            tau_null_all=lf_fake_u["own_p01_all"], tau_null_participating=tau_null_part_u,
        )
        self.assertLessEqual(lf_fake_u_gated["r_core_participating"], 1)

        # Case B: TRUE 4-WAY FLAT SUB-BUNDLE (24 dims flat across ALL 4 nodes + 8 noisy dims on S)
        r_true = 24
        Q_s_shared = pkm._haar_orthogonal(r_true, seed=801)
        R_sub: dict[tuple[str, str], np.ndarray] = {}
        for i, a in enumerate(["N1", "N2", "N3"]):
            for j in range(i + 1, 3):
                b = ["N1", "N2", "N3"][j]
                R_sub[(a, b)] = I_k
                R_sub[(b, a)] = I_k
        for idx, m in enumerate(["N1", "N2", "N3"]):
            blk = np.zeros((k, k), dtype=np.float64)
            blk[:r_true, :r_true] = Q_s_shared
            blk[r_true:, r_true:] = pkm._haar_orthogonal(k - r_true, seed=900 + idx)
            R_sub[(m, "S")] = blk
            R_sub[("S", m)] = blk.T

        lf_true = pc17.connection_laplacian_with_participation(
            names, R_sub, symbolic_node="S", tau_null_all=lf_fake_u["own_p01_all"], tau_null_participating=tau_null_part_u
        )
        self.assertEqual(lf_true["r_core_participating"], r_true)
        self.assertAlmostEqual(lf_true["summary"]["mean_p_sym_in_core"], 0.25, places=4)

        # Verify Stiefel frame extraction produces exact orthonormal columns (G.T @ G = I_r)
        frames = pc17.extract_sheaf_stiefel_frames(names, lf_true["evecs"], k, lf_true["part_core_indices"])
        for m in names:
            G = frames[m]
            self.assertEqual(G.shape, (k, r_true))
            np.testing.assert_allclose(G.T @ G, np.eye(r_true), atol=1e-10)

        # Verify holonomy eigenangle frac_below_15_deg isolates the 24/32 = 75% flat sub-bundle!
        hol_true = pc17.holonomy_metrics_extended(R_sub[("N1", "N2")], R_sub[("N2", "S")], R_sub[("S", "N1")])
        self.assertGreaterEqual(hol_true["frac_below_15_deg"], 0.74)

    def test_upgrade3_centered_subspace_patch_zero_mu_double_count(self):
        rng = np.random.default_rng(2026)
        N, d, k = 16, 64, 16
        # Deliberately huge mean ||mu_B|| ~ 1000 so ANY mu double-count or alpha*mu bug explodes!
        mu_b = rng.standard_normal(d) * 125.0
        Q_full = pkm._haar_orthogonal(d, seed=314)
        U_b = Q_full[:, :k]  # orthonormal columns
        h_rec = mu_b[None, :] + rng.standard_normal((N, d)) * 2.0
        sigma_b = 3.5

        # 1) Exact self-identity to < 1e-11 at alpha=1.0
        z_self = ((h_rec - mu_b) @ U_b) / sigma_b
        h_id = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, z_self, alpha=1.0)
        np.testing.assert_allclose(h_id, h_rec, atol=1e-11)

        # 2) Zero alpha*mu_B scaling bug: at z_target_hat == 0, output is invariant to alpha!
        z_zero = np.zeros((N, k), dtype=np.float64)
        h_a08 = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, z_zero, alpha=0.8)
        h_a10 = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, z_zero, alpha=1.0)
        h_a12 = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, z_zero, alpha=1.2)
        np.testing.assert_allclose(h_a08, h_a10, atol=1e-11)
        np.testing.assert_allclose(h_a12, h_a10, atol=1e-11)

        # 3) Exact mean ablation (z_target_hat=None) equals z_zero and removes ONLY c_par
        h_ma = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, None, alpha=1.0)
        np.testing.assert_allclose(h_ma, h_a10, atol=1e-11)
        np.testing.assert_allclose((h_ma - mu_b) @ U_b, np.zeros((N, k)), atol=1e-11)

        # 4) Orthogonal complement is strictly preserved for ANY donor z & ANY alpha!
        U_perp = Q_full[:, k:]
        z_don = rng.standard_normal((N, k))
        for al in (0.8, 1.0, 1.2):
            hp = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_b, sigma_b, z_don, alpha=al)
            np.testing.assert_allclose((hp - mu_b) @ U_perp, (h_rec - mu_b) @ U_perp, atol=1e-11)
            np.testing.assert_allclose((hp - mu_b) @ U_b, al * sigma_b * z_don, atol=1e-11)

        # 5) Rank-r Stiefel Arm 3 sub-bundle patching preserves full (d - r)-dim complement!
        r = 6
        G_b = pkm._haar_orthogonal(k, seed=55)[:, :r]
        U_bus = U_b @ G_b
        z_bus_self = ((h_rec - mu_b) @ U_bus) / sigma_b
        h_bus_id = pc17.apply_centered_subspace_patch(h_rec, mu_b, U_bus, sigma_b, z_bus_self, alpha=1.0)
        np.testing.assert_allclose(h_bus_id, h_rec, atol=1e-11)


class TestDecisionMatrixAndFeasibilityGate(unittest.TestCase):
    """Tests all 4 branches of the Falsification Decision Matrix + geometric halt gate."""

    def _causal_entry(self, a1, a2a, a2b, a3, a4b, a5, p2a=1e-6, p3=1e-6, col=0.01):
        return {
            "arm1_flip": a1,
            "arm2a_flip": a2a,
            "arm2b_affine_flip": a2b,
            "arm2c_regime_b_flip": a2a * 0.8,
            "arm3_flip": a3,
            "arm4b_c_perm_strat_flip": a4b,
            "arm5_mean_ablation_flip": a5,
            "arm2a_collapse": col,
            "arm3_collapse": col,
            "p_arm2a_vs_strat": p2a,
            "p_arm2a_vs_mean": p2a,
            "p_arm3_vs_strat": p3,
            "p_arm3_vs_mean": p3,
        }

    def test_all_four_tiers_and_affine_rescue(self):
        # TIER 1: Strong Cross-Paradigm Core
        g_t1 = {
            "neural_holonomy_eps": 0.25, "s_rotate_holonomy_eps": 0.30, "c_perm_strat_holonomy_eps": 0.96,
            "s_rotate_frac_lt_15": 0.60, "c_perm_strat_frac_lt_15": 0.05,
            "r_core_participating": 48, "s_rotate_full_csls_r5": 0.55,
            "s_rotate_within_rel_r5": 0.38, "s_spec_within_rel_r5": 0.30, "c_perm_strat_within_rel_r5": 0.08,
        }
        c_t1 = {m: self._causal_entry(0.60, 0.36, 0.38, 0.34, 0.02, 0.01) for m in pc17.CORE_NEURAL_MODELS}
        v1 = pc17.evaluate_pc17_decision_matrix(g_t1, c_t1)
        self.assertEqual(v1["tier"], "TIER_1_STRONG_CROSS_PARADIGM_CORE")
        self.assertFalse(v1["affine_rescue_detected"])

        # TIER 2: Flat Sub-Bundle Only (high full holonomy, clean sub-bundle + Arm 3 > Arm 2a by >=5 pp)
        g_t2 = {
            "neural_holonomy_eps": 0.25, "s_rotate_holonomy_eps": 0.72, "c_perm_strat_holonomy_eps": 0.96,
            "s_rotate_frac_lt_15": 0.22, "c_perm_strat_frac_lt_15": 0.05,
            "r_core_participating": 20, "s_rotate_full_csls_r5": 0.30,
            "s_rotate_within_rel_r5": 0.22, "s_spec_within_rel_r5": 0.18, "c_perm_strat_within_rel_r5": 0.08,
        }
        c_t2 = {m: self._causal_entry(0.60, 0.08, 0.10, 0.18, 0.02, 0.01, p2a=0.10, p3=1e-4) for m in pc17.CORE_NEURAL_MODELS}
        v2 = pc17.evaluate_pc17_decision_matrix(g_t2, c_t2)
        self.assertEqual(v2["tier"], "TIER_2_FLAT_SUBBUNDLE_ONLY")

        # TIER 3: Geometric Mirage (with affine_rescue_detected=True!)
        g_t3 = dict(g_t1)
        c_t3 = {m: self._causal_entry(0.60, 0.04, 0.14, 0.05, 0.02, 0.01, p2a=0.35, p3=0.25) for m in pc17.CORE_NEURAL_MODELS}
        v3 = pc17.evaluate_pc17_decision_matrix(g_t3, c_t3)
        self.assertEqual(v3["tier"], "TIER_3_GEOMETRIC_MIRAGE")
        self.assertTrue(v3["affine_rescue_detected"])

        # TIER 4: Falsified (zero geometric signal over C_perm_strat)
        g_t4 = {
            "neural_holonomy_eps": 0.25, "s_rotate_holonomy_eps": 0.95, "c_perm_strat_holonomy_eps": 0.96,
            "s_rotate_frac_lt_15": 0.04, "c_perm_strat_frac_lt_15": 0.05,
            "r_core_participating": 2, "s_rotate_full_csls_r5": 0.06,
            "s_rotate_within_rel_r5": 0.09, "s_spec_within_rel_r5": 0.08, "c_perm_strat_within_rel_r5": 0.08,
        }
        v4 = pc17.evaluate_pc17_decision_matrix(g_t4, None)
        self.assertEqual(v4["tier"], "TIER_4_FALSIFIED")

        # M6 regression: halted by feasibility gate (secondary L_F/holonomy signal, empty causal) -> HALTED, never PENDING!
        fg_halted = {
            "feasibility_pass": False,
            "best_s_rotate_delta_within_rel_r5": 0.02,
            "best_s_spec_delta_within_rel_r5": 0.01,
        }
        g_sec = dict(g_t4, r_core_participating=12)
        v_halt = pc17.evaluate_pc17_decision_matrix(g_sec, {}, feasibility_gate=fg_halted)
        self.assertEqual(v_halt["tier"], "HALTED_GEOMETRIC_FEASIBILITY")

    def test_b4_val_only_selected_k_no_test_peeking(self):
        # B4 regression: val prefers k=32 while test prefers k=256 -> MUST pick 32!
        mock_reg_a = {
            "by_k": {
                "32": {
                    "pairwise_retrieval": {
                        "S_RotatE": {
                            "llama31-8b": {"val_rigid_within_rel": {"r5": 0.42}, "rigid_within_rel": {"r5": 0.10}},
                            "mistral-7b-v03": {"val_rigid_within_rel": {"r5": 0.40}, "rigid_within_rel": {"r5": 0.12}},
                        }
                    }
                },
                "256": {
                    "pairwise_retrieval": {
                        "S_RotatE": {
                            "llama31-8b": {"val_rigid_within_rel": {"r5": 0.15}, "rigid_within_rel": {"r5": 0.99}},
                            "mistral-7b-v03": {"val_rigid_within_rel": {"r5": 0.18}, "rigid_within_rel": {"r5": 0.99}},
                        }
                    }
                },
            }
        }
        self.assertEqual(pc17.select_best_k_on_val(mock_reg_a), 32)

    def test_m5_resume_state_and_unique_entity_perm_maps(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "causal_llama31-8b.json"
            # Missing file -> FRESH
            self.assertEqual(pc17._check_resume_causal_state(p, resume=True)[0], "FRESH")
            # status=OK -> SKIP_OK (before GPU load!)
            pc17.atomic_write_json(p, {"status": "OK", "arms": {}})
            self.assertEqual(pc17._check_resume_causal_state(p, resume=True)[0], "SKIP_OK")
            self.assertEqual(pc17._check_resume_causal_state(p, resume=False)[0], "FRESH")
            # status=RUNNING -> RESUME_RUNNING
            pc17.atomic_write_json(p, {"status": "RUNNING", "locked_alpha": 1.2, "arms": {"arm0_unpatched": {}}})
            mode, st = pc17._check_resume_causal_state(p, resume=True)
            self.assertEqual(mode, "RESUME_RUNNING")
            self.assertEqual(st["locked_alpha"], 1.2)
            # status=HALTED_GEOMETRIC_FEASIBILITY -> FRESH (never crash trying to resume halted!)
            pc17.atomic_write_json(p, {"status": "HALTED_GEOMETRIC_FEASIBILITY"})
            self.assertEqual(pc17._check_resume_causal_state(p, resume=True)[0], "FRESH")

        anchors = [
            {"row_idx": i, "entity_int_id": 100 + (i % 16), "split": "test",
             "relation_id": f"P{10 + (i % 2)}", "kg_degree_a": 2 + (i % 8), "kg_degree_b": 2}
            for i in range(32)
        ]
        m_all, m_strat, audit = pc17._build_unique_entity_perm_maps(anchors, split="test", seed=42)
        self.assertEqual(len(m_all), 16)
        self.assertEqual(len(m_strat), 16)
        self.assertEqual(audit["n_fixed_points"], 0)
        for eid, peid in m_strat.items():
            self.assertNotEqual(eid, peid)

    def test_geometric_feasibility_halt_gate(self):
        fail_geom = {
            "regime_a": {
                "by_k": {
                    "64": {
                        "pairwise_retrieval": {
                            "S_RotatE": {"llama31-8b": {"rigid_within_rel": {"r5": 0.10}}},
                            "S_Spec": {"llama31-8b": {"rigid_within_rel": {"r5": 0.09}}},
                            "C_perm_strat": {"llama31-8b": {"rigid_within_rel": {"r5": 0.08}}},
                        }
                    }
                }
            }
        }
        fg_fail = pc17.evaluate_geometric_feasibility_gate(fail_geom)
        self.assertFalse(fg_fail["feasibility_pass"])
        self.assertEqual(fg_fail["status"], "HALTED_GEOMETRIC_FEASIBILITY")

        pass_geom = json.loads(json.dumps(fail_geom))
        pass_geom["regime_a"]["by_k"]["64"]["pairwise_retrieval"]["S_RotatE"]["llama31-8b"]["rigid_within_rel"]["r5"] = 0.16
        fg_pass = pc17.evaluate_geometric_feasibility_gate(pass_geom)
        self.assertTrue(fg_pass["feasibility_pass"])
        self.assertEqual(fg_pass["status"], "PROCEED_TO_PHASE4")


class TestUpstreamSignatureCompatibility(unittest.TestCase):
    """Baked-in anti-bug audit: verifies exact upstream function signatures before GPU runs."""

    def test_eval_common_signatures_and_return_keys(self):
        sig_tok = list(inspect.signature(eval_common.tokenize_cf_rows).parameters.keys())
        self.assertEqual(sig_tok, ["tokenizer", "rows"])

        sig_eval = list(inspect.signature(eval_common.run_patched_swap_eval).parameters.keys())
        self.assertEqual(
            sig_eval,
            [
                "model", "tokenizer", "rows", "tok_ids_list", "subj_tok_idx_list",
                "pairs", "layer_b", "patch_vectors", "batch_size", "max_new_tokens",
            ],
        )
        src_eval = inspect.getsource(eval_common.run_patched_swap_eval)
        self.assertIn('"recipient_retain_rate"', src_eval)
        self.assertIn("return summary, f_arr, r_arr, c_arr", src_eval)

        sig_der = list(inspect.signature(eval_common.build_deranged_donors_audited).parameters.keys())
        self.assertEqual(sig_der, ["rows", "pairs", "seed"])

        # B1 regression: exact wf24_platos_key_phase1.build_swap_pairs signature & live call
        wf24_path = _REPO_ROOT / "experiments" / "wf24_platos_key_phase1.py"
        tree = ast.parse(wf24_path.read_text(encoding="utf-8"))
        swap_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_swap_pairs"]
        self.assertEqual(len(swap_defs), 1)
        ast_args = [a.arg for a in swap_defs[0].args.args]
        self.assertEqual(ast_args, ["rows", "indices", "max_pairs", "seed"])

        # Live call through pc17._build_matched_swap_pairs (stubbing pyarrow/transformers only if absent on CPU)
        stubs: dict[str, types.ModuleType] = {}
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            pa_mod = types.ModuleType("pyarrow")
            pq_mod = types.ModuleType("pyarrow.parquet")
            pa_mod.parquet = pq_mod  # type: ignore[attr-defined]
            stubs["pyarrow"] = pa_mod
            stubs["pyarrow.parquet"] = pq_mod
        try:
            import transformers  # noqa: F401
        except ImportError:
            tr_mod = types.ModuleType("transformers")
            tr_mod.AutoModelForCausalLM = object  # type: ignore[attr-defined]
            tr_mod.AutoTokenizer = object  # type: ignore[attr-defined]
            stubs["transformers"] = tr_mod
        with mock.patch.dict(sys.modules, stubs):
            import wf24_platos_key_phase1 as wf24
            sig_swap = list(inspect.signature(wf24.build_swap_pairs).parameters.keys())
            self.assertEqual(sig_swap, ["rows", "indices", "max_pairs", "seed"])
            mock_rows = [
                {"relation_id": "P36", "relation_prefix": "The capital of ", "subj_norm": f"c{i}", "target_true": f"t{i}"}
                for i in range(10)
            ]
            pairs = pc17._build_matched_swap_pairs(mock_rows, list(range(10)), n_pairs=6, seed=42)
            self.assertEqual(len(pairs), 6)

        # B2 regression: exact eval_common.pack_bools dict -> pc17.unpack_bools round-trip!
        rng = np.random.default_rng(7)
        for n in (0, 1, 7, 8, 63, 500):
            arr = rng.random(n) > 0.4
            packed = eval_common.pack_bools(arr)
            self.assertIsInstance(packed, dict)
            unpacked = pc17.unpack_bools(packed)
            np.testing.assert_array_equal(unpacked, arr)
            self.assertEqual(len(unpacked), n)

    def test_platos_key_math_and_sheaf_signatures(self):
        self.assertEqual(list(inspect.signature(pkm.fit_procrustes).parameters.keys()), ["x_a", "x_b", "use_gpu"])
        self.assertEqual(list(inspect.signature(pkm.fit_ridge_affine_sweep).parameters.keys()), ["x_a", "x_b", "lambdas", "use_gpu"])
        self.assertEqual(list(inspect.signature(pkm.mcnemar_and_bootstrap).parameters.keys()), ["hits_a", "hits_b", "n_boot", "seed"])
        self.assertEqual(list(inspect.signature(pkm.two_way_cluster_bootstrap_diff).parameters.keys()), ["vals_a", "vals_b", "clusters_1", "clusters_2", "n_boot", "seed"])
        self.assertEqual(list(inspect.signature(pkm.holm_bonferroni).parameters.keys()), ["p_values"])
        self.assertEqual(list(inspect.signature(pkm.filter_norm_outliers_multi).parameters.keys()), ["xs", "max_med_ratio"])

        self.assertEqual(list(inspect.signature(sheaf_diag.fit_pca_coords).parameters.keys()), ["X_tr", "X_te", "k"])
        self.assertEqual(list(inspect.signature(sheaf_diag.pairwise_orthogonal_procrustes).parameters.keys()), ["Za", "Zb"])
        self.assertEqual(list(inspect.signature(sheaf_diag.holonomy_metrics).parameters.keys()), ["R_ab", "R_bc", "R_ca", "Za_te"])
        self.assertEqual(list(inspect.signature(sheaf_diag.build_connection_laplacian).parameters.keys()), ["model_names", "pairwise_R"])
        self.assertEqual(list(inspect.signature(sheaf_diag.haar_holonomy_null).parameters.keys()), ["k", "n_seeds", "seed_base"])


class TestEndToEndMockFinalizeAndPlotting(unittest.TestCase):
    """Runs sheaf core -> mock finalize -> wf24b_causal_table.md -> 4 dark-theme PNGs."""

    def test_mock_sheaf_finalize_and_4_png_visuals(self):
        rng = np.random.default_rng(20261209)
        n_tr, n_va, n_te, d = 120, 48, 48, 48
        # Shared latent ontology across 3 neural models + S_RotatE + S_Spec
        Z_tr_lat = rng.standard_normal((n_tr, 24))
        Z_va_lat = rng.standard_normal((n_va, 24))
        Z_te_lat = rng.standard_normal((n_te, 24))

        def project_node(seed_i: int, noise: float):
            Q = pkm._haar_orthogonal(d, seed=seed_i)[:, :24]
            tr = Z_tr_lat @ Q.T + noise * rng.standard_normal((n_tr, d))
            va = Z_va_lat @ Q.T + noise * rng.standard_normal((n_va, d))
            te = Z_te_lat @ Q.T + noise * rng.standard_normal((n_te, d))
            return tr, va, te

        neural_tr, neural_va, neural_te = {}, {}, {}
        for idx, m in enumerate(pc17.CORE_NEURAL_MODELS):
            neural_tr[m], neural_va[m], neural_te[m] = project_node(100 + idx, 0.12)
        rot_tr, rot_va, rot_te = project_node(201, 0.18)
        spec_tr, spec_va, spec_te = project_node(202, 0.25)
        regb_tr, regb_va, regb_te = project_node(203, 0.35)

        rel_tr = [f"P{10 + (i % 4)}" for i in range(n_tr)]
        rel_va = [f"P{10 + (i % 4)}" for i in range(n_va)]
        rel_te = [f"P{10 + (i % 4)}" for i in range(n_te)]

        sr_a = pc17.run_sheaf_diagnostics_core(
            neural_tr, neural_va, neural_te,
            {"S_RotatE": rot_tr, "S_Spec": spec_tr},
            {"S_RotatE": rot_va, "S_Spec": spec_va},
            {"S_RotatE": rot_te, "S_Spec": spec_te},
            rel_tr, rel_va, rel_te, ks=(16, 32), seed=42,
        )
        sr_b = pc17.run_sheaf_diagnostics_core(
            neural_tr, neural_va, neural_te,
            {"S_RotatE": regb_tr, "S_Spec": spec_tr},
            {"S_RotatE": regb_va, "S_Spec": spec_va},
            {"S_RotatE": regb_te, "S_Spec": spec_te},
            rel_tr, rel_va, rel_te, ks=(16, 32), seed=42,
        )
        agg_a = pc17._aggregate_seed_geometry([sr_a])
        agg_b = pc17._aggregate_seed_geometry([sr_b])
        # B5 regression: affine_best_lam, affine_best_match_spread, and delta survive _aggregate_seed_geometry!
        m0_pw = agg_a["by_k"]["32"]["pairwise_retrieval"]["S_RotatE"][pc17.CORE_NEURAL_MODELS[0]]
        self.assertIn("affine_best_lam", m0_pw)
        self.assertIn("affine_best_lams_per_seed", m0_pw)
        self.assertIn("affine_best_match_spread", m0_pw)
        self.assertIn("affine_minus_rigid_r5_within_rel", m0_pw)
        self.assertIn("val_rigid_within_rel", m0_pw)

        geom_report = {
            "generated_utc": "2026-12-09T09:00:00Z",
            "stage": "sheaf-diag",
            "neural_models": pc17.CORE_NEURAL_MODELS,
            "selected_k": pc17.select_best_k_on_val(agg_a),
            "regime_a": agg_a,
            "regime_b": agg_b,
        }
        geom_report["feasibility_gate"] = pc17.evaluate_geometric_feasibility_gate(geom_report)
        self.assertTrue(geom_report["feasibility_gate"]["feasibility_pass"])

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pc17"
            out_dir.mkdir(parents=True)
            pc17.atomic_write_json(out_dir / "kg_manifest.json", {"subgraph_stats": {"zero_text_verified": True}})
            pc17.atomic_write_json(out_dir / "kge_train_summary.json", {"seeds": [42]})
            pc17.atomic_write_json(out_dir / "pc17_geometry_report.json", geom_report)

            # Build mock causal_<model>.json using REAL eval_common.pack_bools dict format (B2 regression!)
            n_pairs = 60
            def mk_arm(rate: float, col_rate: float = 0.0):
                n_hit = int(round(rate * n_pairs))
                arr = np.array([True] * n_hit + [False] * (n_pairs - n_hit), dtype=bool)
                return {
                    "n": n_pairs,
                    "donor_flip_count": n_hit,
                    "donor_flip_rate": n_hit / n_pairs,
                    "recipient_retain_rate": max(0.0, 1.0 - n_hit / n_pairs - col_rate),
                    "collapse_rate": col_rate,
                    "flip_bits": eval_common.pack_bools(arr),
                    "samples": [
                        {
                            "donor_subject": "Japan",
                            "donor_target": "Tokyo",
                            "recipient_target": "Paris",
                            "generated": "Tokyo" if rate > 0.2 else "Paris",
                            "outcome": "flip" if rate > 0.2 else "retain",
                        }
                        for _ in range(4)
                    ],
                }

            for m in pc17.CORE_NEURAL_MODELS:
                pc17.atomic_write_json(
                    out_dir / f"causal_{m}.json",
                    {
                        "model": m,
                        "status": "OK",
                        "donor_clusters": [f"d{i % 20}" for i in range(n_pairs)],
                        "recipient_clusters": [f"r{i % 20}" for i in range(n_pairs)],
                        "arms": {
                            "arm0_unpatched": mk_arm(0.00),
                            "arm1_neural_ceiling": mk_arm(0.65),
                            "arm2a_s_rotate_rigid": mk_arm(0.40, 0.01),
                            "arm2b_s_rotate_affine": mk_arm(0.42, 0.01),
                            "arm2s_s_spec_rigid": mk_arm(0.32, 0.01),
                            "arm2c_s_rotate_no_cf_rel": mk_arm(0.28, 0.01),
                            "arm3_sheaf_core_bus": mk_arm(0.38, 0.01),
                            "arm4a_c_perm": mk_arm(0.02, 0.02),
                            "arm4b_c_perm_strat": mk_arm(0.02, 0.02),
                            "arm5_mean_ablation": mk_arm(0.00, 0.00),
                        },
                    },
                )

            rep_path = Path(td) / "reports" / "pc17_symbolic_kg_report.json"
            pc17.cmd_finalize(SimpleNamespace(out_dir=str(out_dir), report=str(rep_path)))

            self.assertTrue(rep_path.exists())
            md_path = rep_path.parent / "wf24b_causal_table.md"
            self.assertTrue(md_path.exists())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("TIER_", md_text)
            self.assertIn("Sampled Qualitative Generation Diffs", md_text)

            # Render all 4 dark-theme PNG figures and verify PNG headers & non-empty size
            fig_dir = Path(td) / "figs"
            written = pc17_plot.render_all(rep_path, fig_dir)
            self.assertEqual(len(written), 4)
            expected_names = {
                "fig1_pairwise_retrieval_and_regime_ablation.png",
                "fig2_triangle_holonomy_and_eigenangles.png",
                "fig3_connection_laplacian_participation.png",
                "fig4_causal_patching_arms_and_verdict.png",
            }
            self.assertEqual({p.name for p in written}, expected_names)
            for p in written:
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG header: {p}")
                self.assertGreater(len(raw), 10_000, f"Suspiciously tiny PNG: {p}")

            # Also verify plotting handles halted/empty causal_models cleanly without crashing
            rep_halted = json.loads(rep_path.read_text(encoding="utf-8"))
            rep_halted["causal_models"] = {}
            rep_halted["decision_matrix"]["tier"] = "TIER_4_FALSIFIED"
            halted_path = Path(td) / "reports" / "halted.json"
            halted_path.write_text(json.dumps(rep_halted), encoding="utf-8")
            p4_halted = pc17_plot.plot_fig4_causal_and_verdict(rep_halted, fig_dir)
            self.assertTrue(p4_halted.exists() and p4_halted.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
