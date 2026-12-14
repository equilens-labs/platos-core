#!/usr/bin/env python3
"""Pure-CPU torch-free unit tests for Diagnostic 6 (Discrete Orthogonal Sheaf:
Cycle Holonomy & Connection Laplacian Spectral Synchronization)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import pc_sheaf_holonomy_diagnostic as sd
from platos_core.platos_key_math import _haar_orthogonal


class TestSheafHolonomyDiagnostic(unittest.TestCase):
    def test_flat_bundle_has_zero_holonomy_and_exact_k_zero_eigenvalues(self) -> None:
        rng = np.random.default_rng(42)
        N_tr, N_te, k = 300, 100, 16
        # Ground-truth latent coordinates with distinct variance decay
        s = np.linspace(5.0, 1.0, k)
        Z_true_tr = rng.standard_normal((N_tr, k)) * s
        Z_true_te = rng.standard_normal((N_te, k)) * s
        # 4 models = orthogonal rotations of Z_true in different ambient dims
        models = ["m0", "m1", "m2", "m3"]
        Z_tr_map, Z_te_map = {}, {}
        for i, m in enumerate(models):
            Q = _haar_orthogonal(k, seed=100 + i)
            X_tr = Z_true_tr @ Q.T
            X_te = Z_true_te @ Q.T
            Z_tr_map[m], Z_te_map[m], *_ = sd.fit_pca_coords(X_tr, X_te, k)

        # Triangle holonomy must be identically 0
        R_01 = sd.pairwise_orthogonal_procrustes(Z_tr_map["m0"], Z_tr_map["m1"])
        R_12 = sd.pairwise_orthogonal_procrustes(Z_tr_map["m1"], Z_tr_map["m2"])
        R_20 = sd.pairwise_orthogonal_procrustes(Z_tr_map["m2"], Z_tr_map["m0"])
        hm = sd.holonomy_metrics(R_01, R_12, R_20, Za_te=Z_te_map["m0"])
        self.assertLess(hm["rel_frob_vs_haar"], 1e-10)
        self.assertLess(hm["mean_angle_deg"], 1e-6)
        self.assertAlmostEqual(hm["trace_over_k"], 1.0, places=6)
        self.assertAlmostEqual(hm["test_roundtrip_cos"], 1.0, places=6)

        # Connection Laplacian must have k exact zero eigenvalues and bulk = M/(M-1) = 4/3
        res = sd.spectral_sync_and_spectrum(models, Z_tr_map, Z_te_map, k_sub_list=(4, 8, 16))
        sp = res["spectrum"]
        self.assertLess(sp["lambda_k_core_max"], 1e-10)
        self.assertAlmostEqual(sp["lambda_k_plus_1_bulk_min"], 4.0 / 3.0, places=5)
        self.assertAlmostEqual(res["spectral_sync_vs_gpa"]["spectral_sync_polar"]["mean_pair_test_r2"], 1.0, places=5)
        self.assertAlmostEqual(res["spectral_sync_vs_gpa"]["iterative_gpa"]["mean_pair_test_r2"], 1.0, places=5)

    def test_curved_bundle_produces_exact_nonzero_holonomy_and_spectral_frustration(self) -> None:
        k = 8
        theta = math.radians(30.0)
        # Pure 2D rotation in plane (0, 1) -> exact 30 deg on 2 dims, 0 on 6 dims
        H_true = np.eye(k)
        H_true[0, 0] = H_true[1, 1] = math.cos(theta)
        H_true[0, 1] = -math.sin(theta)
        H_true[1, 0] = math.sin(theta)
        hm = sd.holonomy_metrics(np.eye(k), np.eye(k), H_true)
        self.assertAlmostEqual(hm["mean_angle_deg"], 30.0 * 2.0 / 8.0, places=3)
        self.assertAlmostEqual(hm["max_angle_deg"], 30.0, places=3)
        self.assertGreater(hm["rel_frob_vs_haar"], 0.1)

        # Noisy multi-model bundle: sheaf modes vs random subspace
        rng = np.random.default_rng(7)
        N_tr, N_te, k = 400, 120, 16
        # First 6 dims strongly shared, last 10 dims mostly model-specific noise
        Z_shared_tr = rng.standard_normal((N_tr, 6)) * 2.0
        Z_shared_te = rng.standard_normal((N_te, 6)) * 2.0
        models = ["a", "b", "c", "d"]
        Z_tr_map, Z_te_map = {}, {}
        for i, m in enumerate(models):
            Q = _haar_orthogonal(k, seed=500 + i)
            noise_tr = np.hstack([rng.standard_normal((N_tr, 6)) * 0.15, rng.standard_normal((N_tr, 10)) * 2.5])
            noise_te = np.hstack([rng.standard_normal((N_te, 6)) * 0.15, rng.standard_normal((N_te, 10)) * 2.5])
            X_tr = (np.hstack([Z_shared_tr, np.zeros((N_tr, 10))]) + noise_tr) @ Q.T
            X_te = (np.hstack([Z_shared_te, np.zeros((N_te, 10))]) + noise_te) @ Q.T
            Z_tr_map[m], Z_te_map[m], *_ = sd.fit_pca_coords(X_tr, X_te, k)

        res = sd.spectral_sync_and_spectrum(models, Z_tr_map, Z_te_map, k_sub_list=(6, 16))
        # The 10 model-specific noisy dims have LARGER per-model variance (2.5 > 2.0) than the 6 shared dims!
        # So sheaf lowest-lambda ordering MUST beat per-model PCA variance ordering AND random subspace at k_sub=6!
        cmp6 = res["sheaf_vs_pca_mode_ordering"]["6"]
        self.assertGreater(cmp6["sheaf_lowest_lambda_test_r2"], cmp6["per_model_pca_var_test_r2"] + 0.10)
        self.assertGreater(cmp6["sheaf_lowest_lambda_test_r2"], cmp6["random_core_subspace_test_r2"] + 0.05)

    def test_haar_holonomy_null_matches_theory(self) -> None:
        null = sd.haar_holonomy_null(32, n_seeds=10)
        self.assertAlmostEqual(null["rel_frob_mean"], 1.0, delta=0.08)
        self.assertAlmostEqual(null["mean_angle_deg"], 90.0, delta=6.0)


if __name__ == "__main__":
    unittest.main()
