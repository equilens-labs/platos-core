#!/usr/bin/env python3
"""Unit tests for platos_core.platos_key_math."""
import numpy as np
from scipy.stats import ortho_group
from platos_core.platos_key_math import (
    _HAS_CUDA,
    _polar_svd_gpu_or_cpu,
    cluster_bootstrap_diff,
    compose_procrustes,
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
    recenter_pca_procrustes_map,
    recenter_procrustes_map,
    two_way_cluster_bootstrap_diff,
)


def test_exact_recovery_same_dim():
    rng = np.random.default_rng(42)
    N, d = 300, 32
    xa = rng.normal(loc=1.5, scale=2.0, size=(N, d))
    R_true = ortho_group.rvs(dim=d, random_state=rng)
    s_true = 2.75
    mu_shift = rng.normal(size=(d,))
    xb = mu_shift + s_true * ((xa - xa.mean(0)) @ R_true.T)

    m = fit_procrustes(xa, xb)
    pred = m.transform(xa)
    assert np.allclose(pred, xb, atol=1e-9)
    assert np.allclose(m.R.T @ m.R, np.eye(d), atol=1e-9)
    assert np.isclose(m.scale_norm, s_true, atol=1e-9)
    assert np.isclose(m.scale_opt, s_true, atol=1e-9)


def test_asymmetric_dims_and_chaining():
    rng = np.random.default_rng(7)
    N, d_a, d_b, d_c = 250, 24, 32, 32
    xa = rng.normal(size=(N, d_a))
    Q_ab = ortho_group.rvs(dim=d_b, random_state=rng)[:, :d_a]  # (32, 24)
    Q_bc = ortho_group.rvs(dim=d_c, random_state=rng)           # (32, 32)
    xb = 0.5 + 1.5 * (xa @ Q_ab.T)
    xc = -0.3 + 0.8 * (xb @ Q_bc.T)

    m_ab = fit_procrustes(xa, xb)
    m_bc = fit_procrustes(xb, xc)
    m_ac_direct = fit_procrustes(xa, xc)
    m_ac_chain = compose_procrustes(m_ab, m_bc)

    assert np.allclose(m_ab.R.T @ m_ab.R, np.eye(d_a), atol=1e-9)
    assert np.allclose(m_ac_chain.transform(xa), xc, atol=1e-8)
    assert np.allclose(m_ac_direct.transform(xa), xc, atol=1e-8)


def test_compression_and_bottleneck_chaining():
    """Cover d_a > d_b compression (e.g. 4096 -> 3584) and A(32) -> M(24) -> B(32) bottleneck."""
    rng = np.random.default_rng(17)
    N, d_wide, d_narrow = 300, 32, 24
    latent = rng.normal(size=(N, d_narrow))
    Q_a = ortho_group.rvs(dim=d_wide, random_state=rng)[:, :d_narrow]
    Q_m = ortho_group.rvs(dim=d_narrow, random_state=rng)
    Q_b = ortho_group.rvs(dim=d_wide, random_state=rng)[:, :d_narrow]
    xa = 0.2 + latent @ Q_a.T
    xm = -0.7 + 1.4 * (latent @ Q_m.T)
    xb = 1.1 + 0.6 * (latent @ Q_b.T)

    m_am = fit_procrustes(xa, xm)
    m_mb = fit_procrustes(xm, xb)
    # Row semi-orthogonality for compression (d_b < d_a)
    assert np.allclose(m_am.R @ m_am.R.T, np.eye(d_narrow), atol=1e-9)
    assert np.allclose(m_mb.R.T @ m_mb.R, np.eye(d_narrow), atol=1e-9)
    m_chain = compose_procrustes(m_am, m_mb)
    assert np.allclose(m_chain.transform(xa), xb, atol=1e-8)

    rmap = random_orthogonal_map(m_am, seed=101)
    assert rmap.R.shape == (d_narrow, d_wide)
    assert np.allclose(rmap.R @ rmap.R.T, np.eye(d_narrow), atol=1e-9)


def test_mismatched_mean_chaining():
    """Verify comp.transform(x) == map_bc.transform(map_ab.transform(x)) when fitted on distinct subsets."""
    rng = np.random.default_rng(29)
    N1, N2, d_a, d_m, d_b = 180, 210, 24, 28, 32
    xa1 = rng.normal(loc=1.0, size=(N1, d_a))
    xm1 = rng.normal(loc=-2.0, size=(N1, d_m))
    xm2 = rng.normal(loc=3.5, size=(N2, d_m))  # shifted intermediate mean
    xb2 = rng.normal(loc=0.5, size=(N2, d_b))

    m_am = fit_procrustes(xa1, xm1)
    m_mb = fit_procrustes(xm2, xb2)
    comp = compose_procrustes(m_am, m_mb)

    x_test = rng.normal(size=(50, d_a))
    assert np.allclose(comp.transform(x_test, use_opt_scale=False), m_mb.transform(m_am.transform(x_test, False), False), atol=1e-11)
    assert np.allclose(comp.transform(x_test, use_opt_scale=True), m_mb.transform(m_am.transform(x_test, True), True), atol=1e-11)


def test_rank_deficient_and_outlier_filter():
    """Verify N < d partial isometry stability and attention-sink outlier filtering."""
    rng = np.random.default_rng(77)
    N, d = 40, 64  # N < d rank-deficient regime
    xa = rng.normal(size=(N, d))
    xb = rng.normal(size=(N, d))
    m = fit_procrustes(xa, xb)
    # Partial isometry satisfies R @ R^T @ R == R
    assert np.allclose(m.R @ m.R.T @ m.R, m.R, atol=1e-8)

    # Synthetic 200x BOS-less attention-sink spikes
    xa_clean = rng.normal(size=(200, 16))
    xb_clean = rng.normal(size=(200, 16))
    xa_dirty = xa_clean.copy()
    xa_dirty[[3, 19, 105]] *= 200.0
    mask = filter_norm_outliers(xa_dirty, xb_clean, max_med_ratio=5.0)
    assert int((~mask).sum()) == 3
    assert not mask[3] and not mask[19] and not mask[105]


def test_pca_truncation_and_mknn_and_random_control():
    rng = np.random.default_rng(123)
    N, d = 200, 32
    # Low-rank signal (rank 8) + tiny noise
    latent = rng.normal(size=(N, 8))
    B_a = ortho_group.rvs(dim=d, random_state=rng)[:, :8]
    B_b = ortho_group.rvs(dim=d, random_state=rng)[:, :8]
    xa = latent @ B_a.T + 0.01 * rng.normal(size=(N, d))
    xb = 2.0 * (latent @ B_b.T) + 0.01 * rng.normal(size=(N, d))

    pca_maps = fit_pca_procrustes(xa, xb, [16, 8, 4])
    assert pca_maps[8].var_explained_a > 0.99
    assert pca_maps[8].var_explained_b > 0.99
    err8 = np.linalg.norm(pca_maps[8].transform(xa) - xb) / np.linalg.norm(xb)
    err4 = np.linalg.norm(pca_maps[4].transform(xa) - xb) / np.linalg.norm(xb)
    assert err8 < 0.05 < err4

    # mKNN should be ~1.0 for clean rotated copies
    mknn = compute_mknn(xa, xb, k=10)
    assert mknn > 0.90

    m = fit_procrustes(xa, xb)
    rmap = random_orthogonal_map(m, seed=99)
    assert np.allclose(rmap.R.T @ rmap.R, np.eye(d), atol=1e-9)


def test_thin_qr_fast_path_cpu():
    """Exercise the N < min(d_a, d_b) // 2 thin-QR fast path on CPU (always runs even without CUDA)."""
    rng = np.random.default_rng(2026)
    N_thin, d_a2, d_b2 = 200, 512, 576
    xa2 = rng.normal(size=(N_thin, d_a2))
    xb2 = rng.normal(size=(N_thin, d_b2))
    R_dense, _ = _polar_svd_gpu_or_cpu((xb2 - xb2.mean(0)).T @ (xa2 - xa2.mean(0)), use_gpu=False)
    m_thin_cpu = fit_procrustes(xa2, xb2, use_gpu=False)
    assert np.allclose(m_thin_cpu.R, R_dense, atol=1e-9)


def test_gpu_cpu_equivalence_high_dim():
    """Exercise the >=512 GPU float64 path when CUDA is available (including N < d and thin-QR)."""
    if not _HAS_CUDA:
        print("SKIPPED: test_gpu_cpu_equivalence_high_dim (CUDA unavailable)")
        return
    rng = np.random.default_rng(2026)
    N, d_a, d_b = 400, 512, 576  # N < d_a < d_b
    xa = rng.normal(size=(N, d_a))
    xb = rng.normal(size=(N, d_b))
    m_cpu = fit_procrustes(xa, xb, use_gpu=False)
    m_gpu = fit_procrustes(xa, xb, use_gpu=True)
    assert np.allclose(m_gpu.R, m_cpu.R, atol=1e-6)
    assert np.allclose(m_gpu.R @ m_gpu.R.T @ m_gpu.R, m_gpu.R, atol=1e-7)

    p_cpu = fit_pca_procrustes(xa, xb, [64, 256], use_gpu=False)
    p_gpu = fit_pca_procrustes(xa, xb, [64, 256], use_gpu=True)
    assert np.allclose(p_gpu[256].transform(xa), p_cpu[256].transform(xa), atol=1e-6)

    # Explicitly exercise the N < min(d_a, d_b) // 2 thin-QR fast path on GPU against dense SVD
    N_thin, d_a2, d_b2 = 200, 512, 576
    xa2 = rng.normal(size=(N_thin, d_a2))
    xb2 = rng.normal(size=(N_thin, d_b2))
    R_dense, _ = _polar_svd_gpu_or_cpu((xb2 - xb2.mean(0)).T @ (xa2 - xa2.mean(0)), use_gpu=False)
    m_thin_gpu = fit_procrustes(xa2, xb2, use_gpu=True)
    assert np.allclose(m_thin_gpu.R, R_dense, atol=1e-9)


def test_generalized_procrustes_and_ridge_and_mcnemar():
    """Test 3-way canonical GPA recovery, ridge affine sweep, and exact McNemar p-value."""
    rng = np.random.default_rng(314)
    N, k_true = 240, 12
    latent = rng.normal(size=(N, k_true))
    Q1 = ortho_group.rvs(dim=32, random_state=rng)[:, :k_true]
    Q2 = ortho_group.rvs(dim=28, random_state=rng)[:, :k_true]
    Q3 = ortho_group.rvs(dim=36, random_state=rng)[:, :k_true]
    x1 = 0.4 + 1.0 * (latent @ Q1.T)
    x2 = -1.2 + 2.5 * (latent @ Q2.T)
    x3 = 0.8 + 0.5 * (latent @ Q3.T)

    core = fit_generalized_procrustes({"m1": x1, "m2": x2, "m3": x3}, k=k_true)
    for src, xs in [("m1", x1), ("m2", x2), ("m3", x3)]:
        for dst, xd in [("m1", x1), ("m2", x2), ("m3", x3)]:
            pred = core.translate(src, dst, xs)
            assert np.allclose(pred, xd, atol=1e-8)

    # Anisotropic stretch where affine beats rigid
    stretch = np.diag(np.linspace(0.3, 3.0, k_true))
    x2_stretched = -0.5 + (latent @ stretch) @ Q2.T
    aff = fit_ridge_affine_sweep(x1, x2_stretched, [1e-6, 1.0, 100.0])
    err_aff = np.linalg.norm(aff[1e-6].transform(x1) - x2_stretched) / np.linalg.norm(x2_stretched)
    assert err_aff < 1e-4

    # Joint multi-space outlier mask
    x1_bad = x1.copy()
    x1_bad[5] *= 150.0
    x3_bad = x3.copy()
    x3_bad[9] *= 150.0
    mask = filter_norm_outliers_multi({"m1": x1_bad, "m2": x2, "m3": x3_bad}, max_med_ratio=5.0)
    assert int((~mask).sum()) == 2 and not mask[5] and not mask[9]

    # Exact McNemar: 20 a_only vs 2 b_only -> strongly significant
    a = np.array([True] * 20 + [False] * 2 + [True] * 30 + [False] * 48)
    b = np.array([False] * 20 + [True] * 2 + [True] * 30 + [False] * 48)
    stats = mcnemar_and_bootstrap(a, b)
    assert stats["a_only"] == 20 and stats["b_only"] == 2
    assert stats["mcnemar_p"] < 1e-3 and stats["ci95_lo"] > 0.08

    # Overflow-safe log-space McNemar for m > 1023 discordant pairs
    a_big = np.array([True] * 600 + [False] * 500 + [True] * 100)
    b_big = np.array([False] * 600 + [True] * 500 + [True] * 100)
    st_big = mcnemar_and_bootstrap(a_big, b_big, n_boot=200)
    assert st_big["a_only"] == 600 and st_big["b_only"] == 500
    assert 0.0 < st_big["mcnemar_p"] < 0.01

    # Continuous paired margin Wilcoxon + bootstrap CI
    va = rng.normal(loc=2.5, scale=0.4, size=120)
    vb = rng.normal(loc=0.1, scale=0.4, size=120)
    pm = paired_margin_stats(va, vb, n_boot=500)
    assert pm["mean_diff"] > 2.0 and pm["ci95_lo"] > 1.8 and pm["wilcoxon_p"] < 1e-10

    # Verify GPA final-G re-alignment matches attach_encoder identically
    attached_m1 = core.attach_encoder("m1_copy", x1)
    assert np.allclose(attached_m1.encode(x1), core.nodes["m1"].encode(x1), atol=1e-7)


def test_span_preserving_haar_recenter_and_cluster_stats():
    """Test N < d span-preserving Haar null, task re-centering, cluster bootstraps, and Holm-Bonferroni."""
    rng = np.random.default_rng(777)
    N, d_a, d_b = 40, 96, 112  # Strictly N < d_a < d_b
    # Ground-truth rank-20 signal inside N < d regime
    latent = rng.normal(size=(N, 20))
    Qa = ortho_group.rvs(dim=d_a, random_state=rng)[:, :20]
    Qb = ortho_group.rvs(dim=d_b, random_state=rng)[:, :20]
    xa = 1.5 + latent @ Qa.T + 0.05 * rng.normal(size=(N, d_a))
    xb = -0.8 + 2.2 * (latent @ Qb.T) + 0.05 * rng.normal(size=(N, d_b))

    pm = fit_procrustes(xa, xb, use_gpu=False)
    sp = random_span_preserving_map(pm, xb, seed=123, use_gpu=False)

    # 1. Exact orthogonality / partial-isometry parity with pm.R
    assert np.allclose(sp.R.T @ sp.R, pm.R.T @ pm.R, atol=1e-9)

    # 2. Exact preservation of total norm, B-span projection norm, and Q_B^perp component
    cb = xb - xb.mean(axis=0)
    _, s_b, vt_b = np.linalg.svd(cb, full_matrices=False)
    r = int(np.sum(s_b > 1e-10 * s_b[0]))
    Q_B = vt_b[:r].T  # (d_b, r)
    x_test = 1.5 + rng.normal(size=(15, 20)) @ Qa.T + 0.2 * rng.normal(size=(15, d_a))
    v_pm = pm.transform(x_test) - pm.mu_b
    v_sp = sp.transform(x_test) - sp.mu_b
    assert np.allclose(np.linalg.norm(v_sp, axis=1), np.linalg.norm(v_pm, axis=1), atol=1e-8)
    assert np.allclose(np.linalg.norm(v_sp @ Q_B, axis=1), np.linalg.norm(v_pm @ Q_B, axis=1), atol=1e-8)
    perp_pm = v_pm - (v_pm @ Q_B) @ Q_B.T
    perp_sp = v_sp - (v_sp @ Q_B) @ Q_B.T
    assert np.allclose(perp_sp, perp_pm, atol=1e-8)
    # Must destroy alignment inside Q_B (not identity)
    cos_align = np.mean([
        np.dot(v_pm[i] @ Q_B, v_sp[i] @ Q_B) / max(np.linalg.norm(v_pm[i] @ Q_B) * np.linalg.norm(v_sp[i] @ Q_B), 1e-12)
        for i in range(len(x_test))
    ])
    assert abs(cos_align) < 0.45

    # 3. PCA span-preserving null preserves exact k-subspace norm
    pm_pca = fit_pca_procrustes(xa, xb, [16], use_gpu=False)[16]
    sp_pca = random_pca_span_map(pm_pca, seed=456)
    vp_true = pm_pca.transform(x_test) - pm_pca.mu_b
    vp_null = sp_pca.transform(x_test) - sp_pca.mu_b
    assert np.allclose(np.linalg.norm(vp_null, axis=1), np.linalg.norm(vp_true, axis=1), atol=1e-8)

    # 4. Task re-centering keeps frozen R and fixes cross-domain mean shift
    R_true = ortho_group.rvs(dim=32, random_state=rng)
    xa_cf = 10.0 + rng.normal(size=(120, 32))
    xb_cf = -8.0 + 1.5 * ((xa_cf - xa_cf.mean(0)) @ R_true.T)
    pm_cf = fit_procrustes(xa_cf, xb_cf, use_gpu=False)
    xa_task = -5.0 + 3.0 * rng.normal(size=(100, 32))
    xb_task = 20.0 + 0.5 * ((xa_task - xa_task.mean(0)) @ R_true.T)
    pm_rc = recenter_procrustes_map(pm_cf, xa_task, xb_task)
    assert np.allclose(pm_rc.R, pm_cf.R, atol=1e-12)
    assert np.allclose(pm_rc.transform(xa_task), xb_task, atol=1e-7)

    pm_cf_p = fit_pca_procrustes(xa_cf, xb_cf, [16], use_gpu=False)[16]
    pm_rc_p = recenter_pca_procrustes_map(pm_cf_p, xa_task, xb_task)
    assert np.allclose(pm_rc_p.R_k, pm_cf_p.R_k, atol=1e-12)
    assert np.allclose(pm_rc_p.mu_b, xb_task.mean(0), atol=1e-12)

    # 5. One-way & two-way cluster bootstraps + Holm-Bonferroni
    # 10 clusters, all positive -> exact sign-flip p = 1/1024 (~0.000977) one-sided, 2/1024 (~0.00195) two-sided
    clusters = np.repeat(np.arange(10), 12)
    va = np.ones(120, dtype=float)
    vb = np.zeros(120, dtype=float)
    cb_st = cluster_bootstrap_diff(va, vb, clusters, n_boot=1000, seed=7)
    assert cb_st["n_clusters"] == 10
    assert abs(cb_st["p_perm_one_sided_gt0"] - (1.0 / 1024.0)) < 1e-12
    assert abs(cb_st["p_perm_two_sided"] - (2.0 / 1024.0)) < 1e-12
    assert cb_st["ci95_lo"] > 0.9

    # Two-way cluster bootstrap
    c1 = np.repeat(np.arange(15), 8)
    c2 = np.tile(np.arange(15), 8)
    tw = two_way_cluster_bootstrap_diff(va, vb, c1, c2, n_boot=500, seed=7)
    assert tw["n_clusters_1"] == 15 and tw["n_clusters_2"] == 15
    assert tw["ci95_lo"] > 0.9 and tw["p_boot_one_sided_gt0"] < 0.01

    # Holm-Bonferroni step-down exactness
    hb = holm_bonferroni({"p1": 0.001, "p2": 0.015, "p3": 0.04, "p4": 0.20})
    assert abs(hb["p1"] - 0.004) < 1e-12
    assert abs(hb["p2"] - 0.045) < 1e-12
    assert abs(hb["p3"] - 0.080) < 1e-12
    assert abs(hb["p4"] - 0.200) < 1e-12


if __name__ == "__main__":
    test_exact_recovery_same_dim()
    test_asymmetric_dims_and_chaining()
    test_compression_and_bottleneck_chaining()
    test_mismatched_mean_chaining()
    test_rank_deficient_and_outlier_filter()
    test_pca_truncation_and_mknn_and_random_control()
    test_generalized_procrustes_and_ridge_and_mcnemar()
    test_span_preserving_haar_recenter_and_cluster_stats()
    test_thin_qr_fast_path_cpu()
    test_gpu_cpu_equivalence_high_dim()
    print("ALL_MATH_TESTS_PASSED")
