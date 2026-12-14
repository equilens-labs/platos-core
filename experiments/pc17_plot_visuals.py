#!/usr/bin/env python3
"""Generate 4 publication-quality dark-theme Phase 17 (PC-17 / WF-24B) charts from
`pc17_symbolic_kg_report.json`.

Matches scripts/pc16_plot_visuals.py dark-theme aesthetic:
  1. fig1_pairwise_retrieval_and_regime_ablation.png
     Left:  Rank sweep (k in {32, 64, 128, 256}) full-pool & within-relation CSLS R@5
            comparing Neural baseline, S_RotatE (Regime A), S_Spec (Regime A),
            S_RotatE_no_cf_rel (Regime B), C_perm_strat (primary null), and C_perm.
     Right: Regime A vs. Regime B (0% CounterFact relations) & Rigid vs. Ridge Affine
            within-relation CSLS R@5 per warm LLM at selected k*.
  2. fig2_triangle_holonomy_and_eigenangles.png
     Left:  Triangle holonomy eps_hol bar chart (Neural-Only vs S_RotatE vs S_Spec vs
            Regime B vs C_perm_strat vs C_perm vs Haar Null) with 1.35x neural gate line.
     Right: Eigenangle CDF curves (0 deg .. 180 deg) with vertical 15 deg flat sub-bundle gate.
  3. fig3_connection_laplacian_participation.png
     Left:  Connection Laplacian L_F eigenspectrum comparing Neural-Only (3-way),
            Neural+S_RotatE, Neural+S_Spec, Neural+C_perm_strat with tau_null_participating.
     Right: Upgrade #1 Symbolic Participation Norm p_{S,m} = ||v_{m,S}||_2^2 vs lambda_m
            scatter separating true 4-way core modes (p_S >= 0.125, low lambda) from
            fake 3-clique neural-only modes (p_S ~ 0).
  4. fig4_causal_patching_arms_and_verdict.png
     Left:  6-arm blind-test causal flip rates across Llama-3.1-8B, Mistral-7B-v0.3,
            Qwen2.5-7B (Arm 1 Neural Ceiling, Arm 2a S_RotatE Rigid, Arm 2b Affine,
            Arm 2s S_Spec, Arm 2c Regime B, Arm 3 Sheaf Core Bus, Arm 4b C_perm_strat,
            Arm 5 Mean Ablation).
     Right: Affine - Rigid delta (pp) & collapse rates with mapped 4-Tier Verdict badge.

Usage:
  python scripts/pc17_plot_visuals.py \
      --report ./reports/pc17_symbolic_kg_report.json \
      --out-dir docs/figures/phase17
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DARK_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"

COL_NEURAL = "#a371f7"    # purple: neural-only baseline / ceiling
COL_ROTATE = "#2ea043"    # green: S_RotatE (primary symbolic)
COL_AFFINE = "#39c5cf"    # cyan: Ridge Affine paired arm
COL_SPEC = "#58a6ff"      # blue: S_Spec (spectral KGE)
COL_REGB = "#ffa657"      # orange: Regime B (no_cf_rel)
COL_BUS = "#f778ba"       # pink: Arm 3 Sheaf Core Bus
COL_STRAT = "#f85149"     # red: C_perm_strat (primary null)
COL_PERM = "#d29922"      # amber: C_perm / Haar null
COL_MEAN = "#6e7681"      # gray: Mean Ablation / C_iso

VERDICT_COL = {
    "TIER_1_STRONG_CROSS_PARADIGM_CORE": "#2ea043",
    "TIER_2_FLAT_SUBBUNDLE_ONLY": "#58a6ff",
    "TIER_3_GEOMETRIC_MIRAGE": "#d29922",
    "TIER_4_FALSIFIED": "#f85149",
    "HALTED_GEOMETRIC_FEASIBILITY": "#f85149",
    "PENDING_CAUSAL_PHASE4": "#a371f7",
}

CORE_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
SHORT_MODEL = {
    "llama31-8b": "Llama-3.1-8B\n(L7)",
    "mistral-7b-v03": "Mistral-7B\n(L9)",
    "qwen25-7b": "Qwen2.5-7B\n(L12)",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "grid.color": GRID,
        "grid.alpha": 0.45,
        "legend.facecolor": PANEL_BG,
        "legend.edgecolor": GRID,
        "font.size": 9.5,
    })


def _mean_r5_across_models(pw_dict: dict, sym_key: str, metric_key: str) -> tuple[float, float]:
    sub = pw_dict.get(sym_key) or {}
    vals = []
    sds = []
    for m, md in sub.items():
        if metric_key in md and "r5" in md[metric_key]:
            vals.append(100.0 * float(md[metric_key]["r5"]))
            sds.append(100.0 * float(md[metric_key].get("r5_sd", 0.0)))
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.mean(sds))


def plot_fig1_retrieval(rep: dict, out_dir: Path) -> Path:
    setup_style()
    geom = rep.get("geometry_report") or {}
    reg_a = (geom.get("regime_a") or {}).get("by_k") or {}
    reg_b = (geom.get("regime_b") or {}).get("by_k") or {}
    ks = sorted((int(k) for k in reg_a.keys()))
    k_sel = str(geom.get("selected_k", ks[-1] if ks else 256))
    tier = (rep.get("decision_matrix") or {}).get("tier", "UNKNOWN")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.0, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        f"Phase 17 (PC-17 / WF-24B): Zero-Text Symbolic Retrieval & Regime B Ablation  [{tier}]",
        fontsize=12.4, fontweight="bold", y=0.97,
    )

    if ks:
        series_cfg = [
            ("Neural-Neural Baseline", "neural_baseline", reg_a, COL_NEURAL, "o--"),
            ("S_RotatE (Regime A, Full KG)", "S_RotatE", reg_a, COL_ROTATE, "o-"),
            ("S_Spec (Regime A, SPPMI-SVD)", "S_Spec", reg_a, COL_SPEC, "s-"),
            ("S_RotatE (Regime B, 0% CF Rels)", "S_RotatE", reg_b, COL_REGB, "^-."),
            ("C_perm_strat (Primary Null)", "C_perm_strat", reg_a, COL_STRAT, "x:"),
            ("C_perm (Unstratified Null)", "C_perm", reg_a, COL_PERM, "d:"),
        ]
        max_y = 20.0
        for label, sk, reg_src, col, style in series_cfg:
            ys, es, xs_ok = [], [], []
            for k in ks:
                kd = reg_src.get(str(k))
                if not kd:
                    continue
                pw = kd.get("pairwise_retrieval") or {}
                if sk not in pw:
                    continue
                m_val, s_val = _mean_r5_across_models(pw, sk, "rigid_within_rel")
                xs_ok.append(k)
                ys.append(m_val)
                es.append(s_val)
            if xs_ok:
                ya = np.array(ys)
                ea = np.array(es)
                max_y = max(max_y, float(np.max(ya + ea)))
                ax0.plot(xs_ok, ya, style, color=col, linewidth=2.1, markersize=6, label=label)
                if np.any(ea > 0):
                    ax0.fill_between(xs_ok, np.maximum(0.0, ya - ea), ya + ea, color=col, alpha=0.14)
        ax0.set_xscale("log", base=2)
        ax0.set_xticks(ks)
        ax0.set_xticklabels([str(k) for k in ks])
        ax0.set_xlabel("PCA Bottleneck Rank k")
        ax0.set_ylabel("Within-Relation CSLS R@5 (%)")
        ax0.set_ylim(0, min(108.0, max(35.0, max_y * 1.25)))
        ax0.set_title("Within-Relation Type-Stratified CSLS R@5 Across Rank Sweep\n(Eliminates Coarse Entity-Type Cluster Inflation)")
        ax0.grid(True)
        ax0.legend(loc="lower right", fontsize=7.8)
    else:
        ax0.text(0.5, 0.5, "No rank-sweep data", ha="center", va="center", color=MUTED)

    # Right panel: per-model comparison at k_sel (Rigid vs Affine & Regime A vs Regime B vs C_perm_strat)
    kd_a = reg_a.get(k_sel) or {}
    kd_b = reg_b.get(k_sel) or {}
    pw_a = kd_a.get("pairwise_retrieval") or {}
    pw_b = kd_b.get("pairwise_retrieval") or {}
    models = [m for m in CORE_MODELS if m in (pw_a.get("S_RotatE") or {})]
    if models:
        x = np.arange(len(models))
        w = 0.14
        rot_rig = [100.0 * pw_a["S_RotatE"][m]["rigid_within_rel"]["r5"] for m in models]
        rot_aff = [100.0 * pw_a["S_RotatE"][m]["affine_within_rel"]["r5"] for m in models]
        spec_rig = [100.0 * (pw_a.get("S_Spec") or {}).get(m, {}).get("rigid_within_rel", {}).get("r5", 0.0) for m in models]
        regb_rig = [100.0 * (pw_b.get("S_RotatE") or {}).get(m, {}).get("rigid_within_rel", {}).get("r5", 0.0) for m in models]
        strat_rig = [100.0 * (pw_a.get("C_perm_strat") or {}).get(m, {}).get("rigid_within_rel", {}).get("r5", 0.0) for m in models]

        bars_spec = [
            ("S_RotatE Rigid O(k)", rot_rig, COL_ROTATE, -2.0 * w),
            ("S_RotatE Ridge Affine", rot_aff, COL_AFFINE, -1.0 * w),
            ("S_Spec Rigid O(k)", spec_rig, COL_SPEC, 0.0),
            ("Regime B (0% CF Rels)", regb_rig, COL_REGB, 1.0 * w),
            ("C_perm_strat Null", strat_rig, COL_STRAT, 2.0 * w),
        ]
        for lbl, vals, col, off in bars_spec:
            ax1.bar(x + off, vals, width=w, color=col, edgecolor=DARK_BG, linewidth=0.4, label=lbl)
        ax1.set_xticks(x)
        ax1.set_xticklabels([SHORT_MODEL.get(m, m) for m in models], fontweight="bold")
        ax1.set_ylabel("Within-Relation CSLS R@5 (%)")
        all_v = rot_rig + rot_aff + spec_rig + regb_rig + strat_rig
        ax1.set_ylim(0, min(110.0, max(35.0, max(all_v) * 1.28 if all_v else 35.0)))
        ax1.set_title(f"Per-LLM Retrieval at k* = {k_sel}: Rigid vs. Affine & Regime B Ablation")
        ax1.grid(axis="y")
        ax1.legend(loc="upper right", fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "No per-model retrieval data", ha="center", va="center", color=MUTED)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig1_pairwise_retrieval_and_regime_ablation.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_fig2_holonomy(rep: dict, out_dir: Path) -> Path:
    setup_style()
    geom = rep.get("geometry_report") or {}
    reg_a = (geom.get("regime_a") or {}).get("by_k") or {}
    reg_b = (geom.get("regime_b") or {}).get("by_k") or {}
    k_sel = str(geom.get("selected_k", 256))
    kd_a = reg_a.get(k_sel) or {}
    kd_b = reg_b.get(k_sel) or {}
    hol_a = kd_a.get("triangle_holonomy") or {}
    hol_b = kd_b.get("triangle_holonomy") or {}
    haar_val = float((kd_a.get("haar_holonomy_null") or {}).get("rel_frob_mean", 1.0))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.8, 6.2))
    fig.suptitle(
        f"Phase 17 (PC-17 / WF-24B): Discrete Sheaf Triangle Holonomy & Eigenangle Spectrum (k* = {k_sel})",
        fontsize=12.4, fontweight="bold", y=0.97,
    )

    entries = [
        ("Neural-Only\n(N1-N2-N3)", hol_a.get("neural_only"), COL_NEURAL),
        ("S_RotatE\n(Regime A)", hol_a.get("S_RotatE"), COL_ROTATE),
        ("S_Spec\n(Regime A)", hol_a.get("S_Spec"), COL_SPEC),
        ("S_RotatE\n(Regime B)", hol_b.get("S_RotatE"), COL_REGB),
        ("C_perm_strat\n(Primary Null)", hol_a.get("C_perm_strat"), COL_STRAT),
        ("C_perm\n(Unstrat Null)", hol_a.get("C_perm"), COL_PERM),
        ("C_iso\n(Gaussian)", hol_a.get("C_iso"), COL_MEAN),
    ]
    labels, vals, sds, cols = [], [], [], []
    for lbl, hd, col in entries:
        if not hd:
            continue
        labels.append(lbl)
        vals.append(float(hd.get("rel_frob_vs_haar", 0.0)))
        sds.append(float(hd.get("rel_frob_vs_haar_sd", 0.0)))
        cols.append(col)

    if labels:
        x = np.arange(len(labels))
        bars = ax0.bar(x, vals, yerr=sds, capsize=3.5, width=0.62, color=cols, edgecolor=DARK_BG, linewidth=0.5)
        eps_n = float((hol_a.get("neural_only") or {}).get("rel_frob_vs_haar", 0.0))
        if eps_n > 0:
            ax0.axhline(1.35 * eps_n, color=COL_ROTATE, linestyle="--", linewidth=1.3, label=f"Tier 1 Gate (1.35× Neural = {1.35 * eps_n:.2f})")
        ax0.axhline(haar_val, color=MUTED, linestyle=":", linewidth=1.3, label=f"Haar O(k) Null ({haar_val:.2f})")
        for b, v, sd in zip(bars, vals, sds):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + sd + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
        ax0.set_ylabel("Normalized Holonomy ε_hol = ||H − I||_F / √(2k)")
        max_bar_top = max(v + sd for v, sd in zip(vals, sds))
        ax0.set_ylim(0, max(1.22, max_bar_top * 1.22))
        ax0.set_title("Closed 3-Cycle Holonomy (Lower = Flatter Bundle)")
        ax0.grid(axis="y")
        ax0.legend(loc="upper left", fontsize=8.0)

    # Right panel: Eigenangle CDFs
    cdf_specs = [
        ("Neural-Only (N1-N2-N3)", hol_a.get("neural_only"), COL_NEURAL, "--"),
        ("S_RotatE (Regime A)", hol_a.get("S_RotatE"), COL_ROTATE, "-"),
        ("S_Spec (Regime A)", hol_a.get("S_Spec"), COL_SPEC, "-"),
        ("S_RotatE (Regime B)", hol_b.get("S_RotatE"), COL_REGB, "-."),
        ("C_perm_strat (Null)", hol_a.get("C_perm_strat"), COL_STRAT, ":"),
    ]
    plotted_cdf = False
    for lbl, hd, col, ls in cdf_specs:
        if not hd or "angle_cdf_grid_deg" not in hd or "angle_cdf_vals" not in hd:
            continue
        plotted_cdf = True
        f15 = 100.0 * float(hd.get("frac_below_15_deg", 0.0))
        ax1.plot(
            hd["angle_cdf_grid_deg"],
            [100.0 * v for v in hd["angle_cdf_vals"]],
            linestyle=ls, color=col, linewidth=2.1,
            label=f"{lbl} (<15°: {f15:.1f}%)",
        )
    if plotted_cdf:
        ax1.axvline(15.0, color=TEXT, linestyle="--", linewidth=1.2, alpha=0.85, label="Flat Sub-Bundle Cut (15°)")
        ax1.set_xlim(0, 180)
        ax1.set_ylim(0, 105)
        ax1.set_xlabel("Holonomy Principal Rotation Angle |θ_m| (degrees)")
        ax1.set_ylabel("Cumulative Fraction of Modes (%)")
        ax1.set_title("Holonomy Eigenangle CDF (Flat Sub-Bundle Isolates Mass Near 0°)")
        ax1.grid(True)
        ax1.legend(loc="lower right", fontsize=8.0)
    else:
        ax1.text(0.5, 0.5, "No eigenangle CDF data", ha="center", va="center", color=MUTED)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig2_triangle_holonomy_and_eigenangles.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_fig3_laplacian_participation(rep: dict, out_dir: Path) -> Path:
    setup_style()
    geom = rep.get("geometry_report") or {}
    reg_a = (geom.get("regime_a") or {}).get("by_k") or {}
    k_sel = str(geom.get("selected_k", 256))
    kd_a = reg_a.get(k_sel) or {}
    lf = kd_a.get("connection_laplacian") or {}
    tau_part = float((lf.get("tau_null_uniform") or {}).get("tau_participating", 0.5))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.8, 6.2))
    fig.suptitle(
        f"Phase 17 (PC-17 / WF-24B): Connection Laplacian L_F Spectrum & Upgrade #1 Symbolic Participation Norm (k* = {k_sel})",
        fontsize=12.1, fontweight="bold", y=0.97,
    )

    # Left: Eigenspectrum curves
    spec_curves = [
        ("Neural-Only (3-way)", lf.get("neural_only"), COL_NEURAL, "--"),
        ("Neural + S_RotatE", (lf.get("S_RotatE") or {}).get("uniform"), COL_ROTATE, "-"),
        ("Neural + S_Spec", (lf.get("S_Spec") or {}).get("uniform"), COL_SPEC, "-"),
        ("Neural + C_perm_strat (Null)", (lf.get("C_perm_strat") or {}).get("uniform"), COL_STRAT, ":"),
    ]
    plotted_l = False
    for lbl, sd, col, ls in spec_curves:
        if not sd or not sd.get("evals_curve"):
            continue
        plotted_l = True
        ev = sd["evals_curve"]
        xs = np.arange(1, len(ev) + 1)
        rc = sd.get("r_core_participating")
        tag = f" (r_part={rc})" if rc is not None else ""
        ax0.plot(xs, ev, linestyle=ls, color=col, linewidth=2.0, label=f"{lbl}{tag}")

    if plotted_l:
        ax0.axhline(tau_part, color=COL_STRAT, linestyle="--", linewidth=1.2, alpha=0.85, label=f"τ_null,part = {tau_part:.3f}")
        ax0.axvline(int(k_sel), color=MUTED, linestyle=":", linewidth=1.1, label=f"Mode index k* = {k_sel}")
        ax0.set_xlabel("Connection Laplacian Mode Index m")
        ax0.set_ylabel("Eigenvalue λ_m (0 = Exact Global Section)")
        ax0.set_ylim(-0.02, 1.35)
        ax0.set_title("Connection Laplacian L_F Eigenspectrum (Uniform Weights)")
        ax0.grid(True)
        ax0.legend(loc="lower right", fontsize=8.0)
    else:
        ax0.text(0.5, 0.5, "No L_F spectrum data", ha="center", va="center", color=MUTED)

    # Right: Upgrade #1 scatter p_{S,m} vs lambda_m!
    scatter_specs = [
        ("S_RotatE modes", (lf.get("S_RotatE") or {}).get("uniform"), COL_ROTATE, "o", 24, 0.72),
        ("S_Spec modes", (lf.get("S_Spec") or {}).get("uniform"), COL_SPEC, "s", 18, 0.55),
        ("C_perm_strat modes (Null)", (lf.get("C_perm_strat") or {}).get("uniform"), COL_STRAT, "x", 26, 0.72),
    ]
    plotted_r = False
    for lbl, sd, col, mk, sz, alp in scatter_specs:
        if not sd or not sd.get("evals_curve") or not sd.get("p_sym_curve"):
            continue
        plotted_r = True
        ax1.scatter(sd["evals_curve"], sd["p_sym_curve"], c=col, marker=mk, s=sz, alpha=alp, label=lbl)

    if plotted_r:
        y_lo, y_hi = -0.02, 1.05
        ymin_frac = (0.125 - y_lo) / (y_hi - y_lo)
        ax1.axhline(0.125, color=TEXT, linestyle="--", linewidth=1.3, label="Participation Gate p_S ≥ 0.125")
        ax1.axhline(0.25, color=MUTED, linestyle=":", linewidth=1.1, label="Uniform 4-Node Participation (0.25)")
        ax1.axvline(tau_part, color=COL_STRAT, linestyle="--", linewidth=1.2, alpha=0.85, label=f"τ_null,part = {tau_part:.3f}")
        # M7 fix: full [0, 1] y-range so decoupled null modes (p_S ~ 0.75-1.0) are visible and shade aligns pixel-exact with 0.125!
        ax1.axvspan(0.0, tau_part, ymin=ymin_frac, ymax=1.0, color=COL_ROTATE, alpha=0.08)
        ax1.set_xlim(-0.02, 1.25)
        ax1.set_ylim(y_lo, y_hi)
        ax1.set_xlabel("Eigenvalue λ_m")
        ax1.set_ylabel("Symbolic Participation Norm p_{S,m} = ||v_{m,S}||²")
        ax1.set_title("Upgrade #1 Guard: True 4-Way Core (Upper-Left) vs. Fake 3-Clique Modes (p_S ≈ 0)")
        ax1.grid(True)
        ax1.legend(loc="upper right", fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "No participation data", ha="center", va="center", color=MUTED)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig3_connection_laplacian_participation.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_fig4_causal_and_verdict(rep: dict, out_dir: Path) -> Path:
    setup_style()
    dm = rep.get("decision_matrix") or {}
    tier = dm.get("tier", "UNKNOWN")
    tcol = VERDICT_COL.get(tier, TEXT)
    causal = rep.get("causal_models") or {}
    ok_models = [m for m in CORE_MODELS if (causal.get(m) or {}).get("status") == "OK"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.2, 6.5), gridspec_kw={"width_ratios": [1.45, 0.95]})
    fig.suptitle(
        f"Phase 17 (PC-17 / WF-24B): Blind-Test Symbolic-to-Neural Causal Patching  [Verdict: {tier}]",
        fontsize=12.4, fontweight="bold", color=tcol, y=0.97,
    )

    if ok_models:
        arm_specs = [
            ("Arm 1: Neural N2→N1", "arm1_neural_ceiling", COL_NEURAL),
            ("Arm 2a: S_RotatE Rigid", "arm2a_s_rotate_rigid", COL_ROTATE),
            ("Arm 2b: S_RotatE Affine", "arm2b_s_rotate_affine", COL_AFFINE),
            ("Arm 2s: S_Spec Rigid", "arm2s_s_spec_rigid", COL_SPEC),
            ("Arm 2c: Regime B (0% CF)", "arm2c_s_rotate_no_cf_rel", COL_REGB),
            ("Arm 3: L_F Core Bus", "arm3_sheaf_core_bus", COL_BUS),
            ("Arm 4b: C_perm_strat Null", "arm4b_c_perm_strat", COL_STRAT),
            ("Arm 5: Mean Ablation", "arm5_mean_ablation", COL_MEAN),
        ]
        x = np.arange(len(ok_models))
        n_a = len(arm_specs)
        w = 0.84 / n_a
        all_vals = []
        for idx, (lbl, akey, col) in enumerate(arm_specs):
            off = (idx - (n_a - 1) / 2.0) * w
            vals = [100.0 * float((causal[m]["arms"].get(akey) or {}).get("donor_flip_rate", 0.0)) for m in ok_models]
            all_vals.extend(vals)
            ax0.bar(x + off, vals, width=w, color=col, edgecolor=DARK_BG, linewidth=0.4, label=lbl)
        ax0.set_xticks(x)
        ax0.set_xticklabels([SHORT_MODEL.get(m, m) for m in ok_models], fontweight="bold")
        ax0.set_ylabel("Blind-Test Exact Donor Flip Rate (%)")
        ax0.set_ylim(0, min(115.0, max(40.0, max(all_vals) * 1.38 if all_vals else 40.0)))
        ax0.set_title("Centered Subspace-Preserving Causal Patching (All 6 Arms + Paired Affine & Regime B)")
        ax0.grid(axis="y")
        ax0.legend(loc="upper right", fontsize=7.2, ncol=2)

        # Right: Affine - Rigid delta & Collapse rates
        deltas = [
            100.0 * (
                float(causal[m]["arms"]["arm2b_s_rotate_affine"]["donor_flip_rate"])
                - float(causal[m]["arms"]["arm2a_s_rotate_rigid"]["donor_flip_rate"])
            )
            for m in ok_models
        ]
        cols_2a = [100.0 * float(causal[m]["arms"]["arm2a_s_rotate_rigid"]["collapse_rate"]) for m in ok_models]
        cols_3 = [100.0 * float(causal[m]["arms"]["arm3_sheaf_core_bus"]["collapse_rate"]) for m in ok_models]

        xr = np.arange(len(ok_models))
        wr = 0.25
        ax1.bar(xr - wr, deltas, width=wr, color=COL_AFFINE, edgecolor=DARK_BG, label="Affine − Rigid Delta (pp)")
        ax1.bar(xr, cols_2a, width=wr, color=COL_PERM, edgecolor=DARK_BG, label="Arm 2a Collapse (%)")
        ax1.bar(xr + wr, cols_3, width=wr, color=COL_BUS, edgecolor=DARK_BG, label="Arm 3 Collapse (%)")
        ax1.axhline(5.0, color=COL_STRAT, linestyle="--", linewidth=1.2, label="+5 pp Spectral-Stretch / Collapse Gate")
        ax1.axhline(0.0, color=MUTED, linewidth=0.8)
        ax1.set_xticks(xr)
        ax1.set_xticklabels([SHORT_MODEL.get(m, m) for m in ok_models], fontweight="bold")
        ax1.set_ylabel("Percentage Points (%)")
        lo = min(min(deltas), 0.0)
        hi = max(max(deltas), max(cols_2a), max(cols_3), 8.0)
        ax1.set_ylim(lo - 3.0, hi + 5.0)
        ax1.set_title(f"Spectral-Stretch Diagnostic & Coherence Guard\nAffine Rescue: {dm.get('affine_rescue_detected', False)}")
        ax1.grid(axis="y")
        ax1.legend(loc="upper right", fontsize=7.6)
    else:
        msg = textwrap.fill(
            dm.get("reason", "Phase 4 GPU causal patching not executed / halted by geometric feasibility gate."),
            width=48,
        )
        ax0.text(0.5, 0.5, f"Phase 4 Causal Patching Skipped / Halted\n\nVerdict: {tier}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=tcol)
        ax0.set_axis_off()
        ax1.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9.5, color=TEXT)
        ax1.set_axis_off()

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig4_causal_patching_arms_and_verdict.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def render_all(report_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    written: list[Path] = []
    for fn in (
        plot_fig1_retrieval,
        plot_fig2_holonomy,
        plot_fig3_laplacian_participation,
        plot_fig4_causal_and_verdict,
    ):
        p = fn(rep, out_dir)
        written.append(p)
        print(f"[pc17_plot_visuals] wrote {p}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Phase 17 (PC-17 / WF-24B) dark-theme visuals.")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    render_all(args.report, args.out_dir)


if __name__ == "__main__":
    main()
