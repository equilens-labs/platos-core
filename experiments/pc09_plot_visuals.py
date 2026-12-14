#!/usr/bin/env python3
"""
Generate publication-quality dark-theme Phase 9 (PC-09) figures strictly from
the aggregated `pc09_report.json` artifact (ZERO hard-coded verdicts, counts,
sample sizes, or k_85 values).

Four figures:
  fig1_scale_ladder_and_moe.png     — Scale ladder (0.5B->32B + 30B-A3B MoE) & weak-to-strong into 14B/32B
  fig2_uncensored_rank_law.png      — Uncensored k-curves (32..2048) & Width vs. Capacity natural experiment
  fig3_sparse_moe_universality.png  — 128-Expert Sparse MoE bidirectional + frozen Core_256 hub + Affine-Rigid + d=2048 head-to-head
  fig4_depth_profiles_14b_moe_32b.png — Surface mKNN vs. causal val transfer depth grids (+ 1-SE plateaus)

Usage:
  python3 scripts/pc09_plot_visuals.py \
      --report ./reports/pc09_report.json \
      --out-dir docs/figures/phase9
"""
from __future__ import annotations

import argparse
import json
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

COL_FULL = "#2ea043"
COL_K256 = "#58a6ff"
COL_HUB = "#39c5cf"
COL_SELF = "#a371f7"
COL_HAAR = "#d29922"
COL_SHUF = "#f85149"
COL_MOE = "#f778ba"

VERDICT_COL = {
    "PASS": "#2ea043",
    "PARTIAL": "#d29922",
    "BOUNDARY": "#f85149",
    "INSUFFICIENT_DATA": "#6e7681",
}

SHORT = {
    "qwen25-05b": "Qwen2.5-0.5B",
    "qwen25-15b": "Qwen2.5-1.5B",
    "qwen25-3b": "Qwen2.5-3B",
    "qwen25-7b": "Qwen2.5-7B",
    "qwen25-14b": "Qwen2.5-14B",
    "qwen25-32b": "Qwen2.5-32B",
    "qwen3-30b-a3b-base": "Qwen3-30B-A3B\n(128E MoE)",
    "llama31-8b": "Llama-3.1-8B",
    "mistral-7b-v03": "Mistral-7B-v0.3",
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
        "font.size": 9.8,
    })


COMPACT = {
    "qwen25-05b": "Q2.5-0.5B",
    "qwen25-15b": "Q2.5-1.5B",
    "qwen25-3b": "Q2.5-3B",
    "qwen25-7b": "Q2.5-7B",
    "qwen25-14b": "Q2.5-14B",
    "qwen25-32b": "Q2.5-32B",
    "qwen3-30b-a3b-base": "30B-MoE",
    "llama31-8b": "Llama-8B",
    "mistral-7b-v03": "Mistral-7B",
}


def _short_1line(m: str) -> str:
    return SHORT.get(m, m).replace("\n", " ")


def _pair_label(pk: str) -> str:
    d, r = pk.split("->")
    return f"{COMPACT.get(d, d)}\n→ {COMPACT.get(r, r)}"


def _get_cond(rep: dict, pk: str, cond: str | None = None) -> dict | None:
    pres = rep.get("pairs_table", {}).get(pk)
    if not pres or pres.get("status") != "OK":
        return None
    cname = cond or pres.get("primary_condition")
    cr = pres.get("conditions", {}).get(cname) if cname else None
    if cr and cr.get("status") == "OK":
        return cr
    return None


def _parse_grid(grid_dict: dict):
    if not grid_dict:
        return None, [], []
    las, lbs = set(), set()
    for k in grid_dict:
        la, lb = k.split("_")
        las.add(int(la))
        lbs.add(int(lb))
    las = sorted(las)
    lbs = sorted(lbs)
    M = np.full((len(las), len(lbs)), np.nan)
    for i, la in enumerate(las):
        for j, lb in enumerate(lbs):
            v = grid_dict.get(f"{la}_{lb}")
            if v is not None:
                M[i, j] = float(v)
    return M, las, lbs


def _n_pair_range(rep: dict, pks: list[str], cond: str | None = None) -> str:
    ns = []
    for pk in pks:
        cr = _get_cond(rep, pk, cond)
        if cr:
            n = cr.get("methods", {}).get("full_rigid", {}).get("n_pairs")
            if n:
                ns.append(int(n))
    if not ns:
        return "n = ?"
    return f"n = {min(ns)}" if min(ns) == max(ns) else f"n = {min(ns)}–{max(ns)}"


# ---------------------------------------------------------------------------
# Figure 1: Scale Ladder (0.5B -> 32B + MoE) & Weak-to-Strong into 14B/32B
# ---------------------------------------------------------------------------
def plot_fig1_scale_ladder(rep: dict, out_dir: Path) -> None:
    setup_style()
    ladder_donors = ["qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-7b", "qwen25-14b", "qwen25-32b", "qwen3-30b-a3b-base"]
    llama_pks = [f"{d}->llama31-8b" for d in ladder_donors if _get_cond(rep, f"{d}->llama31-8b", "all_train") or _get_cond(rep, f"{d}->llama31-8b")]
    w2s_pks = [
        pk for pk in [
            "qwen25-05b->qwen25-14b", "qwen25-3b->qwen25-14b", "qwen25-7b->qwen25-14b",
            "llama31-8b->qwen25-14b", "qwen3-30b-a3b-base->qwen25-14b",
            "qwen25-05b->qwen25-32b", "qwen25-3b->qwen25-32b", "qwen25-7b->qwen25-32b",
            "llama31-8b->qwen25-32b", "qwen3-30b-a3b-base->qwen25-32b",
        ]
        if _get_cond(rep, pk)
    ]
    if not llama_pks and not w2s_pks:
        print("[fig1] no OK pairs; skipped")
        return

    t9a = rep.get("track_9a", {})
    v9a = t9a.get("transfer_verdict", "UNKNOWN")
    pv9a = t9a.get("pair_verdicts", {})
    n_pass_9a = sum(1 for v in pv9a.values() if v.get("verdict") == "PASS")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.2, 6.6), gridspec_kw={"width_ratios": [1.15, 1.25]})
    fig.suptitle(
        f"Phase 9 (PC-09) Track 9A: Large-Scale Transfer Ladder (0.5B → 32B & 30B-A3B MoE) — "
        f"Primary Gate: {v9a} ({n_pass_9a}/{len(pv9a)} PASS)",
        fontsize=12.4, fontweight="bold", y=0.97,
    )

    if llama_pks:
        x = np.arange(len(llama_pks))
        w = 0.20
        full_v, self_v, hub_v, haar_v, shuf_v = [], [], [], [], []
        for pk in llama_pks:
            cr = _get_cond(rep, pk) or _get_cond(rep, pk, "all_train")
            m = cr["methods"]
            full_v.append(100.0 * m["full_rigid"]["flip_rate"])
            self_v.append(100.0 * m["self_at_lb"]["flip_rate"])
            hub_v.append(100.0 * m.get("core3_hub", {}).get("flip_rate", np.nan))
            haar_v.append(100.0 * (cr["stats"].get("haar_full_flip_mean") or 0.0))
            shuf_v.append(100.0 * m["shuffled_donor"]["flip_rate"])

        ax0.bar(x - 1.5 * w, full_v, width=w, color=COL_FULL, label="Full-Rank Rigid R_facts")
        ax0.bar(x - 0.5 * w, self_v, width=w, color=COL_SELF, label="Self-Swap @ L_B (Ceiling)")
        ax0.bar(x + 0.5 * w, np.nan_to_num(hub_v, nan=0.0), width=w, color=COL_HUB, label="Frozen 3-Way Core_256 Hub")
        ax0.bar(x + 1.5 * w, haar_v, width=w, color=COL_HAAR, label="5-Seed Haar Null")
        ax0.scatter(x + 1.5 * w, shuf_v, marker="x", s=38, color=COL_SHUF, zorder=6, label="Shuffled-Donor")
        for bi, val in enumerate(full_v):
            ax0.text(bi - 1.5 * w, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels([SHORT.get(pk.split("->")[0], pk.split("->")[0]) for pk in llama_pks], fontsize=8.0, fontweight="bold", rotation=16)
        ax0.set_ylabel(f"Test Flip Rate into Llama-3.1-8B (%)  [{_n_pair_range(rep, llama_pks)}]")
        ax0.set_ylim(0, max(72.0, (max(self_v) * 1.25 if self_v else 72.0)))
        ax0.set_title("Unified Donor Ladder → Fixed Anchor Llama-3.1-8B\n(Primary condition; 0.5B → 32B Dense + 128-Expert MoE)")
        ax0.grid(axis="y")
        ax0.legend(loc="upper left", fontsize=7.6, ncol=2)
    else:
        ax0.text(0.5, 0.5, "no Llama ladder pairs", ha="center", va="center", color=MUTED, transform=ax0.transAxes)

    if w2s_pks:
        x = np.arange(len(w2s_pks))
        w = 0.25
        ratios, full_w, haar_w, cols = [], [], [], []
        for pk in w2s_pks:
            cr = _get_cond(rep, pk)
            gr = cr["gate_raw"]
            ratios.append(100.0 * gr["flip_ratio_self"])
            full_w.append(100.0 * gr["flip_rate"])
            haar_w.append(100.0 * (cr["stats"].get("haar_full_flip_mean") or 0.0))
            cols.append(COL_MOE if "30b-a3b" in pk else (COL_K256 if "qwen25-14b" in pk.split("->")[1] else COL_FULL))

        ax1.bar(x - 0.5 * w, full_w, width=w, color=cols, label="Full-Rank Rigid Flip (%)")
        ax1.bar(x + 0.5 * w, haar_w, width=w, color=COL_HAAR, label="5-Seed Haar Null (%)")
        for bi, (fv, rv) in enumerate(zip(full_w, ratios)):
            ax1.text(bi - 0.5 * w, fv + 0.8, f"{fv:.1f}%\n({rv:.0f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels([_pair_label(pk) for pk in w2s_pks], fontsize=7.6, fontweight="bold", rotation=22, ha="right")
        ax1.set_ylabel(f"Test Flip Rate (%) & (% of Self Ceiling)  [{_n_pair_range(rep, w2s_pks)}]")
        ax1.set_ylim(0, max(72.0, (max(full_w) * 1.32 if full_w else 72.0)))
        ax1.set_title("Weak-to-Strong & MoE → Large Dense Recipients (14B & 32B)\n(Blue = →14B, Green = →32B, Pink = 128E MoE donor)")
        ax1.grid(axis="y")
        ax1.legend(loc="upper right", fontsize=8.0)
    else:
        ax1.text(0.5, 0.5, "no 14B/32B recipient pairs", ha="center", va="center", color=MUTED, transform=ax1.transAxes)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig1_scale_ladder_and_moe.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Uncensored k-Curves & Width vs. Capacity Rank-Law Natural Experiment
# ---------------------------------------------------------------------------
def plot_fig2_rank_law(rep: dict, out_dir: Path) -> None:
    setup_style()
    rl = rep.get("track_9a", {}).get("rank_law", {})
    ll_all = rl.get("llama31_8b_all_train", {})
    ll_jnt = rl.get("llama31_8b_joint", {})
    qw_all = rl.get("qwen25_7b_all_train", {})
    qw_jnt = rl.get("qwen25_7b_joint", {})

    cls_main = ll_all.get("classification", {})
    verdict_rl = cls_main.get("verdict", "UNKNOWN")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.0, 6.6))
    fig.suptitle(
        f"Phase 9 (PC-09) Uncensored Core Rank Law (k = 32..2048): "
        f"Pre-Registered Verdict = {verdict_rl} "
        f"(β_d={cls_main.get('beta_width_d')}, R²_d={cls_main.get('r2_width_d')}, "
        f"k85[32B/14B]={cls_main.get('iso_width_32b_over_14b_d5120')})",
        fontsize=11.6, fontweight="bold", y=0.97,
    )

    # Panel A: Uncensored all_train retention curves into Llama-3.1-8B
    donors_a = [
        ("qwen25-05b", "#8b949e", "o-"),
        ("qwen25-15b", "#79c0ff", "s-"),
        ("qwen25-3b", "#3fb950", "^-"),
        ("qwen25-7b", "#d29922", "v-"),
        ("qwen25-14b", "#f0883e", "D-"),
        ("qwen25-32b", "#f85149", "P-"),
        ("qwen3-30b-a3b-base", COL_MOE, "*--"),
    ]
    plotted_a = False
    ks_seen = set()
    for dk, col, fmt in donors_a:
        pk = f"{dk}->llama31-8b"
        cr = _get_cond(rep, pk, "all_train")
        if not cr:
            continue
        full = cr["gate_raw"]["flip_rate"]
        fbk = cr.get("flip_by_k", {})
        if not fbk or full <= 0:
            continue
        xs = sorted(int(k) for k in fbk)
        ys = [100.0 * float(fbk[str(k)]) / full for k in xs]
        ks_seen.update(xs)
        k85_v = cr.get("k85", {}).get("k85_interp")
        k85_st = cr.get("k85", {}).get("k85_status", "")
        k85_lbl = f"k₈₅={k85_v:.0f}" if k85_v is not None else f"k₈₅={k85_st}"
        ax0.plot(xs, ys, fmt, color=col, linewidth=2.1, markersize=6.4,
                 label=f"{_short_1line(dk)} ({k85_lbl})")
        plotted_a = True

    if plotted_a:
        ax0.axhline(85.0, color="#3fb950", linestyle="--", linewidth=1.4, label="85% retention gate (defines k₈₅)")
        ax0.axhline(100.0, color=MUTED, linestyle=":", linewidth=1.0)
        ax0.set_xscale("log", base=2)
        xt = sorted(ks_seen)
        ax0.set_xticks(xt)
        ax0.set_xticklabels([str(k) for k in xt], fontsize=8.0, rotation=25)
        ax0.set_xlabel("PCA Bottleneck Rank k (log₂ scale, uncensored up to 2048)")
        ax0.set_ylabel("Retention of Full-Rank Rigid Transfer (%)")
        ax0.set_ylim(0, 110)
        ax0.set_title("Uncensored all_train Retention Curves → Llama-3.1-8B\n(Resolves PC-05 right-censoring above k=512)")
        ax0.grid(True)
        ax0.legend(loc="lower right", fontsize=7.5)
    else:
        ax0.text(0.5, 0.5, "no uncensored k-curves", ha="center", va="center", color=MUTED, transform=ax0.transAxes)

    # Panel B: k_85 vs d_donor (all_train solid vs joint dashed) + MoE d=2048 star
    series_b = [
        ("all_train → Llama-8B (Primary)", ll_all, "#58a6ff", "o-", 2.5),
        ("all_train → Qwen-7B (Replication)", qw_all, "#f85149", "^-", 2.3),
        ("joint → Llama-8B (Recall-selected)", ll_jnt, "#79c0ff", "o--", 1.7),
        ("joint → Qwen-7B (Recall-selected)", qw_jnt, "#ffa657", "^--", 1.7),
    ]
    plotted_b = False
    y_max = 300.0
    for label, ld, col, fmt, lw in series_b:
        rungs = [r for r in ld.get("rungs", []) if r.get("k85_interp") is not None]
        if not rungs:
            continue
        xs = [int(r["d_donor"]) for r in rungs]
        ys = [float(r["k85_interp"]) for r in rungs]
        y_max = max(y_max, max(ys))
        ax1.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=7.2, label=label)
        for r in rungs:
            if r["donor"] in ("qwen25-14b", "qwen25-32b") and "all_train" in label:
                tag = "14B" if "14b" in r["donor"] else "32B"
                dx = -20 if tag == "14B" else 20
                ax1.annotate(f"{tag}:{r['k85_interp']:.0f}", (r["d_donor"], r["k85_interp"]),
                             textcoords="offset points", xytext=(dx, 8), ha="center",
                             fontsize=7.6, fontweight="bold", color=col)
        plotted_b = True

    # Overlay 128-expert MoE (d=2048, 30.5B total) on the exact same d=2048 column!
    for recip, mk, col in [("llama31-8b", "*", COL_MOE), ("qwen25-7b", "P", "#d2a8ff")]:
        cr = _get_cond(rep, f"qwen3-30b-a3b-base->{recip}", "all_train")
        if cr and cr.get("k85", {}).get("k85_interp") is not None:
            kv = float(cr["k85"]["k85_interp"])
            y_max = max(y_max, kv)
            ax1.scatter([2048], [kv], s=155, marker=mk, color=col, edgecolors="#ffffff", linewidths=0.8, zorder=6,
                        label=f"30B-A3B MoE (d=2048) → {_short_1line(recip)}: k₈₅={kv:.0f}")
            plotted_b = True

    if plotted_b:
        ax1.axhspan(128, 384, color="#2ea043", alpha=0.08, label="Fixed-task-ceiling reference (k ≤ 384)")
        ax1.set_xticks([896, 1536, 2048, 3584, 5120])
        ax1.set_xticklabels(["0.5B\nd=896", "1.5B\nd=1536", "3B / 30B-MoE\nd=2048", "7B\nd=3584", "14B & 32B\nd=5120"],
                            fontsize=8.2, fontweight="bold")
        ax1.set_xlabel("Donor Residual Stream Width d_donor (Iso-Width Contrasts at d=2048 & d=5120)")
        ax1.set_ylabel("Interpolated Core Rank k₈₅ (85% of Full-Rank Transfer)")
        ax1.set_ylim(0, y_max * 1.32)
        ax1.set_title("Width vs. Capacity Natural Experiment\n(d=2048: 3B vs 30B-MoE; d=5120: 14B vs 32B; 14B [d=5120] vs 30B-MoE [d=2048])")
        ax1.grid(True)
        ax1.legend(loc="upper right", fontsize=7.2)
    else:
        ax1.text(0.5, 0.5, "no k_85 ladder data", ha="center", va="center", color=MUTED, transform=ax1.transAxes)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig2_uncensored_rank_law.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 128-Expert Sparse MoE Universality + Frozen Hub + Affine-Rigid
# ---------------------------------------------------------------------------
def plot_fig3_sparse_moe(rep: dict, out_dir: Path) -> None:
    setup_style()
    t9b = rep.get("track_9b_sparse_moe", {})
    pv9b = t9b.get("pair_verdicts", {})
    v9b = t9b.get("verdict", "UNKNOWN")
    n_pass_9b = sum(1 for v in pv9b.values() if v.get("verdict") == "PASS")

    moe_primary = [pk for pk in t9b.get("primary_family", []) if _get_cond(rep, pk)]
    moe_extra = [
        pk for pk in [
            "qwen3-30b-a3b-base->qwen25-14b", "qwen25-14b->qwen3-30b-a3b-base",
            "qwen3-30b-a3b-base->qwen25-32b", "qwen25-3b->qwen3-30b-a3b-base",
        ]
        if _get_cond(rep, pk)
    ]
    moe_all = moe_primary + moe_extra
    if not moe_all:
        print("[fig3] no OK MoE pairs; skipped")
        return

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.2, 6.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        f"Phase 9 (PC-09) Track 9B: 128-Expert Sparse MoE Universality (Qwen3-30B-A3B-Base, d=2048) — "
        f"Primary Gate: {v9b} ({n_pass_9b}/{len(pv9b)} PASS)",
        fontsize=12.2, fontweight="bold", y=0.97,
    )

    x = np.arange(len(moe_all))
    w = 0.16
    full_v, k256_v, hub_v, self_v, haar_v, shuf_v, vds = [], [], [], [], [], [], []
    for pk in moe_all:
        cr = _get_cond(rep, pk)
        m = cr["methods"]
        full_v.append(100.0 * m["full_rigid"]["flip_rate"])
        k256_v.append(100.0 * float(cr["flip_by_k"].get("256", 0.0)))
        hub_v.append(100.0 * m.get("core3_hub", {}).get("flip_rate", 0.0))
        self_v.append(100.0 * m["self_at_lb"]["flip_rate"])
        haar_v.append(100.0 * (cr["stats"].get("haar_full_flip_mean") or 0.0))
        shuf_v.append(100.0 * m["shuffled_donor"]["flip_rate"])
        vds.append(pv9b.get(pk, {}).get("verdict", "DIAG"))

    ax0.bar(x - 2.0 * w, full_v, width=w, color=COL_FULL, label="Full-Rank Rigid")
    ax0.bar(x - 1.0 * w, k256_v, width=w, color=COL_K256, label="Pairwise k=256")
    ax0.bar(x + 0.0 * w, hub_v, width=w, color=COL_HUB, label="Frozen 3-Way Core_256 Hub (Zero Refit)")
    ax0.bar(x + 1.0 * w, self_v, width=w, color=COL_SELF, label="Self-Swap @ L_B")
    ax0.bar(x + 2.0 * w, haar_v, width=w, color=COL_HAAR, label="5-Seed Haar Null")
    ax0.scatter(x + 2.0 * w, shuf_v, marker="x", s=34, color=COL_SHUF, zorder=6, label="Shuffled-Donor")
    for bi, (fv, vd) in enumerate(zip(full_v, vds)):
        ax0.text(bi - 2.0 * w, fv + 0.8, f"{fv:.1f}%", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=VERDICT_COL.get(vd, TEXT))
    if moe_primary and moe_extra:
        ax0.axvline(len(moe_primary) - 0.5, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.65)
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{_pair_label(pk)}\n[{vd}]" for pk, vd in zip(moe_all, vds)], fontsize=7.4, fontweight="bold", rotation=20, ha="right")
    ax0.set_ylabel(f"CounterFact Test Flip Rate (%)  [{_n_pair_range(rep, moe_all)}]")
    ax0.set_ylim(0, max(72.0, (max(self_v) * 1.25 if self_v else 72.0)))
    ax0.set_title("128-Expert MoE ↔ Dense Transformer Bidirectional Transfer\n(Left of dashed line = 6 gated primary pairs; right = diagnostic)")
    ax0.grid(axis="y")
    ax0.legend(loc="upper right", fontsize=7.2, ncol=2)

    # Right panel: Affine - Rigid non-rigid distortion delta (pp) across MoE + Track 9A primary pairs
    aff_pks = list(dict.fromkeys(moe_primary + [pk for pk in rep.get("track_9a", {}).get("primary_family", []) if _get_cond(rep, pk)]))
    deltas, dcols = [], []
    for pk in aff_pks:
        cr = _get_cond(rep, pk)
        deltas.append(float(cr["gate_raw"]["affine_minus_rigid_pp"]))
        dcols.append(COL_MOE if "30b-a3b" in pk else COL_K256)
    bars = ax1.bar(np.arange(len(deltas)), deltas, width=0.62, color=dcols, edgecolor=DARK_BG, linewidth=0.5)
    ax1.axhline(5.0, color=COL_SHUF, linestyle="--", linewidth=1.3, label="Non-rigid distortion threshold: ≥ +5 pp")
    ax1.axhline(0.0, color=MUTED, linewidth=0.8, alpha=0.7)
    for b, val in zip(bars, deltas):
        ax1.text(b.get_x() + b.get_width() / 2, val + (0.25 if val >= 0 else -0.7), f"{val:+.1f}",
                 ha="center", va="bottom" if val >= 0 else "top", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(np.arange(len(deltas)))
    ax1.set_xticklabels([_pair_label(pk) for pk in aff_pks], fontsize=7.2, fontweight="bold", rotation=28, ha="right")
    ax1.set_ylabel("Val-Tuned Ridge Affine − Rigid Flip Delta (pp)")
    lo = min(deltas) if deltas else -2.0
    hi = max(deltas) if deltas else 6.0
    ax1.set_ylim(min(-3.0, lo - 1.5), max(7.5, hi + 2.0))
    ax1.set_title("Non-Rigid Distortion Test (Affine − Rigid)\n(Pink = 128E Sparse MoE; Blue = 14B/32B Large Dense)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig3_sparse_moe_universality.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Depth Profiles (Surface mKNN vs. Causal Val Transfer across 14B / 30B-MoE / 32B)
# ---------------------------------------------------------------------------
def plot_fig4_depth_profiles(rep: dict, out_dir: Path) -> None:
    setup_style()
    candidates = [
        "llama31-8b->qwen25-14b",
        "llama31-8b->qwen3-30b-a3b-base",
        "llama31-8b->qwen25-32b",
    ]
    focus = [pk for pk in candidates if rep.get("pairs_table", {}).get(pk, {}).get("status") == "OK"]
    if not focus:
        # Fallback to outgoing pairs if incoming not present yet
        fallback = ["qwen25-14b->llama31-8b", "qwen3-30b-a3b-base->llama31-8b", "qwen25-32b->llama31-8b"]
        focus = [pk for pk in fallback if rep.get("pairs_table", {}).get(pk, {}).get("status") == "OK"]
    if not focus:
        print("[fig4] no OK depth-profile pairs; skipped")
        return

    fig, axes = plt.subplots(len(focus), 2, figsize=(14.0, 4.9 * len(focus)))
    if len(focus) == 1:
        axes = np.array([axes])
    fig.suptitle(
        "Phase 9 (PC-09) Depth Confound Control: Surface mKNN (k=10) vs. Causal Val Flip Rate (14B / 30B-MoE / 32B)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )

    for row, pk in enumerate(focus):
        pres = rep["pairs_table"][pk]
        mknn, mk_las, mk_lbs = _parse_grid(pres.get("mknn_grid", {}))
        caus, ca_las, ca_lbs = _parse_grid(pres.get("val_grid", {}))
        mk_best = pres.get("mknn_best_sel", {})
        best_la = pres.get("best_layer_donor")
        best_lb = pres.get("best_layer_recip")
        plat = pres.get("plateau_summary", {})

        panels = [
            (mknn, mk_las, mk_lbs, "Surface mKNN (cosine, k=10)", "viridis", 0),
            (caus, ca_las, ca_lbs, "Causal Val Flip Rate (★ argmax, □ 1-SE plateau)", "magma", 1),
        ]
        for M, las, lbs, title, cmap, col in panels:
            ax = axes[row][col]
            if M is None:
                ax.text(0.5, 0.5, "no grid", ha="center", va="center", color=MUTED)
                ax.set_axis_off()
                continue
            im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(lbs)))
            ax.set_xticklabels(lbs, fontsize=8.0)
            ax.set_yticks(range(len(las)))
            ax.set_yticklabels(las, fontsize=8.0)
            ax.set_xlabel(f"Recipient layer ({_short_1line(pk.split('->')[1])})", fontsize=8.8)
            ax.set_ylabel(f"Donor layer ({_short_1line(pk.split('->')[0])})", fontsize=8.8)

            sub = ""
            if col == 0 and mk_best.get("layers"):
                ma, mb = mk_best["layers"]
                sub = f"\npeak mKNN={mk_best.get('value', 0):.3f} @ L{ma}→L{mb}"
                if ma in las and mb in lbs:
                    ax.plot(lbs.index(mb), las.index(ma), marker="D", markersize=10,
                            color="#39c5cf", markeredgecolor="#0d1117", linewidth=0.8)
            elif col == 1 and best_la is not None and best_lb is not None:
                sub = f"\nargmax L{best_la}→L{best_lb} (val={plat.get('best_val_flip', 0):.3f} ± {plat.get('val_se', 0):.3f})"
                if best_la in las and best_lb in lbs:
                    j_b = lbs.index(best_lb)
                    ax.plot(j_b, las.index(best_la), marker="*", markersize=15,
                            color="#ffffff", markeredgecolor="#0d1117", linewidth=0.8)
                    for d_l in plat.get("donor_plateau_1se", []):
                        if d_l in las and d_l != best_la:
                            ax.plot(j_b, las.index(d_l), marker="s", markersize=7.5,
                                    fillstyle="none", color="#ffffff", markeredgewidth=1.2)
            ax.set_title(f"{_short_1line(pk.split('->')[0])} → {_short_1line(pk.split('->')[1])}: {title}{sub}",
                         fontsize=9.2, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig4_depth_profiles_14b_moe_32b.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 9 (PC-09) dynamic dark-theme figure generator")
    ap.add_argument("--report", required=True, help="Path to aggregated pc09_report.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for PNG charts")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads(Path(args.report).read_text())

    plot_fig1_scale_ladder(rep, out_dir)
    plot_fig2_rank_law(rep, out_dir)
    plot_fig3_sparse_moe(rep, out_dir)
    plot_fig4_depth_profiles(rep, out_dir)

    for p in sorted(out_dir.glob("fig*.png")):
        print("WROTE:", p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
