#!/usr/bin/env python3
"""Reproducible generator for all five appendix figures of the PlatosCore flagship paper.

Every single number is read directly from archived JSON summaries under
`summaries/` (or `--summaries-dir`). Palette, typography
(DejaVu Sans, Type-42 vector fonts), and native 1:1 print width (6.30 in)
match the redesigned main manuscript figures identically.

Generates:
  1. fig2_sinks_and_hub.pdf
  2. fig5_steering_probes.pdf
  3. fig6_twohop_vs_code.pdf
  4. fig7_ensembling.pdf
  5. fig10_ultra_aliens.pdf
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

# ---------------------------------------------------------------------------
# Global Swiss Minimalist Typography & Palette (identical to Main Figures)
# ---------------------------------------------------------------------------
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["mathtext.fontset"] = "dejavusans"
mpl.rcParams["axes.edgecolor"] = "#CBD5E1"
mpl.rcParams["axes.linewidth"] = 0.75

HERE = Path(__file__).resolve().parent
PRINT_WIDTH = 6.30

GRAPHITE = "#18181B"
CHARCOAL = "#27272A"
SLATE = "#52525B"
MUTED = "#71717A"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_BG = "#EFF6FF"
COBALT_BORDER = "#BFDBFE"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
TRACK = "#CBD5E1"
GRID = "#E2E8F0"
ZEBRA = "#F8FAFC"
NEUTRAL_BG = "#F1F5F9"
SPINE = "#94A3B8"


def _default_summaries_dir() -> Path:
    return HERE.parents[1] / "summaries"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required summary JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def clean_ax(ax, grid_axis: str | None = "x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=CHARCOAL, labelsize=8.0, length=3.0, width=0.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def panel_title(ax, letter: str, title: str, pad: float = 10.0, x: float = 0.0):
    prefix = f"{letter}  " if letter else ""
    ax.set_title(
        f"{prefix}{title}",
        loc="left",
        x=x,
        fontsize=9.5,
        fontweight="bold",
        color=GRAPHITE,
        pad=pad,
    )


def add_zebra(ax, ys, height: float = 0.72, xmin: float = -100.0, xmax: float = 200.0):
    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - height / 2, y + height / 2, color=ZEBRA, zorder=0)


def fmt_sci_p(p: float) -> str:
    if p <= 0:
        return "p < 10^{-300}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    return rf"$p = {mant:.1f}\times 10^{{{exp}}}$"


# =============================================================================
# FIGURE 1/5: fig2_sinks_and_hub.pdf  (6.30 x 5.10 in)
# =============================================================================
def build_fig2_sinks_and_hub(summaries: Path, out_dir: Path):
    # --- Panel a data from pc01 ---
    sink_specs = [
        ("Qwen → Llama", "qwen25-7b_to_llama31-8b.json"),
        ("Qwen → Mistral", "qwen25-7b_to_mistral-7b-v03.json"),
        ("Llama → Qwen", "llama31-8b_to_qwen25-7b.json"),
    ]
    sink_rows = []
    for label, fname in sink_specs:
        d = _load_json(summaries / "pc01" / fname)["test_results"]
        unf = d["unfiltered_raw_transfer"]["donor_flip_rate"] * 100.0
        joint = d["full_rank_transfer"]["donor_flip_rate"] * 100.0
        full = d["full_rank_all_train_fit"]["donor_flip_rate"] * 100.0
        delta_disp = round(full, 1) - round(unf, 1)
        sink_rows.append((label, unf, joint, full, delta_disp))

    # --- Panel b data from pc01b_canonical_core.json ---
    hub_data = _load_json(summaries / "pc01b_02" / "pc01b_canonical_core.json")["pairs"]
    hub_specs = [
        ("Mistral → Llama", "mistral-7b-v03_to_llama31-8b"),
        ("Qwen → Llama", "qwen25-7b_to_llama31-8b"),
        ("Llama → Mistral", "llama31-8b_to_mistral-7b-v03"),
        ("Qwen → Mistral", "qwen25-7b_to_mistral-7b-v03"),
        ("Llama → Qwen", "llama31-8b_to_qwen25-7b"),
        ("Mistral → Qwen", "mistral-7b-v03_to_qwen25-7b"),
    ]
    hub_rows = []
    for label, key in hub_specs:
        entry = hub_data[key]
        r = entry["results"]
        self_v = r["self_swap_at_lb"]["donor_flip_rate"] * 100.0
        full_v = r["direct_full_rank_alltrain"]["donor_flip_rate"] * 100.0
        k256_v = r["direct_pairwise_k256"]["donor_flip_rate"] * 100.0
        hub_v = r["canonical_3way_k256_all3"]["donor_flip_rate"] * 100.0
        haar_v = r["haar_random_floor"]["donor_flip_rate"] * 100.0
        ret_v = entry["ratios"]["canon_sym_vs_pairwise_k256"] * 100.0
        hub_rows.append((label, haar_v, full_v, k256_v, hub_v, self_v, ret_v))

    fig = plt.figure(figsize=(PRINT_WIDTH, 5.10), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.88], hspace=0.64)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: Sink-Trap Recovery Dumbbell Arrow Plot ----
    clean_ax(ax1, "x")
    ya = np.arange(len(sink_rows))[::-1]
    add_zebra(ax1, ya, height=0.76)

    # Vertical divider separating plot area from aligned right-hand readout
    ax1.axvline(46.0, color=GRID, lw=0.8, zorder=1)
    ax1.text(53.4, 2.52, "All-train", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=COBALT)
    ax1.text(61.5, 2.52, "Joint", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=CHARCOAL)

    for i, (label, unf, joint, full, delta) in enumerate(sink_rows):
        y = ya[i]
        # Subtle full span track from unf to max(joint, full)
        ax1.plot([unf, max(joint, full)], [y, y], color=TRACK, lw=1.6, zorder=2)
        # Cobalt recovery arrow from unf to full (stopped slightly short of dot center)
        ax1.annotate(
            "",
            xy=(full - 0.85, y),
            xytext=(unf + 0.85, y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.22",
                color=COBALT,
                lw=1.45,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=3,
        )
        # Markers
        ax1.scatter([unf], [y], s=32, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.6, zorder=5)
        ax1.scatter([joint], [y], s=30, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.6, zorder=5)
        ax1.scatter([full], [y], s=38, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.6, zorder=6)

        # Left crimson readout (never clipped because xlim starts at -6.5)
        ax1.text(unf - 1.35, y, f"{unf:.1f}%", ha="right", va="center",
                 fontsize=8.0, color=CRIMSON, fontweight="bold")
        # Delta cleanly centered above arrow (never touches markers)
        mid_x = 0.5 * (unf + full)
        ax1.text(mid_x, y + 0.17, f"+{delta:.1f} pp", ha="center", va="bottom",
                 fontsize=8.0, color=COBALT_DARK, fontweight="bold")
        # Aligned right-hand tabular readout (eliminates row 3 marker collision)
        ax1.text(53.4, y, f"{full:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold")
        ax1.text(61.5, y, f"{joint:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=CHARCOAL)

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in sink_rows], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-6.5, 62.5)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xlabel("Held-out donor flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Qwen2.5-7B sink recovery (train-only filter)", pad=22)

    handles_a = [
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white",
               label="Unfiltered (7 sinks)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=COBALT, mec="white",
               label="Filtered (all-train)"),
        Line2D([0], [0], ls="none", marker="s", ms=5.0, mfc=CHARCOAL, mec="white",
               label="Filtered (joint pool)"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.01, 1.01),
               ncol=3, frameon=False, fontsize=8.0, handletextpad=0.35, columnspacing=1.1)

    # ---- Panel b: Cleveland Bullseye Dot-Plot (6 Transformer pairs) ----
    clean_ax(ax2, "x")
    yb = np.arange(len(hub_rows))[::-1]
    add_zebra(ax2, yb, height=0.76)

    ax2.axvline(57.5, color=GRID, lw=0.8, zorder=1)
    ax2.text(65.0, 5.58, "Hub", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=COBALT)
    ax2.text(76.2, 5.58, "vs. k=256", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=SLATE)

    for i, (label, haar, full, k256, hub, self_v, ret) in enumerate(hub_rows):
        y = yb[i]
        # Clean thin stem from Haar null to Self-swap ceiling
        ax2.plot([haar, max(self_v, full, k256, hub)], [y, y], color=TRACK, lw=1.6, zorder=2)
        # Self-swap ceiling tick
        ax2.scatter([self_v], [y], s=95, marker="|", color=SLATE, linewidths=1.9, zorder=3)
        # Random null diamond
        ax2.scatter([haar], [y], s=26, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.5, zorder=4)
        # Direct full-rank square
        ax2.scatter([full], [y], s=28, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=4.5)
        # Pairwise k=256 open Cobalt ring
        ax2.scatter([k256], [y], s=68, marker="o", facecolors="white",
                    edgecolors=COBALT, linewidths=1.6, zorder=5)
        # Frozen 3-way Core_256 solid Cobalt dot inside the ring
        ax2.scatter([hub], [y], s=26, marker="o", color=COBALT_DARK,
                    edgecolors="white", linewidths=0.4, zorder=6)

        # Right-hand aligned tabular readout
        ax2.text(65.0, y, f"{hub:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold")
        ax2.text(76.2, y, f"{ret:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=SLATE)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in hub_rows], fontsize=8.5, color=GRAPHITE)
    ax2.set_xlim(-3.0, 77.2)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_ylim(-0.6, 5.85)
    ax2.set_xlabel("Held-out donor flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", r"Frozen 3-way $\mathbf{Core}_{256}$ hub (6 Transformer pairs)", pad=32)

    handles_b = [
        Line2D([0], [0], ls="none", marker="o", ms=4.8, mfc=COBALT_DARK, mec="white",
               label=r"Frozen 3-way $\mathrm{Core}_{256}$"),
        Line2D([0], [0], ls="none", marker="o", ms=6.8, mfc="white", mec=COBALT, mew=1.5,
               label=r"Pairwise $k=256$"),
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white",
               label="Direct full-rank"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.8,
               label="Self-swap ceiling"),
        Line2D([0], [0], ls="none", marker="D", ms=4.6, mfc=CRIMSON, mec="white",
               label="Random null"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.015),
               ncol=3, frameon=False, fontsize=7.8, handletextpad=0.3,
               columnspacing=0.95, labelspacing=0.25)

    fig.subplots_adjust(left=0.205, right=0.985, top=0.905, bottom=0.085)
    out = out_dir / "fig2_sinks_and_hub.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 2/5: fig5_steering_probes.pdf  (6.30 x 3.30 in)
# =============================================================================
def build_fig5_steering_probes(summaries: Path, out_dir: Path):
    # --- Panel a data from pc02_b12_norm_matched.json ---
    steer = _load_json(summaries / "pc01b_02" / "pc02_b12_norm_matched.json")["pairs"]
    pair_keys = [
        "mistral-7b-v03_to_llama31-8b",
        "qwen25-7b_to_llama31-8b",
        "qwen25-7b_to_mistral-7b-v03",
        "llama31-8b_to_qwen25-7b",
    ]
    steer_data = {}
    for axis in ("sentiment", "style"):
        full_vals = [steer[p][axis]["methods_norm_matched"]["facts_full_nm"]["ratio_vs_self"] * 100.0 for p in pair_keys]
        k256_vals = [steer[p][axis]["methods_norm_matched"]["facts_k256_nm"]["ratio_vs_self"] * 100.0 for p in pair_keys]
        rand_vals = [steer[p][axis]["haar_5seed_nm"]["mean_ratio_vs_self"] * 100.0 for p in pair_keys]
        steer_data[axis] = (full_vals, k256_vals, rand_vals)

    # --- Panel b data from eval_probes.json (live sign-agnostic audit) ---
    ep = _load_json(summaries / "pc05" / "eval_probes.json")
    cell_order = [
        ("llama31-8b-instruct", "llama32-3b"),          # intra-family
        ("llama32-3b", "llama31-8b-instruct"),          # intra-family
        ("llama32-3b", "qwen25-7b-instruct"),           # cross-family
        ("llama32-3b", "mistral-7b-instruct-v03"),      # cross-family
        ("llama31-8b-instruct", "qwen25-7b-instruct"),  # cross-family
        ("llama31-8b-instruct", "mistral-7b-instruct-v03"),  # cross-family
    ]
    probe_specs = [
        ("Harmful-Topic\n(Wrapper)", "refusal_intent"),
        ("Sentiment\n(Fixed Tmpl.)", "sentiment"),
        ("Writing Style\n(Fixed Tmpl.)", "style"),
    ]
    probe_rows = []
    for label, task in probe_specs:
        statuses = []
        for src, tgt in cell_order:
            ck = f"{task}__{src}__{tgt}"
            c = ep["cells"][ck]["features"]["core256"]
            zs = c["zero_shot"]["point_auroc"]
            h_seeds = c["controls"]["haar5_rotated_probe"]["seed_aurocs"]
            s_seeds = c["controls"]["label_shuffled_source"]["seed_aurocs"]
            h_abs = sum(max(v, 1.0 - v) for v in h_seeds) / len(h_seeds)
            s_abs = sum(max(v, 1.0 - v) for v in s_seeds) / len(s_seeds)
            passed = (zs - h_abs >= 0.15) and (zs - s_abs >= 0.15)
            statuses.append(passed)
        probe_rows.append((label, statuses, sum(statuses)))

    fig = plt.figure(figsize=(PRINT_WIDTH, 3.30), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.52)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: Grouped Strip/Dot Plot (no washed-out vertical bars) ----
    clean_ax(ax1, "y")
    ax1.axhline(0.0, color=SPINE, lw=0.85, zorder=1)
    ax1.axvline(0.5, color=TRACK, ls="--", lw=0.8, zorder=1)

    offsets = [-0.24, 0.0, 0.24]
    colors = [CHARCOAL, COBALT, CRIMSON]
    markers = ["s", "o", "D"]
    jitter = np.array([-0.038, -0.013, 0.013, 0.038])

    for g_idx, axis in enumerate(("sentiment", "style")):
        groups = steer_data[axis]
        for c_idx, vals in enumerate(groups):
            cx = g_idx + offsets[c_idx]
            col = colors[c_idx]
            mk = markers[c_idx]
            arr = np.sort(np.asarray(vals, dtype=float))
            mean_v = float(np.mean(arr))
            vmin, vmax = float(arr.min()), float(arr.max())

            # Min-max whisker
            ax1.plot([cx, cx], [vmin, vmax], color=col, lw=1.35, alpha=0.8, zorder=3)
            # Bold horizontal mean crossbar
            ax1.plot([cx - 0.085, cx + 0.085], [mean_v, mean_v], color=col,
                     lw=2.3, solid_capstyle="round", zorder=4)
            # Individual pair dots
            ax1.scatter(cx + jitter, arr, s=26, marker=mk, color=col,
                        edgecolors="white", linewidths=0.55, zorder=5)

    # Boundary callout pill cleanly above max dot (67.1%)
    ax1.text(
        0.5, 76.0,
        r"Balanced Truth hits boundary ($\cos \approx 0$)",
        ha="center", va="center", fontsize=7.3, color=CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CRIMSON_BG,
                  edgecolor=CRIMSON_BORDER, linewidth=0.8),
        zorder=6,
    )

    ax1.set_xticks([0.0, 1.0])
    ax1.set_xticklabels(["Sentiment", "Writing Style"], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-0.54, 1.54)
    ax1.set_ylim(-12, 85)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Margin swing (% of self-steering)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Factual-only base steering (4 pairs)", pad=22, x=-0.16)

    handles_a = [
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white", label="Full-rank"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white", label="k=256"),
        Line2D([0], [0], ls="none", marker="D", ms=4.6, mfc=CRIMSON, mec="white", label="Random null"),
    ]
    ax1.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.48, 1.01),
               ncol=3, frameon=False, fontsize=7.8, handletextpad=0.25, columnspacing=0.75)

    # ---- Panel b: Horizontal 6-Cell Dot/Square Matrix (exact 0-6 scale) ----
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.set_xticks([])

    yb = np.arange(len(probe_rows))[::-1]
    cell_xs = np.array([0.5, 1.42, 2.65, 3.57, 4.49, 5.41])  # gap between intra (2) & cross (4)
    sq_w, sq_h = 0.70, 0.44

    # Subtle vertical separator between intra-family (cols 0-1) and cross-family (cols 2-5)
    ax2.plot([2.03, 2.03], [-0.42, 2.42], color=TRACK, ls="--", lw=0.8, zorder=1)
    ax2.text(0.96, -0.52, "Intra-\nfamily", ha="center", va="top", fontsize=7.2, color=MUTED)
    ax2.text(4.03, -0.52, "Cross-family\n(3B/8B → Qwen/Mistral)", ha="center", va="top",
             fontsize=7.2, color=MUTED)

    for r_idx, (label, statuses, n_pass) in enumerate(probe_rows):
        y = yb[r_idx]
        if r_idx % 2 == 1:
            ax2.axhspan(y - 0.37, y + 0.37, color=ZEBRA, zorder=0)
        for c_idx, passed in enumerate(statuses):
            cx = cell_xs[c_idx]
            if passed:
                box = FancyBboxPatch(
                    (cx - sq_w / 2, y - sq_h / 2), sq_w, sq_h,
                    boxstyle="round,pad=0.04,rounding_size=0.10",
                    facecolor=COBALT, edgecolor=COBALT_DARK, linewidth=0.9, zorder=3,
                )
                ax2.add_patch(box)
            else:
                box = FancyBboxPatch(
                    (cx - sq_w / 2, y - sq_h / 2), sq_w, sq_h,
                    boxstyle="round,pad=0.04,rounding_size=0.10",
                    facecolor=CRIMSON_BG, edgecolor=CRIMSON, linewidth=1.1, zorder=3,
                )
                ax2.add_patch(box)
                dx, dy = 0.14, 0.085
                ax2.plot([cx - dx, cx + dx], [y - dy, y + dy], color=CRIMSON, lw=1.0, zorder=4)
                ax2.plot([cx - dx, cx + dx], [y + dy, y - dy], color=CRIMSON, lw=1.0, zorder=4)

        count_col = COBALT_DARK if n_pass == 6 else CRIMSON
        ax2.text(6.15, y, f"{n_pass}/6", ha="left", va="center",
                 fontsize=8.5, fontweight="bold", color=count_col)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in probe_rows], fontsize=8.2, color=GRAPHITE)
    ax2.tick_params(axis="y", length=0, pad=4)
    ax2.set_xlim(-0.05, 7.15)
    ax2.set_ylim(-1.15, 2.58)

    panel_title(ax2, "b", "Portable probes: sign-agnostic audit", pad=22, x=-0.42)
    ax2.text(-0.42, 1.03, "All 18/18 pass signed nulls; sign-agnostic audit:",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=7.6, color=SLATE)

    handles_b = [
        Patch(facecolor=COBALT, edgecolor=COBALT_DARK, lw=0.8, label="Pass (sign-agnostic)"),
        Patch(facecolor=CRIMSON_BG, edgecolor=CRIMSON, lw=1.0, label="Confounded"),
    ]
    ax2.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.35, -0.02),
               ncol=2, frameon=False, fontsize=7.6, handlelength=1.1,
               handletextpad=0.35, columnspacing=0.9)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.815, bottom=0.165)
    out = out_dir / "fig5_steering_probes.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3/5: fig6_twohop_vs_code.pdf  (6.30 x 4.55 in)
# =============================================================================
def build_fig6_twohop_vs_code(summaries: Path, out_dir: Path):
    # --- Panel a data from pc03_twohop_v2_report.json ---
    th = _load_json(summaries / "pc03" / "pc03_twohop_v2_report.json")["pairs"]
    pair_specs = [
        ("Mistral → Llama", "mistral-7b-v03_to_llama31-8b"),
        ("Qwen → Llama", "qwen25-7b_to_llama31-8b"),
        ("Llama → Qwen", "llama31-8b_to_qwen25-7b"),
        ("Qwen → Mistral", "qwen25-7b_to_mistral-7b-v03"),
    ]
    th_rows = []
    for label, key in pair_specs:
        rf = th[key]["entity_hop1"]["r_facts_zeroshot"]
        self_v = rf["self_at_flb"] * 100.0
        full_v = rf["recentered_full"]["flip_rate"] * 100.0
        k256_v = rf["recentered_k256"]["flip_rate"] * 100.0
        rand_v = rf["haar5_sp_k256"] * 100.0
        th_rows.append((label, rand_v, k256_v, full_v, self_v))

    # --- Panel b data from pc03_python_state_v2_report.json & pc03_3b1b_rfacts_all4.json ---
    py_v2 = _load_json(summaries / "pc03" / "pc03_python_state_v2_report.json")["pairs"]
    rf_all4 = _load_json(summaries / "pc03" / "pc03_3b1b_rfacts_all4.json")["pairs"]
    pkeys = [k for _, k in pair_specs]

    readout_cv = [py_v2[k]["3b1a"]["r_code_full"] * 100.0 for k in pkeys]
    operand_cv = [py_v2[k]["3b1b"]["r_code_full"] * 100.0 for k in pkeys]
    readout_seen = [py_v2[k]["3b1a"]["secondary_all_digits_seen"]["r_code_full"] * 100.0 for k in pkeys]
    operand_seen = [py_v2[k]["3b1b"]["secondary_all_digits_seen"]["r_code_full"] * 100.0 for k in pkeys]
    posthoc_rf = [rf_all4[k]["rc_full"] * 100.0 for k in pkeys]

    range_rows = [
        ("3B-1a' (unseen CV)", readout_cv, CRIMSON, "D", "right"),
        ("3B-1b' (unseen CV)", operand_cv, CRIMSON, "D", "right"),
        ("3B-1a' (all-seen)", readout_seen, CHARCOAL, "o", "left"),
        ("3B-1b' (all-seen)", operand_seen, CHARCOAL, "o", "left"),
        (r"Post-hoc $R_{\mathrm{facts}}$ (1–9)", posthoc_rf, COBALT, "o", "left"),
    ]

    fig = plt.figure(figsize=(PRINT_WIDTH, 4.55), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.68)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: Cleveland Dot-Plot (4 pairs, NO bullet bars) ----
    clean_ax(ax1, "x")
    ya = np.arange(len(th_rows))[::-1]
    add_zebra(ax1, ya, height=0.76)

    ax1.axvline(102.5, color=GRID, lw=0.8, zorder=1)
    ax1.text(115.5, 3.55, "Full", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=CHARCOAL)
    ax1.text(129.5, 3.55, "k=256", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=COBALT)

    for i, (label, rand_v, k256_v, full_v, self_v) in enumerate(th_rows):
        y = ya[i]
        ax1.plot([rand_v, self_v], [y, y], color=TRACK, lw=1.6, zorder=2)
        ax1.scatter([self_v], [y], s=95, marker="|", color=SLATE, linewidths=1.9, zorder=3)
        ax1.scatter([rand_v], [y], s=26, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.5, zorder=4)
        ax1.scatter([full_v], [y], s=32, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=5)
        ax1.scatter([k256_v], [y], s=32, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.55, zorder=6)

        ax1.text(115.5, y, f"{full_v:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=CHARCOAL, fontweight="bold")
        ax1.text(129.5, y, f"{k256_v:.1f}%", ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold")

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in th_rows], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-4.0, 131.5)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.55, 3.82)
    ax1.set_xlabel("2-hop completion flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Cross-relation 2-hop completions (20-country & n=1–6 caveats)", pad=22, x=-0.27)

    handles_a = [
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white", label="Re-centred full"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white", label="k=256"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.8, label="Self-swap ceiling"),
        Line2D([0], [0], ls="none", marker="D", ms=4.6, mfc=CRIMSON, mec="white", label="Random (k=256)"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.01, 1.01),
               ncol=4, frameon=False, fontsize=7.8, handletextpad=0.3, columnspacing=0.95)

    # ---- Panel b: Polished Range Plot ----
    clean_ax(ax2, "x")
    yb = np.arange(len(range_rows))[::-1]

    # Shaded regime zones
    ax2.axvspan(-2.5, 25.0, color=CRIMSON_BG, alpha=0.85, zorder=0)
    ax2.axvspan(87.0, 103.5, color=NEUTRAL_BG, alpha=0.9, zorder=0)
    ax2.text(11.25, 4.55, "Unseen-digit CV: fails", ha="center", va="bottom",
             fontsize=7.6, fontweight="bold", color=CRIMSON)
    ax2.text(103.0, 4.55, "All-seen / post-hoc", ha="right", va="bottom",
             fontsize=7.6, fontweight="bold", color=SLATE)

    # Divider between unseen CV (top 2) and all-seen / post-hoc (bottom 3)
    ax2.axhline(2.5, color=TRACK, ls="--", lw=0.85, zorder=1)

    for i, (label, vals, col, mk, side) in enumerate(range_rows):
        y = yb[i]
        lo, hi = min(vals), max(vals)
        if hi - lo > 0.15:
            ax2.plot([lo, hi], [y, y], color=col, lw=3.0, alpha=0.40,
                     solid_capstyle="round", zorder=2)
        ax2.scatter(vals, [y] * len(vals), s=28, marker=mk, color=col,
                    edgecolors="white", linewidths=0.55, zorder=4)
        if hi - lo < 0.15:
            txt = f"{hi:.0f}%"
        else:
            txt = f"{lo:.1f}–{hi:.1f}%"
        if side == "right":
            ax2.text(hi + 2.4, y, txt, ha="left", va="center",
                     fontsize=8.1, color=col, fontweight="bold")
        else:
            ax2.text(lo - 2.4, y, txt, ha="right", va="center",
                     fontsize=8.1, color=col, fontweight="bold")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in range_rows], fontsize=8.3, color=GRAPHITE)
    ax2.set_xlim(-4.0, 105.0)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.6, 4.98)
    ax2.set_xlabel("Exact output flip (%) — min–max across 4 cross-family pairs",
                   fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "Procedural Python execution (5-fold unseen-digit CV vs. all-seen)", pad=22, x=-0.27)

    handles_b = [
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", label="Unseen CV"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white", label="All-seen"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white",
               label=r"Post-hoc $R_{\mathrm{facts}}$ (digits 1–9)"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.01),
               ncol=3, frameon=False, fontsize=7.8, handletextpad=0.3, columnspacing=1.0)

    fig.subplots_adjust(left=0.235, right=0.985, top=0.90, bottom=0.095)
    out = out_dir / "fig6_twohop_vs_code.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 4/5: fig7_ensembling.pdf  (6.30 x 3.55 in)
# =============================================================================
def build_fig7_ensembling(summaries: Path, out_dir: Path):
    d = _load_json(summaries / "pc04" / "pc04_latent_ensembling_report.json")
    seq_prob = d["output_ensembling_3way"]["seq_prob"]["test_acc"] * 100.0
    seq_logp = d["output_ensembling_3way"]["seq_logprob"]["test_acc"] * 100.0

    hosts = d["hosts"]
    llama_s = hosts["llama31-8b"]["standalone_test_acc"] * 100.0
    llama_3w = hosts["llama31-8b"]["track4a_3way_primary"]["test_acc"] * 100.0
    llama_pw = hosts["llama31-8b"]["pairwise"]["qwen25-7b_to_llama31-8b"]["test_core256_acc"] * 100.0

    mistral_s = hosts["mistral-7b-v03"]["standalone_test_acc"] * 100.0
    mistral_3w = hosts["mistral-7b-v03"]["track4a_3way_primary"]["test_acc"] * 100.0

    qwen_s = hosts["qwen25-7b"]["standalone_test_acc"] * 100.0
    qwen_3w = hosts["qwen25-7b"]["track4a_3way_primary"]["test_acc"] * 100.0

    best_single = llama_s

    fig, ax = plt.subplots(figsize=(PRINT_WIDTH, 3.55), dpi=300)
    clean_ax(ax, "x")

    # Row coordinates with clean tier gap
    # Top tier: Blind Output Ensembling (3-way) at y = 5.4, 4.5
    # Divider at y = 3.72
    # Bottom tier: Host Standalone -> Latent Core_256 Blend at y = 2.9, 2.0, 1.1, 0.2
    tier1 = [
        (5.4, "Seq-Prob (3-way)", seq_prob, seq_prob - best_single),
        (4.5, "Seq-LogProb (3-way)", seq_logp, seq_logp - best_single),
    ]
    tier2 = [
        (2.85, "Llama-3.1-8B (3-way)", llama_s, llama_3w),
        (1.95, "Pairwise Qwen → Llama", llama_s, llama_pw),
        (1.05, "Mistral-7B (3-way)", mistral_s, mistral_3w),
        (0.15, "Qwen2.5-7B (3-way)", qwen_s, qwen_3w),
    ]

    # Subtle zebra bands
    for y in (4.5, 1.95, 0.15):
        ax.axhspan(y - 0.38, y + 0.38, color=ZEBRA, zorder=0)

    # Best single model vertical dashed reference line
    ax.axvline(best_single, color=CRIMSON, ls="--", lw=1.15, zorder=2)

    # Right-hand readout column divider
    ax.axvline(28.5, color=GRID, lw=0.8, zorder=1)
    ax.text(33.4, 6.08, "Accuracy", ha="right", va="bottom", fontsize=7.8,
            fontweight="bold", color=CHARCOAL)
    ax.text(36.7, 6.08, "Δ", ha="right", va="bottom", fontsize=7.8,
            fontweight="bold", color=SLATE)

    # Tier headers (left of the 24.84% reference line with white halo so zero line strike-through)
    ax.text(16.25, 6.08, "Blind Output Ensembling (3-way)", ha="left", va="bottom",
            fontsize=7.8, fontweight="bold", color=COBALT,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    ax.axhline(3.78, color=TRACK, lw=0.85, zorder=1)
    ax.text(16.25, 3.36, r"Standalone $\rightarrow$ Latent $\mathbf{Core}_{256}$ Blend",
            ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=CHARCOAL,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)

    # Plot Tier 1: Blind Output Ensembling
    for y, lbl, val, delta in tier1:
        delta_disp = round(val, 2) - round(best_single, 2)
        ax.plot([best_single, val], [y, y], color=COBALT, lw=2.2, alpha=0.45, zorder=3)
        ax.scatter([val], [y], s=50, marker="o", color=COBALT,
                   edgecolors="white", linewidths=0.65, zorder=5)
        ax.text(33.4, y, f"{val:.2f}%", ha="right", va="center",
                fontsize=8.2, color=COBALT_DARK, fontweight="bold")
        ax.text(36.7, y, f"+{delta_disp:.2f}", ha="right", va="center",
                fontsize=8.0, color=COBALT_DARK, fontweight="bold")

    # Plot Tier 2: Host Standalone -> Latent Core_256 Blend dumbbells
    for y, lbl, s_val, l_val in tier2:
        delta_disp = round(l_val, 2) - round(s_val, 2)
        ax.plot([s_val, l_val], [y, y], color=CHARCOAL, lw=1.7, zorder=3)
        if abs(l_val - s_val) > 0.45:
            ax.annotate(
                "",
                xy=(l_val - 0.14, y),
                xytext=(s_val + 0.14, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.35,head_width=0.18",
                    color=CHARCOAL, lw=1.3, shrinkA=0, shrinkB=0,
                ),
                zorder=4,
            )
        # Standalone open ring
        ax.scatter([s_val], [y], s=56, marker="o", facecolors="white",
                   edgecolors=SLATE, linewidths=1.45, zorder=4.5)
        # Latent blend solid Charcoal dot
        ax.scatter([l_val], [y], s=32, marker="o", color=CHARCOAL,
                   edgecolors="white", linewidths=0.5, zorder=5.5)

        readout = f"{s_val:.2f} → {l_val:.2f}%"
        sign = "+" if delta_disp >= 0 else "−"
        d_str = f"{sign}{abs(delta_disp):.2f}"
        d_col = CHARCOAL if delta_disp > 0.5 else MUTED
        ax.text(33.4, y, readout, ha="right", va="center", fontsize=7.9, color=CHARCOAL)
        ax.text(36.7, y, d_str, ha="right", va="center", fontsize=8.0,
                color=d_col, fontweight="bold" if delta_disp > 0.5 else "normal")

    # Reference line callout cleanly placed in empty white space LEFT of 24.84% beside Tier 1
    ax.text(
        best_single - 0.35, 4.95,
        f"Best single model\nLlama-3.1-8B ({best_single:.2f}%)",
        ha="right", va="center", fontsize=7.5, color=CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CRIMSON_BG,
                  edgecolor=CRIMSON_BORDER, linewidth=0.75),
        zorder=6,
    )

    all_y = [r[0] for r in tier1] + [r[0] for r in tier2]
    all_lbl = [r[1] for r in tier1] + [r[1] for r in tier2]
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_lbl, fontsize=8.4, color=GRAPHITE)
    ax.set_xlim(16.0, 37.1)
    ax.set_xticks([16, 18, 20, 22, 24, 26, 28])
    ax.set_ylim(-0.48, 6.50)
    ax.set_xlabel("CounterFact held-out accuracy (%) across all 3,185 test prompts  (Δ in pp)",
                  fontsize=8.4, color=CHARCOAL, labelpad=4)
    panel_title(ax, "", r"Blind output ensembling vs. early-mid latent $\mathbf{Core}_{256}$ blending", pad=24, x=-0.30)

    handles = [
        Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=COBALT, mec="white",
               label="Blind output ensemble"),
        Line2D([0], [0], ls="none", marker="o", ms=6.0, mfc="white", mec=SLATE, mew=1.4,
               label="Standalone host"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white",
               label=r"Latent $\mathrm{Core}_{256}$ blend"),
        Line2D([0], [0], ls="--", color=CRIMSON, lw=1.2, label="Best single model"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.30, 1.01),
              ncol=4, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=0.8)

    fig.subplots_adjust(left=0.265, right=0.985, top=0.825, bottom=0.145)
    out = out_dir / "fig7_ensembling.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 5/5: fig10_ultra_aliens.pdf  (6.30 x 6.50 in)
# =============================================================================
def build_fig10_ultra_aliens(summaries: Path, out_dir: Path):
    rep = _load_json(summaries / "pc16" / "pc16_ultra_alien_report.json")
    pt = rep["pairs_table"]
    flagged = set(rep.get("affine_non_rigidity", {}).get("flagged_pairs", []))

    bands = [
        (
            "xLSTM-7B  (0% attention, gated mLSTM)",
            COBALT_BG, COBALT_DARK,
            [
                ("Mistral → xLSTM", "mistral-7b-v03->xlstm-7b"),
                ("Qwen → xLSTM", "qwen25-7b->xlstm-7b"),
                ("Llama → xLSTM", "llama31-8b->xlstm-7b"),
            ],
            [
                ("xLSTM → Llama", "xlstm-7b->llama31-8b"),
                ("xLSTM → Qwen", "xlstm-7b->qwen25-7b"),
                ("xLSTM → Mistral", "xlstm-7b->mistral-7b-v03"),
            ],
        ),
        (
            "RWKV-7-7.2B  (0% attention, delta-rule RNN)",
            COBALT_BG, COBALT_DARK,
            [
                ("Mistral → RWKV-7", "mistral-7b-v03->rwkv7-7b"),
                ("Llama → RWKV-7", "llama31-8b->rwkv7-7b"),
                ("Qwen → RWKV-7", "qwen25-7b->rwkv7-7b"),
            ],
            [
                ("RWKV-7 → Qwen", "rwkv7-7b->qwen25-7b"),
                ("RWKV-7 → Llama", "rwkv7-7b->llama31-8b"),
                ("RWKV-7 → Mistral", "rwkv7-7b->mistral-7b-v03"),
            ],
        ),
        (
            "LLaDA-8B  (0% causal mask, masked diffusion)",
            CRIMSON_BG, CRIMSON,
            [
                ("LLaDA → Qwen", "llada-8b->qwen25-7b"),
                ("LLaDA → Llama", "llada-8b->llama31-8b"),
                ("LLaDA → Mistral", "llada-8b->mistral-7b-v03"),
            ],
            [
                ("Llama → LLaDA", "llama31-8b->llada-8b"),
                ("Qwen → LLaDA", "qwen25-7b->llada-8b"),
                ("Mistral → LLaDA", "mistral-7b-v03->llada-8b"),
            ],
        ),
    ]

    # --- Panel b data: LLaDA bidirectional-context control ---
    ctx_specs = [
        ("LLaDA (L28) → Qwen", "llada-8b->qwen25-7b", True),
        ("LLaDA (L28) → Mistral", "llada-8b->mistral-7b-v03", True),
        ("LLaDA (L25) → Llama", "llada-8b->llama31-8b", False),
    ]
    ctx_rows = []
    for label, key, is_disjoint in ctx_specs:
        entry = pt[key]
        m = entry["plot_data"]["methods"]
        st = entry["stats"]["primary_vs_llada_prefix_only"]
        full_v = m["full_rigid"] * 100.0
        pref_v = m["llada_prefix_only"] * 100.0
        l0_v = m["l0_embed"] * 100.0
        delta_pp = (pref_v - full_v)
        p_val = st["mcnemar_p"]
        ctx_rows.append((label, full_v, pref_v, l0_v, delta_pp, p_val, is_disjoint))

    fig = plt.figure(figsize=(PRINT_WIDTH, 6.50), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.35, 1.05], hspace=0.40)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: 3 Faceted Cleveland Dot-Plot Sub-Bands ----
    clean_ax(ax1, "x")

    # Compute y-coordinates top-to-bottom with clean header bands and hairlines
    cursor = 0.0
    row_items = []
    header_items = []
    hairlines = []
    for b_idx, (title, bg_col, txt_col, grp1, grp2) in enumerate(bands):
        header_items.append((cursor, title, bg_col, txt_col))
        cursor -= 0.92
        for lbl, key in grp1:
            row_items.append((cursor, lbl, key))
            cursor -= 0.80
        hairlines.append(cursor + 0.40)
        cursor -= 0.14
        for lbl, key in grp2:
            row_items.append((cursor, lbl, key))
            cursor -= 0.80
        cursor -= 0.38

    y_top = 0.72
    y_bot = cursor + 0.58

    # Vertical divider separating plot area from aligned right-hand readout
    ax1.axvline(64.5, color=GRID, lw=0.8, zorder=1)
    ax1.text(74.8, 0.52, "Rigid", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=CHARCOAL)
    ax1.text(89.2, 0.52, "(% self)", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=SLATE)

    # Shaded band header strips (cover full plot width cleanly, never floating on gridlines)
    for hy, title, bg_col, txt_col in header_items:
        ax1.axhspan(hy - 0.34, hy + 0.34, color=bg_col, zorder=1.5)
        ax1.text(-1.2, hy, title, ha="left", va="center",
                 fontsize=8.0, fontweight="bold", color=txt_col, zorder=3)

    # Faint hairlines separating incoming vs. outgoing within each band
    for ly in hairlines:
        ax1.plot([-2.5, 64.5], [ly, ly], color=TRACK, ls=":", lw=0.8, zorder=1.5)

    # Plot all 18 rows
    yticks, ylabels = [], []
    for idx, (y, lbl, key) in enumerate(row_items):
        pd = pt[key]["plot_data"]
        m = pd["methods"]
        self_v = m["self_at_lb"] * 100.0
        rig_v = m["full_rigid"] * 100.0
        hub_v = m["core3_hub"] * 100.0
        l0_v = m["l0_embed"] * 100.0
        haar_v = pd["haar5_mean_flip"] * 100.0
        pct_self = 100.0 * rig_v / self_v if self_v > 0 else 0.0
        is_flagged = key in flagged

        yticks.append(y)
        ylabels.append(lbl + ("*" if is_flagged else ""))

        # Thin horizontal stem up to max of self_swap / rigid / hub
        x_end = max(self_v, rig_v, hub_v)
        ax1.plot([haar_v, x_end], [y, y], color=TRACK, lw=1.35, zorder=2)

        # Self-swap ceiling tick
        ax1.scatter([self_v], [y], s=72, marker="|", color=SLATE, linewidths=1.7, zorder=3)
        # 5-seed Haar null
        ax1.scatter([haar_v], [y], s=18, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.4, zorder=4)
        # Raw L0 embed control
        ax1.scatter([l0_v], [y], s=21, marker="s", facecolors="white",
                    edgecolors=SLATE, linewidths=1.0, zorder=4.5)
        # Full-rank rigid O(d)
        ax1.scatter([rig_v], [y], s=25, marker="o", color=CHARCOAL,
                    edgecolors="white", linewidths=0.5, zorder=5)
        # Frozen 3-way hub
        ax1.scatter([hub_v], [y], s=23, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.45, zorder=5.5)

        # Aligned right-hand tabular readout at x > 66%
        rig_col = COBALT_DARK if rig_v >= 45.0 else CHARCOAL
        star = "*" if is_flagged else ""
        ax1.text(74.8, y, f"{rig_v:.1f}%{star}", ha="right", va="center",
                 fontsize=7.9, color=rig_col, fontweight="bold")
        ax1.text(89.2, y, f"({pct_self:.1f}%)", ha="right", va="center",
                 fontsize=7.8, color=SLATE)

    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=8.0, color=GRAPHITE)
    ax1.set_xlim(-2.5, 90.2)
    ax1.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax1.set_ylim(y_bot, y_top)
    ax1.set_xlabel("Held-out donor flip (%)  —  * sole non-rigid pair (+6.4 pp affine, Holm p = 0.0053)",
                   fontsize=8.0, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Zero-attention RNNs & masked diffusion vs. Transformers (0% collapse)", pad=32, x=-0.27)

    handles_a = [
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white", label=r"Full-rank rigid $O(d)$"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white", label="Frozen 3-way hub"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.7, label="Self-swap ceiling"),
        Line2D([0], [0], ls="none", marker="s", ms=4.6, mfc="white", mec=SLATE, mew=1.0, label="Raw L0 embed"),
        Line2D([0], [0], ls="none", marker="D", ms=4.4, mfc=CRIMSON, mec="white", label="5-seed Haar null"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.01, 1.01),
               ncol=3, frameon=False, fontsize=7.6, handletextpad=0.3,
               columnspacing=0.95, labelspacing=0.22)

    # ---- Panel b: Horizontal Dumbbell Drop Plot (LLaDA Context Control) ----
    clean_ax(ax2, "x")
    yb = np.arange(len(ctx_rows))[::-1]
    add_zebra(ax2, yb, height=0.76)

    ax2.axvline(48.0, color=GRID, lw=0.8, zorder=1)
    for i, (lbl, full_v, pref_v, l0_v, delta_pp, p_val, is_disjoint) in enumerate(ctx_rows):
        y = yb[i]
        d_col = CRIMSON if is_disjoint else SLATE
        # Drop arrow from Full prompt -> Subject prefix only
        ax2.plot([pref_v, full_v], [y, y], color=d_col, lw=1.7, alpha=0.5, zorder=2)
        if full_v - pref_v > 3.0:
            ax2.annotate(
                "",
                xy=(pref_v + 1.0, y),
                xytext=(full_v - 1.0, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.42,head_width=0.20",
                    color=d_col, lw=1.45, shrinkA=0, shrinkB=0,
                ),
                zorder=3,
            )
        # Markers
        ax2.scatter([full_v], [y], s=36, marker="o", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=5)
        ax2.scatter([pref_v], [y], s=36, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.55, zorder=5.5)
        ax2.scatter([l0_v], [y], s=32, marker="s", facecolors="white",
                    edgecolors=CRIMSON, linewidths=1.25, zorder=4.5)

        # Delta cleanly centered above dumbbell arrow
        mid_x = 0.5 * (full_v + pref_v)
        ax2.text(mid_x, y + 0.21, f"−{abs(delta_pp):.1f} pp", ha="center", va="bottom",
                 fontsize=7.9, color=d_col, fontweight="bold")

        # Aligned right-hand readout
        if is_disjoint:
            note = f"{full_v:.1f}→{pref_v:.1f}%   {fmt_sci_p(p_val)}"
        else:
            note = f"{full_v:.1f}→{pref_v:.1f}%   (L0 vocab overlap)"
        ax2.text(49.2, y, note, ha="left", va="center", fontsize=7.8,
                 color=CRIMSON if is_disjoint else SLATE,
                 fontweight="bold" if is_disjoint else "normal")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in ctx_rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.0, 81.5)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_ylim(-0.55, 2.85)
    ax2.set_xlabel("Held-out donor flip (%) at validation-selected donor layer (L25/L28)",
                   fontsize=8.2, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "LLaDA-8B bidirectional-context control (relation suffix & [MASK])", pad=22, x=-0.27)

    handles_b = [
        Line2D([0], [0], ls="none", marker="o", ms=5.2, mfc=CHARCOAL, mec="white", label="Full prompt"),
        Line2D([0], [0], ls="none", marker="o", ms=5.2, mfc=COBALT, mec="white", label="Subject prefix only"),
        Line2D([0], [0], ls="none", marker="s", ms=5.0, mfc="white", mec=CRIMSON, mew=1.2, label="Raw L0 embed"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.01),
               ncol=3, frameon=False, fontsize=7.7, handletextpad=0.3, columnspacing=1.0)

    fig.subplots_adjust(left=0.225, right=0.985, top=0.915, bottom=0.068)
    out = out_dir / "fig10_ultra_aliens.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Render all 5 redesigned appendix figures from JSON summaries.")
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=None,
        help="Path to archived summaries directory (auto-detected if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE,
        help="Output directory for generated PDFs (defaults to script directory).",
    )
    args = parser.parse_args()

    summaries = (args.summaries_dir or _default_summaries_dir()).resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading summaries from: {summaries}")
    print(f"Writing appendix PDFs to: {out_dir}")

    build_fig2_sinks_and_hub(summaries, out_dir)
    build_fig5_steering_probes(summaries, out_dir)
    build_fig6_twohop_vs_code(summaries, out_dir)
    build_fig7_ensembling(summaries, out_dir)
    build_fig10_ultra_aliens(summaries, out_dir)


if __name__ == "__main__":
    main()
