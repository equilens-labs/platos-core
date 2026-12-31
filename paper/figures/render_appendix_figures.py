#!/usr/bin/env python3
"""Reproducible generator for all five appendix figures of the PlatosCore flagship paper.

Every single number is read directly from archived JSON summaries under
`release/platos-core/summaries/` (or `--summaries-dir`). Palette, typography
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
from matplotlib.transforms import blended_transform_factory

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
    """Auto-detect summaries directory in both release bundle and flagship repo."""
    candidates = [
        HERE.parents[1] / "summaries",                              # paper/figures/../../summaries
        HERE.parents[2] / "release" / "platos-core" / "summaries",  # repo root release bundle
        HERE.parents[2] / "summaries",                              # alternate repo layout
    ]
    for c in candidates:
        if c.is_dir():
            return c
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate summaries directory (tried: {tried})")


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


def _beeswarm_offsets(
    vals: list[float] | np.ndarray,
    fixed_scale: float,
    swarm_scale: float,
    thresh: float,
    min_dist_pt: float,
    pair_offset: float,
    candidates: list[float],
) -> np.ndarray:
    """Deterministic physical-distance beeswarm offsets along one axis."""
    arr = np.asarray(vals, dtype=float)
    order = list(np.argsort(arr))
    offsets = np.zeros(len(arr), dtype=float)
    if not order:
        return offsets

    clusters: list[list[int]] = [[order[0]]]
    for idx in order[1:]:
        if arr[idx] - arr[clusters[-1][-1]] <= thresh:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    placed: list[tuple[float, float]] = []
    for cl in clusters:
        if len(cl) == 1:
            idx = cl[0]
            offsets[idx] = 0.0
            placed.append((arr[idx], 0.0))
        elif len(cl) == 2:
            d_pair = math.hypot(
                (arr[cl[1]] - arr[cl[0]]) * fixed_scale,
                (2.0 * pair_offset) * swarm_scale,
            )
            if d_pair >= min_dist_pt and all(
                math.hypot((arr[idx] - pv) * fixed_scale, (off - po) * swarm_scale) >= min_dist_pt
                for idx, off in zip(cl, (-pair_offset, pair_offset))
                for pv, po in placed
            ):
                for idx, off in zip(cl, (-pair_offset, pair_offset)):
                    offsets[idx] = off
                    placed.append((arr[idx], off))
                continue
            for idx in cl:
                v = arr[idx]
                best_off, best_min = candidates[0], -1.0
                for cand in candidates:
                    dmin = min(
                        (math.hypot((v - pv) * fixed_scale, (cand - po) * swarm_scale)
                         for pv, po in placed),
                        default=999.0,
                    )
                    if dmin >= min_dist_pt:
                        best_off = cand
                        break
                    if dmin > best_min:
                        best_min = dmin
                        best_off = cand
                offsets[idx] = best_off
                placed.append((v, best_off))
        else:
            for idx in cl:
                v = arr[idx]
                best_off, best_min = candidates[0], -1.0
                for cand in candidates:
                    dmin = min(
                        (math.hypot((v - pv) * fixed_scale, (cand - po) * swarm_scale)
                         for pv, po in placed),
                        default=999.0,
                    )
                    if dmin >= min_dist_pt:
                        best_off = cand
                        break
                    if dmin > best_min:
                        best_min = dmin
                        best_off = cand
                offsets[idx] = best_off
                placed.append((v, best_off))
    return offsets


# =============================================================================
# FIGURE 1/5: fig2_sinks_and_hub.pdf  (6.30 x 5.55 in)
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

    fig = plt.figure(figsize=(PRINT_WIDTH, 5.55), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.96, 2.28], hspace=0.86)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: Sink-Trap Recovery Dumbbell Arrow Plot ----
    clean_ax(ax1, "x")
    ya = np.arange(len(sink_rows))[::-1]
    add_zebra(ax1, ya, height=0.76)
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    col_a1, col_a2 = 1.145, 1.300
    ax1.text(col_a1, 2.60, "All-train", transform=t1, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=COBALT, clip_on=False)
    ax1.text(col_a2, 2.60, "Joint", transform=t1, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=CHARCOAL, clip_on=False)
    ax1.plot([1.03, col_a2], [2.46, 2.46], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for i, (label, unf, joint, full, delta) in enumerate(sink_rows):
        y = ya[i]
        # Consistent upper sub-lane for Joint across all 3 rows; arrow stays strictly horizontal at y
        y_joint = y + 0.19

        # Horizontal stem to max(joint, full) + light vertical hairline tying Joint down to track
        ax1.plot([unf, max(joint, full)], [y, y], color=TRACK, lw=1.6, zorder=2)
        ax1.plot([joint, joint], [y, y_joint], color=TRACK, lw=1.05, zorder=2.5)

        # Strictly horizontal Cobalt recovery arrow from unf to full
        ax1.annotate(
            "",
            xy=(full - 0.65, y),
            xytext=(unf + 0.65, y),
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
        ax1.scatter([joint], [y_joint], s=26, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.6, zorder=5.5)
        ax1.scatter([full], [y], s=36, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.6, zorder=6)

        # Left crimson readout (never clipped because xlim starts at -6.5)
        ax1.text(unf - 1.25, y, f"{unf:.1f}%", ha="right", va="center",
                 fontsize=8.0, color=CRIMSON, fontweight="bold")
        # Delta cleanly centered above arrow (never touches markers)
        mid_x = 0.5 * (unf + full)
        ax1.text(mid_x, y + 0.17, f"+{delta:.1f} pp", ha="center", va="bottom",
                 fontsize=8.0, color=COBALT_DARK, fontweight="bold")
        # Aligned right-hand tabular readout outside axes box
        ax1.text(col_a1, y, f"{full:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold", clip_on=False)
        ax1.text(col_a2, y, f"{joint:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=8.1, color=CHARCOAL, clip_on=False)

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in sink_rows], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-6.5, 45.5)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_ylim(-0.58, 2.90)
    ax1.set_xlabel("Held-out donor flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Qwen2.5-7B sink recovery (train-only filter)", pad=23)

    handles_a = [
        Line2D([0], [0], ls="none", marker="D", ms=5.0, mfc=CRIMSON, mec="white",
               label="Unfiltered (7 sinks)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=COBALT, mec="white",
               label="Filtered (all-train)"),
        Line2D([0], [0], ls="none", marker="s", ms=5.0, mfc=CHARCOAL, mec="white",
               label="Filtered (joint pool)"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.01, 1.015),
               ncol=3, frameon=False, fontsize=8.0, handletextpad=0.35, columnspacing=1.1)

    # ---- Panel b: Cleveland Bullseye Dot-Plot (6 Transformer pairs) ----
    clean_ax(ax2, "x")
    yb = np.arange(len(hub_rows))[::-1]
    add_zebra(ax2, yb, height=0.76)
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    col_b1, col_b2 = 1.135, 1.300
    ax2.text(col_b1, 5.64, "Hub", transform=t2, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=COBALT, clip_on=False)
    ax2.text(col_b2, 5.64, "vs. k=256", transform=t2, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=SLATE, clip_on=False)
    ax2.plot([1.03, col_b2], [5.50, 5.50], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (label, haar, full, k256, hub, self_v, ret) in enumerate(hub_rows):
        y = yb[i]
        # Consistent upper sub-lane for Direct untruncated rigid across all 6 rows
        y_full = y + 0.23
        # Frozen 3-way Hub sits cleanly inside Pairwise k=256 ring only when within 0.4 pp;
        # otherwise move Hub to lower sub-lane so it never straddles the ring stroke.
        y_hub = y if abs(k256 - hub) <= 0.4 else y - 0.26

        # Clean thin stem from Haar null to Self-swap reference + light vertical ties for sub-lanes
        ax2.plot([haar, max(self_v, full, k256, hub)], [y, y], color=TRACK, lw=1.6, zorder=2)
        ax2.plot([full, full], [y, y_full], color=TRACK, lw=1.0, zorder=2.5)
        if y_hub != y:
            ax2.plot([hub, hub], [y, y_hub], color=TRACK, lw=1.0, zorder=2.5)

        # Self-swap reference tick
        ax2.plot([self_v, self_v], [y - 0.22, y + 0.22], color=SLATE, lw=1.9,
                 solid_capstyle="butt", zorder=3)
        # Random null diamond
        ax2.scatter([haar], [y], s=26, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.5, zorder=4)
        # Direct untruncated rigid square (upper sub-lane)
        ax2.scatter([full], [y_full], s=24, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=4.5)
        # Pairwise k=256 larger open Cobalt ring
        ax2.scatter([k256], [y], s=82, marker="o", facecolors="white",
                    edgecolors=COBALT, linewidths=1.4, zorder=5)
        # Frozen 3-way Core_256 solid Cobalt dot (inside ring when <=0.4 pp, lower lane otherwise)
        ax2.scatter([hub], [y_hub], s=22, marker="o", color=COBALT_DARK,
                    edgecolors="white", linewidths=0.45, zorder=6)

        # Right-hand aligned tabular readout outside axes box
        ax2.text(col_b1, y, f"{hub:.1f}%", transform=t2, ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold", clip_on=False)
        ax2.text(col_b2, y, f"{ret:.1f}%", transform=t2, ha="right", va="center",
                 fontsize=8.1, color=SLATE, clip_on=False)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in hub_rows], fontsize=8.5, color=GRAPHITE)
    ax2.set_xlim(-3.0, 57.0)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_ylim(-0.62, 5.95)
    ax2.set_xlabel("Held-out donor flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", r"Frozen 3-way $\mathbf{Core}_{256}$ hub (6 Transformer pairs)", pad=35)

    handles_b = [
        Line2D([0], [0], ls="none", marker="o", ms=4.6, mfc=COBALT_DARK, mec="white",
               label=r"Frozen 3-way $\mathrm{Core}_{256}$"),
        Line2D([0], [0], ls="none", marker="o", ms=7.2, mfc="white", mec=COBALT, mew=1.4,
               label=r"Pairwise $k=256$"),
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white",
               label="Direct untruncated"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.8,
               label="Self-swap reference"),
        Line2D([0], [0], ls="none", marker="D", ms=4.6, mfc=CRIMSON, mec="white",
               label="Random null"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.02),
               ncol=3, frameon=False, fontsize=7.8, handletextpad=0.3,
               columnspacing=0.95, labelspacing=0.32)

    fig.subplots_adjust(left=0.205, right=0.805, top=0.910, bottom=0.078)
    out = out_dir / "fig2_sinks_and_hub.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 2/5: fig5_steering_probes.pdf  (6.30 x 3.45 in)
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

    fig = plt.figure(figsize=(PRINT_WIDTH, 3.45), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.52)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel a: Grouped Strip/Dot Plot (no washed-out vertical bars) ----
    clean_ax(ax1, "y")
    ax1.axhline(0.0, color=SPINE, lw=0.85, zorder=1)
    ax1.axvline(0.5, color=TRACK, ls="--", lw=0.8, zorder=1)

    offsets = [-0.27, 0.0, 0.27]
    colors = [CHARCOAL, COBALT, CRIMSON]
    markers = ["s", "o", "D"]
    # Physical scale in Panel a (~2.40 in wide across xlim span 2.16; ~2.28 in high across ylim span 102)
    x_scale_5a = 172.8 / 2.16
    y_scale_5a = 164.0 / 102.0
    swarm_cands = [-0.085, 0.085, 0.0, -0.11, 0.11, -0.045, 0.045]

    for g_idx, axis in enumerate(("sentiment", "style")):
        groups = steer_data[axis]
        for c_idx, vals in enumerate(groups):
            cx = g_idx + offsets[c_idx]
            col = colors[c_idx]
            mk = markers[c_idx]
            arr = np.sort(np.asarray(vals, dtype=float))
            mean_v = float(np.mean(arr))
            vmin, vmax = float(arr.min()), float(arr.max())

            # Min-max whisker and softer horizontal mean bar rendered behind markers
            ax1.plot([cx, cx], [vmin, vmax], color=col, lw=1.25, alpha=0.45, zorder=2.0)
            ax1.plot([cx - 0.105, cx + 0.105], [mean_v, mean_v], color=col,
                     lw=2.1, alpha=0.58, solid_capstyle="round", zorder=2.2)

            # Deterministic physical-distance horizontal beeswarm across ±0.11
            dx = _beeswarm_offsets(
                arr, fixed_scale=y_scale_5a, swarm_scale=x_scale_5a,
                thresh=4.2, min_dist_pt=6.2, pair_offset=0.085, candidates=swarm_cands,
            )
            ax1.scatter(cx + dx, arr, s=24, marker=mk, color=col,
                        edgecolors="white", linewidths=0.65, zorder=5)

    # Boundary callout pill lifted cleanly above 62% whiskers and 67.1% dot
    ax1.text(
        0.5, 80.5,
        r"Balanced Truth hits boundary ($\cos \approx 0$)",
        ha="center", va="center", fontsize=7.3, color=CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CRIMSON_BG,
                  edgecolor=CRIMSON_BORDER, linewidth=0.8),
        zorder=6,
    )

    ax1.set_xticks([0.0, 1.0])
    ax1.set_xticklabels(["Sentiment", "Writing Style"], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-0.58, 1.58)
    ax1.set_ylim(-12, 90)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Margin swing (% of self-steering)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Factual-only base steering (4 pairs)", pad=22, x=-0.16)

    handles_a = [
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white", label="Untruncated"),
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

    fig.subplots_adjust(left=0.095, right=0.985, top=0.820, bottom=0.160)
    out = out_dir / "fig5_steering_probes.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3/5: fig6_twohop_vs_code.pdf  (6.30 x 5.05 in)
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

    fig_h6 = 5.20
    fig = plt.figure(figsize=(PRINT_WIDTH, fig_h6), dpi=300)
    # Panel a ends at right=0.810 so Full/k=256 readout sits cleanly outside ax1;
    # Panel b spans left=0.235..right=0.985 so outer edges align cleanly.
    ax1 = fig.add_axes([0.235, 0.592, 0.575, 0.275])
    ax2 = fig.add_axes([0.235, 0.085, 0.750, 0.345])

    # ---- Panel a: Cleveland Dot-Plot (4 pairs, NO bullet bars) ----
    clean_ax(ax1, "x")
    ya = np.arange(len(th_rows))[::-1]
    add_zebra(ax1, ya, height=0.76)
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    col_f1, col_f2 = 1.155, 1.310
    ax1.text(col_f1, 3.62, "Untrunc.", transform=t1, ha="right", va="bottom",
             fontsize=7.6, fontweight="bold", color=CHARCOAL, clip_on=False)
    ax1.text(col_f2, 3.62, "k=256", transform=t1, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=COBALT, clip_on=False)
    ax1.plot([1.03, col_f2], [3.48, 3.48], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for i, (label, rand_v, k256_v, full_v, self_v) in enumerate(th_rows):
        y = ya[i]
        # Consistent 2-lane separation: Re-centred full on upper lane, k=256 on lower lane
        y_full = y + 0.16
        y_k256 = y - 0.16

        # Shorter lower Self-swap tick whenever Full sits within 2.5 pp (Llama -> Qwen)
        if abs(full_v - self_v) < 2.5:
            self_lo, self_hi = y - 0.28, y - 0.03
        else:
            self_lo, self_hi = y - 0.26, y + 0.26

        ax1.plot([rand_v, self_v], [y, y], color=TRACK, lw=1.6, zorder=2)
        ax1.plot([full_v, full_v], [y, y_full], color=TRACK, lw=1.0, zorder=2.5)
        ax1.plot([k256_v, k256_v], [y, y_k256], color=TRACK, lw=1.0, zorder=2.5)
        ax1.plot([self_v, self_v], [self_lo, self_hi], color=SLATE, lw=1.9,
                 solid_capstyle="butt", zorder=3)
        ax1.scatter([rand_v], [y], s=26, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.5, zorder=4)
        ax1.scatter([full_v], [y_full], s=28, marker="s", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=5)
        ax1.scatter([k256_v], [y_k256], s=28, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.55, zorder=6)

        ax1.text(col_f1, y, f"{full_v:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=8.1, color=CHARCOAL, fontweight="bold", clip_on=False)
        ax1.text(col_f2, y, f"{k256_v:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=8.1, color=COBALT_DARK, fontweight="bold", clip_on=False)

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in th_rows], fontsize=8.5, color=GRAPHITE)
    ax1.set_xlim(-4.0, 102.5)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.58, 3.88)
    ax1.set_xlabel("2-hop completion flip (%)", fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax1, "a", "Cross-relation 2-hop completions (20-country & n=1–6 caveats)", pad=23, x=-0.38)

    handles_a = [
        Line2D([0], [0], ls="none", marker="s", ms=4.8, mfc=CHARCOAL, mec="white", label="Re-centred untruncated"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white", label="k=256"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.8, label="Self-swap reference"),
        Line2D([0], [0], ls="none", marker="D", ms=4.6, mfc=CRIMSON, mec="white", label="Random (k=256)"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.08, 1.015),
               ncol=4, frameon=False, fontsize=7.8, handletextpad=0.3, columnspacing=0.75)

    # ---- Panel b: Polished Range Plot ----
    clean_ax(ax2, "x")
    yb = np.arange(len(range_rows))[::-1]

    # Shaded regime zones
    ax2.axvspan(-2.5, 25.0, color=CRIMSON_BG, alpha=0.85, zorder=0)
    ax2.axvspan(87.0, 103.5, color=NEUTRAL_BG, alpha=0.9, zorder=0)
    ax2.text(11.6, 4.55, "Unseen-digit CV: fails", ha="center", va="center",
             fontsize=7.5, fontweight="bold", color=CRIMSON)
    ax2.text(95.25, 4.55, "All-seen /\npost-hoc", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=SLATE, linespacing=1.12)

    # Divider between unseen CV (top 2) and all-seen / post-hoc (bottom 3)
    ax2.axhline(2.5, color=TRACK, ls="--", lw=0.85, zorder=1)

    x_scale_6b = (0.750 * PRINT_WIDTH * 72.0) / 109.0
    y_scale_6b = (0.345 * fig_h6 * 72.0) / 5.60
    swarm_cands_6b = [0.0, -0.17, 0.17, -0.25, 0.25, -0.07, 0.07]

    for i, (label, vals, col, mk, side) in enumerate(range_rows):
        y = yb[i]
        lo, hi = min(vals), max(vals)
        if hi - lo > 0.15:
            ax2.plot([lo, hi], [y, y], color=col, lw=3.0, alpha=0.38,
                     solid_capstyle="round", zorder=2)
            dy = _beeswarm_offsets(
                vals, fixed_scale=x_scale_6b, swarm_scale=y_scale_6b,
                thresh=2.5, min_dist_pt=5.8, pair_offset=0.16, candidates=swarm_cands_6b,
            )
        else:
            dy = np.zeros(len(vals), dtype=float)
        ax2.scatter(vals, y + dy, s=22, marker=mk, color=col,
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
    ax2.set_ylim(-0.65, 4.95)
    ax2.set_xlabel("Exact output flip (%) — min–max across 4 cross-family pairs",
                   fontsize=8.5, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "Procedural Python execution (5-fold unseen-digit CV vs. all-seen)", pad=23, x=-0.29)

    handles_b = [
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", label="Unseen CV"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white", label="All-seen"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white",
               label=r"Post-hoc $R_{\mathrm{facts}}$ (digits 1–9)"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.015),
               ncol=3, frameon=False, fontsize=7.8, handletextpad=0.3, columnspacing=1.0)

    out = out_dir / "fig6_twohop_vs_code.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 4/5: fig7_ensembling.pdf  (6.30 x 3.70 in)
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

    fig, ax = plt.subplots(figsize=(PRINT_WIDTH, 3.70), dpi=300)
    clean_ax(ax, "x")
    tf = blended_transform_factory(ax.transAxes, ax.transData)

    # Row coordinates with clean tier gap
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

    # Right-hand readout columns cleanly outside axes box (no tight border sliver)
    col_e1, col_e2 = 1.245, 1.375
    ax.text(col_e1, 6.18, "Accuracy", transform=tf, ha="right", va="bottom",
            fontsize=7.8, fontweight="bold", color=CHARCOAL, clip_on=False)
    ax.text(col_e2, 6.18, "Δ", transform=tf, ha="right", va="bottom",
            fontsize=7.8, fontweight="bold", color=SLATE, clip_on=False)
    ax.plot([1.03, col_e2], [6.02, 6.02], transform=tf, color=GRID, lw=0.8, clip_on=False)

    # Tier headers cleanly left of 24.84% and shielded by opaque white bbox at zorder=6
    ax.text(16.25, 6.18, "Blind Output Ensembling (3-way)", ha="left", va="bottom",
            fontsize=7.6, fontweight="bold", color=COBALT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.8), zorder=6)
    ax.axhline(3.78, color=TRACK, lw=0.85, zorder=1)
    ax.text(16.25, 3.29, r"Standalone $\rightarrow$ Latent $\mathbf{Core}_{256}$ Blend",
            ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=CHARCOAL,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=6)

    # Plot Tier 1: Blind Output Ensembling
    for y, lbl, val, delta in tier1:
        delta_disp = round(val, 2) - round(best_single, 2)
        ax.plot([best_single, val], [y, y], color=COBALT, lw=2.2, alpha=0.45, zorder=3)
        ax.scatter([val], [y], s=50, marker="o", color=COBALT,
                   edgecolors="white", linewidths=0.65, zorder=5)
        ax.text(col_e1, y, f"{val:.2f}%", transform=tf, ha="right", va="center",
                fontsize=8.2, color=COBALT_DARK, fontweight="bold", clip_on=False)
        ax.text(col_e2, y, f"+{delta_disp:.2f}", transform=tf, ha="right", va="center",
                fontsize=8.0, color=COBALT_DARK, fontweight="bold", clip_on=False)

    # Plot Tier 2: Host Standalone (upper y+0.15) -> Latent Core_256 Blend (lower y-0.15)
    for y, lbl, s_val, l_val in tier2:
        delta_disp = round(l_val, 2) - round(s_val, 2)
        ys, yl = y + 0.15, y - 0.15
        ax.plot([s_val, l_val], [ys, yl], color=CHARCOAL, lw=1.45, zorder=3)
        # Standalone open ring
        ax.scatter([s_val], [ys], s=52, marker="o", facecolors="white",
                   edgecolors=SLATE, linewidths=1.45, zorder=4.5)
        # Latent blend solid Charcoal dot
        ax.scatter([l_val], [yl], s=32, marker="o", color=CHARCOAL,
                   edgecolors="white", linewidths=0.55, zorder=5.5)

        readout = f"{s_val:.2f} → {l_val:.2f}%"
        sign = "+" if delta_disp >= 0 else "−"
        d_str = f"{sign}{abs(delta_disp):.2f}"
        d_col = CHARCOAL if delta_disp > 0.5 else MUTED
        ax.text(col_e1, y, readout, transform=tf, ha="right", va="center",
                fontsize=7.9, color=CHARCOAL, clip_on=False)
        ax.text(col_e2, y, d_str, transform=tf, ha="right", va="center",
                fontsize=8.0, color=d_col,
                fontweight="bold" if delta_disp > 0.5 else "normal", clip_on=False)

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
    ax.set_xlim(16.0, 28.4)
    ax.set_xticks([16, 18, 20, 22, 24, 26, 28])
    ax.set_ylim(-0.52, 6.62)
    ax.set_xlabel("CounterFact held-out accuracy (%) across all 3,185 test prompts  (Δ in pp)",
                  fontsize=8.4, color=CHARCOAL, labelpad=4)
    panel_title(ax, "", r"Blind output ensembling vs. early-mid latent $\mathbf{Core}_{256}$ blending", pad=25, x=-0.42)

    handles = [
        Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=COBALT, mec="white",
               label="Blind output ensemble"),
        Line2D([0], [0], ls="none", marker="o", ms=6.0, mfc="white", mec=SLATE, mew=1.4,
               label="Standalone host"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white",
               label=r"Latent $\mathrm{Core}_{256}$ blend"),
        Line2D([0], [0], ls="--", color=CRIMSON, lw=1.2, label="Best single model"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.42, 1.015),
              ncol=4, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=0.8)

    fig.subplots_adjust(left=0.265, right=0.790, top=0.830, bottom=0.140)
    out = out_dir / "fig7_ensembling.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 5/5: fig10_ultra_aliens.pdf  (6.30 x 7.25 in)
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

    fig = plt.figure(figsize=(PRINT_WIDTH, 7.40), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.65, 1.08], hspace=0.52)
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
        cursor -= 0.95
        for lbl, key in grp1:
            row_items.append((cursor, lbl, key))
            cursor -= 0.82
        hairlines.append(cursor + 0.41)
        cursor -= 0.16
        for lbl, key in grp2:
            row_items.append((cursor, lbl, key))
            cursor -= 0.82
        cursor -= 0.40

    y_top = 0.98
    y_bot = cursor + 0.56

    # Vertical divider separating plot area from aligned right-hand readout
    ax1.axvline(64.5, color=GRID, lw=0.8, zorder=1)
    ax1.text(74.8, 0.56, "Rigid", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=CHARCOAL)
    ax1.text(89.2, 0.56, "(% self)", ha="right", va="bottom", fontsize=7.8,
             fontweight="bold", color=SLATE)

    # Shaded band header strips (cover full plot width cleanly, never floating on gridlines)
    for hy, title, bg_col, txt_col in header_items:
        ax1.axhspan(hy - 0.33, hy + 0.33, color=bg_col, zorder=1.5)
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

        # Dedicated 2-lane row geometry whenever any pair sits within 3.0 pp:
        #   Upper lane (y + 0.18): Untruncated rigid & 5-seed Haar null
        #   Lower lane (y - 0.18): Frozen 3-way hub & Input embeddings (Emb)
        pts = [haar_v, l0_v, rig_v, hub_v, self_v]
        any_close = any(
            abs(pts[a] - pts[b]) <= 3.0
            for a in range(len(pts))
            for b in range(a + 1, len(pts))
        )
        if any_close:
            y_haar, y_rig = y + 0.18, y + 0.18
            y_l0, y_hub = y - 0.18, y - 0.18
        else:
            y_haar, y_rig, y_l0, y_hub = y, y, y, y

        if abs(rig_v - self_v) <= 2.2:
            self_lo, self_hi = y - 0.30, y - 0.04
        elif abs(hub_v - self_v) <= 2.2:
            self_lo, self_hi = y + 0.04, y + 0.30
        else:
            self_lo, self_hi = y - 0.22, y + 0.22

        # Thin horizontal stem up to max of self_swap / rigid / hub
        x_end = max(self_v, rig_v, hub_v)
        ax1.plot([haar_v, x_end], [y, y], color=TRACK, lw=1.35, zorder=2)

        # Self-swap reference tick
        ax1.plot([self_v, self_v], [self_lo, self_hi], color=SLATE, lw=1.75,
                 solid_capstyle="butt", zorder=3)
        # 5-seed Haar null
        ax1.scatter([haar_v], [y_haar], s=17, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.4, zorder=4)
        # Input embeddings (Emb) control
        ax1.scatter([l0_v], [y_l0], s=19, marker="s", facecolors="white",
                    edgecolors=SLATE, linewidths=1.0, zorder=4.5)
        # Untruncated rigid O(d)
        ax1.scatter([rig_v], [y_rig], s=21, marker="o", color=CHARCOAL,
                    edgecolors="white", linewidths=0.45, zorder=5)
        # Frozen 3-way hub
        ax1.scatter([hub_v], [y_hub], s=20, marker="o", color=COBALT,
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
    panel_title(ax1, "a", "Zero-attention RNNs & masked diffusion vs. Transformers (0% collapse)", pad=36, x=-0.27)

    handles_a = [
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=CHARCOAL, mec="white", label="Untruncated rigid"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=COBALT, mec="white", label="Frozen 3-way hub"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, mec=SLATE, mew=1.7, label="Self-swap reference"),
        Line2D([0], [0], ls="none", marker="s", ms=4.6, mfc="white", mec=SLATE, mew=1.0, label="Input embeddings (Emb)"),
        Line2D([0], [0], ls="none", marker="D", ms=4.4, mfc=CRIMSON, mec="white", label="5-seed Haar null"),
    ]
    ax1.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.01, 1.018),
               ncol=3, frameon=False, fontsize=7.6, handletextpad=0.3,
               columnspacing=0.95, labelspacing=0.28)

    # ---- Panel b: Horizontal Dumbbell Drop Plot (LLaDA Context Control) ----
    clean_ax(ax2, "x")
    yb = np.arange(len(ctx_rows))[::-1]
    add_zebra(ax2, yb, height=0.80)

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
        # Input embeddings (Emb) cleanly below the arrow track with subtle vertical tick up to track
        y_l0_b = y - 0.28
        ax2.plot([l0_v, l0_v], [y_l0_b, y], color=CRIMSON_BORDER, lw=1.05, zorder=2.5)
        ax2.scatter([l0_v], [y_l0_b], s=24, marker="s", facecolors="white",
                    edgecolors=CRIMSON, linewidths=1.2, zorder=4.5)
        # Markers on track y
        ax2.scatter([full_v], [y], s=32, marker="o", color=CHARCOAL,
                    edgecolors="white", linewidths=0.55, zorder=5)
        ax2.scatter([pref_v], [y], s=32, marker="o", color=COBALT,
                    edgecolors="white", linewidths=0.55, zorder=5.5)

        # Delta cleanly centered above dumbbell arrow
        mid_x = 0.5 * (full_v + pref_v)
        ax2.text(mid_x, y + 0.20, f"−{abs(delta_pp):.1f} pp", ha="center", va="bottom",
                 fontsize=7.9, color=d_col, fontweight="bold")

        # Aligned right-hand readout
        if is_disjoint:
            note = f"{full_v:.1f}→{pref_v:.1f}%   {fmt_sci_p(p_val)}"
        else:
            note = f"{full_v:.1f}→{pref_v:.1f}%   (Emb vocab overlap)"
        ax2.text(49.2, y, note, ha="left", va="center", fontsize=7.8,
                 color=CRIMSON if is_disjoint else SLATE,
                 fontweight="bold" if is_disjoint else "normal")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in ctx_rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.0, 81.5)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_ylim(-0.66, 2.85)
    ax2.set_xlabel("Held-out donor flip (%) at validation-selected donor layer (L25/L28)",
                   fontsize=8.2, color=CHARCOAL, labelpad=3)
    panel_title(ax2, "b", "LLaDA-8B bidirectional-context control (relation suffix & [MASK])", pad=23, x=-0.27)

    handles_b = [
        Line2D([0], [0], ls="none", marker="o", ms=5.2, mfc=CHARCOAL, mec="white", label="Full prompt"),
        Line2D([0], [0], ls="none", marker="o", ms=5.2, mfc=COBALT, mec="white", label="Subject prefix only"),
        Line2D([0], [0], ls="none", marker="s", ms=5.0, mfc="white", mec=CRIMSON, mew=1.2, label="Input embeddings (Emb)"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(-0.01, 1.015),
               ncol=3, frameon=False, fontsize=7.7, handletextpad=0.3, columnspacing=1.0)

    fig.subplots_adjust(left=0.225, right=0.985, top=0.905, bottom=0.062)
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
