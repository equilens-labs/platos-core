#!/usr/bin/env python3
"""Generate publication-quality Phase 6b (PC-06b) Entity-Key Mechanism charts from the
aggregated report produced by scripts/pc06b_entity_key_mechanism.py --stage finalize
(`pc06b_report.json`).

Dark-theme style matches scripts/pc06_plot_visuals.py / pc04_plot_visuals.py.  Five figures:
  fig1  Entity-Key Hit rate vs. the mandatory controls across Slices A/B/C/D, both directions
  fig2  Stacked outcome breakdown (Entity-Key Hit / Source-Answer Intrusion / Orig Retained /
        Other+Collapse) for the primary full_rigid transfer
  fig3  5-seed Haar-random orthogonal null per-seed distribution (rank-matched null floor)
  fig4  Pre-registered gate satisfaction per slice x direction (read from the verdict block)
  fig5  Slice D Matched-Pair Same-Source-Answer Double-Switch & Same-Output Collapse rates

EVERY number and the verdict itself are read from the report JSON; nothing is hard-coded.
Slices with n == 0 valid pairs are annotated "no valid pairs" and never rendered as zero
bars, so the figures cannot mislead.

Usage:
  python scripts/pc06b_plot_visuals.py \
      --report ./reports/pc06b_report.json \
      --out-dir docs/figures/phase6b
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

# Condition palette (consistent across figures)
COL_FULL = "#2ea043"     # full_rigid_L7_L20 (primary entity-key transfer)
COL_SELF = "#a371f7"     # self_swap_same_layer (ceiling)
COL_L0 = "#58a6ff"       # l0_embedding_only (L0 input-embedding control)
COL_WRONG = "#f85149"    # matched_wrong_donor (deranged donor control)
COL_HAAR = "#d29922"     # haar5_full (rank-matched Haar-random null)
COL_UNP = "#6e7681"      # unpatched

# Outcome-breakdown palette (fig2)
COL_HIT = "#2ea043"        # entity_key_hit
COL_INTRUSION = "#f85149"  # source_answer_intrusion
COL_RETAIN = "#58a6ff"     # orig_retention
COL_OTHER = "#6e7681"      # other + collapse

VERDICT_COL = {"ENTITY_KEY_SUPPORTED": "#2ea043",
               "ENTITY_KEY_PARTIAL_COARSE": "#58a6ff",
               "NARROW_FACTUAL_INTERCHANGE": "#d29922",
               "BOUNDARY": "#f85149"}

DIRECTIONS = ["llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"]
SLICES = ["A", "B", "C", "D"]
SLICE_LABEL = {"A": "Slice A\nCross-Relation", "B": "Slice B\nHeld-Out Relations",
               "C": "Slice C\nSurface Aliases", "D": "Slice D\nMatched Double-Switch"}
SHORT = {"llama31-8b": "Llama-3.1\n8B", "falcon-mamba-7b": "Falcon-Mamba\n7B"}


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
        "font.size": 10,
    })


def _dir_label(pk: str) -> str:
    d, r = pk.split("->")
    return f"{SHORT.get(d, d)}\n→\n{SHORT.get(r, r)}"


def _cond(dir_res: dict, sl: str, cond: str) -> dict:
    """Condition block for (direction, slice, condition); {} if absent."""
    return (dir_res.get("slices", {}).get(sl, {}).get("conditions", {}) or {}).get(cond, {}) or {}


def _rate(dir_res: dict, sl: str, cond: str, key: str = "entity_key_hit_rate") -> float | None:
    blk = _cond(dir_res, sl, cond)
    v = blk.get(key)
    return None if v is None else float(v)


def _slice_n(dir_res: dict, sl: str) -> int:
    return int(dir_res.get("slices", {}).get(sl, {}).get("n", 0) or 0)


def plot_fig1_entity_key_vs_controls(rep: dict, out_dir: Path) -> None:
    setup_style()
    dirs = rep.get("results", {}).get("directions", {})
    active = [pk for pk in DIRECTIONS if pk in dirs and any(_slice_n(dirs[pk], sl) > 0 for sl in SLICES)]
    if not active:
        print("[fig1] no direction produced valid pairs; skipped")
        return

    fig, axes = plt.subplots(1, len(active), figsize=(8.6 * len(active), 6.4), squeeze=False)
    fig.suptitle("Phase 6b (PC-06b): Factual Entity-Key Mechanism — Entity-Key Hit Rate vs. Mandatory Controls\n"
                 "(frozen pair Llama-3.1-8B L7 ↔ Falcon-Mamba-7B L20; ZERO training on the new benchmark)",
                 fontsize=12.6, fontweight="bold", y=0.975)

    # condition order + palette + x-offsets for grouped bars
    series = [
        ("Self-Swap @ L_B (ceiling)", "self_swap_same_layer", COL_SELF),
        ("Full-Rigid L7→L20 (primary)", "full_rigid_L7_L20", COL_FULL),
        ("L0 Embedding-Only", "l0_embedding_only", COL_L0),
        ("Matched Wrong Donor", "matched_wrong_donor", COL_WRONG),
        ("5-Seed Haar Null", "haar5_full", COL_HAAR),
    ]
    w = 0.15
    x = np.arange(len(SLICES))

    for ax, pk in zip(axes[0], active):
        dir_res = dirs[pk]
        for si, (name, cond, col) in enumerate(series):
            vals = []
            for sl in SLICES:
                v = _rate(dir_res, sl, cond)
                vals.append(np.nan if v is None else 100.0 * v)
            offset = (si - 2) * w
            ax.bar(x + offset, vals, width=w, label=name, color=col,
                   edgecolor="#0d1117", linewidth=0.5)
            for xi, v in zip(x, vals):
                if not np.isnan(v):
                    ax.text(xi + offset, v + 0.6, f"{v:.0f}", ha="center", va="bottom",
                            fontsize=6.6, fontweight="bold", color=TEXT)
        # annotate n per slice
        for xi, sl in zip(x, SLICES):
            n = _slice_n(dir_res, sl)
            if n == 0:
                ax.text(xi, ax.get_ylim()[1] * 0.5, "no valid\npairs", ha="center", va="center",
                        fontsize=8, color=MUTED, style="italic")
        ax.set_xticks(x)
        ax.set_xticklabels([SLICE_LABEL[sl] for sl in SLICES], fontsize=8.4, fontweight="bold")
        ax.set_ylabel("Entity-Key Hit Rate (%)  —  output matches R₂(E_A)")
        top = np.nanmax([_rate(dir_res, sl, c) or 0.0 for _, c, _ in series for sl in SLICES] + [0.1])
        ax.set_ylim(0, max(30.0, 128.0 * top))
        ax.set_title(f"{_dir_label(pk).replace(chr(10), ' ')}\n"
                     f"map-fit rows: {dir_res.get('n_map_fit_rows', '?')}",
                     fontsize=9.8, fontweight="bold")
        ax.grid(axis="y")
        ax.legend(loc="upper right", fontsize=7.4, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "fig1_entity_key_vs_controls.png", dpi=160)
    plt.close(fig)


def plot_fig2_intrusion_and_breakdown(rep: dict, out_dir: Path) -> None:
    setup_style()
    dirs = rep.get("results", {}).get("directions", {})
    active = [pk for pk in DIRECTIONS if pk in dirs and any(_slice_n(dirs[pk], sl) > 0 for sl in SLICES)]
    if not active:
        print("[fig2] no direction produced valid pairs; skipped")
        return

    fig, axes = plt.subplots(1, len(active), figsize=(8.6 * len(active), 6.4), squeeze=False)
    fig.suptitle("Phase 6b: Outcome Breakdown of Full-Rigid Entity-Key Transfer\n"
                 "(entity-key hit vs. source-answer intrusion vs. orig retention vs. other/collapse — mutually exclusive)",
                 fontsize=12.6, fontweight="bold", y=0.975)

    x = np.arange(len(SLICES))
    for ax, pk in zip(axes[0], active):
        dir_res = dirs[pk]
        hit, intr, ret, oth = [], [], [], []
        for sl in SLICES:
            blk = _cond(dir_res, sl, "full_rigid_L7_L20")
            hit.append(100.0 * float(blk.get("entity_key_hit_rate", 0.0)))
            intr.append(100.0 * float(blk.get("source_answer_intrusion_rate", 0.0)))
            ret.append(100.0 * float(blk.get("orig_retention_rate", 0.0)))
            oth.append(100.0 * (float(blk.get("other_rate", 0.0)) + float(blk.get("collapse_rate", 0.0))))
        ax.bar(x, hit, width=0.6, label="Entity-Key Hit (R₂(E_A))", color=COL_HIT,
               edgecolor="#0d1117", linewidth=0.5)
        ax.bar(x, intr, width=0.6, bottom=hit, label="Source-Answer Intrusion (R₁(E_A))",
               color=COL_INTRUSION, edgecolor="#0d1117", linewidth=0.5)
        ax.bar(x, ret, width=0.6, bottom=np.array(hit) + np.array(intr), label="Orig Retained (R₂(E_B))",
               color=COL_RETAIN, edgecolor="#0d1117", linewidth=0.5)
        ax.bar(x, oth, width=0.6, bottom=np.array(hit) + np.array(intr) + np.array(ret),
               label="Other / Collapse", color=COL_OTHER, edgecolor="#0d1117", linewidth=0.5)
        for xi, sl in zip(x, SLICES):
            if _slice_n(dir_res, sl) == 0:
                ax.text(xi, 50, "no valid pairs", ha="center", va="center",
                        fontsize=8, color=MUTED, style="italic")
        ax.set_xticks(x)
        ax.set_xticklabels([SLICE_LABEL[sl] for sl in SLICES], fontsize=8.4, fontweight="bold")
        ax.set_ylabel("Share of valid pairs (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"{_dir_label(pk).replace(chr(10), ' ')}\nfull_rigid_L7_L20",
                     fontsize=9.8, fontweight="bold")
        ax.grid(axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.6, ncol=2)

    fig.tight_layout(rect=[0, 0.08, 1, 0.92])
    fig.savefig(out_dir / "fig2_intrusion_and_breakdown.png", dpi=160)
    plt.close(fig)


def plot_fig3_haar_null_per_seed(rep: dict, out_dir: Path) -> None:
    setup_style()
    dirs = rep.get("results", {}).get("directions", {})
    active = [pk for pk in DIRECTIONS if pk in dirs and any(_slice_n(dirs[pk], sl) > 0 for sl in SLICES)]
    if not active:
        print("[fig3] no direction produced valid pairs; skipped")
        return

    fig, axes = plt.subplots(1, len(active), figsize=(8.6 * len(active), 6.2), squeeze=False)
    fig.suptitle("Phase 6b: 5-Seed Haar-Random Orthogonal Null (rank-matched) per-seed distribution\n"
                 "(the causal-transfer floor an entity-key effect must clear; diamonds = full_rigid primary)",
                 fontsize=12.4, fontweight="bold", y=0.975)

    x = np.arange(len(SLICES))
    for ax, pk in zip(axes[0], active):
        dir_res = dirs[pk]
        for sl_i, sl in enumerate(SLICES):
            blk = _cond(dir_res, sl, "haar5_full")
            per_seed = blk.get("per_seed_rates")
            if not per_seed or _slice_n(dir_res, sl) == 0:
                continue
            ys = [100.0 * float(v) for v in per_seed]
            xs = x[sl_i] + np.linspace(-0.18, 0.18, len(ys))
            ax.scatter(xs, ys, s=30, color=COL_HAAR, zorder=5, label="Haar-5 seeds" if (sl_i, pk) == (0, pk) else None)
            mean = float(np.mean(ys))
            ax.hlines(mean, x[sl_i] - 0.22, x[sl_i] + 0.22, color=COL_HAAR, linewidth=2.0)
            full = _rate(dir_res, sl, "full_rigid_L7_L20")
            if full is not None:
                ax.scatter([x[sl_i]], [100.0 * full], marker="D", s=46, color=COL_FULL,
                           zorder=6, label="full_rigid" if (sl_i, pk) == (0, pk) else None)
                ax.text(x[sl_i], 100.0 * full + 1.4, f"{100.0 * full:.0f}%", ha="center",
                        fontsize=7.6, fontweight="bold", color=COL_FULL)
        ax.set_xticks(x)
        ax.set_xticklabels([SLICE_LABEL[sl] for sl in SLICES], fontsize=8.4, fontweight="bold")
        ax.set_ylabel("Entity-Key Hit Rate (%)")
        ax.set_title(f"{_dir_label(pk).replace(chr(10), ' ')}", fontsize=9.8, fontweight="bold")
        ax.grid(axis="y")
        ax.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "fig3_haar_null_per_seed.png", dpi=160)
    plt.close(fig)


def plot_fig4_gate_satisfaction(rep: dict, out_dir: Path) -> None:
    setup_style()
    verdict = rep.get("verdict", {})
    dir_support = verdict.get("direction_support", {})
    verdict_label = verdict.get("verdict", "UNKNOWN")
    active = [pk for pk in DIRECTIONS if pk in dir_support]
    if not active:
        print("[fig4] no direction_support in verdict; skipped")
        return

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    fig.suptitle(f"Phase 6b: Pre-registered Gate Satisfaction per Slice × Direction\n"
                 f"Overall verdict: {verdict_label}",
                 fontsize=12.4, fontweight="bold", y=0.97,
                 color=VERDICT_COL.get(verdict_label, TEXT))

    cell = {}
    for pk in active:
        slice_ok = dir_support[pk].get("slice_ok", {})
        for sl in SLICES:
            cell[(pk, sl)] = bool(slice_ok.get(sl, False))

    M = np.array([[1.0 if cell.get((pk, sl), False) else 0.0 for sl in SLICES] for pk in active])
    im = ax.imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(SLICES)))
    ax.set_xticklabels([f"Slice {sl}" for sl in SLICES], fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(active)))
    ax.set_yticklabels([_dir_label(pk).replace(chr(10), " ") for pk in active], fontsize=8.6)
    for i, pk in enumerate(active):
        for j, sl in enumerate(SLICES):
            ok = cell.get((pk, sl), False)
            ax.text(j, i, "PASS" if ok else "FAIL", ha="center", va="center",
                    fontsize=10.0, fontweight="bold",
                    color="#ffffff" if ok else "#b62324")
    ax.set_xticks(np.arange(-0.5, len(SLICES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(active), 1), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="all gates satisfied")
    ax.set_title("Green = every pre-registered gate met (ceiling share, beats L0/wrong-donor/Haar,\n"
                 "intrusion bound) for that slice in that direction", fontsize=8.8, color=MUTED)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_dir / "fig4_gate_satisfaction.png", dpi=160)
    plt.close(fig)


def plot_fig5_matched_pair_double_switch(rep: dict, out_dir: Path) -> None:
    setup_style()
    dirs = rep.get("results", {}).get("directions", {})
    active = [pk for pk in DIRECTIONS if pk in dirs and _slice_n(dirs[pk], "D") > 0]
    if not active:
        print("[fig5] no direction produced valid Slice D pairs; skipped")
        return

    fig, axes = plt.subplots(1, len(active), figsize=(8.8 * len(active), 6.2), squeeze=False)
    fig.suptitle("Phase 6b (Slice D): Matched-Pair Same-Source-Answer Double-Switch Test\n"
                 "(identical donor answer R₁(E₁)=R₁(E₂) & identical recipient prompt R₂(E_host); coarse-proxy = 0% double-switch)",
                 fontsize=12.2, fontweight="bold", y=0.975)

    cond_specs = [
        ("Self-Swap\n(ceiling)", "self_swap_same_layer", COL_SELF),
        ("Full-Rigid\n(primary)", "full_rigid_L7_L20", COL_FULL),
        ("Full-Rigid\n(_rc)", "full_rigid_L7_L20_rc", "#3fb950"),
        ("Core-256\n(PCA)", "pca_k256_L7_L20", "#79c0ff"),
        ("L0 Embed\nOnly", "l0_embedding_only", COL_L0),
        ("Same-Ans\nSibling", "matched_wrong_donor", COL_WRONG),
        ("Haar-5\nNull", "haar5_full", COL_HAAR),
    ]
    x = np.arange(len(cond_specs))
    w = 0.36

    for ax, pk in zip(axes[0], active):
        dir_res = dirs[pk]
        n_pairs = int(dir_res.get("slices", {}).get("D", {}).get("n_pairs", 0) or 0)
        ds_vals, coll_vals = [], []
        for _, cond, _ in cond_specs:
            ds = _rate(dir_res, "D", cond, "double_switch_rate")
            sc = _rate(dir_res, "D", cond, "same_output_collapse_rate")
            ds_vals.append(np.nan if ds is None else 100.0 * ds)
            coll_vals.append(np.nan if sc is None else 100.0 * sc)
        b1 = ax.bar(x - w / 2, ds_vals, width=w, color=[c for _, _, c in cond_specs],
                    edgecolor="#0d1117", linewidth=0.6, label="Double-Switch Rate (both E₁→y₁ & E₂→y₂)")
        b2 = ax.bar(x + w / 2, coll_vals, width=w, color=COL_UNP, alpha=0.72, hatch="//",
                    edgecolor="#0d1117", linewidth=0.6, label="Same-Output Collapse Rate (coarse proxy)")
        for bar, v in zip(b1, ds_vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEXT)
        for bar, v in zip(b2, coll_vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=7.0, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _, _ in cond_specs], fontsize=8.0, fontweight="bold")
        ax.set_ylabel("Share of Matched Pairs (%)")
        ax.set_ylim(0, 108)
        ax.set_title(f"{_dir_label(pk).replace(chr(10), ' ')}  (n_pairs={n_pairs})",
                     fontsize=9.8, fontweight="bold")
        ax.grid(axis="y")
        ax.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_dir / "fig5_matched_pair_double_switch.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads(Path(args.report).read_text())
    plot_fig1_entity_key_vs_controls(rep, out_dir)
    plot_fig2_intrusion_and_breakdown(rep, out_dir)
    plot_fig3_haar_null_per_seed(rep, out_dir)
    plot_fig4_gate_satisfaction(rep, out_dir)
    plot_fig5_matched_pair_double_switch(rep, out_dir)
    for p in sorted(out_dir.glob("fig*.png")):
        print("WROTE:", p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()