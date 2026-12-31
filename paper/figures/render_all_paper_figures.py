#!/usr/bin/env python3
"""Render all redesigned, cohesive vector figures for the flagship manuscript.

Primary arrays and point estimates are either read directly from archived JSON
summaries or verified at runtime via `_verify_close` against `summaries/`
(raising AssertionError on drift > 0.06 pp for percentages or > 0.15 for
interpolated k85 ranks; Fig 7 bootstrap CI whiskers reflect Table 20 since
`eval_llama31-8b.json` stores point k85 without CIs). Native 1:1 print width
(6.30 in), unified Swiss Minimalist palette and DejaVu Sans typography matching
Figure 1 (fig0_mechanism.pdf).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["mathtext.fontset"] = "dejavusans"
mpl.rcParams["axes.edgecolor"] = "#CBD5E1"
mpl.rcParams["axes.linewidth"] = 0.75

HERE = Path(__file__).resolve().parent


def _default_summaries_dir() -> Path:
    candidates = [
        HERE.parents[1] / "summaries",
        HERE.parents[2] / "release" / "platos-core" / "summaries",
        HERE.parents[2] / "summaries",
        HERE.parents[2] / "evidence",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return HERE.parents[1] / "summaries"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required summary JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_close(label: str, actual: float, expected: float, tol: float = 0.06) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(
            f"Summary verification drift for {label}: plotted={actual:.2f}, archived={expected:.2f} (tol={tol})"
        )


def _resolve_phase_dirs(summaries_dir: Path) -> tuple[Path, Path]:
    base = summaries_dir.resolve()
    p1_candidates = [
        base / "2026-12-02" / "platos-key" / "reports",
        base / "pc01",
    ]
    pc06_candidates = [
        base / "2026-12-06" / "pc06" / "reports_pc06",
        base / "pc06",
    ]
    p1_dir = next((p for p in p1_candidates if p.is_dir()), None)
    pc06_dir = next((p for p in pc06_candidates if p.is_dir()), None)
    if p1_dir is None:
        tried = ", ".join(str(p) for p in p1_candidates)
        raise FileNotFoundError(f"Could not locate Phase 1 summary JSONs (tried: {tried})")
    if pc06_dir is None:
        tried = ", ".join(str(p) for p in pc06_candidates)
        raise FileNotFoundError(f"Could not locate Phase 6 summary JSONs (tried: {tried})")
    return p1_dir, pc06_dir


# Unified Swiss Minimalist Palette
GRAPHITE = "#18181B"
CHARCOAL = "#334155"
SLATE = "#64748B"
MUTED = "#64748B"
CEIL_SLATE = "#64748B"
COBALT = "#2563EB"
COBALT_DARK = "#1D4ED8"
COBALT_BG = "#EFF6FF"
COBALT_BORDER = "#BFDBFE"
CRIMSON = "#DC2626"
CRIMSON_BG = "#FEF2F2"
CRIMSON_BORDER = "#FCA5A5"
AMBER = "#B45309"
TRACK = "#CBD5E1"
GRID = "#E2E8F0"
ZEBRA = "#F8FAFC"


def clean_ax(ax, grid_axis="x", tick_size=8.0):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=CHARCOAL, labelsize=tick_size, length=3, width=0.75)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def draw_ceiling_tick(ax, x_val: float, y: float, half_h: float = 0.24,
                      color: str = CEIL_SLATE, lw: float = 2.2, zorder: float = 3.5):
    """Crisp vertical reference marker (`|`) of exact data-row height."""
    ax.plot([x_val, x_val], [y - half_h, y + half_h], color=color, lw=lw,
            solid_capstyle="butt", zorder=zorder)


def beeswarm_offsets(
    xs: list[float],
    x_scale: float,
    y_scale: float,
    dx_thresh: float = 2.6,
    min_dist_in: float = 0.112,
    bar_xs: list[float] | None = None,
    bar_half_h: float = 0.145,
    bar_clear_in: float = 0.072,
) -> list[float]:
    """Deterministic physical-distance-aware beeswarm offsets clear of bars and neighbors."""
    order = list(np.argsort(xs))
    offsets = np.zeros(len(xs), dtype=float)
    if not order:
        return offsets.tolist()
    bars = list(bar_xs) if bar_xs else []

    def _is_clear(x: float, dy: float, placed: list[tuple[float, float]]) -> tuple[bool, float]:
        dists = [math.hypot((x - px) * x_scale, (dy - py) * y_scale) for px, py in placed]
        d_dot = min(dists) if dists else 999.0
        d_bar = 999.0
        for bx in bars:
            dx_in = abs(x - bx) * x_scale
            dy_seg = max(0.0, abs(dy) - bar_half_h) * y_scale
            d_bar = min(d_bar, math.hypot(dx_in, dy_seg))
        ok = (d_dot >= min_dist_in) and (d_bar >= bar_clear_in)
        margin = min(d_dot - min_dist_in, d_bar - bar_clear_in)
        return ok, margin

    clusters: list[list[int]] = [[order[0]]]
    for idx in order[1:]:
        if xs[idx] - xs[clusters[-1][-1]] <= dx_thresh:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    placed: list[tuple[float, float]] = []
    candidates = [0.0, 0.15, -0.15, 0.22, -0.22, 0.26, -0.26]
    pair_candidates = [(0.15, -0.15), (-0.15, 0.15), (0.22, -0.22), (-0.22, 0.22), (0.26, -0.26)]
    for cl in clusters:
        if len(cl) == 2:
            # Prefer symmetric pair offsets that also clear nearby vertical bars
            chosen_pair = None
            for dy_a, dy_b in pair_candidates:
                ok_a, _ = _is_clear(xs[cl[0]], dy_a, placed)
                ok_b, _ = _is_clear(xs[cl[1]], dy_b, placed)
                d_ab = math.hypot((xs[cl[0]] - xs[cl[1]]) * x_scale, (dy_a - dy_b) * y_scale)
                if ok_a and ok_b and d_ab >= min_dist_in:
                    chosen_pair = (dy_a, dy_b)
                    break
            if chosen_pair is not None:
                for idx, dy in zip(cl, chosen_pair):
                    offsets[idx] = dy
                    placed.append((xs[idx], dy))
                continue

        # Place points closest to a vertical bar first so they claim clean ±y offsets
        cl_ordered = sorted(
            cl,
            key=lambda i: min((abs(xs[i] - bx) for bx in bars), default=999.0),
        )
        for idx in cl_ordered:
            x = xs[idx]
            chosen = candidates[0]
            best_margin = -999.0
            for dy in candidates:
                ok, margin = _is_clear(x, dy, placed)
                if ok:
                    chosen = dy
                    break
                if margin > best_margin:
                    best_margin = margin
                    chosen = dy
            offsets[idx] = chosen
            placed.append((x, chosen))
    return offsets.tolist()


# =============================================================================
# FIGURE 2: 7-Paradigm Architecture Overview + Masked Diffusion Context Control
# =============================================================================
def build_fig2_arch_universality(summaries_dir: Path):
    p1_dir, pc06_dir = _resolve_phase_dirs(summaries_dir)
    pc06_pt = _load_json(pc06_dir / "pc06_alien_report.json")["pairs_table"]
    pc09_dir = summaries_dir.resolve() / "pc09"
    pc16_dir = summaries_dir.resolve() / "pc16"
    pc16_pt = _load_json(pc16_dir / "pc16_ultra_alien_report.json")["pairs_table"]

    def _p1_row(lbl: str, fname: str) -> tuple[str, float, float, float]:
        tr = _load_json(p1_dir / fname)["test_results"]
        return (
            lbl,
            tr["full_rank_transfer"]["donor_flip_rate"] * 100.0,
            tr["self_swap_ceiling"]["donor_flip_rate"] * 100.0,
            tr["random_rotation_floor"]["donor_flip_rate"] * 100.0,
        )

    def _pc06_row(lbl: str, key: str) -> tuple[str, float, float, float]:
        entry = pc06_pt[key]
        return (
            lbl,
            entry["gate_raw"]["flip_rate"] * 100.0,
            entry["gate_raw"]["self_at_lb"] * 100.0,
            entry["plot_data"]["haar5_mean_flip"] * 100.0,
        )

    def _pc09_moe_row(lbl: str, donor: str, recip: str) -> tuple[str, float, float, float]:
        ev = _load_json(pc09_dir / f"eval_{recip}.json")["pairs"][f"{donor}->{recip}"]["conditions"]["joint"]
        m = ev["methods"]
        haar5 = sum(m[f"haar_full_s{i}"]["flip_rate"] for i in range(5)) / 5.0
        return (
            lbl,
            m["full_rigid"]["flip_rate"] * 100.0,
            m["self_at_lb"]["flip_rate"] * 100.0,
            haar5 * 100.0,
        )

    def _pc16_row(lbl: str, key: str) -> tuple[str, float, float, float]:
        pd = pc16_pt[key]["plot_data"]
        return (
            lbl,
            pd["methods"]["full_rigid"] * 100.0,
            pd["methods"]["self_at_lb"] * 100.0,
            pd["haar5_mean_flip"] * 100.0,
        )

    paradigms = [
        (
            "Dense Transformers\n(Llama · Mistral · Qwen)",
            CHARCOAL,
            [
                _p1_row("M→L", "mistral-7b-v03_to_llama31-8b.json"),
                _p1_row("L→Q", "llama31-8b_to_qwen25-7b.json"),
                _p1_row("Q→L", "qwen25-7b_to_llama31-8b.json"),
                _p1_row("Q→M", "qwen25-7b_to_mistral-7b-v03.json"),
            ],
            "70–91%",
        ),
        (
            "GeGLU Transformer\n(Gemma-2-9B)",
            CHARCOAL,
            [
                _pc06_row("G→L", "gemma2-9b->llama31-8b"),
                _pc06_row("M→G", "mistral-7b-v03->gemma2-9b"),
                _pc06_row("G→M", "gemma2-9b->mistral-7b-v03"),
                _pc06_row("L→G", "llama31-8b->gemma2-9b"),
                _pc06_row("G→Q", "gemma2-9b->qwen25-7b"),
                _pc06_row("Q→G", "qwen25-7b->gemma2-9b"),
            ],
            "79–95%",
        ),
        (
            "128-Expert Sparse MoE\n(Qwen3-30B-A3B)",
            CHARCOAL,
            [
                _pc09_moe_row("L→MoE", "llama31-8b", "qwen3-30b-a3b-base"),
                _pc09_moe_row("M→MoE", "mistral-7b-v03", "qwen3-30b-a3b-base"),
                _pc09_moe_row("Q→MoE", "qwen25-7b", "qwen3-30b-a3b-base"),
                _pc09_moe_row("MoE→L", "qwen3-30b-a3b-base", "llama31-8b"),
                _pc09_moe_row("MoE→M", "qwen3-30b-a3b-base", "mistral-7b-v03"),
                _pc09_moe_row("MoE→Q", "qwen3-30b-a3b-base", "qwen25-7b"),
            ],
            "64–90%",
        ),
        (
            "Pure 64L SSM (0% attn)\n(Falcon-Mamba-7B)",
            COBALT,
            [
                _pc06_row("G→Ma", "gemma2-9b->falcon-mamba-7b"),
                _pc06_row("L→Ma", "llama31-8b->falcon-mamba-7b"),
                _pc06_row("M→Ma", "mistral-7b-v03->falcon-mamba-7b"),
                _pc06_row("Q→Ma", "qwen25-7b->falcon-mamba-7b"),
                _pc06_row("Ma→L", "falcon-mamba-7b->llama31-8b"),
                _pc06_row("Ma→G", "falcon-mamba-7b->gemma2-9b"),
                _pc06_row("Ma→Q", "falcon-mamba-7b->qwen25-7b"),
                _pc06_row("Ma→M", "falcon-mamba-7b->mistral-7b-v03"),
            ],
            "76–88%",
        ),
        (
            "Gated RNN (0% attn)\n(xLSTM-7B)",
            COBALT,
            [
                _pc16_row("M→xL", "mistral-7b-v03->xlstm-7b"),
                _pc16_row("Q→xL", "qwen25-7b->xlstm-7b"),
                _pc16_row("L→xL", "llama31-8b->xlstm-7b"),
                _pc16_row("xL→L", "xlstm-7b->llama31-8b"),
                _pc16_row("xL→Q", "xlstm-7b->qwen25-7b"),
                _pc16_row("xL→M", "xlstm-7b->mistral-7b-v03"),
            ],
            "45–118%",
        ),
        (
            "Delta-Rule RNN (0% attn)\n(RWKV-7-7.2B)",
            COBALT,
            [
                _pc16_row("M→RW", "mistral-7b-v03->rwkv7-7b"),
                _pc16_row("L→RW", "llama31-8b->rwkv7-7b"),
                _pc16_row("Q→RW", "qwen25-7b->rwkv7-7b"),
                _pc16_row("RW→Q", "rwkv7-7b->qwen25-7b"),
                _pc16_row("RW→L", "rwkv7-7b->llama31-8b"),
                _pc16_row("RW→M", "rwkv7-7b->mistral-7b-v03"),
            ],
            "59–102%",
        ),
        (
            "Masked Diffusion (bidir.)\n(LLaDA-8B-Base)",
            CRIMSON,
            [
                _pc16_row("LD→Q", "llada-8b->qwen25-7b"),
                _pc16_row("LD→L", "llada-8b->llama31-8b"),
                _pc16_row("LD→M", "llada-8b->mistral-7b-v03"),
                _pc16_row("L→LD", "llama31-8b->llada-8b"),
                _pc16_row("Q→LD", "qwen25-7b->llada-8b"),
                _pc16_row("M→LD", "mistral-7b-v03->llada-8b"),
            ],
            "69–167%*",
        ),
    ]

    # Verify right-hand % self range labels match the dynamically loaded rows
    for p_name, _, p_rows, pct_lbl in paradigms:
        pcts = [100.0 * r[1] / r[2] for r in p_rows]
        lo_exp, hi_exp = int(round(min(pcts))), int(round(max(pcts)))
        star = "*" if pct_lbl.endswith("*") else ""
        expected_lbl = f"{lo_exp}–{hi_exp}%{star}"
        if pct_lbl != expected_lbl:
            raise AssertionError(
                f"Fig 2a % self label mismatch for {p_name!r}: label={pct_lbl!r}, computed={expected_lbl!r}"
            )

    fig_w, fig_h = 6.30, 6.20
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    # Identical wide plot frame for Panels a & b; ~0.50 in whitespace between a x-label and b title
    ax1 = fig.add_axes([0.255, 0.448, 0.575, 0.436])
    ax2 = fig.add_axes([0.255, 0.072, 0.575, 0.220])

    # ---- Panel a: Range & True Beeswarm Strip Plot ----
    clean_ax(ax1, "x", tick_size=8.0)
    y_pos = np.arange(len(paradigms))[::-1]
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    xlim1 = (-2.5, 62.0)
    ylim1 = (-0.56, 6.66)
    x_scale1 = (0.575 * fig_w) / (xlim1[1] - xlim1[0])
    y_scale1 = (0.436 * fig_h) / (ylim1[1] - ylim1[0])

    for idx, y in enumerate(y_pos):
        if idx % 2 == 1:
            ax1.axhspan(y - 0.48, y + 0.48, color=ZEBRA, zorder=0)

    ax1.axvspan(0, 6.0, color=CRIMSON_BG, alpha=0.85, zorder=0.5)
    ax1.text(3.0, 6.48, "Nulls", ha="center", va="bottom", fontsize=7.6, color=CRIMSON, fontweight="bold")
    ax1.axhline(3.5, color=TRACK, ls="--", lw=0.8, zorder=1)
    ax1.axhline(0.5, color=TRACK, ls="--", lw=0.8, zorder=1)

    # Single crisp right-hand column (% self)
    col_x = 1.245
    ax1.text(col_x, 6.50, "% self", transform=t1, ha="right", va="bottom",
             fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
    ax1.plot([1.03, col_x], [6.36, 6.36], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for idx, (label, col, pairs, self_txt) in enumerate(paradigms):
        y = y_pos[idx]
        rigids = [p[1] for p in pairs]
        selfs = [p[2] for p in pairs]
        rands = [p[3] for p in pairs]

        mean_self = float(np.mean(selfs))
        mean_rand = float(np.mean(rands))
        r_min, r_max, r_mean = min(rigids), max(rigids), float(np.mean(rigids))

        ax1.plot([mean_rand, mean_self], [y, y], color=TRACK, lw=1.8, zorder=1.8)
        ax1.plot([r_min, r_max], [y, y], color=col, lw=3.2, alpha=0.28, solid_capstyle="round", zorder=2.4)
        draw_ceiling_tick(ax1, mean_self, y, half_h=0.145, color=CEIL_SLATE, lw=2.0, zorder=2.7)
        draw_ceiling_tick(ax1, r_mean, y, half_h=0.145, color=CHARCOAL, lw=1.9, zorder=2.8)

        dy_offs = beeswarm_offsets(
            rigids, x_scale1, y_scale1,
            dx_thresh=2.4, min_dist_in=0.092,
            bar_xs=[r_mean, mean_self], bar_half_h=0.140, bar_clear_in=0.062,
        )
        ax1.scatter(rigids, y + np.array(dy_offs), s=21, color=col,
                    edgecolors="white", linewidths=0.60, zorder=4.4)
        ax1.scatter([mean_rand], [y], s=26, marker="D", color=CRIMSON,
                    edgecolors="white", linewidths=0.65, zorder=4.8)

        txt_col = CRIMSON if col == CRIMSON else (COBALT_DARK if col == COBALT else CHARCOAL)
        fw = "bold" if col in (COBALT, CRIMSON) else "normal"
        ax1.text(col_x, y, self_txt, transform=t1, ha="right", va="center",
                 fontsize=8.2, color=txt_col, fontweight=fw, clip_on=False)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[0] for p in paradigms], fontsize=8.1, color=GRAPHITE)
    ax1.set_xlim(*xlim1)
    ax1.set_xticks([0, 15, 30, 45, 60])
    ax1.set_ylim(*ylim1)
    ax1.set_xlabel("Held-out factual flip rate (%) — 42 directed pairs  (*incoming self-swap 7–18%)",
                   fontsize=8.0, color=CHARCOAL, labelpad=4)

    fig.text(0.015, 0.968, "a  Rigid factual transfer across seven neural architectures",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    handles1 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.3, mfc=CHARCOAL, mec="white", mew=0.6, label="Attention / MoE"),
        Line2D([0], [0], ls="none", marker="o", ms=5.3, mfc=COBALT, mec="white", mew=0.6, label="0%-Attn SSM / RNN"),
        Line2D([0], [0], ls="none", marker="o", ms=5.3, mfc=CRIMSON, mec="white", mew=0.6, label="Masked diffusion"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, color=CHARCOAL, mew=2.0, label="Row mean"),
        Line2D([0], [0], ls="none", marker="|", ms=7.2, color=CEIL_SLATE, mew=2.0, label="Mean self-swap"),
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", mew=0.6, label="Random null"),
    ]
    fig.legend(handles=handles1, loc="upper center", bbox_to_anchor=(0.49, 0.952), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=1.15, labelspacing=0.30)

    # ---- Panel b: Horizontal Dumbbell Drop Plot (verified against pc16 summaries) ----
    clean_ax(ax2, "x", tick_size=8.0)
    def _llada_ctx(label: str, key: str, note: str, col: str):
        r_slug = key.split("->")[1]
        ev = _load_json(pc16_dir / f"eval_{r_slug}.json")["pairs"][key]
        fr, po, emb = ev["full_rigid"], ev["llada_prefix_only"], ev["l0_embed"]
        full_v = round(fr["flip_rate"] * 100.0, 1)
        pref_v = round(po["flip_rate"] * 100.0, 1)
        emb_v = round(emb["flip_rate"] * 100.0, 1)
        drop_pp = (fr["n_flip"] - po["n_flip"]) / fr["n_pairs"] * 100.0
        return (label, full_v, pref_v, emb_v, f"−{drop_pp:.1f} pp", note, col)

    rows = [
        _llada_ctx("LLaDA (L28) → Qwen-7B", "llada-8b->qwen25-7b", "p = 8.3×10⁻³²", CRIMSON),
        _llada_ctx("LLaDA (L28) → Mistral-7B", "llada-8b->mistral-7b-v03", "p = 7.2×10⁻¹⁸", CRIMSON),
        _llada_ctx("LLaDA (L25) → Llama-8B", "llada-8b->llama31-8b", "Emb = 25.3%", SLATE),
    ]
    yb = np.arange(len(rows))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    for idx, y in enumerate(yb):
        if idx % 2 == 1:
            ax2.axhspan(y - 0.47, y + 0.47, color=ZEBRA, zorder=0)

    b_col = 1.245
    ax2.text(b_col, 2.52, "McNemar p / Emb", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.02, b_col], [2.38, 2.38], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, full_v, pref_v, l0_v, delta_txt, note_txt, dcol) in enumerate(rows):
        y = yb[i]
        ax2.annotate(
            "", xy=(pref_v + 0.9, y), xytext=(full_v - 0.9, y),
            arrowprops=dict(arrowstyle="-|>", color=dcol, lw=1.65, mutation_scale=9.5, shrinkA=0, shrinkB=0),
            zorder=3.0,
        )
        # Place the input-embedding pointer cleanly below the main arrow track so zero collision occurs
        ax2.scatter([l0_v], [y - 0.30], s=36, marker="^", color=CRIMSON,
                    edgecolors="white", linewidths=0.55, zorder=4.2)
        ax2.scatter([full_v], [y], s=44, color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
        ax2.scatter([pref_v], [y], s=44, color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.6)

        mid_x = 0.5 * (full_v + pref_v)
        ax2.text(mid_x, y + 0.22, delta_txt, ha="center", va="bottom",
                 fontsize=8.1, color=dcol, fontweight="bold", zorder=5.0)

        ax2.text(b_col, y, note_txt, transform=t2, ha="right", va="center",
                 fontsize=8.1, color=dcol, fontweight="bold" if dcol == CRIMSON else "normal", clip_on=False)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.5, 50)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_ylim(-0.68, 2.72)
    ax2.set_xlabel("Held-out factual flip rate (%) at validation donor layer (L25/L28)", fontsize=8.4, color=CHARCOAL, labelpad=4)

    fig.text(0.015, 0.332, "b  Masked diffusion: removing downstream context reduces LLaDA transfer",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    handles2 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.3, mfc=CHARCOAL, mec="white", mew=0.6, label="Full prompt (+ [MASK])"),
        Line2D([0], [0], ls="none", marker="o", ms=5.3, mfc=COBALT, mec="white", mew=0.6, label="Subject prefix only"),
        Line2D([0], [0], ls="none", marker="^", ms=6.0, mfc=CRIMSON, mec="white", mew=0.55, label="Input embeddings (Emb)"),
    ]
    fig.legend(handles=handles2, loc="upper left", bbox_to_anchor=(0.015, 0.316), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=1.05)

    out = HERE / "fig_arch_universality.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3: 66-Fold Scale Ladder (0.5B -> 32B) & 128-Expert Sparse MoE
# =============================================================================
def build_fig3_scale_and_moe(summaries_dir: Path):
    pc09_dir = summaries_dir.resolve() / "pc09"

    def _row(lbl: str, donor: str, recip: str, show_aff: bool = False):
        ev = _load_json(pc09_dir / f"eval_{recip}.json")["pairs"][f"{donor}->{recip}"]["conditions"]["joint"]
        m = ev["methods"]
        self_v = round(m["self_at_lb"]["flip_rate"] * 100.0, 1)
        rig_v = round(m["full_rigid"]["flip_rate"] * 100.0, 1)
        k256_v = round(m["pca_k256"]["flip_rate"] * 100.0, 1)
        aff_v = round(m["affine"]["flip_rate"] * 100.0, 1) if show_aff else None
        rand_v = round(sum(m[f"haar_full_s{i}"]["flip_rate"] for i in range(5)) / 5.0 * 100.0, 1)
        pct = round(100.0 * m["full_rigid"]["flip_rate"] / m["self_at_lb"]["flip_rate"])
        return (lbl, self_v, rig_v, k256_v, aff_v, rand_v, f"{rig_v:.1f}%", f"({pct:d}%)")

    dense_rows = [
        _row("Llama-8B → Qwen-32B*", "llama31-8b", "qwen25-32b"),
        _row("Llama-8B → Qwen-14B*", "llama31-8b", "qwen25-14b"),
        _row("Qwen-14B → Llama-8B*", "qwen25-14b", "llama31-8b"),
        _row("Qwen-32B → Llama-8B*", "qwen25-32b", "llama31-8b"),
        _row("Qwen-0.5B → 32B (66×)", "qwen25-05b", "qwen25-32b"),
        _row("Qwen-0.5B → 14B (part.)", "qwen25-05b", "qwen25-14b"),
    ]
    moe_rows = [
        _row("Llama-8B → 30B-MoE*", "llama31-8b", "qwen3-30b-a3b-base"),
        _row("Mistral-7B → 30B-MoE*", "mistral-7b-v03", "qwen3-30b-a3b-base"),
        _row("Qwen-7B → 30B-MoE*", "qwen25-7b", "qwen3-30b-a3b-base"),
        _row("30B-MoE → Llama-8B*", "qwen3-30b-a3b-base", "llama31-8b", show_aff=True),
    ]

    fig = plt.figure(figsize=(6.30, 5.60), dpi=300)
    # Shared x-axis at bottom of Panel b; ~0.48 in clear gap between ax1 bottom and Panel b title
    ax1 = fig.add_axes([0.265, 0.480, 0.555, 0.394])
    ax2 = fig.add_axes([0.265, 0.088, 0.555, 0.270])

    fig.text(0.015, 0.968, "a  Dense scale ladder across a 66-fold parameter span (0.5B to 32B)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.382, "b  128-expert Sparse Mixture-of-Experts (Qwen3-30B-A3B, 8/128 active)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    leg_h = [
        Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=CHARCOAL, mec="white", mew=0.6, label="Untruncated rigid"),
        Line2D([0], [0], ls="none", marker="s", ms=5.1, mfc=COBALT, mec="white", mew=0.6, label="Rank k=256"),
        Line2D([0], [0], ls="none", marker="|", ms=7.6, color=CEIL_SLATE, mew=2.1, label="Self-swap"),
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", mew=0.6, label="Random null"),
        Line2D([0], [0], ls="none", marker="^", ms=5.6, mfc="white", mec=AMBER, mew=1.4, label="Ridge-Affine (Holm p < 0.05)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.495, 0.952), ncol=3,
               frameon=False, fontsize=7.9, handletextpad=0.32, columnspacing=0.95, labelspacing=0.28)

    for ax, rows, is_top in [(ax1, dense_rows, True), (ax2, moe_rows, False)]:
        clean_ax(ax, "x", tick_size=8.0)
        ys = np.arange(len(rows))[::-1]
        tf = blended_transform_factory(ax.transAxes, ax.transData)

        for i, (lbl, self_v, rig_v, k256_v, aff_v, rand_v, rig_s, pct_s) in enumerate(rows):
            y = ys[i]
            is_66x = "(66×)" in lbl
            if is_66x:
                ax.axhspan(y - 0.45, y + 0.45, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.6, zorder=0.2)
            elif i % 2 == 1:
                ax.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

            ax.plot([rand_v, self_v], [y, y], color=TRACK, lw=2.0, zorder=1.8)
            draw_ceiling_tick(ax, self_v, y, half_h=0.25, color=CEIL_SLATE, lw=2.2, zorder=3.0)
            ax.scatter([rand_v], [y], s=30, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.0)

            # Separate close Untruncated rigid vs Rank k=256 cleanly on sub-lanes when within 2.5 pp
            if abs(rig_v - k256_v) < 2.5:
                y_rig, y_k256 = y + 0.13, y - 0.13
            else:
                y_rig, y_k256 = y, y

            ax.scatter([rig_v], [y_rig], s=44, marker="o", color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
            ax.scatter([k256_v], [y_k256], s=34, marker="s", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.7)

            if aff_v is not None:
                ax.scatter([aff_v], [y], s=44, marker="^", facecolors="white", edgecolors=AMBER, linewidths=1.45, zorder=5.0)
                if "30B-MoE → Llama-8B" in lbl:
                    ax.plot([rig_v, aff_v], [y + 0.22, y + 0.22], color=AMBER, lw=1.05, zorder=4.8)
                    ax.text(0.5 * (rig_v + aff_v), y + 0.27, "+5.8 pp", ha="center", va="bottom",
                            fontsize=7.8, color=AMBER, fontweight="bold")

            tcol = COBALT_DARK if is_66x else CHARCOAL
            fw = "bold" if (is_66x or "→ Qwen-32B" in lbl or "→ 30B-MoE" in lbl) else "normal"
            ax.text(1.155, y, rig_s, transform=tf, ha="right", va="center",
                    fontsize=8.0, color=tcol, fontweight=fw, clip_on=False)
            ax.text(1.310, y, pct_s, transform=tf, ha="right", va="center",
                    fontsize=8.0, color=COBALT_DARK if is_66x else MUTED, fontweight=fw, clip_on=False)

        if is_top:
            ax.text(1.155, len(rows) - 0.36, "Rigid", transform=tf, ha="right", va="bottom",
                    fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
            ax.text(1.310, len(rows) - 0.36, "(% self)", transform=tf, ha="right", va="bottom",
                    fontsize=8.0, fontweight="bold", color=MUTED, clip_on=False)
            ax.plot([1.05, 1.310], [len(rows) - 0.48, len(rows) - 0.48], transform=tf, color=GRID, lw=0.8, clip_on=False)

        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=GRAPHITE)
        ax.set_xlim(-2.5, 58)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_ylim(-0.62, len(rows) - 0.34)

    ax1.tick_params(labelbottom=False)
    ax2.set_xlabel("Held-out factual flip rate (%) — fitted on jointly recalled training pairs",
                   fontsize=8.5, color=CHARCOAL, labelpad=5)

    out = HERE / "fig4_scale_ladder.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 4: Zero-Text Symbolic Knowledge Graph -> Live Neural Models
# =============================================================================
def build_fig4_symbolic_kg(summaries_dir: Path):
    pc17 = _load_json(summaries_dir.resolve() / "pc17" / "pc17_symbolic_kg_report.json")
    pc17b = _load_json(summaries_dir.resolve() / "pc17" / "pc17b_addendum_report.json")

    def _causal_row(lbl: str, arms: dict):
        return (
            lbl,
            round(arms["arm1_neural_ceiling"]["donor_flip_rate"] * 100.0, 1),
            round(arms["arm2a_s_rotate_rigid"]["donor_flip_rate"] * 100.0, 1),
            round(arms["arm2s_s_spec_rigid"]["donor_flip_rate"] * 100.0, 1),
            round(arms["arm2c_s_rotate_no_cf_rel"]["donor_flip_rate"] * 100.0, 1),
            round(arms["arm4b_c_perm_strat"]["donor_flip_rate"] * 100.0, 1),
        )

    causal_rows = [
        _causal_row("Llama-3.1-8B (L7)", pc17["causal_models"]["llama31-8b"]["arms"]),
        _causal_row("Mistral-7B (L9)", pc17["causal_models"]["mistral-7b-v03"]["arms"]),
        _causal_row("Qwen2.5-7B (L12)", pc17["causal_models"]["qwen25-7b"]["arms"]),
        _causal_row("Falcon-Mamba (L20, SSM)*", pc17b["check_b_falcon_mamba_ssm"]["arms"]),
    ]
    # Panel b uses the rounded five-model mean stratified null (6.7% in both regimes, Table 26).
    # (label, rot_rega, svd_rega, rot_regb, svd_regb, null)
    ret_rows = [
        ("Llama-3.1-8B (L7)", 59.0, 57.5, 33.6, 44.1, 6.7),
        ("Mistral-7B (L9)", 55.9, 54.5, 33.3, 42.5, 6.7),
        ("Gemma-2-9B (L22, GeGLU)", 54.5, 53.6, 32.4, 41.9, 6.7),
        ("Falcon-Mamba (L20, SSM)", 53.0, 52.8, 31.8, 41.4, 6.7),
        ("Qwen2.5-7B (L12)", 50.0, 49.5, 30.7, 39.3, 6.7),
    ]
    # Verify Panel b retrieval values and 5-model mean stratified null against geometry_report (k=256)
    geom = pc17["geometry_report"]
    pw_a = geom["regime_a"]["by_k"]["256"]["pairwise_retrieval"]
    pw_b = geom["regime_b"]["by_k"]["256"]["pairwise_retrieval"]
    mkeys_5 = ["llama31-8b", "mistral-7b-v03", "gemma2-9b", "falcon-mamba-7b", "qwen25-7b"]
    strat_mean_a = float(np.mean([pw_a["C_perm_strat"][m]["rigid_within_rel"]["r5"] * 100.0 for m in mkeys_5]))
    strat_mean_b = float(np.mean([pw_b["C_perm_strat"][m]["rigid_within_rel"]["r5"] * 100.0 for m in mkeys_5]))
    for (lbl, r_a, s_a, r_b, s_b, null_v), mkey in zip(ret_rows, mkeys_5):
        _verify_close(f"fig4b {mkey} rot_a", r_a, pw_a["S_RotatE"][mkey]["rigid_within_rel"]["r5"] * 100.0)
        _verify_close(f"fig4b {mkey} svd_a", s_a, pw_a["S_Spec"][mkey]["rigid_within_rel"]["r5"] * 100.0)
        _verify_close(f"fig4b {mkey} rot_b", r_b, pw_b["S_RotatE"][mkey]["rigid_within_rel"]["r5"] * 100.0)
        _verify_close(f"fig4b {mkey} svd_b", s_b, pw_b["S_Spec"][mkey]["rigid_within_rel"]["r5"] * 100.0)
        _verify_close(f"fig4b {mkey} strat_null_a", null_v, strat_mean_a)
        _verify_close(f"fig4b {mkey} strat_null_b", null_v, strat_mean_b)

    fig = plt.figure(figsize=(6.30, 6.50), dpi=300)
    ax1 = fig.add_axes([0.270, 0.628, 0.426, 0.228])
    ax2 = fig.add_axes([0.270, 0.184, 0.426, 0.286])
    ax_q = fig.add_axes([0.020, 0.014, 0.960, 0.076])

    leg_h = [
        Line2D([0], [0], ls="none", marker="s", ms=5.2, mfc=CHARCOAL, mec="white", mew=0.6, label="RotatE rigid O(256) (Reg. A)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.4, mfc=COBALT, mec="white", mew=0.6, label="Zero-gradient SVD (Reg. A)"),
        Line2D([0], [0], ls="none", marker="|", ms=7.6, color=CEIL_SLATE, mew=2.1, label="Neural-to-neural ref. (Panel a)"),
        Line2D([0], [0], ls="none", marker="s", ms=5.2, mfc="white", mec=CHARCOAL, mew=1.45, label="RotatE Reg. B (0% target rels)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.4, mfc="white", mec=COBALT, mew=1.45, label="SVD Reg. B (retrieval only)"),
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", mew=0.6, label="Stratified null"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 0.990), ncol=3,
               frameon=False, fontsize=7.6, handletextpad=0.30, columnspacing=0.80, labelspacing=0.32)

    sub_dy = 0.155

    # ---- Panel a: Causal flips ----
    fig.text(0.015, 0.896, "a  Zero-text Wikidata rewrites live neural completions (n = 500, 0.0–0.4% collapse)",
             fontsize=9.4, fontweight="bold", color=GRAPHITE)
    clean_ax(ax1, "x", tick_size=8.0)
    y1 = np.arange(len(causal_rows))[::-1]
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    col1, col2 = 1.320, 1.670
    ax1.text(col1, 3.55, "RotatE / SVD", transform=t1, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=MUTED, clip_on=False)
    ax1.text(col2, 3.55, "(% ref.)", transform=t1, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=MUTED, clip_on=False)
    ax1.plot([1.05, col2], [3.41, 3.41], transform=t1, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, ref_v, rot_v, svd_v, rot_regb_v, null_v) in enumerate(causal_rows):
        y = y1[i]
        is_ssm = "Mamba" in lbl
        if is_ssm:
            ax1.axhspan(y - 0.45, y + 0.45, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.65, zorder=0.2)
        elif i % 2 == 1:
            ax1.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        # Split cleanly from stratified null to upper RotatE lane (Reg. B -> Reg. A) & lower SVD lane (Reg. A)
        ax1.plot([null_v, null_v], [y - sub_dy, y + sub_dy], color=TRACK, lw=1.2, zorder=1.8)
        ax1.plot([null_v, rot_v], [y + sub_dy, y + sub_dy], color="#94A3B8", lw=1.2, zorder=2.0)
        ax1.plot([null_v, svd_v], [y - sub_dy, y - sub_dy], color="#93C5FD", lw=1.2, zorder=2.0)
        ax1.plot([rot_v, ref_v], [y + sub_dy, y + sub_dy], color=TRACK, lw=1.1, ls=":", zorder=1.8)
        ax1.plot([svd_v, ref_v], [y - sub_dy, y - sub_dy], color=TRACK, lw=1.1, ls=":", zorder=1.8)
        draw_ceiling_tick(ax1, ref_v, y, half_h=0.26, color=CEIL_SLATE, lw=2.2, zorder=3.0)

        ax1.scatter([null_v], [y], s=28, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.8)
        ax1.scatter([rot_regb_v], [y + sub_dy], s=32, marker="s", facecolors="white", edgecolors=CHARCOAL, linewidths=1.45, zorder=4.4)
        ax1.scatter([rot_v], [y + sub_dy], s=34, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.65, zorder=4.6)
        ax1.scatter([svd_v], [y - sub_dy], s=34, marker="o", color=COBALT, edgecolors="white", linewidths=0.65, zorder=4.6)

        pct_r = 100.0 * rot_v / ref_v
        pct_s = 100.0 * svd_v / ref_v
        col = COBALT_DARK if is_ssm else CHARCOAL
        fw = "bold" if is_ssm else "normal"
        ax1.text(col1, y, f"{rot_v:.1f} / {svd_v:.1f}%", transform=t1, ha="right", va="center",
                 fontsize=7.8, color=col, fontweight=fw, clip_on=False)
        ax1.text(col2, y, f"({pct_r:.0f} / {pct_s:.0f}%)", transform=t1, ha="right", va="center",
                 fontsize=7.8, color=COBALT_DARK if is_ssm else MUTED, fontweight=fw, clip_on=False)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in causal_rows], fontsize=8.2, color=GRAPHITE)
    ax1.set_xlim(-2.0, 38)
    ax1.set_xticks([0, 10, 20, 30])
    ax1.set_ylim(-0.62, 3.74)
    ax1.set_xlabel("Blind-test factual flip rate (%)  (*post-hoc uncached pure-SSM)",
                   fontsize=8.2, color=CHARCOAL, labelpad=4)

    # ---- Panel b: Geometric retrieval R@5 ----
    fig.text(0.015, 0.498, "b  Rigid O(256) geometric retrieval across five models (n = 2,882)",
             fontsize=9.4, fontweight="bold", color=GRAPHITE)
    clean_ax(ax2, "x", tick_size=8.0)
    y2 = np.arange(len(ret_rows))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    ax2.text(col1, 4.56, "RotatE / SVD", transform=t2, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=MUTED, clip_on=False)
    ax2.text(col2, 4.56, "(Reg. B)", transform=t2, ha="right", va="bottom",
             fontsize=7.8, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.05, col2], [4.42, 4.42], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, rot_v, svd_v, rot_regb_v, svd_regb_v, null_v) in enumerate(ret_rows):
        y = y2[i]
        if i % 2 == 1:
            ax2.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax2.plot([null_v, null_v], [y - sub_dy, y + sub_dy], color=TRACK, lw=1.2, zorder=1.8)
        ax2.plot([null_v, rot_v], [y + sub_dy, y + sub_dy], color="#94A3B8", lw=1.2, zorder=2.0)
        ax2.plot([null_v, svd_v], [y - sub_dy, y - sub_dy], color="#93C5FD", lw=1.2, zorder=2.0)

        ax2.scatter([null_v], [y], s=28, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.8)
        ax2.scatter([rot_regb_v], [y + sub_dy], s=32, marker="s", facecolors="white", edgecolors=CHARCOAL, linewidths=1.45, zorder=4.4)
        ax2.scatter([svd_regb_v], [y - sub_dy], s=34, marker="o", facecolors="white", edgecolors=COBALT, linewidths=1.45, zorder=4.4)
        ax2.scatter([rot_v], [y + sub_dy], s=34, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.65, zorder=4.6)
        ax2.scatter([svd_v], [y - sub_dy], s=34, marker="o", color=COBALT, edgecolors="white", linewidths=0.65, zorder=4.6)

        ax2.text(col1, y, f"{rot_v:.1f} / {svd_v:.1f}%", transform=t2, ha="right", va="center",
                 fontsize=7.8, color=CHARCOAL, clip_on=False)
        ax2.text(col2, y, f"({rot_regb_v:.1f} / {svd_regb_v:.1f}%)", transform=t2, ha="right", va="center",
                 fontsize=7.6, color=MUTED, clip_on=False)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in ret_rows], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-2.5, 65)
    ax2.set_xticks([0, 15, 30, 45, 60])
    ax2.set_ylim(-0.62, 4.74)
    ax2.set_xlabel("Held-out within-relation retrieval R@5 (%)", fontsize=8.4, color=CHARCOAL, labelpad=4)

    # ---- Bottom Verbatim Stan Musial Callout Card ----
    ax_q.set_xlim(0, 1)
    ax_q.set_ylim(0, 1)
    ax_q.axis("off")
    ax_q.add_patch(FancyBboxPatch((0.0, 0.04), 1.0, 0.92,
                                  boxstyle="round,pad=0,rounding_size=0.08",
                                  facecolor=COBALT_BG, edgecolor=COBALT_BORDER, linewidth=0.9))
    ax_q.text(0.018, 0.70,
              'Verbatim SVD → pure-SSM Falcon-Mamba-7B (matches Llama)  |  "Stan Musial is a professional"',
              ha="left", va="center", fontsize=7.8, fontweight="bold", color=GRAPHITE)
    t_nat = ax_q.text(0.018, 0.27,
                      'Native: " baseball player who has played for"',
                      ha="left", va="center", fontsize=7.7, color=SLATE)
    t_pat = ax_q.text(0.982, 0.27,
                      'Patched: " basketball player who has played for"',
                      ha="right", va="center", fontsize=7.7, fontweight="bold", color=COBALT_DARK)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = ax_q.transData.inverted()
    nat_x1 = inv.transform(t_nat.get_window_extent(ren))[1, 0]
    pat_x0 = inv.transform(t_pat.get_window_extent(ren))[0, 0]
    ax_q.text(0.5 * (nat_x1 + pat_x0), 0.27, "→",
              ha="center", va="center", fontsize=8.0, fontweight="bold", color=SLATE)

    out = HERE / "fig9_symbolic_kg.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 5: Matched-Pair Entity Identity Double-Switch (Mamba <-> Llama)
# =============================================================================
def build_fig5_entity_double_switch(summaries_dir: Path):
    pc06b_dir = summaries_dir.resolve() / "pc06b"
    m2l_d = _load_json(pc06b_dir / "eval_falcon-mamba-7b_to_llama31-8b.json")["slices"]["D"]["conditions"]
    l2m_d = _load_json(pc06b_dir / "eval_llama31-8b_to_falcon-mamba-7b.json")["slices"]["D"]["conditions"]
    for ck, exp_m, exp_l in [
        ("self_swap_same_layer", 71.7, 76.3),
        ("full_rigid_L7_L20", 25.0, 6.8),
        ("full_rigid_L7_L20_rc", 31.7, 15.3),
        ("pca_k256_L7_L20", 11.7, 0.0),
        ("l0_embedding_only", 0.0, 0.0),
        ("matched_wrong_donor", 0.0, 0.0),
        ("haar5_full", 0.0, 0.0),
    ]:
        _verify_close(f"fig5a M->L {ck}", exp_m, m2l_d[ck]["double_switch_rate"] * 100.0)
        _verify_close(f"fig5a L->M {ck}", exp_l, l2m_d[ck]["double_switch_rate"] * 100.0)
    fig = plt.figure(figsize=(6.30, 5.75), dpi=300)
    ax_ex = fig.add_axes([0.020, 0.903, 0.960, 0.082])
    ax1 = fig.add_axes([0.285, 0.510, 0.415, 0.308])
    ax2 = fig.add_axes([0.285, 0.072, 0.415, 0.244])

    # ---- Top Callout Strip ----
    ax_ex.set_xlim(0, 1)
    ax_ex.set_ylim(0, 1)
    ax_ex.axis("off")
    ax_ex.add_patch(FancyBboxPatch((0.0, 0.04), 1.0, 0.92,
                                   boxstyle="round,pad=0,rounding_size=0.08",
                                   facecolor=COBALT_BG, edgecolor=COBALT_BORDER, linewidth=0.9))
    ax_ex.text(0.018, 0.70,
               "Matched-pair test (same donor answer, distinct host answers; coarse categories score 0%):",
               ha="left", va="center", fontsize=7.8, fontweight="bold", color=COBALT_DARK)
    t_left = ax_ex.text(0.018, 0.27,
                        'Donors: Jaws & Jurassic Park (Spielberg)  →  Host: "Psycho was released in" (1960)',
                        ha="left", va="center", fontsize=7.7, color=GRAPHITE)
    t_right = ax_ex.text(0.982, 0.27,
                         '"1975" & "1993"',
                         ha="right", va="center", fontsize=7.8, fontweight="bold", color=COBALT_DARK)
    fig.canvas.draw()
    ren_ex = fig.canvas.get_renderer()
    inv_ex = ax_ex.transData.inverted()
    ex_x1 = inv_ex.transform(t_left.get_window_extent(ren_ex))[1, 0]
    ex_x0 = inv_ex.transform(t_right.get_window_extent(ren_ex))[0, 0]
    ax_ex.text(0.5 * (ex_x1 + ex_x0), 0.27, "→",
               ha="center", va="center", fontsize=7.9, fontweight="bold", color=GRAPHITE)

    # ---- Panel a: Paired Directional Dumbbell / Dot-Plot ----
    fig.text(0.015, 0.868, "a  Zero-shot entity double-switches: Falcon-Mamba-7B ↔ Llama-3.1-8B",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    leg1 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=COBALT, mec="white", mew=0.6, label="Mamba → Llama (n = 60)"),
        Line2D([0], [0], ls="none", marker="s", ms=5.2, mfc=CHARCOAL, mec="white", mew=0.6, label="Llama → Mamba (n = 59)"),
        Line2D([0], [0], ls="none", marker="D", ms=4.8, mfc=CRIMSON, mec="white", mew=0.6, label="Controls (0%)"),
    ]
    fig.legend(handles=leg1, loc="upper left", bbox_to_anchor=(0.015, 0.850), ncol=3,
               frameon=False, fontsize=7.8, handletextpad=0.32, columnspacing=0.90)

    clean_ax(ax1, "x", tick_size=8.0)
    active_rows = [
        (4.0, "Self-swap reference", 71.7, 76.3, "71.7% (43/60)", "76.3% (45/59)", False),
        (3.0, "Untruncated rigid (zero-shot)", 25.0, 6.8, "25.0% (15/60)", "6.8% (4/59)", True),
        (2.0, "Untruncated rigid (re-centred)", 31.7, 15.3, "31.7% (19/60)", "15.3% (9/59)", False),
        (1.0, "Rank k=256 (zero-shot)", 11.7, 0.0, "11.7% (7/60)", "0.0% (0/59)", False),
    ]
    ctrl_y = -0.15
    t1 = blended_transform_factory(ax1.transAxes, ax1.transData)

    c1, c2 = 1.34, 1.67
    ax1.text(c1, 4.54, "M→L", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=COBALT_DARK, clip_on=False)
    ax1.text(c2, 4.54, "L→M", transform=t1, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=CHARCOAL, clip_on=False)
    ax1.plot([1.05, c2], [4.41, 4.41], transform=t1, color=GRID, lw=0.8, clip_on=False)

    ax1.axhline(0.45, color=TRACK, ls="--", lw=0.85, zorder=1)

    for idx, (y, lbl, m2l, l2m, t_m2l, t_l2m, highlight) in enumerate(active_rows):
        if highlight:
            ax1.axhspan(y - 0.44, y + 0.44, facecolor=COBALT_BG, edgecolor=COBALT_BORDER, lw=0.65, zorder=0.2)
        elif idx % 2 == 0:
            ax1.axhspan(y - 0.44, y + 0.44, color=ZEBRA, zorder=0)

        ax1.plot([min(m2l, l2m), max(m2l, l2m)], [y, y], color="#94A3B8", lw=2.0, zorder=2.5)
        ax1.scatter([l2m], [y], s=38, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.7, zorder=4.2)
        ax1.scatter([m2l], [y], s=44, marker="o", color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.6)

        if highlight:
            ax1.text(m2l + 3.2, y, "Holm p = 1.2×10⁻⁴", ha="left", va="center",
                     fontsize=7.8, color=COBALT_DARK, fontweight="bold", zorder=5)

        ax1.text(c1, y, t_m2l, transform=t1, ha="right", va="center",
                 fontsize=7.8, color=COBALT_DARK, fontweight="bold" if highlight else "normal", clip_on=False)
        ax1.text(c2, y, t_l2m, transform=t1, ha="right", va="center",
                 fontsize=7.8, color=SLATE, clip_on=False)

    # Collapsed shaded band for all 3 negative controls (freeing 2 full rows of height!)
    ax1.axhspan(ctrl_y - 0.42, ctrl_y + 0.42, facecolor=CRIMSON_BG, edgecolor=CRIMSON_BORDER, lw=0.6, zorder=0.2)
    ax1.scatter([0.0], [ctrl_y], s=32, marker="D", color=CRIMSON, edgecolors="white", linewidths=0.65, zorder=4.5)
    ax1.text(3.8, ctrl_y, "0.0% both directions (all 3 controls)", ha="left", va="center",
             fontsize=7.7, color=CRIMSON, fontweight="bold")
    ax1.text(c2, ctrl_y, "0.0% (0/60 · 0/59)", transform=t1, ha="right", va="center",
             fontsize=7.8, color=CRIMSON, fontweight="bold", clip_on=False)

    all_ys = [r[0] for r in active_rows] + [ctrl_y]
    all_lbls = [r[1] for r in active_rows] + ["All 3 negative controls\n(Emb · Sibling · 5×Haar)"]
    ax1.set_yticks(all_ys)
    ax1.set_yticklabels(all_lbls, fontsize=8.0, color=GRAPHITE)
    ax1.set_xlim(-3.5, 84)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-0.68, 4.72)
    ax1.set_xlabel("Matched-pair double-switch rate (%) on identical host prompt", fontsize=8.3, color=CHARCOAL, labelpad=4)

    # ---- Panel b: Category Breakdown Cleveland Dot-Plot ----
    fig.text(0.015, 0.380, "b  Category breakdown (Mamba → Llama): elements and films drive switching",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    leg2 = [
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=COBALT, mec="white", mew=0.6, label="Zero-shot rigid"),
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc="white", mec=COBALT_DARK, mew=1.6, label="Re-centred"),
        Line2D([0], [0], ls="none", marker="s", ms=5.1, mfc=CHARCOAL, mec="white", mew=0.6, label="k=256"),
        Line2D([0], [0], ls="none", marker="|", ms=7.6, color=CEIL_SLATE, mew=2.1, label="Self-swap"),
    ]
    fig.legend(handles=leg2, loc="upper left", bbox_to_anchor=(0.015, 0.362), ncol=4,
               frameon=False, fontsize=7.8, handletextpad=0.28, columnspacing=0.85)

    clean_ax(ax2, "x", tick_size=8.0)
    cats = [
        ("Chemical elements (n=18)", 83.33, 33.33, 50.0, 5.56, "33.3% (6/18)", "83%"),
        ("Films (n=31)", 83.87, 29.03, 32.26, 19.35, "29.0% (9/31)", "84%"),
        ("Literary works (n=10)", 20.0, 0.0, 0.0, 0.0, "0.0% (0/10)", "20%"),
    ]
    for (_, self_v, rig_v, rc_v, k256_v, _, _), ckey in zip(cats, ["element", "film", "literary_work"]):
        _verify_close(f"fig5b {ckey} self", self_v, m2l_d["self_swap_same_layer"]["per_category"][ckey]["double_switch_rate"] * 100.0)
        _verify_close(f"fig5b {ckey} rigid", rig_v, m2l_d["full_rigid_L7_L20"]["per_category"][ckey]["double_switch_rate"] * 100.0)
        _verify_close(f"fig5b {ckey} rc", rc_v, m2l_d["full_rigid_L7_L20_rc"]["per_category"][ckey]["double_switch_rate"] * 100.0)
        _verify_close(f"fig5b {ckey} k256", k256_v, m2l_d["pca_k256_L7_L20"]["per_category"][ckey]["double_switch_rate"] * 100.0)
    yc = np.arange(len(cats))[::-1]
    t2 = blended_transform_factory(ax2.transAxes, ax2.transData)

    b1, b2 = 1.43, 1.67
    ax2.text(b1, 2.55, "Zero-shot", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.text(b2, 2.55, "Self", transform=t2, ha="right", va="bottom",
             fontsize=7.9, fontweight="bold", color=MUTED, clip_on=False)
    ax2.plot([1.05, b2], [2.41, 2.41], transform=t2, color=GRID, lw=0.8, clip_on=False)

    for i, (lbl, self_v, rig_v, rc_v, k256_v, zs_s, sf_s) in enumerate(cats):
        y = yc[i]
        if i % 2 == 1:
            ax2.axhspan(y - 0.45, y + 0.45, color=ZEBRA, zorder=0)

        ax2.plot([0.0, self_v], [y, y], color=TRACK, lw=1.9, zorder=1.8)
        draw_ceiling_tick(ax2, self_v, y, half_h=0.26, color=CEIL_SLATE, lw=2.2, zorder=3.0)

        if rig_v == 0.0 and rc_v == 0.0 and k256_v == 0.0:
            # Separate all 3 zero-percent markers vertically with generous x-spine clearance
            sub_z = 0.285
            ax2.plot([0.0, 0.0], [y - sub_z, y + sub_z], color=TRACK, lw=1.2, zorder=2.5)
            ax2.scatter([rig_v], [y + sub_z], s=27, marker="o", color=COBALT, edgecolors="white", linewidths=0.65, zorder=4.8)
            ax2.scatter([k256_v], [y], s=25, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.65, zorder=4.4)
            ax2.scatter([rc_v], [y - sub_z], s=27, marker="o", facecolors="white", edgecolors=COBALT_DARK, linewidths=1.45, zorder=4.6)
        else:
            # Consistent 3 sub-lanes with thin horizontal connectors to x=0 / Self-swap
            sub_d = 0.20
            ax2.plot([0.0, 0.0], [y - sub_d, y + sub_d], color=TRACK, lw=1.2, zorder=2.0)
            ax2.plot([0.0, rig_v], [y + sub_d, y + sub_d], color="#93C5FD", lw=1.25, zorder=2.2)
            ax2.plot([rig_v, self_v], [y + sub_d, y + sub_d], color=TRACK, lw=0.95, ls=":", zorder=1.9)
            ax2.plot([0.0, rc_v], [y - sub_d, y - sub_d], color="#94A3B8", lw=1.25, zorder=2.2)
            ax2.plot([rc_v, self_v], [y - sub_d, y - sub_d], color=TRACK, lw=0.95, ls=":", zorder=1.9)
            ax2.scatter([k256_v], [y], s=32, marker="s", color=CHARCOAL, edgecolors="white", linewidths=0.65, zorder=4.3)
            ax2.scatter([rc_v], [y - sub_d], s=34, marker="o", facecolors="white", edgecolors=COBALT_DARK, linewidths=1.55, zorder=4.5)
            ax2.scatter([rig_v], [y + sub_d], s=36, marker="o", color=COBALT, edgecolors="white", linewidths=0.7, zorder=4.8)

        ax2.text(b1, y, zs_s, transform=t2, ha="right", va="center",
                 fontsize=7.9, color=COBALT_DARK if rig_v > 0 else MUTED,
                 fontweight="bold" if rig_v > 0 else "normal", clip_on=False)
        ax2.text(b2, y, sf_s, transform=t2, ha="right", va="center",
                 fontsize=7.9, color=SLATE, clip_on=False)

    ax2.set_yticks(yc)
    ax2.set_yticklabels([c[0] for c in cats], fontsize=8.2, color=GRAPHITE)
    ax2.set_xlim(-4.5, 105)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.78, 2.75)
    ax2.set_xlabel("Mamba → Llama double-switch rate (%) by category (1 company pair: 0/1)",
                   fontsize=8.3, color=CHARCOAL, labelpad=4)

    out = HERE / "fig8_slice_d_entity.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 6: Unified Depth Geometry — Observational mKNN vs Causal + Mid-Depth Closure
# =============================================================================
def build_fig6_depth_and_mknn(summaries_dir: Path):
    p1_dir, pc06_dir = _resolve_phase_dirs(summaries_dir)
    pair_specs = [
        ("mistral-7b-v03_to_llama31-8b.json", "Mistral-7B → Llama-8B", "Mistral L", "Llama L"),
        ("qwen25-7b_to_llama31-8b.json", "Qwen2.5-7B → Llama-8B", "Qwen L", "Llama L"),
        ("llama31-8b_to_qwen25-7b.json", "Llama-8B → Qwen2.5-7B", "Llama L", "Qwen L"),
    ]

    fig = plt.figure(figsize=(6.30, 6.45), dpi=300)
    # Generous vertical separation between top legend and Panels a, b, and c
    gs_top = fig.add_gridspec(1, 3, left=0.095, right=0.885, top=0.880, bottom=0.715, wspace=0.30)
    gs_mid = fig.add_gridspec(1, 3, left=0.095, right=0.885, top=0.580, bottom=0.415, wspace=0.30)
    ax_c = fig.add_axes([0.095, 0.072, 0.875, 0.210])

    im_mknn = None
    im_flip = None
    for col_i, (fname, title, ylab, xlab) in enumerate(pair_specs):
        d = json.loads((p1_dir / fname).read_text())
        mgrid = d["mknn_grid"]
        fgrid = d["val_flip_grid"]
        opt_la = d["optimal_layers"]["donor_layer"]
        opt_lb = d["optimal_layers"]["recipient_layer"]
        bm_la, bm_lb = d["optimal_layers"]["best_mknn"]["layers"]

        m_d = sorted({int(k.split(":")[0]) for k in mgrid})
        m_r = sorted({int(k.split(":")[1]) for k in mgrid})
        M = np.array([[mgrid[f"{la}:{lb}"] for lb in m_r] for la in m_d])

        f_d = sorted({int(k.split(":")[0]) for k in fgrid})
        f_r = sorted({int(k.split(":")[1]) for k in fgrid})
        F = np.array([[100.0 * fgrid[f"{la}:{lb}"] for lb in f_r] for la in f_d])

        # Row 0: Observational mKNN
        ax_m = fig.add_subplot(gs_top[0, col_i])
        im_mknn = ax_m.imshow(M, cmap="RdPu", vmin=0.14, vmax=0.62, aspect="auto")
        ax_m.set_title(title, fontsize=8.3, fontweight="bold", color=GRAPHITE, pad=5)
        ax_m.set_xticks(range(0, len(m_r), 2))
        ax_m.set_xticklabels([f"{m_r[j]}" for j in range(0, len(m_r), 2)], fontsize=7.6)
        ax_m.set_yticks(range(0, len(m_d), 2))
        ax_m.set_yticklabels([f"{m_d[j]}" for j in range(0, len(m_d), 2)], fontsize=7.6)
        ax_m.set_xlim(-0.62, len(m_r) - 0.38)
        ax_m.set_ylim(len(m_d) - 0.38, -0.62)
        ax_m.set_ylabel(f"mKNN\n({ylab})" if col_i == 0 else ylab, fontsize=8.0, color=CHARCOAL)
        ax_m.set_xlabel(xlab, fontsize=7.8, color=SLATE, labelpad=2)
        ax_m.tick_params(length=2.2, width=0.65)
        if opt_la in m_d and opt_lb in m_r:
            ci, cj = m_d.index(opt_la), m_r.index(opt_lb)
            ax_m.add_patch(Rectangle((cj - 0.45, ci - 0.45), 0.90, 0.90, fill=False, edgecolor="white", lw=1.35, zorder=4.8, clip_on=True))
            ax_m.add_patch(Rectangle((cj - 0.45, ci - 0.45), 0.90, 0.90, fill=False, edgecolor=GRAPHITE, lw=1.0, zorder=5.2, clip_on=True))
            ax_m.text(cj, ci, f".{int(round(M[ci, cj] * 100)):02d}", ha="center", va="center",
                      fontsize=5.4, color="white" if M[ci, cj] > 0.36 else GRAPHITE, fontweight="bold", zorder=6)
        if bm_la in m_d and bm_lb in m_r:
            bi, bj = m_d.index(bm_la), m_r.index(bm_lb)
            ax_m.add_patch(Rectangle((bj - 0.45, bi - 0.45), 0.90, 0.90, fill=False, edgecolor="white", lw=1.35, zorder=4.6, clip_on=True))
            ax_m.add_patch(Rectangle((bj - 0.45, bi - 0.45), 0.90, 0.90, fill=False, edgecolor=CRIMSON, lw=1.0, ls="--", zorder=5.0, clip_on=True))
            ax_m.text(bj, bi, f".{int(round(M[bi, bj] * 100)):02d}", ha="center", va="center",
                      fontsize=5.4, color="white" if M[bi, bj] > 0.36 else GRAPHITE, fontweight="bold", zorder=6)

        # Row 1: Causal flip % (minimalist grammar: numeric readout ONLY on the 2 highlighted cells!)
        ax_f = fig.add_subplot(gs_mid[0, col_i])
        im_flip = ax_f.imshow(F, cmap="Blues", vmin=0, vmax=52, aspect="auto")
        ax_f.set_xticks(range(len(f_r)))
        ax_f.set_xticklabels([f"{x}" for x in f_r], fontsize=7.5)
        ax_f.set_yticks(range(len(f_d)))
        ax_f.set_yticklabels([f"{x}" for x in f_d], fontsize=7.5)
        ax_f.set_xlim(-0.58, len(f_r) - 0.42)
        ax_f.set_ylim(len(f_d) - 0.42, -0.58)
        ax_f.set_ylabel(f"Flip %\n({ylab})" if col_i == 0 else ylab, fontsize=8.0, color=CHARCOAL)
        ax_f.set_xlabel(xlab, fontsize=7.8, color=SLATE, labelpad=2)
        ax_f.tick_params(length=2.2, width=0.65)
        if opt_la in f_d and opt_lb in f_r:
            ci, cj = f_d.index(opt_la), f_r.index(opt_lb)
            val_c = F[ci, cj]
            ax_f.add_patch(Rectangle((cj - 0.48, ci - 0.48), 0.96, 0.96, fill=False, edgecolor="white", lw=1.7, zorder=4.8, clip_on=True))
            ax_f.add_patch(Rectangle((cj - 0.48, ci - 0.48), 0.96, 0.96, fill=False, edgecolor=GRAPHITE, lw=1.25, zorder=5.2, clip_on=True))
            ax_f.text(cj, ci, f"{int(round(val_c))}", ha="center", va="center",
                      fontsize=7.2, color="white" if val_c > 32 else GRAPHITE, fontweight="bold", zorder=6)
        if bm_la in f_d and bm_lb in f_r:
            bi, bj = f_d.index(bm_la), f_r.index(bm_lb)
            val_b = F[bi, bj]
            ax_f.add_patch(Rectangle((bj - 0.48, bi - 0.48), 0.96, 0.96, fill=False, edgecolor="white", lw=1.7, zorder=4.6, clip_on=True))
            ax_f.add_patch(Rectangle((bj - 0.48, bi - 0.48), 0.96, 0.96, fill=False, edgecolor=CRIMSON, lw=1.25, ls="--", zorder=5.0, clip_on=True))
            ax_f.text(bj, bi, f"{int(round(val_b))}", ha="center", va="center",
                      fontsize=7.2, color="white" if val_b > 32 else GRAPHITE, fontweight="bold", zorder=6)

    cax1 = fig.add_axes([0.903, 0.715, 0.016, 0.165])
    cb1 = fig.colorbar(im_mknn, cax=cax1)
    cb1.ax.tick_params(labelsize=7.5)
    cb1.set_label("mKNN", fontsize=8.0, color=CHARCOAL)

    cax2 = fig.add_axes([0.903, 0.415, 0.016, 0.165])
    cb2 = fig.colorbar(im_flip, cax=cax2)
    cb2.ax.tick_params(labelsize=7.5)
    cb2.set_label("Flip %", fontsize=8.0, color=CHARCOAL)

    leg_h = [
        Patch(facecolor="none", edgecolor=GRAPHITE, lw=1.6, label="Best causal transfer layer pair"),
        Patch(facecolor="none", edgecolor=CRIMSON, lw=1.6, ls="--", label="Peak surface mKNN (suboptimal site)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=2,
               frameon=False, fontsize=8.0, columnspacing=1.2)

    fig.text(0.015, 0.928, "a  Observational mKNN peaks late (L1+ grid), missing optimal causal sites",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.614, "b  Live causal donor-flip rate (%) across evaluated validation grids",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)
    fig.text(0.015, 0.308, "c  Subject-token causal closure cliff across three models (53–72% depth)",
             fontsize=9.5, fontweight="bold", color=GRAPHITE)

    # ---- Panel c: Closure Cliff ----
    clean_ax(ax_c, "both", tick_size=8.0)
    curves = [
        ("llama31-8b", 32, "Llama-3.1-8B (32L Transformer)", CHARCOAL, "o"),
        ("gemma2-9b", 42, "Gemma-2-9B (42L GeGLU)", CEIL_SLATE, "s"),
        ("falcon-mamba-7b", 64, "Falcon-Mamba-7B (64L Pure SSM)", COBALT, "^"),
    ]
    ax_c.axvspan(53, 72, color=CRIMSON_BG, alpha=0.85, zorder=0)
    ax_c.axvline(53, color=CRIMSON, ls=":", lw=1.0, zorder=0.8)
    ax_c.axvline(72, color=CRIMSON, ls=":", lw=1.0, zorder=0.8)
    ax_c.text(62.5, 64.5, "Shared causal closure cliff\n(53–72% of model depth)", ha="center", va="center",
              fontsize=8.0, color=CRIMSON, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=CRIMSON_BORDER, lw=0.75), zorder=5)

    for mname, nlayers, label, col, mk in curves:
        d = json.loads((pc06_dir / f"eval_{mname}.json").read_text())
        grid = d["self_swap_val_grid"]
        xs = sorted(int(k) for k in grid)
        pct = [100.0 * x / nlayers for x in xs]
        ys = [100.0 * grid[str(x)] for x in xs]
        ax_c.plot(pct, ys, color=col, lw=1.75, marker=mk, ms=5.2, mec="white", mew=0.85, label=label, zorder=4.0)

    ax_c.set_xlim(0, 95)
    ax_c.set_ylim(-3, 75)
    ax_c.set_xlabel("Relative layer depth (% of total layers)", fontsize=8.4, color=CHARCOAL, labelpad=4)
    ax_c.set_ylabel("Validation self-swap (%)", fontsize=8.3, color=CHARCOAL)
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.06, 0.020), frameon=True,
                facecolor="white", framealpha=0.95, edgecolor=GRID,
                fontsize=7.5, borderpad=0.30, labelspacing=0.22)

    out = HERE / "fig_depth_and_mknn.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 7: Uncensored Causal Rank k_85 Across Scale (Section 5.3)
# =============================================================================
def build_fig7_rank_scaling(summaries_dir: Path):
    ev_llama = _load_json(summaries_dir.resolve() / "pc09" / "eval_llama31-8b.json")["pairs"]
    x_base = np.array([896, 1536, 2048, 3584, 4940, 5280], dtype=float)
    dodge = 75.0
    x_full = x_base - dodge
    x_joint = x_base + dodge

    full_k = np.array([118.8, 121.4, 184.7, 382.7, 299.2, 232.4])
    full_lo = np.array([85, 102, 127, 201, 236, 205], dtype=float)
    full_hi = np.array([231, 315, 245, 447, 384, 278], dtype=float)

    joint_k = np.array([132.5, 193.2, 178.2, 124.3, 236.3, 229.7])
    joint_lo = np.array([101, 124, 130, 105, 188, 183], dtype=float)
    joint_hi = np.array([205, 291, 225, 176, 385, 287], dtype=float)

    for idx, dkey in enumerate(["qwen25-05b", "qwen25-15b", "qwen25-3b", "qwen25-7b", "qwen25-14b", "qwen25-32b"]):
        conds = ev_llama[f"{dkey}->llama31-8b"]["conditions"]
        _verify_close(f"fig7 full {dkey}", float(full_k[idx]), float(conds["all_train"]["k85"]["k85_interp"]), tol=0.15)
        _verify_close(f"fig7 joint {dkey}", float(joint_k[idx]), float(conds["joint"]["k85"]["k85_interp"]), tol=0.15)
    moe_conds = ev_llama["qwen3-30b-a3b-base->llama31-8b"]["conditions"]
    _verify_close("fig7 full moe", 477.3, float(moe_conds["all_train"]["k85"]["k85_interp"]), tol=0.15)
    _verify_close("fig7 joint moe", 324.0, float(moe_conds["joint"]["k85"]["k85_interp"]), tol=0.15)

    fig_w, fig_h = 6.30, 4.05
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    ax = fig.add_axes([0.125, 0.160, 0.850, 0.618])
    clean_ax(ax, "both", tick_size=8.2)

    xlim = (640.0, 5660.0)
    ylim = (0.0, 790.0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # Shaded fixed-width band (d = 5120) with clean unboxed soft cobalt annotation
    ax.axvspan(4580, 5580, color=COBALT_BG, alpha=0.90, zorder=0)
    ax.text(5080, 525, "Fixed d = 5120\n14B → 32B\nLlama ratios:\n0.78 and 0.97",
            ha="center", va="center", fontsize=8.2, color=COBALT_DARK, fontweight="bold",
            linespacing=1.22, zorder=5)

    # Proportional reference line + clean unboxed parallel crimson annotation
    xs_line = np.linspace(750, 5480, 100)
    ax.plot(xs_line, 0.14 * xs_line, color=CRIMSON, ls=":", lw=1.6,
            label="Proportional ref. (k₈₅ = 0.14 d)", zorder=1.5)
    dx_in = (0.850 * fig_w) / (xlim[1] - xlim[0])
    dy_in = (0.618 * fig_h) / (ylim[1] - ylim[0])
    angle_deg = math.degrees(math.atan2(0.14 * dy_in, dx_in))
    ax.text(3660, 593, "Proportional scaling fails  (k₈₅/d: 13–15% → 4.5%)",
            ha="center", va="center", rotation=angle_deg, rotation_mode="anchor",
            fontsize=8.2, color=CRIMSON, fontweight="bold", zorder=5)

    ax.errorbar(x_full, full_k, yerr=[full_k - full_lo, full_hi - full_k],
                color=CHARCOAL, lw=1.75, marker="o", ms=5.3, mec="white", mew=0.7,
                capsize=3.0, capthick=1.0, elinewidth=1.1,
                label="Dense full pool (32B/14B = 0.78)", zorder=3)
    ax.errorbar(x_joint, joint_k, yerr=[joint_k - joint_lo, joint_hi - joint_k],
                color=COBALT, lw=1.65, ls="--", marker="s", ms=5.1, mec="white", mew=0.7,
                capsize=3.0, capthick=1.0, elinewidth=1.1,
                label="Dense joint pool (32B/14B = 0.97)", zorder=3.5)

    ax.scatter([2048], [477.3], s=50, marker="D", color=CHARCOAL, edgecolors="white", linewidths=0.75, zorder=4.5)
    ax.scatter([2048], [324.0], s=50, marker="D", color=COBALT, edgecolors="white", linewidths=0.75, zorder=4.5)
    ax.annotate("30B-MoE (full: 477)", xy=(2048, 488.0), xytext=(1900, 585),
                fontsize=8.1, color=CHARCOAL, fontweight="bold", ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("30B-MoE (joint: 324)", xy=(2005, 324.0), xytext=(800, 392),
                fontsize=8.1, color=COBALT_DARK, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.8))

    ax.text(4940, 405, "14B", ha="center", va="bottom", fontsize=8.2, color=CHARCOAL, fontweight="bold")
    ax.text(5280, 305, "32B", ha="center", va="bottom", fontsize=8.2, color=CHARCOAL, fontweight="bold")

    ax.set_xticks([896, 1536, 2048, 3584, 5120])
    ax.set_xticklabels(["896\n(0.5B)", "1536\n(1.5B)", "2048\n(3B / MoE)", "3584\n(7B)", "5120\n(14B / 32B)"], fontsize=7.5)
    ax.set_xlabel("Donor residual hidden width d (uncensored causal PCA sweep up to k = 2,048)",
                  fontsize=8.5, color=CHARCOAL, labelpad=4)
    ax.set_ylabel("Effective causal rank k₈₅\n(95% bootstrap CI)", fontsize=8.5, color=CHARCOAL)

    fig.text(0.015, 0.948, "Effective causal rank k₈₅ into Llama-3.1-8B across donor scale",
             fontsize=9.4, fontweight="bold", color=GRAPHITE)

    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.51, 0.916), ncol=2,
               frameon=False, fontsize=8.0, handlelength=2.0, columnspacing=1.2, labelspacing=0.34)

    out = HERE / "fig_rank_scaling.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render all vector figures for the Plato's Core flagship manuscript."
    )
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing evaluation summary JSONs (with pc01/ and pc06/ "
            "subdirectories)."
        ),
    )
    args = parser.parse_args()
    summaries_dir = args.summaries_dir if args.summaries_dir is not None else _default_summaries_dir()

    build_fig2_arch_universality(summaries_dir)
    build_fig3_scale_and_moe(summaries_dir)
    build_fig4_symbolic_kg(summaries_dir)
    build_fig5_entity_double_switch(summaries_dir)
    build_fig6_depth_and_mknn(summaries_dir)
    build_fig7_rank_scaling(summaries_dir)


if __name__ == "__main__":
    main()
