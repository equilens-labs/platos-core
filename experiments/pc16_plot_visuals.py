#!/usr/bin/env python3
"""Generate publication-quality dark-theme Phase 16 (PC-16) charts from
`pc16_ultra_alien_report.json`.

Matches scripts/pc06_plot_visuals.py dark-theme aesthetic. Three figures:
  fig1_ultra_alien_transfer_overview.png : Bidirectional transfer vs controls + Affine-Rigid delta
  fig2_depth_and_llada_bidir_control.png : Surface mKNN vs Causal depth + LLaDA prefix-only control
  fig3_core256_retention_and_hub.png     : PCA k-retention curves + Zero-refit Frozen 3-Way Hub

Only OK pairs are rendered; missing/INSUFFICIENT_DATA/PREFLIGHT_FAIL models are
handled cleanly without zero-bar distortion.

Usage:
  python scripts/pc16_plot_visuals.py \
      --report ./reports/pc16_ultra_alien_report.json \
      --out-dir docs/figures/phase16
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

COL_FULL = "#2ea043"      # full-rank rigid (primary)
COL_HUB = "#58a6ff"       # frozen 3-way Core_256 hub
COL_SELF = "#a371f7"      # self-swap ceiling
COL_L0 = "#39c5cf"        # L0 embedding control
COL_HAAR = "#d29922"      # 5-seed Haar null
COL_SHUF = "#f85149"      # shuffled-donor floor
COL_PREFIX = "#f778ba"    # LLaDA subject_prefix_only control

PARADIGM_COL = {
    "llada-8b": "#bc8cff",   # Masked Diffusion
    "xlstm-7b": "#58a6ff",   # mLSTM
    "rwkv7-7b": "#ffa657",   # RWKV-7 RNN
}

VERDICT_COL = {
    "PASS": "#2ea043",
    "PARTIAL": "#d29922",
    "BOUNDARY": "#f85149",
    "PREFLIGHT_FAIL": "#ff7b72",
    "INSUFFICIENT_DATA": "#6e7681",
}

ULTRA_ALIENS = ["llada-8b", "xlstm-7b", "rwkv7-7b"]
WARM_MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]

SHORT = {
    "llada-8b": "LLaDA\n8B",
    "xlstm-7b": "xLSTM\n7B",
    "rwkv7-7b": "RWKV-7\n7.2B",
    "llama31-8b": "Llama\n3.1-8B",
    "mistral-7b-v03": "Mistral\n7B",
    "qwen25-7b": "Qwen\n2.5-7B",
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


def _pair_label(pk: str) -> str:
    d, r = pk.split("->")
    return f"{SHORT.get(d, d)}\n→\n{SHORT.get(r, r)}"


def _pair_oneline(pk: str) -> str:
    d, r = pk.split("->")
    return f"{SHORT.get(d, d).replace(chr(10), ' ')} → {SHORT.get(r, r).replace(chr(10), ' ')}"


def _plot_data(rep: dict, pk: str) -> dict:
    return (rep.get("pairs_table", {}).get(pk, {}) or {}).get("plot_data", {}) or {}


def _pair_ok(rep: dict, pk: str) -> bool:
    return _plot_data(rep, pk).get("status") == "OK"


def _alien_of_pair(pk: str) -> str:
    d, r = pk.split("->")
    if d in ULTRA_ALIENS:
        return d
    return r


def _pair_verdict(rep: dict, pk: str) -> str:
    alien = _alien_of_pair(pk)
    pv = (rep.get("model_verdicts", {}).get(alien, {}) or {}).get("pair_verdicts", {}).get(pk, {})
    return pv.get("verdict", "INSUFFICIENT_DATA")


def parse_grid(grid_dict: dict | None):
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


def ordered_ok_pairs(rep: dict) -> list[str]:
    ordered = []
    for alien in ULTRA_ALIENS:
        for w in WARM_MODELS:
            for pk in (f"{alien}->{w}", f"{w}->{alien}"):
                if _pair_ok(rep, pk):
                    ordered.append(pk)
    return ordered


def plot_fig1_overview(rep: dict, out_dir: Path) -> Path | None:
    setup_style()
    ok_pairs = ordered_ok_pairs(rep)
    if not ok_pairs:
        print("[fig1] no OK pairs; skipped")
        return None

    overall = (rep.get("overall_hypothesis") or {}).get("verdict", "UNKNOWN")
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(max(16.5, 1.05 * len(ok_pairs) + 7.0), 7.2),
        gridspec_kw={"width_ratios": [1.55, 1.05]},
    )
    fig.suptitle(
        f"Phase 16 (PC-16): Ultra-Alien Architectures — Causal Transfer vs. Controls  [Overall: {overall}]",
        fontsize=12.6, fontweight="bold", y=0.97,
    )

    x = np.arange(len(ok_pairs))
    w = 0.14
    full, selflb, hub, l0, haar, shuf = [], [], [], [], [], []
    vds = []
    for pk in ok_pairs:
        vds.append(_pair_verdict(rep, pk))
        pd = _plot_data(rep, pk)
        m = pd.get("methods", {})
        full.append(100.0 * m.get("full_rigid", 0.0))
        selflb.append(100.0 * m.get("self_at_lb", 0.0))
        hub.append(100.0 * m.get("core3_hub", 0.0))
        l0.append(100.0 * m.get("l0_embed", 0.0))
        haar.append(100.0 * (pd.get("haar5_mean_flip") or 0.0))
        shuf.append(100.0 * m.get("shuffled_donor", 0.0))

    series = [
        ("Full-Rank Rigid (Primary)", full, COL_FULL, -2.5 * w),
        ("Frozen 3-Way Core_256 Hub", hub, COL_HUB, -1.5 * w),
        ("Self-Swap @ L_B Ceiling", selflb, COL_SELF, -0.5 * w),
        ("L0 Token-Embed Control", l0, COL_L0, 0.5 * w),
        ("5-Seed Haar Null", haar, COL_HAAR, 1.5 * w),
        ("Shuffled-Donor Floor", shuf, COL_SHUF, 2.5 * w),
    ]
    for name, arr, col, off in series:
        ax0.bar(x + off, arr, width=w, label=name, color=col, edgecolor=DARK_BG, linewidth=0.4)

    for bi, val, vd in zip(x, full, vds):
        ax0.text(
            bi - 2.5 * w, val + 0.8, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=VERDICT_COL.get(vd, TEXT), rotation=90 if len(ok_pairs) > 10 else 0,
        )

    ax0.set_xticks(x)
    ax0.set_xticklabels(
        [f"{_pair_label(pk)}\n[{vd}]" for pk, vd in zip(ok_pairs, vds)],
        fontsize=6.4 if len(ok_pairs) > 10 else 7.4, fontweight="bold",
    )
    ax0.set_ylabel("CounterFact Test Flip Rate (%)")
    # M8: compute ymax over ALL bar series with generous legend headroom
    all_vals = full + selflb + hub + l0 + haar + shuf
    ymax = max(70.0, (max(all_vals) * 1.28 if all_vals else 70.0))
    ax0.set_ylim(0, ymax)
    ax0.set_title("Bidirectional Transfer vs. Mandatory Controls (LLaDA-8B · xLSTM-7B · RWKV-7-7.2B)")
    ax0.grid(axis="y")
    ax0.legend(loc="upper right", fontsize=7.2, ncol=2)

    # Right panel: Affine - Rigid non-rigidity test (M8: clean ticks for 18 pairs)
    deltas, dcols = [], []
    nr_info = (rep.get("affine_non_rigidity") or {}).get("per_pair", {})
    for pk in ok_pairs:
        m = _plot_data(rep, pk).get("methods", {})
        aff, rig = m.get("affine"), m.get("full_rigid")
        deltas.append(0.0 if (aff is None or rig is None) else 100.0 * (aff - rig))
        dcols.append(PARADIGM_COL.get(_alien_of_pair(pk), MUTED))

    bars = ax1.bar(np.arange(len(deltas)), deltas, width=0.60, color=dcols, edgecolor=DARK_BG, linewidth=0.5)
    ax1.axhline(5.0, color="#f85149", linestyle="--", linewidth=1.3, label="+5.0 pp non-rigidity flag")
    ax1.axhline(0.0, color=MUTED, linestyle="-", linewidth=0.8, alpha=0.6)
    for bi, pk, v in zip(bars, ok_pairs, deltas):
        flag = "*" if (nr_info.get(pk) or {}).get("non_rigid_flag") else ""
        ax1.text(
            bi.get_x() + bi.get_width() / 2,
            v + (0.35 if v >= 0 else -0.75),
            f"{v:+.1f}{flag}",
            ha="center", va="bottom" if v >= 0 else "top",
            fontsize=6.2 if len(ok_pairs) > 12 else 7.0, fontweight="bold",
        )
    ax1.set_xticks(np.arange(len(deltas)))
    ax1.set_xticklabels(
        [_pair_oneline(pk) for pk in ok_pairs],
        fontsize=6.0 if len(ok_pairs) > 12 else 7.0, rotation=40, ha="right",
    )
    ax1.set_ylabel("Ridge Affine − Rigid Delta (pp)")
    lo = min(deltas) if deltas else -2.0
    hi = max(deltas) if deltas else 8.0
    ax1.set_ylim(min(-3.0, lo - 2.0), max(9.0, hi + 2.6))
    ax1.set_title("Non-Rigidity Check (Affine − Rigid, Holm-Corrected)\nPurple=LLaDA · Blue=xLSTM · Orange=RWKV-7")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig1_ultra_alien_transfer_overview.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_fig2_depth_and_llada_bidir(rep: dict, out_dir: Path) -> Path | None:
    setup_style()
    # M7: fallback across WARM_MODELS so each ultra-alien picks its first available OK warm anchor
    focus = []
    for alien in ULTRA_ALIENS:
        for w in WARM_MODELS:
            pk = f"{alien}->{w}"
            if _pair_ok(rep, pk):
                focus.append(pk)
                break

    llada_diag = ((rep.get("preflights") or {}).get("llada-8b") or {}).get("llada_bidirectional_diag")
    llada_out = [f"llada-8b->{w}" for w in WARM_MODELS if _pair_ok(rep, f"llada-8b->{w}")]

    # M7: include llada_out in empty-check guard
    if not focus and not llada_diag and not llada_out:
        print("[fig2] no focus pairs or LLaDA diagnostics; skipped")
        return None

    n_rows = max(len(focus), 0) + (1 if (llada_diag or llada_out) else 0)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.8, 4.5 * n_rows))
    if n_rows == 1:
        axes = np.array([axes])

    fig.suptitle(
        "Phase 16 Depth Confound (mKNN vs. Causal) & LLaDA-8B Bidirectional Contamination Control",
        fontsize=12.4, fontweight="bold", y=0.985,
    )

    for r_idx, pk in enumerate(focus):
        pd = _plot_data(rep, pk)
        mknn, mk_las, mk_lbs = parse_grid(pd.get("mknn_grid"))
        caus, ca_las, ca_lbs = parse_grid(pd.get("val_grid"))
        # M7: safe None guard on best_layers
        bl = pd.get("best_layers") or [None, None]
        bl_str = f"L{bl[0]}→L{bl[1]}" if (len(bl) >= 2 and bl[0] is not None and bl[1] is not None) else "N/A"
        for c_idx, (M, las, lbs, title, cmap) in enumerate([
            (mknn, mk_las, mk_lbs, f"{_pair_oneline(pk)} — Surface mKNN (k=10)", "viridis"),
            (caus, ca_las, ca_lbs, f"{_pair_oneline(pk)} — Causal Val Flip (best {bl_str})", "magma"),
        ]):
            ax = axes[r_idx][c_idx]
            if M is None:
                ax.text(0.5, 0.5, "no grid data", ha="center", va="center", color=MUTED)
                ax.set_axis_off()
                continue
            im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(lbs)))
            ax.set_xticklabels(lbs, fontsize=8)
            ax.set_yticks(range(len(las)))
            ax.set_yticklabels(las, fontsize=8)
            ax.set_xlabel(f"Recipient Layer ({pk.split('->')[1]})")
            ax.set_ylabel(f"Donor Layer ({pk.split('->')[0]})")
            ax.set_title(title, fontsize=9.6)

    if llada_diag or llada_out:
        ax_l = axes[n_rows - 1][0]
        ax_r = axes[n_rows - 1][1]
        if llada_diag:
            layers = sorted(llada_diag.keys(), key=lambda s: int(s.lstrip("L")))
            xs = [int(s.lstrip("L")) for s in layers]
            cos_vals = [float(llada_diag[k].get("mean_cosine", 0.0)) for k in layers]
            r2_vals = [float(llada_diag[k].get("procrustes_r2", 0.0)) for k in layers]
            shift_vals = [float(llada_diag[k].get("mean_rel_l2_shift", 0.0)) for k in layers]
            ax_l.plot(xs, cos_vals, "o-", color=COL_HUB, linewidth=2.0, label="Mean Cosine (masked vs prefix)")
            ax_l.plot(xs, r2_vals, "s--", color=COL_FULL, linewidth=1.8, label="Rigid Procrustes R²")
            ax_l.plot(xs, shift_vals, "^:", color=COL_SHUF, linewidth=1.8, label="Mean Rel. L2 Shift")
            ax_l.set_xlabel("LLaDA-8B Layer")
            ax_l.set_ylabel("Alignment / Shift")
            # M7: dynamic ylim so mean_rel_l2_shift > 1.08 is never clipped
            all_y = cos_vals + r2_vals + shift_vals
            y_lo = min(-0.05, min(all_y) - 0.08) if all_y else -0.05
            y_hi = max(1.12, max(all_y) * 1.18) if all_y else 1.12
            ax_l.set_ylim(y_lo, y_hi)
            ax_l.set_title("LLaDA-8B Bidirectional Shift: Masked-Suffix vs. Subject-Prefix-Only")
            ax_l.grid(True)
            ax_l.legend(fontsize=8.0, loc="best")
        else:
            ax_l.text(0.5, 0.5, "LLaDA preflight diag unavailable", ha="center", va="center", color=MUTED)
            ax_l.set_axis_off()

        if llada_out:
            xx = np.arange(len(llada_out))
            w = 0.25
            masked_f = [100.0 * _plot_data(rep, pk).get("methods", {}).get("full_rigid", 0.0) for pk in llada_out]
            l0_f = [100.0 * _plot_data(rep, pk).get("methods", {}).get("l0_embed", 0.0) for pk in llada_out]
            # M7: never draw missing llada_prefix_only as 0.0%
            pref_raw = [_plot_data(rep, pk).get("methods", {}).get("llada_prefix_only") for pk in llada_out]
            ax_r.bar(xx - w, masked_f, width=w, color=PARADIGM_COL["llada-8b"], label="Masked-Suffix (Primary)")
            has_pref = any(v is not None for v in pref_raw)
            if has_pref:
                px = [xi for xi, v in zip(xx, pref_raw) if v is not None]
                pv = [100.0 * float(v) for v in pref_raw if v is not None]
                ax_r.bar(px, pv, width=w, color=COL_PREFIX, label="Subject-Prefix-Only (Control)")
                for xi, v in zip(xx, pref_raw):
                    if v is None:
                        ax_r.text(xi, 1.0, "N/A", ha="center", va="bottom", fontsize=7.5, color=MUTED)
            ax_r.bar(xx + w, l0_f, width=w, color=COL_L0, label="L0 Token-Embed Control")
            ax_r.set_xticks(xx)
            ax_r.set_xticklabels([_pair_oneline(pk) for pk in llada_out], fontsize=8.5, fontweight="bold")
            ax_r.set_ylabel("CounterFact Test Flip Rate (%)")
            # M7: legend headroom on ax_r
            r_vals = masked_f + l0_f + [100.0 * float(v) for v in pref_raw if v is not None]
            ax_r.set_ylim(0, max(50.0, max(r_vals) * 1.28 if r_vals else 50.0))
            ax_r.set_title("LLaDA-8B Donor Control: Does Bidirectional Context Drive Transfer?")
            ax_r.grid(axis="y")
            ax_r.legend(fontsize=8.0, loc="upper right")
        else:
            ax_r.text(0.5, 0.5, "LLaDA outgoing pairs unavailable", ha="center", va="center", color=MUTED)
            ax_r.set_axis_off()

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "fig2_depth_and_llada_bidir_control.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_fig3_retention_and_hub(rep: dict, out_dir: Path) -> Path | None:
    setup_style()
    ok_pairs = ordered_ok_pairs(rep)
    if not ok_pairs:
        print("[fig3] no OK pairs; skipped")
        return None

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.6, 6.2))
    fig.suptitle(
        "Phase 16 (PC-16): Core_256 Bottleneck Retention & Zero-Refit Frozen 3-Way Transformer Hub Plug-In",
        fontsize=12.4, fontweight="bold", y=0.97,
    )

    # M8: per-k means over all pairs that actually have str(k) + dynamic ylim
    ks = [32, 64, 128, 256, 512, 1024]
    max_ret_y = 100.0
    for alien in ULTRA_ALIENS:
        per_k: dict[int, list[float]] = {k: [] for k in ks}
        n_pairs_used = 0
        for pk in ok_pairs:
            if _alien_of_pair(pk) != alien:
                continue
            pd = _plot_data(rep, pk)
            full_v = pd.get("methods", {}).get("full_rigid", 0.0)
            sweep = pd.get("pca_sweep", {})
            if full_v <= 0 or not sweep:
                continue
            had_any = False
            for k in ks:
                if str(k) in sweep:
                    pct = 100.0 * float(sweep[str(k)]) / float(full_v)
                    per_k[k].append(pct)
                    had_any = True
            if had_any:
                n_pairs_used += 1
        avail_ks = [k for k in ks if per_k[k]]
        if not avail_ks:
            continue
        means = [float(np.mean(per_k[k])) for k in avail_ks]
        los = [float(np.min(per_k[k])) for k in avail_ks]
        his = [float(np.max(per_k[k])) for k in avail_ks]
        max_ret_y = max(max_ret_y, max(his))
        col = PARADIGM_COL[alien]
        ax0.plot(avail_ks, means, "o-", color=col, linewidth=2.2, label=f"{alien} (n={n_pairs_used} pairs)")
        ax0.fill_between(avail_ks, los, his, color=col, alpha=0.16)

    ax0.set_xscale("log", base=2)
    ax0.set_xticks(ks)
    ax0.set_xticklabels([str(k) for k in ks])
    ax0.axvline(256, color=TEXT, linestyle=":", linewidth=1.2, alpha=0.8)
    ax0.axhline(75.0, color="#2ea043", linestyle="--", linewidth=1.2, label="Pre-registered k=256 gate (75%)")
    ax0.set_xlabel("PCA Bottleneck Rank k")
    ax0.set_ylabel("Retention of Full-Rank Rigid Transfer (%)")
    ax0.set_ylim(0, max(118.0, max_ret_y * 1.12))
    ax0.set_title("Subspace Compactness Across Ultra-Alien Paradigms")
    ax0.grid(True)
    ax0.legend(loc="lower right", fontsize=8.2)

    # Right panel: Frozen 3-way Transformer Hub vs Direct k=256 vs Full-Rank (M8: legend headroom)
    x = np.arange(len(ok_pairs))
    w = 0.26
    full_v = [100.0 * _plot_data(rep, pk).get("methods", {}).get("full_rigid", 0.0) for pk in ok_pairs]
    k256_v = [100.0 * _plot_data(rep, pk).get("pca_sweep", {}).get("256", 0.0) for pk in ok_pairs]
    hub_v = [100.0 * _plot_data(rep, pk).get("methods", {}).get("core3_hub", 0.0) for pk in ok_pairs]

    ax1.bar(x - w, full_v, width=w, color=COL_FULL, label="Direct Full-Rank Rigid")
    ax1.bar(x, k256_v, width=w, color=COL_L0, label="Direct Pairwise k=256")
    ax1.bar(x + w, hub_v, width=w, color=COL_HUB, label="Frozen 3-Way Core_256 Hub (Zero Refit)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [_pair_oneline(pk) for pk in ok_pairs],
        fontsize=6.0 if len(ok_pairs) > 12 else 7.0, rotation=38, ha="right",
    )
    ax1.set_ylabel("CounterFact Test Flip Rate (%)")
    all_r = full_v + k256_v + hub_v
    ax1.set_ylim(0, max(50.0, max(all_r) * 1.26 if all_r else 50.0))
    ax1.set_title("Zero-Refit Plug-In onto Frozen Llama/Mistral/Qwen Core_256 Hub")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = out_dir / "fig3_core256_retention_and_hub.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def render_all(report_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    written = []
    for fn in (plot_fig1_overview, plot_fig2_depth_and_llada_bidir, plot_fig3_retention_and_hub):
        p = fn(rep, out_dir)
        if p is not None:
            written.append(p)
            print(f"[pc16_plot_visuals] wrote {p}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Phase 16 (PC-16) dark-theme visuals.")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    render_all(args.report, args.out_dir)


if __name__ == "__main__":
    main()
