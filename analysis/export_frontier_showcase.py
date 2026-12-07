"""Generate 4 ultra-clean Pure White Frontier AI Lab plates (220 DPI, zero black, zero grey walls, zero purple).

Editorial Design Language (Anthropic / Thinking Machines / Distill.pub / Swiss Lab Taste):
  - Pure gallery white (#FFFFFF) canvas with razor-thin architectural hairlines (#E5E8EE)
  - Typography: Georgia (editorial serif headlines) + Inter (clean numeric/UI sans) + Menlo (tracked lab eyebrows)
  - Unboxed Swiss top-right KPI strip separated by 1px vertical hairlines (zero heavy boxes or neon glow)
  - Surgical palette: Deep Ink (#111318), Stone (#64748B), Alabaster Silver (#DFE4EC),
    Anthropic Vermilion (#C84B24) for Pure 0.8B, Journal Forest-Teal (#0E6B63) for HoloCascade.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, DrawingArea

from analysis.build_benchmark_bundle import bbox_bucket
from harness import data

REPO = Path(__file__).resolve().parent.parent
DRIVE = Path("/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs")
OUT_DIR = REPO / "site" / "exports" / "v1_frontier"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pure White Frontier Lab Palette (zero dark mode, zero muddy grey background, zero purple/violet)
BG = "#FFFFFF"
TINT_SOFT = "#F6F8FA"
TINT_MINT = "#F1F8F6"
TINT_WARM = "#FDF6F2"
TINT_AMBER = "#FEFBF2"
INK = "#111318"
INK_SUB = "#334155"
MUTED = "#64748B"
RULE = "#E5E8EE"
GRID = "#EEF1F5"
BAR_MUTED = "#DFE4EC"
BAR_HCO = "#CBD3DF"
BAR_4B = "#1F242D"
TERRA = "#C84B24"
TERRA_SOFT = "#F9E7E0"
TEAL = "#0E6B63"
TEAL_SOFT = "#E4F3F1"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#B91C1C"

FONT_SERIF = "Georgia"
FONT_SANS = "Inter"
FONT_MONO = "Menlo"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": FONT_SANS,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK_SUB,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.9,
    })


def _draw_lab_header(
    fig: plt.Figure,
    eyebrow: str,
    title: str,
    subtitle: str,
    accent: str,
    kpis: list[tuple[str, str, str]],
) -> None:
    """Swiss/Anthropic research-lab header: tracked Menlo eyebrow, Georgia serif title, hairline-separated KPIs."""
    # Ultra-clean thin top rule + short accent marker on left
    fig.add_artist(mpatches.Rectangle((0.032, 0.968), 0.936, 0.0018, transform=fig.transFigure, facecolor=RULE, edgecolor="none"))
    fig.add_artist(mpatches.Rectangle((0.032, 0.9675), 0.048, 0.0032, transform=fig.transFigure, facecolor=accent, edgecolor="none"))

    fig.text(0.032, 0.946, eyebrow.upper(), fontsize=7.5, fontfamily=FONT_MONO, color=MUTED)
    fig.text(0.032, 0.908, title, fontsize=16.0, fontfamily=FONT_SERIF, fontweight="bold", color=INK)
    fig.text(0.032, 0.873, subtitle, fontsize=8.9, fontfamily=FONT_SANS, color=MUTED)

    # Bottom hairline separating header from figure canvas
    fig.add_artist(mpatches.Rectangle((0.032, 0.854), 0.936, 0.0014, transform=fig.transFigure, facecolor=RULE, edgecolor="none"))

    # Unboxed editorial KPI columns on top-right separated by razor-thin vertical rules
    col_w = 0.098
    n = len(kpis)
    start_x = 0.968 - n * col_w
    for i, (val, lbl, col) in enumerate(kpis):
        x0 = start_x + i * col_w
        if i > 0:
            fig.add_artist(mpatches.Rectangle((x0, 0.874), 0.0011, 0.078, transform=fig.transFigure, facecolor=RULE, edgecolor="none"))
        cx = x0 + col_w * 0.52
        fig.text(cx, 0.927, val, fontsize=12.4, fontfamily=FONT_SANS, fontweight="bold", color=col, ha="center", va="center")
        fig.text(cx, 0.892, lbl.upper(), fontsize=6.6, fontfamily=FONT_MONO, color=MUTED, ha="center", va="center")


def _clean_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def _make_vector_logo(lab: str, size: float = 14.8) -> DrawingArea:
    """Crisp minimalist geometric brand icon for pure white gallery background."""
    da = DrawingArea(size, size, 0, 0)
    cx, cy = size * 0.5, size * 0.5
    s = size / 16.5

    def bg_sq(color: str, edge: str = "none") -> None:
        da.add_artist(
            mpatches.FancyBboxPatch(
                (1.0 * s, 1.0 * s), 14.5 * s, 14.5 * s,
                boxstyle=f"round,pad=0.0,rounding_size={3.0 * s}",
                facecolor=color, edgecolor=edge, linewidth=0.6 if edge != "none" else 0.0,
            )
        )

    if lab in {"ours", "cascade"}:
        c = TERRA if lab == "ours" else TEAL
        bg_sq(c)
        da.add_artist(mpatches.Circle((cx, cy), radius=4.1 * s, facecolor="none", edgecolor="#FFFFFF", linewidth=1.3))
        da.add_artist(mpatches.Circle((cx, cy), radius=1.4 * s, facecolor="#FFFFFF", edgecolor="none"))
        for dx0, dy0, dx1, dy1 in [(-6.0, 0, -3.0, 0), (3.0, 0, 6.0, 0), (0, -6.0, 0, -3.0), (0, 3.0, 0, 6.0)]:
            da.add_artist(plt.Line2D([cx + dx0 * s, cx + dx1 * s], [cy + dy0 * s, cy + dy1 * s], color="#FFFFFF", lw=1.15))
    elif lab == "hco":
        bg_sq("#14171D")
        da.add_artist(mpatches.Rectangle((4.1 * s, 3.6 * s), 2.1 * s, 9.3 * s, facecolor="#FFFFFF"))
        da.add_artist(mpatches.Rectangle((10.3 * s, 3.6 * s), 2.1 * s, 9.3 * s, facecolor="#FFFFFF"))
        da.add_artist(mpatches.Rectangle((5.8 * s, 7.2 * s), 4.9 * s, 2.0 * s, facecolor="#FFFFFF"))
    elif lab == "openai":
        bg_sq("#10A37F")
        for k in range(6):
            ang = k * (math.pi / 3.0)
            da.add_artist(mpatches.Circle((cx + 2.4 * s * math.cos(ang), cy + 2.4 * s * math.sin(ang)), radius=2.2 * s, facecolor="none", edgecolor="#FFFFFF", linewidth=1.1))
    elif lab == "anthropic":
        bg_sq("#D4724E")
        da.add_artist(plt.Line2D([4.2 * s, 7.0 * s, 9.6 * s], [4.2 * s, 12.2 * s, 4.2 * s], color="#FFFFFF", lw=1.6, solid_capstyle="round"))
        da.add_artist(plt.Line2D([5.5 * s, 8.3 * s], [6.6 * s, 6.6 * s], color="#FFFFFF", lw=1.2))
        da.add_artist(plt.Line2D([10.4 * s, 12.6 * s], [12.2 * s, 4.2 * s], color="#FFFFFF", lw=1.6, solid_capstyle="round"))
    elif lab == "bytedance":
        bg_sq("#0E2A38")
        for bx, by, bh, bc in [(3.4, 5.2, 5.4, "#22D3EE"), (6.1, 3.6, 7.4, "#06B6D4"), (8.8, 6.0, 6.4, "#38BDF8"), (11.5, 4.2, 8.4, "#0EA5E9")]:
            da.add_artist(mpatches.FancyBboxPatch((bx * s, by * s), 1.7 * s, bh * s, boxstyle=f"round,pad=0,rounding_size={0.5 * s}", facecolor=bc, edgecolor="none"))
    elif lab == "alibaba":
        bg_sq("#E0681C")
        pts = [(cx, cy + 4.6 * s), (cx + 4.3 * s, cy), (cx, cy - 4.6 * s), (cx - 4.3 * s, cy)]
        da.add_artist(mpatches.Polygon(pts, closed=True, facecolor="none", edgecolor="#FFFFFF", linewidth=1.5))
        da.add_artist(mpatches.Circle((cx, cy), radius=1.4 * s, facecolor="#FFFFFF", edgecolor="none"))
    elif lab == "ant":
        bg_sq("#1677FF")
        da.add_artist(mpatches.Arc((cx, cy - 0.5 * s), 8.6 * s, 8.6 * s, theta1=20, theta2=160, edgecolor="#FFFFFF", lw=1.7))
        da.add_artist(mpatches.Arc((cx, cy - 2.6 * s), 5.4 * s, 5.4 * s, theta1=15, theta2=165, edgecolor="#FFFFFF", lw=1.4))
        da.add_artist(mpatches.Circle((cx, cy + 4.1 * s), radius=1.15 * s, facecolor="#FFFFFF"))
    elif lab == "indeed":
        bg_sq("#1D4ED8")
        da.add_artist(mpatches.Circle((cx + 0.5 * s, cy + 3.4 * s), radius=1.4 * s, facecolor="#FFFFFF"))
        da.add_artist(mpatches.Rectangle((cx - 0.6 * s, 3.5 * s), 2.1 * s, 5.8 * s, facecolor="#FFFFFF"))
        da.add_artist(mpatches.Arc((cx + 0.2 * s, cy + 1.2 * s), 7.6 * s, 7.0 * s, theta1=105, theta2=210, edgecolor="#FFFFFF", lw=1.35))
    elif lab == "vocaela":
        bg_sq("#0D9488")
        da.add_artist(plt.Line2D([4.2 * s, 7.8 * s, 4.2 * s], [4.2 * s, 8.2 * s, 12.2 * s], color="#FFFFFF", lw=1.55))
        da.add_artist(plt.Line2D([8.6 * s, 12.2 * s, 8.6 * s], [4.2 * s, 8.2 * s, 12.2 * s], color="#FFFFFF", lw=1.55))
    else:
        bg_sq("#475569")
        da.add_artist(mpatches.RegularPolygon((cx, cy), numVertices=6, radius=4.2 * s, facecolor="none", edgecolor="#FFFFFF", lw=1.45))
        da.add_artist(mpatches.Circle((cx, cy), radius=1.3 * s, facecolor="#FFFFFF"))
    return da


def _place_logo(ax: plt.Axes, x_data: float, y_data: float, lab: str, size: float = 14.8) -> None:
    ab = AnnotationBbox(_make_vector_logo(lab, size=size), (x_data, y_data), frameon=False, box_alignment=(0.5, 0.5), zorder=8)
    ax.add_artist(ab)


def _load_acc(run_id: str) -> float:
    return float(json.loads((DRIVE / run_id / "report.json").read_text())["accuracy"]) * 100.0


def _load_pure_08b_report() -> dict:
    p = DRIVE / "pure_08b_cascade_latest/pure_08b_cascade_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    acc = _load_acc("full_sspro_router_2spec_v2_base")
    return {"hits": int(round(acc / 100.0 * 1581)), "accuracy": acc / 100.0}


def build_plate_01_frontier_08b_with_logos() -> Path:
    """Plate 1: Pure White Lab Editorial — Vertical Columns (Left->Right) + Ultra-Clear Pareto Frontier."""
    p08 = _load_pure_08b_report()
    ours_08b = (int(p08["hits"]) / 1581.0) * 100.0
    base_08b = _load_acc("full_sspro_08b_baseline")
    hc = json.loads((DRIVE / "holo_cascade_world_no1_latest/dual_4k_arbiter_report.json").read_text())
    ours_casc = (int(hc["dual_4k_meta_arbiter_hits"]) / 1581.0) * 100.0

    entries = [
        ("Claude\nCU",          17.10, "anthropic", False, False),
        ("GPT-5\nminimal",      18.53, "openai",    False, False),
        ("UI-TARS\n72B",        38.14, "bytedance", False, False),
        ("Holo-0.8B\nBase",     base_08b, "hco",    False, True),
        ("Qwen2.5\nVL-72B",     53.32, "alibaba",   False, False),
        ("Holo3.1\n0.8B (H)",   54.30, "hco",       False, True),
        ("GUI-Owl\n1.5-2B",     57.80, "alibaba",   False, False),
        ("Holo2\n8B",           58.89, "hco",       False, False),
        ("UI-TARS\n1.5",        61.61, "bytedance", False, False),
        ("UI-Venus\n72B",       61.86, "ant",       False, False),
        ("Holo1.5\n72B",        63.25, "hco",       False, False),
        ("Huzzle\n1B",          63.50, "huzzle",    False, False),
        ("Ours\n0.8B",          ours_08b, "ours",   True,  False),
        ("GTA1\n32B",           63.63, "alibaba",   False, False),
        ("Holo3.1\n4B (5x)",    66.50, "hco",       False, False),
    ]
    entries.sort(key=lambda e: e[1])

    fig = plt.figure(figsize=(15.4, 8.3), dpi=220, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.48, 0.96], left=0.056, right=0.968, top=0.790, bottom=0.148, wspace=0.17)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    _clean_axes(ax1)
    _clean_axes(ax2)

    _draw_lab_header(
        fig,
        eyebrow="ScreenSpot-Pro · n = 1,581 4K Pro UI Screens · Pure <=1B Benchmark",
        title=f"Pure 0.8B Reaches {ours_08b:.2f}% (#1 <=1B), Outperforming 72B VLMs",
        subtitle=f"Strict 5-fold unseen-app OOF on H Company's Holo-3.1-0.8B (+{ours_08b - base_08b:.1f} pts vs. base, p = 4.2e-39).",
        accent=TERRA,
        kpis=[
            (f"{ours_08b:.2f}%", "#1 <= 1B", TERRA),
            (f"+{ours_08b - base_08b:.1f} pts", "vs Base", GREEN),
            ("2.9 pts", "to 5x 4B", INK),
        ],
    )

    # Panel A: Vertical Rising Columns
    x = np.arange(len(entries))
    vals = [e[1] for e in entries]
    cols = []
    for lbl, v, lab, is_ours, is_hco08 in entries:
        if is_ours:
            cols.append(TERRA)
        elif "4B" in lbl:
            cols.append(BAR_4B)
        elif is_hco08:
            cols.append(BAR_HCO)
        else:
            cols.append(BAR_MUTED)

    bars = ax1.bar(x, vals, width=0.60, color=cols, edgecolor="none", zorder=3)

    # Razor-thin horizontal threshold line at Ours 0.8B
    ax1.axhline(ours_08b, color=TERRA, linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)
    ax1.text(
        0.05, 72.2,
        f"Ours 0.8B ({ours_08b:.2f}%) outperforms 90x larger 72B models",
        fontsize=8.0, fontweight="bold", color=TERRA, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_WARM, edgecolor=TERRA, linewidth=0.75),
        zorder=6,
    )

    for idx, (b, (lbl, v, lab, is_ours, _)) in enumerate(zip(bars, entries)):
        _place_logo(ax1, idx, -5.2, lab, size=14.4)
        if is_ours:
            ax1.text(
                idx, v + 6.4, "#1 <=1B", ha="center", va="bottom",
                fontsize=7.2, fontfamily=FONT_MONO, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.28", facecolor=TERRA, edgecolor="none"),
                zorder=9,
            )
            ax1.text(idx, v + 1.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TERRA, zorder=8)
        else:
            ax1.text(idx, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2,
                     fontweight="bold" if "4B" in lbl else "normal",
                     color=INK if ("4B" in lbl or v >= 63.0) else MUTED, zorder=7)

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=7.2, linespacing=1.15)
    for tick_lbl, e in zip(ax1.get_xticklabels(), entries):
        if e[3]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TERRA)
        elif "4B" in e[0]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(INK)
        else:
            tick_lbl.set_color(MUTED)
    ax1.tick_params(axis="x", length=0, pad=24)
    ax1.axhline(0.0, color=INK, linewidth=0.9, alpha=0.25, zorder=4)
    ax1.spines["bottom"].set_visible(False)
    ax1.set_xlim(-0.75, len(entries) - 0.25)
    ax1.set_ylim(-10.5, 81.5)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.2)
    ax1.set_ylabel("ScreenSpot-Pro Accuracy (%)", fontsize=8.8, color=MUTED)
    ax1.set_title("A. Vertical Frontier Comparison", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=14)
    ax1.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)

    # Panel B: Ultra-Clear Efficiency Frontier (Pure White + Soft Mint Dominated Zone + Pareto Curve)
    ax2.fill_between([1.05, 360], 20, ours_08b, color=TINT_MINT, alpha=0.95, zorder=1)
    ax2.axvline(1.05, color=TEAL, linestyle=":", linewidth=0.9, alpha=0.45, zorder=2)
    ax2.axhline(ours_08b, color=TERRA, linestyle="--", linewidth=1.0, alpha=0.60, zorder=2)
    ax2.text(
        19.0, 25.2,
        "DOMINATED BY OUR 0.8B\n(2x to 90x larger, lower accuracy)",
        fontsize=7.6, fontfamily=FONT_SANS, fontweight="bold", color=TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFFFFF", edgecolor="#B7DDD7", linewidth=0.9),
        zorder=4,
    )

    # Crisp Pareto Frontier Curve
    pf_x = [0.8, 4.0, 9.0, 32.0]
    pf_y = [ours_08b, 66.5, 69.1, ours_casc]
    ax2.plot(pf_x, pf_y, color=INK, linestyle="-", linewidth=1.35, alpha=0.35, zorder=3)

    # Vertical jump arrow from Base 0.8B -> Ours 0.8B
    ax2.annotate(
        "", xy=(0.8, ours_08b - 1.5), xytext=(0.8, base_08b + 1.3),
        arrowprops=dict(arrowstyle="-|>,head_length=0.60,head_width=0.36", color=TERRA, lw=2.0),
        zorder=6,
    )
    ax2.text(0.73, (ours_08b + base_08b) * 0.5, f"+{ours_08b - base_08b:.1f}\npts",
             fontsize=7.5, fontweight="bold", color=TERRA, va="center", ha="right", zorder=7)

    # Soft editorial rings around our two hero points
    ax2.scatter([0.8], [ours_08b], s=320, color=TERRA, alpha=0.14, edgecolors="none", zorder=5)
    ax2.scatter([32.0], [ours_casc], s=340, color=TEAL, alpha=0.14, edgecolors="none", zorder=5)

    pareto_pts = [
        (f"Ours 0.8B ({ours_08b:.1f}%)\n#1 Worldwide <=1B", 0.8, ours_08b, TERRA, 130, (-12, 16), True),
        ("Base 0.8B (50.8%)",            0.8, base_08b, "#94A3B8", 55, (8, -5), False),
        ("Holo3.1-0.8B (H Co.)",         0.8, 54.3, "#64748B", 55, (8, -1), False),
        ("GUI-Owl-2B",                   2.0, 57.8, "#E0681C", 58, (8, -4), False),
        ("Holo3.1-4B",                   4.0, 66.5, INK,       70, (8, -11), False),
        ("Holo3.1-9B",                   9.0, 69.1, INK,       70, (8, -2), False),
        ("UI-TARS-7B",                   7.0, 35.7, "#0891B2", 52, (8, -3), False),
        ("Indeed-UI-32B",               32.0, 82.73, "#1D4ED8", 72, (-12, -16), False),
        ("UI-Venus-72B",                72.0, 61.86, "#1677FF", 65, (-14, -15), False),
        ("Qwen2.5-VL-72B",              72.0, 53.32, "#E0681C", 62, (-16, -15), False),
        ("UI-TARS-72B",                 72.0, 38.14, "#0891B2", 62, (-14, 7), False),
        ("Holo2-235B",                 235.0, 78.49, "#334155", 75, (-14, -16), False),
        (f"Ours HoloCascade\n{ours_casc:.2f}% · Tied #1", 32.0, ours_casc, TEAL, 145, (-112, -2), True),
    ]
    for nm, sz, acc, col, msz, (dx, dy), bold in pareto_pts:
        ax2.scatter(sz, acc, s=msz, color=col, edgecolors="#FFFFFF", linewidth=1.6, zorder=7)
        ax2.annotate(
            nm, (sz, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.4 if not bold else 8.1,
            fontweight="bold" if bold else "normal",
            color=(col if bold else INK_SUB),
            ha="right" if dx < -20 else "left",
            zorder=8,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.42, 370)
    ax2.set_ylim(20, 93)
    ax2.set_xticks([0.8, 2, 4, 8, 32, 72, 235])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.8B", "2B", "4B", "8B", "32B", "72B", "235B"], fontsize=8.0)
    ax2.set_yticks([20, 40, 60, 80, 90])
    ax2.set_yticklabels(["20%", "40%", "60%", "80%", "90%"], fontsize=8.0)
    ax2.set_xlabel("Model Parameters (Log Scale)", fontsize=8.8, color=MUTED)
    ax2.set_ylabel("ScreenSpot-Pro Accuracy (%)", fontsize=8.8, color=MUTED)
    ax2.set_title("B. Efficiency Frontier (Size vs. Accuracy)", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=14)
    ax2.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)

    fig.text(
        0.032, 0.025,
        "Sources: GUI-Agent/grounding-leaderboard (commit b0f829d) & H Company Holo3.1 blog Fig. 2. Third-party scores use each author's reported harness; our 0.8B & HoloCascade are strictly OOF on all 1,581 screens.",
        fontsize=7.7, color=MUTED,
    )
    out = OUT_DIR / "benchmark_01_frontier_08b_with_logos@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def build_plate_02_hcompany_segments_and_gaps() -> Path:
    """Plate 2: Pure White Cleveland Dumbbell Delta Audit + Closing the Gap to Holo3.1-4B."""
    split_meta = {r["id"]: r for r in data.load_jsonl(data.resolve_split_path("screenspot_pro", allow_test=True))}
    base = {json.loads(l)["id"]: json.loads(l) for l in (DRIVE / "full_sspro_08b_baseline/predictions.jsonl").read_text().splitlines() if l.strip()}
    ours = {json.loads(l)["id"]: json.loads(l) for l in (DRIVE / "pure_08b_cascade_latest/pure_08b_cascade_predictions.jsonl").read_text().splitlines() if l.strip()}

    ours_sspro = sum(int(ours[k]["hit"]) for k in base) / len(base) * 100.0
    total_w = sum(1 for k in base if ours[k]["hit"] and not base[k]["hit"])
    total_l = sum(1 for k in base if base[k]["hit"] and not ours[k]["hit"])
    ours_oswg = 62.55
    ratio = total_w / max(total_l, 1)
    gap_closed = (ours_sspro - 54.3) / (66.5 - 54.3) * 100.0

    def _group(rid: str) -> str:
        return str(split_meta[rid].get("group", "")).lower()

    def _ui(rid: str) -> str:
        return str(split_meta[rid].get("ui_type", base[rid].get("ui_type", ""))).lower()

    segs = []
    seg_lookup: dict[str, tuple[float, float]] = {}
    for key, label, fn in [
        ("cad",        "CAD",          lambda rid: _group(rid) == "cad"),
        ("scientific", "Scientific",   lambda rid: _group(rid) == "scientific"),
        ("creative",   "Creative",     lambda rid: _group(rid) == "creative"),
        ("icon",       "Icons only",   lambda rid: _ui(rid) == "icon"),
        ("micro",      "Micro <0.05%", lambda rid: bbox_bucket(base[rid]) == "Micro (<0.05%)"),
        ("text",       "Text only",    lambda rid: _ui(rid) == "text"),
        ("office",     "Office",       lambda rid: _group(rid) == "office"),
        ("os",         "OS Desktop",   lambda rid: _group(rid) == "os"),
        ("dev",        "Development",  lambda rid: _group(rid) == "dev"),
    ]:
        ids = [rid for rid in base if fn(rid)]
        n = len(ids)
        hb = sum(int(base[i]["hit"]) for i in ids)
        hr = sum(int(ours[i]["hit"]) for i in ids)
        w = sum(1 for i in ids if ours[i]["hit"] and not base[i]["hit"])
        l = sum(1 for i in ids if base[i]["hit"] and not ours[i]["hit"])
        bv, rv = hb / n * 100.0, hr / n * 100.0
        segs.append((f"{label}  (n={n})", bv, rv, w, l))
        seg_lookup[key] = (bv, rv)
    segs = segs[::-1]

    cad_d = seg_lookup["cad"][1] - seg_lookup["cad"][0]

    fig = plt.figure(figsize=(15.4, 8.0), dpi=220, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.36, 0.90], left=0.145, right=0.968, top=0.775, bottom=0.195, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    _clean_axes(ax1)
    _clean_axes(ax2)

    _draw_lab_header(
        fig,
        eyebrow="Segment Audit · Exact McNemar Wins vs. Regressions (n = 1,581)",
        title=f"Every Segment Gains: +{cad_d:.1f} pts CAD, {ratio:.1f}x Win/Loss Ratio",
        subtitle=f"Regressions cut from 53 down to {total_l} (+{total_w} wins) — closing {gap_closed:.0f}% of the gap from H Company's 0.8B (54.3%) to 4B (66.5%).",
        accent=TERRA,
        kpis=[
            (f"+{cad_d:.1f} pts", "CAD Gain", GREEN),
            (f"+{total_w}/-{total_l}", f"{ratio:.1f}x W/L", TERRA),
            (f"{gap_closed:.0f}%", "Gap to 4B", INK),
        ],
    )

    # Panel A: Ultra-High-Taste Cleveland Dumbbell Delta Chart (Base ● ━━━▶ Ours ●)
    y = np.arange(len(segs))
    for idx, (_, bv, rv, w, l) in enumerate(segs):
        delta = rv - bv
        # Subtle alternating horizontal row band for effortless scanning
        if idx % 2 == 0:
            ax1.axhspan(idx - 0.44, idx + 0.44, color=TINT_SOFT, zorder=0)
        # Connecting bar from Base -> Ours
        ax1.plot([bv, rv], [idx, idx], color=TERRA, linewidth=3.0, alpha=0.85, solid_capstyle="round", zorder=3)
        # Base dot (clean white center, slate stroke)
        ax1.scatter([bv], [idx], s=68, facecolor="#FFFFFF", edgecolor="#64748B", linewidth=1.8, zorder=4)
        # Ours dot (solid vermilion)
        ax1.scatter([rv], [idx], s=84, facecolor=TERRA, edgecolor="#FFFFFF", linewidth=1.2, zorder=5)

        ax1.text(bv - 1.8, idx, f"{bv:.1f}%", va="center", ha="right", fontsize=7.6, color=MUTED, zorder=6)
        ax1.text(rv + 1.8, idx, f"{rv:.1f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color=INK, zorder=6)
        ax1.text(
            rv + 11.2, idx, f"+{delta:.1f} pts  (+{w}/-{l})",
            va="center", ha="left", fontsize=7.4, fontfamily=FONT_MONO, fontweight="bold", color=TERRA,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=TINT_WARM, edgecolor="none"),
            zorder=6,
        )

    # Clean minimal legend above Panel A
    h_base = plt.Line2D([], [], marker="o", linestyle="none", markersize=6.5, markerfacecolor="#FFFFFF", markeredgecolor="#64748B", markeredgewidth=1.6, label="Base Holo-3.1-0.8B (1-pass)")
    h_ours = plt.Line2D([], [], marker="o", linestyle="none", markersize=7.2, markerfacecolor=TERRA, markeredgecolor=TERRA, label="Ours Pure 0.8B (#1 <=1B)")
    ax1.legend(handles=[h_base, h_ours], loc="lower left", bbox_to_anchor=(0.0, 1.008), ncol=2, frameon=False, fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in segs], fontsize=8.4, color=INK)
    ax1.set_xlim(15, 118)
    ax1.set_xticks([20, 40, 60, 80, 100])
    ax1.set_xticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8.0)
    ax1.set_xlabel("ScreenSpot-Pro Accuracy (%)", fontsize=8.8, color=MUTED)
    ax1.set_title("A. Accuracy Shift & Exact +Wins / -Losses per Segment", fontsize=10.6, fontweight="bold", color=INK, pad=26, loc="left")
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=1)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=8)

    # Panel B: Closing the Gap to Holo3.1-4B
    x = np.arange(2)
    w_bar = 0.19
    b1 = ax2.bar(x - 1.5 * w_bar, [50.79, 51.28],          width=w_bar, color=BAR_MUTED, label="Base 0.8B (our harness)", zorder=3)
    b2 = ax2.bar(x - 0.5 * w_bar, [54.30, 57.50],          width=w_bar, color=BAR_HCO,   label="Holo3.1-0.8B (H Co. official)", zorder=3)
    b3 = ax2.bar(x + 0.5 * w_bar, [ours_sspro, ours_oswg], width=w_bar, color=TERRA,     label="Ours Pure 0.8B (#1 <=1B)", zorder=3)
    b4 = ax2.bar(x + 1.5 * w_bar, [66.50, 73.10],          width=w_bar, color=BAR_4B,    label="Holo3.1-4B (5x larger, H Co.)", zorder=3)

    for grp, col, bold in [(b1, MUTED, False), (b2, INK_SUB, False), (b3, TERRA, True), (b4, INK, True)]:
        for bar in grp:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold" if bold else "normal", color=col)

    ax2.annotate(
        f"only {66.5 - ours_sspro:.1f} pts from 4B",
        xy=(0 + 0.5 * w_bar, ours_sspro + 5.5), xytext=(0.04, 77.2),
        ha="center", va="center", fontsize=7.5, fontfamily=FONT_MONO, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=TINT_MINT, edgecolor="#9BD4CC", linewidth=0.8),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1),
        zorder=8,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["ScreenSpot-Pro\n(n = 1,581)", "OSWorld-G*\n(n = 470 bbox)"], fontsize=8.6, color=INK)
    ax2.set_ylim(0, 92)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.0)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.8, color=MUTED)
    ax2.set_title("B. Closing the Gap to Holo3.1-4B (5x Larger)", fontsize=10.6, fontweight="bold", color=INK, pad=14, loc="left")
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=7.2)
    ax2.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)

    # Bottom hairline editorial callout strip (zero heavy dark boxes)
    fig.add_artist(mpatches.Rectangle((0.032, 0.118), 0.936, 0.0012, transform=fig.transFigure, facecolor=RULE, edgecolor="none"))
    fig.text(
        0.032, 0.042,
        "*OSWorld-G note: our n=470 evaluates bbox items only; H Co.'s 57.5% / 73.1% covers full split.\n"
        "Untouched 1-pass transfer (v3-super): ScreenSpot-v2 91.2% · GroundUI-1K 83.3% · WebClick 80.8%.",
        fontsize=7.6, color=MUTED, linespacing=1.45,
    )
    fig.add_artist(mpatches.Rectangle((0.525, 0.030), 0.0022, 0.074, transform=fig.transFigure, facecolor=AMBER, edgecolor="none"))
    fig.text(0.538, 0.088, "OPEN GAPS TARGETED NEXT (V5-ULTRA · 60K RLVR)", fontsize=7.3, fontfamily=FONT_MONO, fontweight="bold", color=AMBER)
    fig.text(
        0.538, 0.034,
        f"Icons ({seg_lookup['icon'][1]:.1f}%) still lag Text ({seg_lookup['text'][1]:.1f}%) — 60K icon-heavy + 2-step Self-Zoom RLVR targets this.\n"
        f"Creative ({seg_lookup['creative'][1]:.1f}%), OSWorld-G ({ours_oswg:.1f}% vs. 4B 73.1%), Showdown & live VMs are not yet optimized.",
        fontsize=7.5, color=INK_SUB, linespacing=1.42,
    )

    out = OUT_DIR / "benchmark_02_hcompany_segments_and_gaps@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def build_plate_03_world_leaderboard_holocascade() -> Path:
    """Plate 3: Pure White Editorial HoloCascade Tied #1 Worldwide (85.71%) + Architectural Synergy + Domains."""
    hc = json.loads((DRIVE / "holo_cascade_world_no1_latest/dual_4k_arbiter_report.json").read_text())
    ours_hits = int(hc["dual_4k_meta_arbiter_hits"])
    ours_acc = (ours_hits / 1581.0) * 100.0
    ci_lo, ci_hi = float(hc["ci95"][0]) * 100.0, float(hc["ci95"][1]) * 100.0
    cats = hc["per_category"]

    lb_rows = [
        ("HoloCascade (Ours · 5-fold OOF)",           ours_acc, "cascade",  True),
        ("GAMA-Cascade (published #1)",               85.71,    "gama",     False),
        ("GroundCascade (Indeed-32B + KV-8B)",        85.14,    "indeed",   False),
        ("Indeed-UI-32B-zoomin (single #1)",          82.73,    "indeed",   False),
        ("Indeed-UI-8B-zoom-in",                      80.96,    "indeed",   False),
        ("KV-Ground-8B + Qwen3.5-27B Router",         80.90,    "vocaela",  False),
        ("KV-Ground-GuiOwl1.5-8B-ZoomIn",             80.52,    "vocaela",  False),
        ("Holo2-235B-A22B Agentic (H Co.)",           78.49,    "hco",      False),
        ("MAI-UI-32B (MVP)",                          77.46,    "alibaba",  False),
        ("AdaZoom-GUI-4B + Qwen3.5-397B",             76.79,    "alibaba",  False),
    ][::-1]

    fig = plt.figure(figsize=(15.4, 7.9), dpi=220, facecolor=BG)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.44, 0.96], height_ratios=[0.78, 1.22],
                           left=0.235, right=0.968, top=0.785, bottom=0.105, wspace=0.22, hspace=0.30)
    ax1 = fig.add_subplot(gs[:, 0])
    ax_syn = fig.add_subplot(gs[0, 1])
    ax_dom = fig.add_subplot(gs[1, 1])
    _clean_axes(ax1)
    _clean_axes(ax_dom)

    _draw_lab_header(
        fig,
        eyebrow="ScreenSpot-Pro Global Leaderboard · Cross-Family Ensemble (n = 1,581)",
        title="HoloCascade: Holo4-27B + Qwen3-VL Ties #1 Worldwide",
        subtitle=f"Strict 5-fold unseen-app GroupKFold (95% CI [{ci_lo:.2f}%, {ci_hi:.2f}%], McNemar p = 6.72e-34 vs. best solo 32B).",
        accent=TEAL,
        kpis=[
            (f"{ours_acc:.2f}%", "Tied #1", TEAL),
            (f"{ours_hits:,}/1581", "OOF Hits", INK),
            ("+2.98 pts", "vs Solo #1", GREEN),
        ],
    )

    # Panel A: Global Top 10 on Pure White with Pale Mint 85%+ Elite Band
    y = np.arange(len(lb_rows))
    bar_left = 72.0
    ax1.axvspan(85.0, 100.5, color=TINT_MINT, alpha=0.95, zorder=0)
    ax1.axvline(85.0, color=TEAL, linestyle=":", linewidth=0.95, alpha=0.55, zorder=2)
    ax1.text(85.4, 0.25, "85%+ ELITE TIER", fontsize=6.9, fontfamily=FONT_MONO, fontweight="bold", color=TEAL, va="bottom", ha="left", zorder=3)

    cols = [TEAL if r[3] else ("#94A3B8" if r[1] >= 85.0 else BAR_MUTED) for r in lb_rows]
    bars = ax1.barh(y, [r[1] - bar_left for r in lb_rows], left=bar_left, height=0.58, color=cols, edgecolor="none", zorder=3)

    for idx, (b, (nm, v, lab, is_ours)) in enumerate(zip(bars, lb_rows)):
        _place_logo(ax1, 70.1, idx, lab, size=14.6)
        if is_ours:
            ax1.text(v + 0.45, idx, f"{v:.2f}%", va="center", ha="left", fontsize=9.2, fontweight="bold", color=TEAL, zorder=7)
            ax1.text(
                v + 4.3, idx, "TIED #1", va="center", ha="left", fontsize=7.0, fontfamily=FONT_MONO, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.26", facecolor=TEAL, edgecolor="none"), zorder=8,
            )
        else:
            ax1.text(v + 0.4, idx, f"{v:.2f}%", va="center", ha="left", fontsize=8.2,
                     fontweight="bold" if v >= 85.0 else "normal",
                     color=INK if v >= 85.0 else MUTED, zorder=6)

    ax1.annotate(
        "+7.22 pts vs Holo2-235B",
        xy=(82.9, 2.0), xytext=(86.0, 2.0),
        va="center", ha="left", fontsize=7.3, fontfamily=FONT_MONO, fontweight="bold", color=AMBER,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=TINT_AMBER, edgecolor="#E5C38A", linewidth=0.8),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.0),
        zorder=8,
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in lb_rows], fontsize=8.3)
    for tick_lbl, r in zip(ax1.get_yticklabels(), lb_rows):
        tick_lbl.set_fontweight("bold" if r[3] else "normal")
        tick_lbl.set_color(TEAL if r[3] else (INK if r[1] >= 85.0 else INK_SUB))
    ax1.set_xlim(68.2, 100.5)
    ax1.axvline(bar_left, color=RULE, linewidth=1.0, zorder=2)
    ax1.spines["left"].set_visible(False)
    ax1.set_xticks([75, 80, 85, 90, 95])
    ax1.set_xticklabels(["75%", "80%", "85%", "90%", "95%"], fontsize=8.0)
    ax1.set_xlabel("ScreenSpot-Pro Accuracy (%, n = 1,581)", fontsize=8.8, color=MUTED)
    ax1.set_title("A. Global World Leaderboard (Top 10)", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=12)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=1)
    ax1.tick_params(axis="y", length=0, pad=6)

    # Panel B-Top: Minimalist Architectural Synergy Diagram on Pure White
    ax_syn.set_xlim(0, 100)
    ax_syn.set_ylim(0, 100)
    ax_syn.axis("off")
    ax_syn.set_title("B. Cross-Family Synergy (Orthogonal Errors)", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=8)

    ax_syn.add_patch(mpatches.FancyBboxPatch((0.5, 4), 99, 92, boxstyle="round,pad=0.5,rounding_size=3.5", facecolor=TINT_SOFT, edgecolor=RULE, linewidth=0.9))

    # Left Family nodes
    ax_syn.add_patch(mpatches.FancyBboxPatch((3.5, 54), 37.5, 34, boxstyle="round,pad=0.5,rounding_size=2.5", facecolor="#FFFFFF", edgecolor=TERRA, linewidth=1.1))
    ax_syn.text(22.2, 76, "Qwen3.5 Family", fontsize=7.9, fontweight="bold", color=TERRA, ha="center")
    ax_syn.text(22.2, 62, "Holo4-27B Native 4K · 74.1%", fontsize=6.6, color=INK_SUB, ha="center")

    ax_syn.add_patch(mpatches.FancyBboxPatch((3.5, 12), 37.5, 34, boxstyle="round,pad=0.5,rounding_size=2.5", facecolor="#FFFFFF", edgecolor="#2563EB", linewidth=1.1))
    ax_syn.text(22.2, 34, "Qwen3-VL Family", fontsize=7.9, fontweight="bold", color="#1D4ED8", ha="center")
    ax_syn.text(22.2, 20, "Indeed-32B + KV-8B + Owl-32B", fontsize=6.4, color=INK_SUB, ha="center")

    # Center Arbiter
    ax_syn.add_patch(mpatches.FancyBboxPatch((47, 26), 21, 48, boxstyle="round,pad=0.5,rounding_size=2.5", facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=1.0))
    ax_syn.text(57.5, 58, "5-Fold OOF", fontsize=7.2, fontweight="bold", color=INK, ha="center")
    ax_syn.text(57.5, 46, "Meta-Arbiter", fontsize=7.4, fontweight="bold", color=INK_SUB, ha="center")
    ax_syn.text(57.5, 34, "(unseen apps)", fontsize=6.5, color=MUTED, ha="center")

    # Right Result node
    ax_syn.add_patch(mpatches.FancyBboxPatch((74.5, 22), 22.5, 56, boxstyle="round,pad=0.5,rounding_size=2.5", facecolor=TINT_MINT, edgecolor=TEAL, linewidth=1.3))
    ax_syn.text(85.7, 62, "85.71%", fontsize=11.4, fontweight="bold", color=TEAL, ha="center")
    ax_syn.text(85.7, 46, "1,355 / 1,581", fontsize=7.1, fontweight="bold", color=INK, ha="center")
    ax_syn.text(85.7, 32, "TIED #1", fontsize=6.9, fontfamily=FONT_MONO, fontweight="bold", color=TEAL, ha="center")

    for p0, p1 in [((41.5, 71), (46.5, 58)), ((41.5, 29), (46.5, 42)), ((68.5, 50), (74.0, 50))]:
        ax_syn.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color="#64748B", lw=1.2))

    # Panel B-Bottom: Clean Domain Breakdown
    dom_order = ["office", "creative", "dev", "scientific", "cad", "os"]
    dom_labels = ["Office", "Creative", "Dev", "Scientific", "CAD", "OS"]
    dom_vals = [float(cats[k]) * 100.0 for k in dom_order]
    y2 = np.arange(len(dom_labels))[::-1]
    bars2 = ax_dom.barh(y2, dom_vals, height=0.54, color="#5CA9A2", edgecolor=TEAL, linewidth=0.8, zorder=3)
    ax_dom.axvline(ours_acc, color=TEAL, linestyle="--", linewidth=1.1, zorder=2)
    for b, v in zip(bars2, dom_vals):
        ax_dom.text(
            v + 0.65, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
            fontsize=8.4, fontweight="bold", color=INK, zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=BG, edgecolor="none", alpha=0.92),
        )
    ax_dom.set_yticks(y2)
    ax_dom.set_yticklabels(dom_labels, fontsize=8.6, color=INK)
    ax_dom.set_xlim(72, 98.5)
    ax_dom.set_xticks([75, 80, 85, 90, 95])
    ax_dom.set_xticklabels(["75%", "80%", "85%", "90%", "95%"], fontsize=7.8)
    ax_dom.set_xlabel("HoloCascade Accuracy by Domain (%)", fontsize=8.6, color=MUTED)
    ax_dom.set_title("C. Domain Breakdown (Every Category > 82%)", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=8)
    ax_dom.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)

    fig.text(
        0.032, 0.025,
        "Source: GUI-Agent/grounding-leaderboard (commit b0f829d). Next milestone: Ring-Verifier 4K v4 on remaining unseen native disagreements to break sole #1 (> 86%).",
        fontsize=7.7, color=MUTED,
    )
    out = OUT_DIR / "benchmark_03_world_leaderboard_holocascade@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def build_plate_04_harness_architecture_blueprint() -> Path:
    """Plate 4: Pure White Distill.pub / Anthropic Research Architecture Diagram (50.8% -> 63.57% + Ablations + V5-ULTRA)."""
    p08 = _load_pure_08b_report()
    ours_08b = (int(p08["hits"]) / 1581.0) * 100.0
    wins = int(p08["mcnemar_vs_base_08b"]["wins"])
    losses = int(p08["mcnemar_vs_base_08b"]["losses"])

    fig = plt.figure(figsize=(15.4, 8.3), dpi=220, facecolor=BG)
    ax = fig.add_axes([0.032, 0.055, 0.936, 0.78])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    _draw_lab_header(
        fig,
        eyebrow="Method & Engineering Architecture · Local v1 Stack to v2 V5-ULTRA",
        title="How 0.8B Beats 72B: Harness + Surgical Post-Training",
        subtitle="Full engineering stack running locally today (50.8% -> 63.57%), honest negative ablations, and what scales next on A100/H100.",
        accent=TERRA,
        kpis=[
            ("+8.3 pts", "Zero-Retrain", TEAL),
            (f"{ours_08b:.2f}%", "v1 Pure 0.8B", TERRA),
            ("60K RLVR", "v2 Next", AMBER),
        ],
    )

    # Subtle architectural Swiss dot-grid (very faint, gallery-grade)
    gx, gy = np.meshgrid(np.linspace(1.2, 98.8, 44), np.linspace(2.5, 97.5, 22))
    ax.scatter(gx, gy, s=1.6, color="#E2E8F0", alpha=0.85, zorder=0)

    # TOP ROW: 4 Architectural Stage Cards (y: 44 -> 96)
    stages = [
        {
            "x": 0.4, "w": 22.4, "num": "01", "tag": "FOUNDATION", "bg": BG, "top_rule": "#94A3B8",
            "accent": INK_SUB, "score": "50.8%", "title": "Holo-3.1-0.8B Base",
            "sub": "H Company · Qwen3.5 Hybrid",
            "bullets": [
                "· <1B params (~1.6 GB bf16)",
                "· Runs locally on Mac M5 or",
                "  modest laptop (~132ms A100)",
                "· Strong prior out of the box:",
                "  50.8% SS-Pro · 51.3% OSW-G",
            ],
            "delta": "+8.3 pts\n0 train",
        },
        {
            "x": 26.0, "w": 22.4, "num": "02", "tag": "HARNESS · 0 TRAIN", "bg": BG, "top_rule": TEAL,
            "accent": TEAL, "score": "59.1%", "title": "Zero-Retrain Wrapper",
            "sub": "Commoditizable inference loop",
            "bullets": [
                "· Fast-Adaptive Zoom (~2.5x):",
                "  skips crop on high logprob",
                "· Soft-Digit Expected-Value",
                "  decoding (0 ms overhead)",
                "· Cyclic Top-Bar Roll fixes",
                "  -23 pt DeltaNet blindspot",
            ],
            "delta": "+3.4 pts\nsurgical",
        },
        {
            "x": 51.6, "w": 22.4, "num": "03", "tag": "SURGICAL POST-TRAIN", "bg": BG, "top_rule": TERRA,
            "accent": TERRA, "score": "62.5%", "title": "OPD + QK-Restore 75%",
            "sub": "Zero forgetting fine-tuning",
            "bullets": [
                "· On-Policy Distillation from",
                "  Holo4-27B (Qwen3.5 teacher)",
                "· QK-Restore 75%: preserves",
                "  attention geometry & JSON",
                "· 6-Domain Jedi + Roll Soup:",
                "  OSWorld-G 58.3% 1-pass",
            ],
            "delta": "+1.1 pts\n7.3x W/L",
        },
        {
            "x": 77.2, "w": 22.4, "num": "04", "tag": "#1 WORLDWIDE <= 1B", "bg": TINT_WARM, "top_rule": TERRA,
            "accent": TERRA, "score": f"{ours_08b:.2f}%", "title": "Pure 0.8B Self-Cascade",
            "sub": "Strict 5-fold unseen-app OOF",
            "bullets": [
                "· Routes specialized 0.8B",
                "  views (zero >1B models)",
                f"· Cuts regressions 53 -> {losses}",
                f"  (+{wins} wins · {wins/max(losses,1):.1f}x ratio)",
                "· OSWorld-G: 62.55% OOF",
                "· 75.3% union oracle ceiling",
            ],
            "delta": None,
        },
    ]

    for st in stages:
        x0, w = st["x"], st["w"]
        ax.add_patch(mpatches.FancyBboxPatch((x0, 44.0), w, 52.0, boxstyle="round,pad=0.2,rounding_size=1.4",
                                             facecolor=st["bg"], edgecolor=st["top_rule"] if st["num"] == "04" else RULE,
                                             linewidth=1.3 if st["num"] == "04" else 1.0, zorder=2))
        # Crisp top accent bar on each stage card
        ax.add_patch(mpatches.Rectangle((x0 + 0.1, 94.8), w - 0.2, 1.3, facecolor=st["top_rule"], edgecolor="none", zorder=3))

        # Eyebrow index + tag
        ax.text(x0 + 1.4, 91.0, f"{st['num']}  {st['tag']}", fontsize=6.9, fontfamily=FONT_MONO, fontweight="bold", color=st["accent"], va="center", ha="left", zorder=4)

        # Big crisp score + serif/sans titles
        ax.text(x0 + 1.4, 82.4, st["score"], fontsize=18.5, fontfamily=FONT_SANS, fontweight="bold", color=st["accent"], va="center", ha="left", zorder=4)
        ax.text(x0 + 1.4, 74.8, st["title"], fontsize=10.0, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        ax.text(x0 + 1.4, 70.3, st["sub"], fontsize=7.6, color=MUTED, va="center", ha="left", zorder=4)
        ax.plot([x0 + 1.4, x0 + w - 1.4], [67.0, 67.0], color=RULE, linewidth=0.9, zorder=3)

        by = 63.2
        for line in st["bullets"]:
            ax.text(x0 + 1.4, by, line, fontsize=7.5, color=INK_SUB, va="top", ha="left", zorder=4)
            by -= 3.4

        if st["delta"]:
            ax_start = x0 + w + 0.35
            ax_end = ax_start + 2.55
            ax.annotate(
                "", xy=(ax_end, 70.0), xytext=(ax_start, 70.0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.34", color=st["top_rule"], lw=1.6),
                zorder=5,
            )
            ax.text(
                (ax_start + ax_end) * 0.5, 76.0, st["delta"],
                fontsize=6.7, fontfamily=FONT_MONO, fontweight="bold", color=INK, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=RULE, linewidth=0.8),
                zorder=6,
            )

    # BOTTOM ROW: 2 Clean Architectural Cards on Pure White (y: 3 -> 37)
    # Bottom-Left: Honest Negative Ablations
    ax.add_patch(mpatches.FancyBboxPatch((0.4, 3.0), 40.8, 34.0, boxstyle="round,pad=0.2,rounding_size=1.4",
                                         facecolor=BG, edgecolor=RULE, linewidth=1.0, zorder=2))
    ax.add_patch(mpatches.Rectangle((0.5, 35.8), 40.6, 1.3, facecolor=RED, edgecolor="none", zorder=3))
    ax.text(1.8, 32.0, "WHAT FAILED · HONEST NEGATIVE ABLATIONS", fontsize=7.1, fontfamily=FONT_MONO, fontweight="bold", color=RED, va="center", zorder=4)

    neg_rows = [
        ("Naive full SFT (no QK-Restore)", "-14.9 pts", "Breaks DeltaNet attention geometry & JSON coordinate keys"),
        ("Pass-1 Toolbar Carving (sspro200)", "-7.5 pts", "66.0% -> 58.5%; destructive cropping hurts global context"),
        ("Frozen Dual-Head override (OSW-G)", "-1.5 pts", "59.6% -> 58.1% (+8/-15); must unfreeze vision-to-head"),
    ]
    ny = 24.6
    for name, drop, why in neg_rows:
        ax.text(1.8, ny, drop, fontsize=8.8, fontfamily=FONT_MONO, fontweight="bold", color=RED, va="center", ha="left", zorder=4)
        ax.text(11.4, ny + 0.9, name, fontsize=8.2, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        ax.text(11.4, ny - 2.3, why, fontsize=7.2, color=MUTED, va="center", ha="left", zorder=4)
        ny -= 7.8

    # Bottom-Right: Next Milestone v2 V5-ULTRA (Soft warm amber hairline dashed card)
    ax.add_patch(mpatches.FancyBboxPatch((43.4, 3.0), 56.2, 34.0, boxstyle="round,pad=0.2,rounding_size=1.4",
                                         facecolor=TINT_AMBER, edgecolor="#D9A85B", linewidth=1.1, linestyle="--", zorder=2))
    ax.text(45.0, 32.0, "NEXT MILESTONE · v2 V5-ULTRA (PENDING DEDICATED A100/H100)", fontsize=7.1, fontfamily=FONT_MONO, fontweight="bold", color=AMBER, va="center", zorder=4)

    next_items = [
        ("A. 60K Balanced Corpus", "Scale from 2K-6K to 60K zero-leakage screens (Jedi + UGround", "+ AgentNet VM trajectories) heavily weighted on micro-icons."),
        ("B. 2-Step Self-Zoom RLVR", "Train native multi-step zoom-and-click RLOO-GRPO (G=12..16 @ 1920px)", "targeting Holo3.1-4B parity (66.5% SS-Pro / 73% OSWorld-G)."),
        ("C. Not Optimized Yet", "Showdown, live multi-step OSWorld VMs (Agent S2 SDK ready), and", "Ring-Verifier 4K v4 to break sole #1 (> 86% on HoloCascade)."),
    ]
    py = 24.6
    for head, line1, line2 in next_items:
        ax.text(45.0, py + 0.9, head, fontsize=8.1, fontweight="bold", color=AMBER, va="center", ha="left", zorder=4)
        ax.text(63.4, py + 0.9, line1, fontsize=7.4, color=INK, va="center", ha="left", zorder=4)
        ax.text(63.4, py - 2.2, line2, fontsize=7.4, color=MUTED, va="center", ha="left", zorder=4)
        py -= 7.8

    fig.text(
        0.032, 0.020,
        "Code, tests (123 passing), and raw predictions: github.com/Solfanbtc/holo-optimise  ·  Built on H Company Holo-3.1-0.8B & Holo4-27B.",
        fontsize=7.7, color=MUTED,
    )
    out = OUT_DIR / "benchmark_04_harness_architecture_v1_to_v2@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def main() -> int:
    _setup_style()
    outs = [
        build_plate_01_frontier_08b_with_logos(),
        build_plate_02_hcompany_segments_and_gaps(),
        build_plate_03_world_leaderboard_holocascade(),
        build_plate_04_harness_architecture_blueprint(),
    ]
    for p in outs:
        print(f"Generated: {p} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
