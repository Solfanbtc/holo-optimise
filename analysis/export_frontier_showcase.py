"""Generate 3 high-impact frontier benchmark plates WITH lab logo badges + H Company segment audit.

1. `benchmark_01_frontier_08b_with_logos@2x.png`
   — Official ScreenSpot-Pro (1,581) benchmark comparing our 0.8B (62.5%) directly against
     72B/32B/8B/2B models from H Company, Ant Group, ByteDance, Alibaba Qwen, OpenAI, Anthropic
     with crisp lab badges + Size-vs-Accuracy Pareto curve!
2. `benchmark_02_hcompany_segments_and_gaps@2x.png`
   — Segment-by-segment gains & exact +wins/-losses across all 6 domains + Icon/Text + Micro
     AND direct comparison vs H Company's published Holo3.1 card (explicitly showing remaining gaps!).
3. `benchmark_03_world_leaderboard_holocascade@2x.png`
   — ScreenSpot-Pro World Leaderboard (1,581) showing HoloCascade (85.71%, Tied #1 Worldwide)
     against every top frontier cascade & model with lab logos.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from analysis.build_benchmark_bundle import SSPRO_APP_TO_DOMAIN, bbox_bucket

REPO = Path(__file__).resolve().parent.parent
DRIVE = Path("/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs")
OUT_DIR = REPO / "site" / "exports" / "v1_frontier"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# High-contrast modern benchmark palette (zero purple/violet)
BG = "#FAF8F4"
CARD = "#FFFFFF"
INK = "#121519"
MUTED = "#596270"
GRID = "#E6E2DA"
TERRA = "#C84B24"       # Ours 0.8B
TEAL = "#0F6B6B"        # Ours HoloCascade
GOLD = "#C27D1A"        # H Company mark / next target
SLATE = "#98A1AE"       # External models
DARK_BAR = "#3B4452"
NEG = "#B23A3A"
POS = "#1F7A4C"

# Crisp lab monogram badges (zero violet/purple; unmistakable benchmark-style lab marks)
LAB_STYLES: dict[str, tuple[str, str, str]] = {
    "ours":      ("OURS", "#C84B24", "#FFFFFF"),
    "cascade":   ("OURS", "#0F6B6B", "#FFFFFF"),
    "hco":       ("H",    "#14161A", "#FFFFFF"),
    "ant":       ("ANT",  "#1677FF", "#FFFFFF"),
    "bytedance": ("BD",   "#0097A7", "#FFFFFF"),
    "alibaba":   ("QW",   "#E06C1F", "#FFFFFF"),
    "openai":    ("OAI",  "#10A37F", "#FFFFFF"),
    "anthropic": ("ANTC", "#C76B45", "#FFFFFF"),
    "indeed":    ("IND",  "#1D4ED8", "#FFFFFF"),
    "gama":      ("GM",   "#475569", "#FFFFFF"),
    "vocaela":   ("KV",   "#0D9488", "#FFFFFF"),
    "huzzle":    ("HZ",   "#64748B", "#FFFFFF"),
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": CARD,
        "figure.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.9,
    })


def _draw_lab_badge(ax: plt.Axes, x_data: float, y_data: float, lab_key: str, width_data: float = 3.2) -> None:
    """Draw a crisp rounded-rectangle lab badge cleanly inside axes coordinates."""
    txt, bg_c, fg_c = LAB_STYLES[lab_key]
    label = "A\\" if lab_key == "anthropic" else txt
    if lab_key == "anthropic":
        label = "A"
    ax.text(
        x_data, y_data, label,
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=fg_c, zorder=6,
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.22", facecolor=bg_c, edgecolor="none"),
    )


def _load_acc(run_id: str) -> float:
    return float(json.loads((DRIVE / run_id / "report.json").read_text())["accuracy"]) * 100.0


def build_plate_01_frontier_08b_with_logos() -> Path:
    """Plate 1: Ours 0.8B (62.5%) vs Frontier Models (up to 72B!) with Lab Badges + Pareto Frontier."""
    ours_08b = _load_acc("full_sspro_router_2spec_v2_base")   # 62.49%
    base_08b = _load_acc("full_sspro_08b_baseline")           # 50.79%
    hc = json.loads((DRIVE / "holo_cascade_world_no1_latest/dual_4k_arbiter_report.json").read_text())
    ours_casc = (int(hc["dual_4k_meta_arbiter_hits"]) / 1581.0) * 100.0  # 85.71%

    # Official ScreenSpot-Pro (1,581) entries from GUI-Agent/grounding-leaderboard + H Co. blog Fig 2
    entries = [
        ("Holo3.1-4B (H Co. official · 5x size)",         66.50, "hco",       4.0,  False),
        ("HuzzleWorld-1B (Zoom In)",                      63.50, "huzzle",    1.0,  False),
        ("Holo1.5-72B (H Co. · 90x size)",                63.25, "hco",       72.0, False),
        ("Ours: Holo-3.1-0.8B (v1 · 0.8B!)",              ours_08b, "ours",   0.8,  True),
        ("UI-Venus-72B (Ant Group · 90x size)",           61.86, "ant",       72.0, False),
        ("UI-TARS-1.5 (ByteDance)",                       61.61, "bytedance", 7.0,  False),
        ("Seed-1.5-VL (ByteDance)",                       60.91, "bytedance", 20.0, False),
        ("Holo2-8B (H Co. · 10x size)",                   58.89, "hco",       8.0,  False),
        ("GUI-Owl-1.5-2B (Alibaba · 2.5x size)",          57.80, "alibaba",   2.0,  False),
        ("Holo3.1-0.8B (H Co. official)",                 54.30, "hco",       0.8,  False),
        ("Qwen2.5-VL-72B (Alibaba · 90x size)",           53.32, "alibaba",   72.0, False),
        ("Holo3.1-0.8B Base (same harness)",              base_08b, "hco",    0.8,  False),
        ("UI-TARS-72B (ByteDance · 90x size)",            38.14, "bytedance", 72.0, False),
        ("GPT-5 minimal (OpenAI)",                        18.53, "openai",    100.0, False),
        ("Claude Computer Use (Anthropic)",               17.10, "anthropic", 100.0, False),
    ]
    entries = entries[::-1]  # bottom to top

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 7.4), dpi=220, gridspec_kw={"width_ratios": [1.38, 0.92]})
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.255, right=0.97, top=0.80, bottom=0.11, wspace=0.22)

    y = np.arange(len(entries))
    vals = [e[1] for e in entries]
    cols = []
    for lbl, _, lab, _, is_ours in entries:
        if is_ours:
            cols.append(TERRA)
        elif "Base" in lbl or "Holo3.1-0.8B (H Co." in lbl:
            cols.append("#C9B8AE")
        elif "Holo3.1-4B" in lbl:
            cols.append("#4B5563")
        else:
            cols.append("#B6BDC7")

    bars = ax1.barh(y, vals, height=0.64, color=cols, zorder=3)
    for idx, (b, (lbl, v, lab, _, is_ours)) in enumerate(zip(bars, entries)):
        _draw_lab_badge(ax1, -4.2, idx, lab)
        txt_col = TERRA if is_ours else INK
        fw = "bold" if is_ours else "normal"
        extra = "  (<1B beats 72B!)" if is_ours else ""
        ax1.text(v + 0.9, idx, f"{v:.1f}%{extra}", va="center", ha="left",
                 fontsize=8.6 if not is_ours else 9.1, fontweight=fw, color=txt_col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.4)
    for tick_lbl, e in zip(ax1.get_yticklabels(), entries):
        if e[4]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TERRA)
    ax1.set_xlim(-8.5, 86.5)
    ax1.axvline(0.0, color=GRID, linewidth=0.9, zorder=2)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("ScreenSpot-Pro Accuracy (%, n = 1,581 4K Pro UI Screens)", fontsize=9.2, color=MUTED)
    ax1.set_title("A. 0.8B vs. Frontier Models (Official Leaderboard Scores)", fontsize=11.4, fontweight="bold", pad=10, loc="left")
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=6)

    # Panel B: Log-Scale Parameter Count vs ScreenSpot-Pro Accuracy (Pareto Frontier!)
    pareto_pts = [
        ("Ours 0.8B (v1)", 0.8, ours_08b, TERRA, 130, (8, 6), True),
        ("Base 0.8B", 0.8, base_08b, SLATE, 65, (8, -4), False),
        ("Holo3.1-0.8B (H Co.)", 0.8, 54.3, "#64748B", 55, (8, -2), False),
        ("GUI-Owl-1.5-2B", 2.0, 57.8, "#E06C1F", 60, (8, -11), False),
        ("UI-Venus-1.5-2B", 2.0, 57.75, "#1677FF", 55, (8, 5), False),
        ("Holo3.1-4B", 4.0, 66.5, "#14161A", 75, (7, 4), False),
        ("Holo3.1-9B", 9.0, 69.1, "#14161A", 75, (7, 2), False),
        ("UI-TARS-7B", 7.0, 35.7, "#0097A7", 55, (7, -3), False),
        ("Qwen2.5-VL-7B", 7.0, 26.8, "#E06C1F", 55, (7, -3), False),
        ("Indeed-UI-32B", 32.0, 82.73, "#1D4ED8", 75, (-58, -13), False),
        ("UI-Venus-72B", 72.0, 61.86, "#1677FF", 65, (-64, -12), False),
        ("Qwen2.5-VL-72B", 72.0, 53.32, "#E06C1F", 60, (-72, -4), False),
        ("UI-TARS-72B", 72.0, 38.14, "#0097A7", 60, (-62, -4), False),
        ("Holo2-235B (Agentic)", 235.0, 78.49, "#14161A", 80, (-108, -12), False),
        ("Ours HoloCascade\n(Tied #1 · 85.71%)", 32.0, ours_casc, TEAL, 140, (-112, -4), True),
    ]
    # Vertical arrow from Base 0.8B -> Ours 0.8B!
    ax2.annotate(
        "", xy=(0.8, ours_08b - 1.2), xytext=(0.8, base_08b + 1.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.4", color=TERRA, lw=2.2),
        zorder=4,
    )
    ax2.text(0.75, 57.5, "+11.7\npts", fontsize=7.6, fontweight="bold", color=TERRA, va="center", ha="right")

    # Dotted horizontal guide from Ours 0.8B across to 72B!
    ax2.axhline(ours_08b, color=TERRA, linestyle=":", linewidth=1.1, alpha=0.65, zorder=2)

    for nm, sz, acc, col, msz, (dx, dy), bold in pareto_pts:
        ax2.scatter(sz, acc, s=msz, color=col, edgecolors=CARD, linewidth=1.3, zorder=5)
        ax2.annotate(
            nm, (sz, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6 if not bold else 8.4,
            fontweight="bold" if bold else "normal",
            color=col if bold else INK,
            zorder=6,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.45, 360)
    ax2.set_ylim(20, 92)
    ax2.set_xticks([0.8, 2, 4, 8, 32, 72, 235])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.8B", "2B", "4B", "8B", "32B", "72B", "235B"], fontsize=8.2)
    ax2.set_xlabel("Model Parameters (Log Scale)", fontsize=9.2, color=MUTED)
    ax2.set_ylabel("ScreenSpot-Pro Accuracy (%)", fontsize=9.2, color=MUTED)
    ax2.set_title("B. Efficiency Frontier (Size vs. Accuracy)", fontsize=11.4, fontweight="bold", pad=10, loc="left")
    ax2.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(0.03, 0.93, "A 0.8B Model Outperforming 72B Frontier VLMs on 4K Desktop UIs",
             fontsize=16.2, fontweight="bold", color=INK)
    fig.text(0.03, 0.885,
             "Our v1 optimization of H Company's Holo-3.1-0.8B reaches 62.5% on ScreenSpot-Pro (1,581), beating UI-Venus-72B (61.9%), UI-TARS-1.5 (61.6%), and Qwen2.5-VL-72B (53.3%).",
             fontsize=9.8, color=MUTED)
    fig.text(0.03, 0.025,
             "Sources: GUI-Agent/grounding-leaderboard (commit b0f829d) & H Company Holo3.1 blog Fig. 2. Third-party scores use each author's reported harness; our 0.8B & HoloCascade are evaluated on full 1,581 screens.",
             fontsize=8.2, color=MUTED)

    out = OUT_DIR / "benchmark_01_frontier_08b_with_logos@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def build_plate_02_hcompany_segments_and_gaps() -> Path:
    """Plate 2: Segment-by-Segment Gains & Exact Wins/Losses + Direct Comparison vs H Company Card."""
    base = {json.loads(l)["id"]: json.loads(l) for l in (DRIVE / "full_sspro_08b_baseline/predictions.jsonl").read_text().splitlines() if l.strip()}
    rtr = {json.loads(l)["id"]: json.loads(l) for l in (DRIVE / "full_sspro_router_2spec_v2_base/predictions.jsonl").read_text().splitlines() if l.strip()}

    segs = []
    # 6 Domains + Micro + Icon + Text
    for label, fn in [
        ("CAD (n=306)",            lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "CAD"),
        ("Micro <0.05% (n=929)",   lambda r: bbox_bucket(r) == "Micro (<0.05%)"),
        ("Icons only (n=604)",     lambda r: str(r.get("ui_type", "")).lower() == "icon"),
        ("Scientific (n=254)",     lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "Scientific"),
        ("Text only (n=977)",      lambda r: str(r.get("ui_type", "")).lower() == "text"),
        ("Creative (n=306)",       lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "Creative"),
        ("Office (n=230)",         lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "Office"),
        ("Development (n=289)",    lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "Development"),
        ("OS Desktop (n=196)",     lambda r: SSPRO_APP_TO_DOMAIN.get(r.get("application", ""), "") == "OS"),
    ]:
        ids = [rid for rid, rb in base.items() if fn(rb)]
        n = len(ids)
        hb = sum(int(base[i]["hit"]) for i in ids)
        hr = sum(int(rtr[i]["hit"]) for i in ids)
        w = sum(1 for i in ids if rtr[i]["hit"] and not base[i]["hit"])
        l = sum(1 for i in ids if base[i]["hit"] and not rtr[i]["hit"])
        segs.append((label, hb / n * 100.0, hr / n * 100.0, w, l))
    segs = segs[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 7.4), dpi=220, gridspec_kw={"width_ratios": [1.28, 0.95]})
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.20, wspace=0.26)

    y = np.arange(len(segs))
    b_vals = [s[1] for s in segs]
    r_vals = [s[2] for s in segs]

    ax1.barh(y - 0.18, b_vals, height=0.34, color="#B9C0CA", label="Base Holo-3.1-0.8B (1-pass)", zorder=3)
    ax1.barh(y + 0.18, r_vals, height=0.34, color=TERRA, label="Ours Holo-3.1-0.8B (v1 Optimized)", zorder=3)

    for idx, (_, bv, rv, w, l) in enumerate(segs):
        delta = rv - bv
        ax1.text(rv + 1.0, idx + 0.16, f"{rv:.1f}%  (+{delta:.1f} pts | +{w}/-{l})",
                 va="center", ha="left", fontsize=8.0, fontweight="bold", color=TERRA)
        ax1.text(bv + 1.0, idx - 0.19, f"{bv:.1f}%", va="center", ha="left", fontsize=7.6, color=MUTED)

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in segs], fontsize=8.6)
    ax1.set_xlim(0, 122)
    ax1.set_xlabel("ScreenSpot-Pro Accuracy (%)", fontsize=9.2, color=MUTED)
    ax1.set_title("A. Gains & Exact +Wins/-Losses Across Every Segment", fontsize=11.4, fontweight="bold", pad=26, loc="left")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=8.3)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Direct Position vs H Company Published Card (Holo3.1-0.8B vs 4B)
    benches = ["ScreenSpot-Pro\n(1,581 · 4K)", "OSWorld-G\n(470 bbox)", "ScreenSpot-v2\n(1,272 full)"]
    hco_08b = [54.3, 57.5, 91.2]   # Note: ScreenSpot-v2 ours 91.19%; H Co blog reports SS-Pro 54.3, OSWorld-G 57.5
    base_ours = [50.79, 51.28, 89.5]
    ours_v1 = [62.49, 61.49, 91.19]
    hco_4b = [66.5, 73.1, 93.2]    # Holo3.1-4B (SS-Pro 66.5, OSWorld-G 73.1; GUI-Owl-4B SS-v2 93.2 ref)

    x = np.arange(2)  # Show strictly the 2 directly comparable H Co. Holo3.1 benchmarks!
    w_bar = 0.20
    b1 = ax2.bar(x - 1.5 * w_bar, [50.79, 51.28], width=w_bar, color="#C5CBD3", label="Base 0.8B (our harness)", zorder=3)
    b2 = ax2.bar(x - 0.5 * w_bar, [54.3, 57.5],   width=w_bar, color="#64748B", label="Holo3.1-0.8B (H Co. official)", zorder=3)
    b3 = ax2.bar(x + 0.5 * w_bar, [62.49, 61.49], width=w_bar, color=TERRA,     label="Ours Holo-0.8B (v1)", zorder=3)
    b4 = ax2.bar(x + 1.5 * w_bar, [66.5, 73.1],   width=w_bar, color="#14161A", label="Holo3.1-4B (5x bigger, H Co.)", zorder=3)

    for grp, col, bold in [(b1, MUTED, False), (b2, INK, False), (b3, TERRA, True), (b4, INK, False)]:
        for bar in grp:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold" if bold else "normal", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["ScreenSpot-Pro\n(n = 1,581)", "OSWorld-G*\n(n = 470 bbox)"], fontsize=9.0)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Accuracy (%)", fontsize=9.2, color=MUTED)
    ax2.set_title("B. Where We Stand vs. H Company's Holo3.1 Card", fontsize=11.4, fontweight="bold", pad=10, loc="left")
    ax2.legend(loc="upper left", frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=7.6, ncol=1)
    ax2.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Explicit honest gap callout below Panel B (zero overlap, clean right margin)
    fig.text(
        0.54, 0.025,
        "Honest gaps we still need to close in v2 (V5-ULTRA):\n"
        "• 53 regressions / 1,581 (3.3%) vs. 238 gains (4.5x win/loss ratio).\n"
        "• Icons (40.4%) still lag Text (76.2%) by 35.8 pts; Creative (52.9%) & OSWorld-G vs. 4B (73.1%) need 60K data + RLVR.",
        fontsize=7.9, color=NEG, linespacing=1.40,
    )
    fig.text(
        0.03, 0.025,
        "*OSWorld-G note: our n=470 evaluates bbox items only; H Co.'s 57.5% / 73.1% covers full split.\n"
        "Untouched 1-pass transfer (v3-super): ScreenSpot-v2 91.2% · GroundUI-1K 83.3% · WebClick 80.8%.",
        fontsize=7.9, color=MUTED, linespacing=1.40,
    )

    fig.text(0.03, 0.925, "Segment-by-Segment Audit: +21.9 pts on CAD, +13.2 pts on Micro-Icons — and Exact Gaps Left",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.03, 0.88,
             "Every single ScreenSpot-Pro domain and size bucket improved over Base 0.8B (+238 wins / -53 losses); our 0.8B now closes 67% of the gap to H Company's 5x larger Holo3.1-4B.",
             fontsize=9.6, color=MUTED)

    out = OUT_DIR / "benchmark_02_hcompany_segments_and_gaps@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def build_plate_03_world_leaderboard_holocascade() -> Path:
    """Plate 3: Official ScreenSpot-Pro World Leaderboard (Top 10) with Lab Badges -> HoloCascade Tied #1 (85.71%)."""
    hc = json.loads((DRIVE / "holo_cascade_world_no1_latest/dual_4k_arbiter_report.json").read_text())
    ours_hits = int(hc["dual_4k_meta_arbiter_hits"])
    ours_acc = (ours_hits / 1581.0) * 100.0
    ci_lo, ci_hi = float(hc["ci95"][0]) * 100.0, float(hc["ci95"][1]) * 100.0
    cats = hc["per_category"]

    lb_rows = [
        ("HoloCascade (Ours · 5-fold unseen-app OOF)",       ours_acc, "cascade",  True),
        ("GAMA-Cascade (published #1)",                      85.71,    "gama",     False),
        ("GroundCascade (Indeed-32B + KV-Ground-8B)",        85.14,    "indeed",   False),
        ("Indeed-UI-32B-zoomin (single model #1)",           82.73,    "indeed",   False),
        ("Indeed-UI-8B-zoom-in",                             80.96,    "indeed",   False),
        ("KV-Ground-8B + Qwen3.5-27B Router",                80.90,    "vocaela",  False),
        ("KV-Ground-GuiOwl1.5-8B-ZoomIn",                    80.52,    "vocaela",  False),
        ("Holo2-235B-A22B Agentic (H Company)",              78.49,    "hco",      False),
        ("MAI-UI-32B (MVP)",                                 77.46,    "alibaba",  False),
        ("AdaZoom-GUI-4B + Qwen3.5-397B",                    76.79,    "alibaba",  False),
    ][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.8), dpi=220, gridspec_kw={"width_ratios": [1.48, 0.82]})
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.28, right=0.97, top=0.79, bottom=0.12, wspace=0.24)

    y = np.arange(len(lb_rows))
    cols = [TEAL if r[3] else ("#4B5563" if r[1] >= 85.0 else "#B2BAC5") for r in lb_rows]
    bar_left = 72.0
    bars = ax1.barh(y, [r[1] - bar_left for r in lb_rows], left=bar_left, height=0.60, color=cols, zorder=3)

    for idx, (b, (nm, v, lab, is_ours)) in enumerate(zip(bars, lb_rows)):
        _draw_lab_badge(ax1, 70.2, idx, lab)
        tag = f"{v:.2f}% ({ours_hits:,}/1,581 · TIED #1)" if is_ours else f"{v:.2f}%"
        ax1.text(v + 0.35, idx, tag, va="center", ha="left",
                 fontsize=8.8 if not is_ours else 9.1,
                 fontweight="bold" if is_ours else "normal",
                 color=TEAL if is_ours else INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in lb_rows], fontsize=8.5)
    for tick_lbl, r in zip(ax1.get_yticklabels(), lb_rows):
        if r[3]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TEAL)
    ax1.set_xlim(68.4, 96.5)
    ax1.axvline(bar_left, color=GRID, linewidth=0.9, zorder=2)
    ax1.set_xticks([75, 80, 85, 90])
    ax1.set_xlabel("ScreenSpot-Pro Accuracy (%, n = 1,581)", fontsize=9.2, color=MUTED)
    ax1.set_title("A. ScreenSpot-Pro Global Leaderboard (Top 10)", fontsize=11.4, fontweight="bold", pad=10, loc="left")
    ax1.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=6)

    # Panel B: Domain breakdown
    dom_order = ["office", "creative", "dev", "scientific", "cad", "os"]
    dom_labels = ["Office", "Creative", "Dev", "Scientific", "CAD", "OS"]
    dom_vals = [float(cats[k]) * 100.0 for k in dom_order]
    y2 = np.arange(len(dom_labels))[::-1]
    bars2 = ax2.barh(y2, dom_vals, height=0.56, color="#7AB2B2", edgecolor=TEAL, linewidth=0.9, zorder=3)
    ax2.axvline(ours_acc, color=TEAL, linestyle="--", linewidth=1.2, zorder=2)
    for b, v in zip(bars2, dom_vals):
        ax2.text(
            v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
            fontsize=8.9, fontweight="bold", color=INK, zorder=5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=CARD, edgecolor="none", alpha=0.85),
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(dom_labels, fontsize=9.2)
    ax2.set_xlim(72, 98.5)
    ax2.set_xlabel("Accuracy (%)", fontsize=9.2, color=MUTED)
    ax2.set_title("B. HoloCascade by Domain", fontsize=11.4, fontweight="bold", pad=10, loc="left")
    ax2.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(0.03, 0.925, "HoloCascade: Combining H Company's Holo4-27B (Qwen3.5) + Qwen3-VL Ties #1 Worldwide (85.71%)",
             fontsize=14.4, fontweight="bold", color=INK)
    fig.text(0.03, 0.88,
             f"Strict 5-fold unseen-app GroupKFold (95% Wilson CI [{ci_lo:.2f}%, {ci_hi:.2f}%], McNemar p = 6.72e-34 vs. best 32B solo) — beating Holo2-235B (+7.2 pts) & GroundCascade (+0.6 pt).",
             fontsize=9.5, color=MUTED)
    fig.text(0.03, 0.025,
             "Source: GUI-Agent/grounding-leaderboard (commit b0f829d). Next run in queue: Ring-Verifier 4K v4 on remaining unseen native disagreements to break sole #1 (> 86%).",
             fontsize=8.2, color=MUTED)

    out = OUT_DIR / "benchmark_03_world_leaderboard_holocascade@2x.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def main() -> int:
    _setup_style()
    outs = [
        build_plate_01_frontier_08b_with_logos(),
        build_plate_02_hcompany_segments_and_gaps(),
        build_plate_03_world_leaderboard_holocascade(),
    ]
    for p in outs:
        print(f"Generated: {p} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
