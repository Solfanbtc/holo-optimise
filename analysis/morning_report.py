"""Generate crisp, dependency-free SVG Pareto & Bbox-Size breakthrough charts from verified Drive reports.

Sober visual palette (deep navy, steel blue, teal, warm amber, slate — zero purple/violet).
Reads only verified raw `report.json` / `predictions.jsonl` artifacts from Google Drive.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

DRIVE_ROOT = Path("/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs")
OUT_DIR = Path(__file__).resolve().parent.parent / "runs" / "morning_report"

NAVY = "#13293D"
STEEL = "#247BA0"
TEAL = "#0F766E"
AMBER = "#D97706"
SLATE = "#64748B"
CRIMSON = "#B91C1C"


def _load_report(name: str) -> dict | None:
    p = DRIVE_ROOT / name / "report.json"
    return json.loads(p.read_text()) if p.exists() else None


def _load_preds(name: str) -> list[dict] | None:
    p = DRIVE_ROOT / name / "predictions.jsonl"
    if not p.exists():
        return None
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _panel_pareto(
    ox: float,
    oy: float,
    pw: float,
    ph: float,
    title: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    points: list[tuple[str, str, str, float, float]],
    hline: tuple[float, str, str] | None = None,
) -> list[str]:
    els: list[str] = []
    els.append(f'<text x="{ox + pw/2:.1f}" y="{oy - 14:.1f}" text-anchor="middle" font-size="15" font-weight="700" fill="{NAVY}">{html.escape(title)}</text>')
    els.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>')

    # Grid lines
    for t in range(5):
        frac = t / 4.0
        yv = ymin + frac * (ymax - ymin)
        py = oy + ph - frac * ph
        els.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-dasharray="4 4"/>')
        els.append(f'<text x="{ox-8:.1f}" y="{py+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.0f}%</text>')

        xv = xmin + frac * (xmax - xmin)
        px = ox + frac * pw
        els.append(f'<line x1="{px:.1f}" y1="{oy}" x2="{px:.1f}" y2="{oy+ph}" stroke="#E2E8F0" stroke-dasharray="4 4"/>')
        els.append(f'<text x="{px:.1f}" y="{oy+ph+18:.1f}" text-anchor="middle" font-size="11" fill="#475569">{xv:.0f} ms</text>')

    if hline:
        hy, hcol, hlbl = hline
        py = oy + ph - ((hy - ymin) / (ymax - ymin)) * ph
        els.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox+pw}" y2="{py:.1f}" stroke="{hcol}" stroke-width="1.8" stroke-dasharray="6 4"/>')
        els.append(f'<text x="{ox+pw-8:.1f}" y="{py-6:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="{hcol}">{html.escape(hlbl)}</text>')

    for rn, lbl, col, dx, dy in points:
        rep = _load_report(rn)
        if not rep:
            continue
        xval = rep["efficiency"]["latency_median_ms"]
        yval = rep["accuracy"] * 100.0
        px = ox + ((xval - xmin) / (xmax - xmin)) * pw
        py = oy + ph - ((yval - ymin) / (ymax - ymin)) * ph
        r = 7.5 if col in (AMBER, TEAL, CRIMSON) else 5.5
        els.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#0F172A" stroke-width="1.2"/>')
        anchor = "end" if dx < 0 else "start"
        fw = "700" if col in (AMBER, TEAL, CRIMSON) else "500"
        els.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" font-size="11.5" font-weight="{fw}" fill="#0F172A">{html.escape(lbl)}</text>')

    els.append(f'<text x="{ox+pw/2:.1f}" y="{oy+ph+40:.1f}" text-anchor="middle" font-size="12" fill="#334155">Latence médiane P50 (ms / clic — plus bas = meilleur)</text>')
    return els


def build_pareto_svg(out_path: Path) -> None:
    w, h = 1280, 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<text x="{w/2}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="{NAVY}">Holo-3.1-0.8B — Frontière de Pareto Précision vs Latence (30 Nov 2026)</text>',
    ]
    parts += _panel_pareto(
        75, 80, 530, 360,
        "OSWorld-G COMPLET (n = 470)",
        0, 1600, 49, 63,
        [
            ("full_oswg_08b_baseline", "Base 0.8B (51.3%, 1397ms)", SLATE, -10, -10),
            ("full_oswg_08b_writeback_1pass", "Write-Back 1p (53.0%)", STEEL, 10, 14),
            ("full_oswg_super4_qk75_1pass", "Super-4 QK75 1p (53.2%)", STEEL, 10, -8),
            ("full_oswg_v2opd27_qk75_1pass", "V2-OPD-27B-QK75 1p (57.7% @ 132ms)", TEAL, 12, 4),
            ("full_oswg_08b_reczoom_v2", "Base RecZoom v2 (58.1%)", SLATE, 10, -8),
            ("full_oswg_08b_tournament", "Base Tournament (58.3%)", NAVY, 12, 14),
            ("full_oswg_v2opd27_qk75_reground", "V2-OPD-27B-QK75 Reground (60.85% @ 271ms)", AMBER, 12, -8),
        ],
    )
    parts += _panel_pareto(
        685, 80, 530, 360,
        "ScreenSpot-Pro Seed-42 (n = 200) vs Holo-3.1-4B",
        0, 3600, 53, 73,
        [
            ("sspro_08b_baseline", "Base 0.8B (55.5%)", SLATE, 10, 14),
            ("sspro200_seed42_holo4_ties_qk75_1pass", "TIES QK75 1p (57.5%)", STEEL, 10, 14),
            ("sspro200_seed42_v2opd27_qk75_1pass", "V2-OPD-27B-QK75 1p (59.5% @ 276ms)", TEAL, 12, -8),
            ("sspro200_seed42_holo4_27b_reground", "Holo4-27B Reground (66.5% @ 843ms)", NAVY, 12, -8),
            ("sspro200_seed42_rloo_pure_reczoom", "RLOO Pure RecZoom (67.0%)", NAVY, -12, 16),
            ("sspro200_holo4_08b_from27b_reczoom", "Holo4-27B RecZoom (67.5%)", AMBER, -12, -10),
            ("sspro_4b_baseline", "Ref Holo-3.1-4B (70.5%, 5x plus gros)", CRIMSON, -12, -10),
        ],
        hline=(69.0, TEAL, "Routeur 2x 0.8B : 69,00 % (Union Oracle : 76,00 %)"),
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts))


def _bucket(row: dict) -> str:
    w, h = row["img_size"]
    x1, y1, x2, y2 = row["bbox"]
    frac = max(0.0, (x2 - x1) * (y2 - y1)) / max(float(w * h), 1.0)
    if frac < 0.0005:
        return "Micro (<0.05%)"
    if frac < 0.0020:
        return "Small (0.05-0.2%)"
    if frac < 0.0100:
        return "Medium (0.2-1%)"
    return "Large (>1%)"


def _panel_bars(
    ox: float, oy: float, pw: float, ph: float, title: str,
    buckets: list[str], series: list[tuple[str, str, str]], ymax: float = 100.0,
) -> list[str]:
    els = [
        f'<text x="{ox + pw/2:.1f}" y="{oy - 14:.1f}" text-anchor="middle" font-size="15" font-weight="700" fill="{NAVY}">{html.escape(title)}</text>',
        f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>',
    ]
    for t in range(6):
        yv = t * ymax / 5.0
        py = oy + ph - (yv / ymax) * ph
        els.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-dasharray="4 4"/>')
        els.append(f'<text x="{ox-8:.1f}" y="{py+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.0f}%</text>')

    loaded = [(lbl, _load_preds(rn), col) for lbl, rn, col in series]
    n_b = len(buckets)
    n_s = len(loaded)
    grp_w = pw / n_b
    bar_w = (grp_w * 0.72) / n_s

    for bi, bk in enumerate(buckets):
        gx = ox + bi * grp_w + grp_w * 0.14
        els.append(f'<text x="{ox + (bi + 0.5)*grp_w:.1f}" y="{oy + ph + 18:.1f}" text-anchor="middle" font-size="11" fill="#1E293B">{html.escape(bk)}</text>')
        for si, (lbl, rows, col) in enumerate(loaded):
            if not rows:
                continue
            sub = [r for r in rows if _bucket(r) == bk]
            val = (sum(1 for r in sub if r["hit"]) / max(len(sub), 1)) * 100.0
            bh = (val / ymax) * ph
            bx = gx + si * bar_w
            by = oy + ph - bh
            els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            els.append(f'<text x="{bx + (bar_w-3)/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0F172A">{val:.1f}</text>')

    # Legend
    lx = ox + 12
    ly = oy + 18
    for lbl, _, col in loaded:
        els.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" fill="{col}" rx="2"/>')
        els.append(f'<text x="{lx+16}" y="{ly}" font-size="11" fill="#1E293B">{html.escape(lbl)}</text>')
        ly += 17
    return els


def build_bbox_svg(out_path: Path) -> None:
    w, h = 1280, 490
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<text x="{w/2}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="{NAVY}">Gains par taille de cible UI — 0.8B bat Holo-3.1-4B sur les petites cibles (85,2 % vs 84,0 %)</text>',
    ]
    parts += _panel_bars(
        70, 80, 540, 350,
        "OSWorld-G COMPLET (n = 470)",
        ["Micro (<0.05%)", "Small (0.05-0.2%)", "Medium (0.2-1%)", "Large (>1%)"],
        [
            ("Base 0.8B (1p)", "full_oswg_08b_baseline", SLATE),
            ("V2-OPD-27B-QK75 (1p)", "full_oswg_v2opd27_qk75_1pass", TEAL),
            ("V2-OPD-27B-QK75 Reground", "full_oswg_v2opd27_qk75_reground", AMBER),
        ],
        ymax=90.0,
    )
    parts += _panel_bars(
        680, 80, 540, 350,
        "ScreenSpot-Pro Seed-42 (n = 200)",
        ["Micro (<0.05%)", "Small (0.05-0.2%)", "Medium (0.2-1%)"],
        [
            ("Base 0.8B (1p)", "sspro_08b_baseline", SLATE),
            ("V2-OPD-27B-QK75 (1p)", "sspro200_seed42_v2opd27_qk75_1pass", TEAL),
            ("Holo4-27B RecZoom (0.8B)", "sspro200_holo4_08b_from27b_reczoom", AMBER),
            ("Ref Holo-3.1-4B (5x)", "sspro_4b_baseline", NAVY),
        ],
        ymax=100.0,
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_pareto_svg(OUT_DIR / "pareto_accuracy_latency.svg")
    build_bbox_svg(OUT_DIR / "bbox_size_breakthrough.svg")
    print(f"Generated crisp SVG charts in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
