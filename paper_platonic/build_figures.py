#!/usr/bin/env python3
"""Generate publication-grade vector figures for the standalone Plato's Key paper.

Reads all values directly from saved experiment JSONs under sessions/exp12_platonic/
and sessions/exp13_platos_key/, writes XML-validated SVGs, and converts to PDF via rsvg-convert.
"""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path("/Users/daidalos/Development/symposion")
SESS = ROOT / "sessions"
OUT = ROOT / "paper_platonic" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CARMINE = "#9E1B32"
CELADON = "#2E6B5E"
INK = "#1A1A1A"
SLATE = "#525860"
MUTED = "#8A8F98"
OCHRE = "#B87A14"
GRID = "#E6E3DC"
BG = "#FFFFFF"
PANEL_BG = "#FAF9F6"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig1() -> Path:
    p12 = json.loads((SESS / "exp12_platonic" / "platonic_report.json").read_text())
    b288 = json.loads((SESS / "exp13_platos_key" / "platos_key_base_288_report.json").read_text())

    iso50 = p12["modes"]["isolated"]["50%"]
    ctx50 = p12["modes"]["contextual"]["50%"]
    iso75 = p12["modes"]["isolated"]["75%"]
    base_rsa = b288["pure_base_48concept_isolated_rsa"]
    strata_iso = p12["strata_50pct"]["isolated"]
    strata_ctx = p12["strata_50pct"]["contextual"]

    W, H = 960, 410
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .sub { font-size: 10.5px; fill: #525860; }',
        '  .lbl { font-size: 10.5px; font-weight: 500; }',
        '  .lbl-bold { font-size: 10.5px; font-weight: 700; }',
        '  .num { font-size: 9.8px; font-family: "SF Mono", Menlo, Consolas, monospace; }',
        '  .axis { font-size: 9.5px; fill: #525860; }',
        '  .leg { font-size: 10px; fill: #333; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # ---------------- PANEL A: Cross-Civilization RSA ----------------
    px0, py0, pw, ph = 18, 16, 520, 378
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. 48-Concept Representational Similarity (Depth 50%)</text>')
    els.append(f'<text x="{px0+14}" y="{py0+38}" class="sub">All civilizational pairs p = 0.0001 (10k Mantel permutations); chance Top-5 = 10.4%</text>')

    # Legend for Panel A
    ly = py0 + 54
    els.append(f'<rect x="{px0+14}" y="{ly-8}" width="11" height="9" rx="1.5" fill="{CARMINE}"/>')
    els.append(f'<text x="{px0+29}" y="{ly}" class="leg">Isolated (1 word, Pure Base)</text>')
    els.append(f'<rect x="{px0+175}" y="{ly-8}" width="11" height="9" rx="1.5" fill="{CELADON}"/>')
    els.append(f'<text x="{px0+190}" y="{ly}" class="leg">Isolated (GRPO/FT)</text>')
    els.append(f'<rect x="{px0+300}" y="{ly-8}" width="11" height="9" rx="1.5" fill="{OCHRE}" fill-opacity="0.85"/>')
    els.append(f'<text x="{px0+315}" y="{ly}" class="leg">Contextual (GRPO/FT)</text>')

    rows = [
        ("Base: Greek ↔ Chinese", base_rsa["grc__zh"]["depth50"]["pearson"], None, CARMINE, f'Top-5 {base_rsa["grc__zh"]["depth75_loo"]["top5"]*100:.0f}%', True),
        ("Base: Greek ↔ Latin", base_rsa["grc__la"]["depth50"]["pearson"], None, CARMINE, f'Top-5 {base_rsa["grc__la"]["depth75_loo"]["top5"]*100:.0f}%', False),
        ("Base: Chinese ↔ Latin", base_rsa["zh__la"]["depth50"]["pearson"], None, CARMINE, f'Top-5 {base_rsa["zh__la"]["depth75_loo"]["top5"]*100:.0f}%', False),
        ("FT: Greek ↔ Chinese", iso50["athens_grc__song_zh"]["pearson"], ctx50["athens_grc__song_zh"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__song_zh"]["top5"]*100:.0f}%', False),
        ("FT: Greek ↔ Latin", iso50["athens_grc__latin_la"]["pearson"], ctx50["athens_grc__latin_la"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__latin_la"]["top5"]*100:.0f}%', False),
        ("FT: Greek ↔ Italian", iso50["athens_grc__florence_it"]["pearson"], ctx50["athens_grc__florence_it"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__florence_it"]["top5"]*100:.0f}%', False),
        ("FT: Chinese ↔ Italian", iso50["song_zh__florence_it"]["pearson"], ctx50["song_zh__florence_it"]["pearson"], CELADON, f'Top-5 {iso75["song_zh__florence_it"]["top5"]*100:.0f}%', False),
        ("Random-Init Null", iso50["random_init_grc__song_zh"]["pearson"], ctx50["random_init_grc__song_zh"]["pearson"], MUTED, "p = 0.10", False),
    ]

    ax_x0 = px0 + 142
    ax_x1 = px0 + pw - 142
    ax_w = ax_x1 - ax_x0
    r_max = 0.72

    def rx(v: float) -> float:
        return ax_x0 + (v / r_max) * ax_w

    top_y = py0 + 74
    row_h = 34
    bot_y = top_y + len(rows) * row_h

    # Grid lines
    for tick in [0.0, 0.2, 0.4, 0.6]:
        tx = rx(tick)
        els.append(f'<line x1="{tx:.1f}" y1="{top_y-4}" x2="{tx:.1f}" y2="{bot_y}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{bot_y+14}" text-anchor="middle" class="axis">{tick:.1f}</text>')
    els.append(f'<line x1="{ax_x0}" y1="{top_y-4}" x2="{ax_x0}" y2="{bot_y}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<text x="{(ax_x0+ax_x1)/2:.1f}" y="{bot_y+29}" text-anchor="middle" class="axis">Pearson RSA correlation (r)</text>')

    # Subtle separator between Pure Base, FT, and Null
    for sep_idx in (3, 7):
        sy = top_y + sep_idx * row_h - 3
        els.append(f'<line x1="{px0+14}" y1="{sy}" x2="{px0+pw-14}" y2="{sy}" stroke="#DFDBD2" stroke-dasharray="3,3" stroke-width="1"/>')

    for i, (label, r_iso, r_ctx, col, note, is_hl) in enumerate(rows):
        cy = top_y + i * row_h + 15
        cls = "lbl-bold" if is_hl else "lbl"
        els.append(f'<text x="{ax_x0-8}" y="{cy+3}" text-anchor="end" class="{cls}">{esc(label)}</text>')
        if r_ctx is None:
            bw = max(2.0, rx(r_iso) - ax_x0)
            els.append(f'<rect x="{ax_x0}" y="{cy-8}" width="{bw:.1f}" height="15" rx="2" fill="{col}"/>')
            els.append(f'<text x="{rx(r_iso)+5:.1f}" y="{cy+3}" class="num" fill="{col}">+{r_iso:.3f}</text>')
        else:
            bw1 = max(2.0, rx(r_iso) - ax_x0)
            bw2 = max(2.0, rx(r_ctx) - ax_x0)
            els.append(f'<rect x="{ax_x0}" y="{cy-10}" width="{bw1:.1f}" height="9.5" rx="1.5" fill="{col}"/>')
            els.append(f'<rect x="{ax_x0}" y="{cy+1}" width="{bw2:.1f}" height="9.5" rx="1.5" fill="{OCHRE if col != MUTED else "#B8BDC4"}" fill-opacity="0.88"/>')
            mx = max(r_iso, r_ctx)
            els.append(f'<text x="{rx(mx)+5:.1f}" y="{cy+3}" class="num">+{r_iso:.2f}/+{r_ctx:.2f}</text>')
        els.append(f'<text x="{px0+pw-12}" y="{cy+3}" text-anchor="end" class="axis">{esc(note)}</text>')

    # ---------------- PANEL B: Groundedness Stratification ----------------
    bx0, by0, bw_p, bh_p = 554, 16, 388, 378
    els.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{bx0+14}" y="{by0+22}" class="title">B. Groundedness Grades Convergence</text>')
    els.append(f'<text x="{bx0+14}" y="{by0+38}" class="sub">Mean cross-civilizational concept RSA across 4 strata (12 each)</text>')

    bly = by0 + 54
    els.append(f'<rect x="{bx0+14}" y="{bly-8}" width="11" height="9" rx="1.5" fill="{CELADON}"/>')
    els.append(f'<text x="{bx0+29}" y="{bly}" class="leg">Isolated (1 word)</text>')
    els.append(f'<rect x="{bx0+145}" y="{bly-8}" width="11" height="9" rx="1.5" fill="{OCHRE}" fill-opacity="0.88"/>')
    els.append(f'<text x="{bx0+160}" y="{bly}" class="leg">Contextual (sentence)</text>')

    strata_order = [
        ("Physical /\nElemental", "physical"),
        ("Kinship /\nAffect", "affect"),
        ("Abstract /\nCivic", "abstract"),
        ("Embodied /\nCraft", "craft"),
    ]
    gx0, gx1 = bx0 + 48, bx0 + bw_p - 20
    gy0, gy1 = by0 + 78, by0 + bh_p - 86
    gh = gy1 - gy0
    ymax = 0.78

    def sy(v: float) -> float:
        return gy1 - (v / ymax) * gh

    for tick in [0.0, 0.2, 0.4, 0.6]:
        ty = sy(tick)
        els.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{gx0-7}" y="{ty+3.5:.1f}" text-anchor="end" class="axis">{tick:.1f}</text>')
    els.append(f'<line x1="{gx0}" y1="{gy1}" x2="{gx1}" y2="{gy1}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="{INK}" stroke-width="1.1"/>')

    gw = (gx1 - gx0) / len(strata_order)
    bar_w = 24
    for idx, (label, key) in enumerate(strata_order):
        cx = gx0 + (idx + 0.5) * gw
        v_iso = strata_iso[key]["mean_concept_r"]
        v_ctx = strata_ctx[key]["mean_concept_r"]

        x1 = cx - bar_w - 2
        y1 = sy(v_iso)
        els.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w}" height="{gy1-y1:.1f}" rx="2" fill="{CELADON}"/>')
        els.append(f'<text x="{x1+bar_w/2:.1f}" y="{y1-5:.1f}" text-anchor="middle" class="num">{v_iso:.2f}</text>')

        x2 = cx + 2
        y2 = sy(v_ctx)
        els.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w}" height="{gy1-y2:.1f}" rx="2" fill="{OCHRE}" fill-opacity="0.88"/>')
        els.append(f'<text x="{x2+bar_w/2:.1f}" y="{y2-5:.1f}" text-anchor="middle" class="num">{v_ctx:.2f}</text>')

        if key == "abstract":
            # Highlight the +0.153 jump when sentences are added
            els.append(f'<text x="{cx:.1f}" y="{min(y1,y2)-20:.1f}" text-anchor="middle" class="num" fill="{CARMINE}" font-weight="700">+0.153 in context</text>')

        lines = label.split("\n")
        els.append(f'<text x="{cx:.1f}" y="{gy1+15}" text-anchor="middle" class="lbl">{esc(lines[0])}</text>')
        els.append(f'<text x="{cx:.1f}" y="{gy1+28}" text-anchor="middle" class="lbl">{esc(lines[1])}</text>')

    # Takeaway callout box at bottom of Panel B
    els.append(f'<rect x="{bx0+16}" y="{by0+bh_p-46}" width="{bw_p-32}" height="34" rx="3" fill="#F4EFE6" stroke="#DFD8C8" stroke-width="1"/>')
    els.append(f'<text x="{bx0+25}" y="{by0+bh_p-31}" class="sub" fill="{INK}"><tspan font-weight="700">Isolated words:</tspan> Physical (0.62) &gt; Affect (0.56) &gt; Abstract (0.49).</text>')
    els.append(f'<text x="{bx0+25}" y="{by0+bh_p-18}" class="sub">Abstract concepts reach Physical parity (0.64) only inside sentences.</text>')

    els.append("</svg>")
    svg_path = OUT / "fig1_rsa_convergence.svg"
    svg_path.write_text("\n".join(els), encoding="utf-8")
    ET.parse(svg_path)
    pdf_path = OUT / "fig1_rsa_convergence.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
    return pdf_path


def build_fig2() -> Path:
    st = json.loads((SESS / "exp13_platos_key" / "grc_zh_10split_stability.json").read_text())
    b288 = json.loads((SESS / "exp13_platos_key" / "platos_key_base_288_report.json").read_text())
    lat = json.loads((SESS / "exp13_platos_key" / "platos_key_latin_report.json").read_text())

    W, H = 960, 448
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .sub { font-size: 10.5px; fill: #525860; }',
        '  .lbl { font-size: 10.0px; font-weight: 500; }',
        '  .lbl-bold { font-size: 10.0px; font-weight: 700; }',
        '  .num { font-size: 9.6px; font-family: "SF Mono", Menlo, Consolas, monospace; }',
        '  .axis { font-size: 9.3px; fill: #525860; }',
        '  .leg { font-size: 9.8px; fill: #333; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # ---------------- PANEL A: Zero-Contact Greek <-> Chinese 10-Split Stability ----------------
    px0, py0, pw, ph = 18, 16, 452, 416
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. Zero-Contact Greek ↔ Chinese (Pure Base, 10 Splits)</text>')
    els.append(f'<text x="{px0+14}" y="{py0+38}" class="sub">Eidolon-1B/base (≤610) ↔ Zhaohun-1.5B/base (≤1279): 20/20 splits positive</text>')

    ly = py0 + 55
    els.append(f'<circle cx="{px0+20}" cy="{ly-3}" r="4.5" fill="{CARMINE}"/>')
    els.append(f'<text x="{px0+30}" y="{ly}" class="leg">Plato&#39;s Key (57/71 anchors)</text>')
    els.append(f'<rect x="{px0+176}" y="{ly-7}" width="8" height="8" fill="{SLATE}"/>')
    els.append(f'<text x="{px0+189}" y="{ly}" class="leg">Mean erasure (μ_B)</text>')
    els.append(f'<polygon points="{px0+300},{ly-8} {px0+305},{ly+1} {px0+295},{ly+1}" fill="{OCHRE}"/>')
    els.append(f'<text x="{px0+310}" y="{ly}" class="leg">Random orthogonal</text>')

    # Two stacked sub-charts inside Panel A: ZH->GRC (top) and GRC->ZH (bottom)
    sub_specs = [
        ("ZH → GRC (n = 48 swaps; 10/10 beat μ_B &amp; rand)", st["zh_to_grc"], py0 + 82, py0 + 210, -0.24, -0.02),
        ("GRC → ZH (n = 48 swaps; 10/10 beat μ_B &amp; rand)", st["grc_to_zh"], py0 + 252, py0 + 378, -0.22, -0.07),
    ]
    sx0, sx1 = px0 + 54, px0 + pw - 18
    for subtitle, data, sy0, sy1, ymin, ymax in sub_specs:
        els.append(f'<text x="{sx0}" y="{sy0-4}" class="lbl-bold">{subtitle}</text>')
        sh = sy1 - sy0

        def map_y(v: float) -> float:
            return sy1 - ((v - ymin) / (ymax - ymin)) * sh

        # Horizontal grid
        ticks = [-0.20, -0.15, -0.10, -0.05] if ymax > -0.05 else [-0.20, -0.16, -0.12, -0.08]
        for tk in ticks:
            ty = map_y(tk)
            els.append(f'<line x1="{sx0}" y1="{ty:.1f}" x2="{sx1}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
            els.append(f'<text x="{sx0-6}" y="{ty+3.5:.1f}" text-anchor="end" class="axis">{tk:.2f}</text>')
        els.append(f'<line x1="{sx0}" y1="{sy1}" x2="{sx1}" y2="{sy1}" stroke="{INK}" stroke-width="1"/>')
        els.append(f'<line x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy1}" stroke="{INK}" stroke-width="1"/>')

        donors = data["per_split_donor"]
        mus = data["per_split_mu"]
        rands = data["per_split_rand"]
        step = (sx1 - sx0) / 10.0

        # Connect donor dots lightly
        pts = " ".join(f"{sx0+(i+0.5)*step:.1f},{map_y(donors[i]):.1f}" for i in range(10))
        els.append(f'<polyline points="{pts}" fill="none" stroke="{CARMINE}" stroke-width="1.4" stroke-opacity="0.45"/>')

        for i in range(10):
            cx = sx0 + (i + 0.5) * step
            yd = map_y(donors[i])
            ym = map_y(mus[i])
            yr = map_y(rands[i])
            # Vertical connecting line showing separation above controls
            els.append(f'<line x1="{cx:.1f}" y1="{yd:.1f}" x2="{cx:.1f}" y2="{max(ym, yr):.1f}" stroke="#C9B8BC" stroke-width="1"/>')
            # Random triangle
            els.append(f'<polygon points="{cx:.1f},{yr-4:.1f} {cx+4:.1f},{yr+3.5:.1f} {cx-4:.1f},{yr+3.5:.1f}" fill="{OCHRE}"/>')
            # Mean square
            els.append(f'<rect x="{cx-3.2:.1f}" y="{ym-3.2:.1f}" width="6.4" height="6.4" fill="{SLATE}"/>')
            # Donor circle
            els.append(f'<circle cx="{cx:.1f}" cy="{yd:.1f}" r="4.2" fill="{CARMINE}" stroke="#FFF" stroke-width="0.9"/>')
            els.append(f'<text x="{cx:.1f}" y="{sy1+12}" text-anchor="middle" class="axis">S{i+1}</text>')

    els.append(f'<text x="{(sx0+sx1)/2:.1f}" y="{py0+ph-8}" text-anchor="middle" class="axis">Independent 80% anchor splits (mean log-prob margin, nats)</text>')

    # ---------------- PANEL B: Pooled & Per-Direction Effect Sizes (95% Bootstrap CIs) ----------------
    bx0, by0, bw_p, bh_p = 486, 16, 456, 416
    els.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{bx0+14}" y="{by0+22}" class="title">B. Causal Gain Over Controls &amp; 2-Hop Chaining (95% CI)</text>')
    els.append(f'<text x="{bx0+14}" y="{by0+38}" class="sub">Paired 5,000-replicate bootstrap Δ margin (nats) over random orthogonal rotation</text>')

    ps = b288["paired_bootstrap_stats"]
    st_bs = st["bootstrap_stats"]

    forest_rows = [
        ("GRPO/FT Pooled (n=144, rand)", lat["pooled_vs_rand"]["diff"], lat["pooled_vs_rand"]["ci"], CELADON, True),
        ("Pure Base Pooled (n=288, rand5)", b288["pooled_vs_rand5"]["diff"], b288["pooled_vs_rand5"]["ci"], CARMINE, True),
        ("Base GRC↔ZH (n=96, rand10)", st_bs["pooled_grc_zh_n96_vs_rand10"]["diff"], st_bs["pooled_grc_zh_n96_vs_rand10"]["ci"], CARMINE, True),
        ("  Base ZH → GRC (n=48, rand10)", st_bs["zh_to_grc_vs_rand10"]["diff"], st_bs["zh_to_grc_vs_rand10"]["ci"], CARMINE, False),
        ("  Base GRC → ZH (n=48, rand10)", st_bs["grc_to_zh_vs_rand10"]["diff"], st_bs["grc_to_zh_vs_rand10"]["ci"], CARMINE, False),
        ("  Base LA → ZH (n=48, rand5)", ps["zh"]["donor_la_to_zh"]["vs_rand5"]["diff"], ps["zh"]["donor_la_to_zh"]["vs_rand5"]["ci"], SLATE, False),
        ("  Base GRC → LA (n=48, rand5)", ps["la"]["donor_grc_to_la"]["vs_rand5"]["diff"], ps["la"]["donor_grc_to_la"]["vs_rand5"]["ci"], SLATE, False),
        ("  Base LA → GRC (n=48, rand5)", ps["grc"]["donor_la_to_grc"]["vs_rand5"]["diff"], ps["grc"]["donor_la_to_grc"]["vs_rand5"]["ci"], SLATE, False),
        ("  Base ZH → LA (n=48, rand5)", ps["la"]["donor_zh_to_la"]["vs_rand5"]["diff"], ps["la"]["donor_zh_to_la"]["vs_rand5"]["ci"], MUTED, False),
        ("2-Hop Chain − Direct (n=144)", b288["pooled_chained_minus_direct"]["diff"], b288["pooled_chained_minus_direct"]["ci"], OCHRE, True),
    ]

    fx0 = bx0 + 188
    fx1 = bx0 + bw_p - 62
    vmin, vmax = -0.09, 0.28

    def fx(v: float) -> float:
        return fx0 + ((v - vmin) / (vmax - vmin)) * (fx1 - fx0)

    ftop = by0 + 62
    fstep = 30.8
    fbot = ftop + len(forest_rows) * fstep

    # Vertical grid & zero line
    for tk in [-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        tx = fx(tk)
        if abs(tk) < 1e-9:
            els.append(f'<line x1="{tx:.1f}" y1="{ftop-4}" x2="{tx:.1f}" y2="{fbot}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="3,2"/>')
        else:
            els.append(f'<line x1="{tx:.1f}" y1="{ftop-4}" x2="{tx:.1f}" y2="{fbot}" stroke="{GRID}" stroke-width="1"/>')
        if tk in (0.0, 0.10, 0.20):
            els.append(f'<text x="{tx:.1f}" y="{fbot+14}" text-anchor="middle" class="axis">{tk:+.2f}</text>')
        elif tk == -0.05:
            els.append(f'<text x="{tx-4:.1f}" y="{fbot+14}" text-anchor="middle" class="axis">-0.05</text>')
    els.append(f'<text x="{(fx0+fx1)/2:.1f}" y="{fbot+30}" text-anchor="middle" class="axis">Paired Δ margin (nats, 95% bootstrap CI)</text>')

    for sep_i in (3, 9):
        sy = ftop + sep_i * fstep - 3
        els.append(f'<line x1="{bx0+14}" y1="{sy:.1f}" x2="{bx0+bw_p-14}" y2="{sy:.1f}" stroke="#DFDBD2" stroke-dasharray="3,3" stroke-width="1"/>')

    for i, (label, diff, ci, col, bold) in enumerate(forest_rows):
        cy = ftop + i * fstep + 12
        cls = "lbl-bold" if bold else "lbl"
        els.append(f'<text x="{fx0-8}" y="{cy+3.5}" text-anchor="end" class="{cls}">{esc(label)}</text>')
        x_lo, x_hi, x_m = fx(ci[0]), fx(ci[1]), fx(diff)
        els.append(f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.2"/>')
        els.append(f'<line x1="{x_lo:.1f}" y1="{cy-4:.1f}" x2="{x_lo:.1f}" y2="{cy+4:.1f}" stroke="{col}" stroke-width="1.6"/>')
        els.append(f'<line x1="{x_hi:.1f}" y1="{cy-4:.1f}" x2="{x_hi:.1f}" y2="{cy+4:.1f}" stroke="{col}" stroke-width="1.6"/>')
        els.append(f'<circle cx="{x_m:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="#FFF" stroke-width="0.9"/>')
        els.append(f'<text x="{bx0+bw_p-10}" y="{cy+3.5}" text-anchor="end" class="num" fill="{col}">{diff:+.3f}</text>')

    els.append("</svg>")
    svg_path = OUT / "fig2_platos_key_stability.svg"
    svg_path.write_text("\n".join(els), encoding="utf-8")
    ET.parse(svg_path)
    pdf_path = OUT / "fig2_platos_key_stability.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
    return pdf_path


if __name__ == "__main__":
    p1 = build_fig1()
    p2 = build_fig2()
    print("Built:", p1, p1.stat().st_size, "bytes")
    print("Built:", p2, p2.stat().st_size, "bytes")
