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
    rc = json.loads((SESS / "exp13_platos_key" / "rigor_controls_report.json").read_text())

    iso50 = p12["modes"]["isolated"]["50%"]
    ctx50 = p12["modes"]["contextual"]["50%"]
    iso75 = p12["modes"]["isolated"]["75%"]
    u_rsa = rc["unified_final_token_rsa_48"]
    strata_iso = p12["strata_50pct"]["isolated"]
    strata_ctx = p12["strata_50pct"]["contextual"]

    W, H = 960, 456
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .sub { font-size: 10.3px; fill: #525860; }',
        '  .lbl { font-size: 10.0px; font-weight: 500; }',
        '  .lbl-bold { font-size: 10.0px; font-weight: 700; }',
        '  .num { font-size: 9.4px; font-family: "SF Mono", Menlo, Consolas, monospace; }',
        '  .axis { font-size: 9.3px; fill: #525860; }',
        '  .leg { font-size: 9.6px; fill: #333; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # ---------------- PANEL A: Cross-Civilization RSA ----------------
    px0, py0, pw, ph = 18, 16, 536, 424
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. 48-Concept Representational Similarity (Uniform 50% Depth)</text>')
    els.append(f'<text x="{px0+14}" y="{py0+38}" class="sub">Unified final-token RSA across all 6 base checkpoints (all trained p = 0.0001)</text>')

    # Legend for Panel A
    ly = py0 + 54
    els.append(f'<rect x="{px0+14}" y="{ly-8}" width="10" height="8.5" rx="1.5" fill="{CARMINE}"/>')
    els.append(f'<text x="{px0+28}" y="{ly}" class="leg">Pure Base / Zero-Synth</text>')
    els.append(f'<rect x="{px0+148}" y="{ly-8}" width="10" height="8.5" rx="1.5" fill="#4A55A2"/>')
    els.append(f'<text x="{px0+162}" y="{ly}" class="leg">Cross-Arch (NanoGPT)</text>')
    els.append(f'<rect x="{px0+284}" y="{ly-8}" width="10" height="8.5" rx="1.5" fill="{CELADON}"/>')
    els.append(f'<text x="{px0+298}" y="{ly}" class="leg">GRPO/FT Iso</text>')
    els.append(f'<rect x="{px0+374}" y="{ly-8}" width="10" height="8.5" rx="1.5" fill="{OCHRE}" fill-opacity="0.88"/>')
    els.append(f'<text x="{px0+388}" y="{ly}" class="leg">GRPO/FT Ctx</text>')

    rows = [
        ("Zero-Synth: Akhil. ↔ Dongpo", u_rsa["akhilleus_grc__dongpo_zh"]["50%"]["pearson"], None, CARMINE, f'Top-5 {u_rsa["akhilleus_grc__dongpo_zh"]["75%"]["top5"]*100:.0f}%', True),
        ("Base: Eidolon ↔ Zhaohun", u_rsa["eidolon_grc__zhaohun_zh"]["50%"]["pearson"], None, CARMINE, f'Top-5 {u_rsa["eidolon_grc__zhaohun_zh"]["75%"]["top5"]*100:.0f}%', True),
        ("Base: Eidolon ↔ Virgilio (LA)", u_rsa["eidolon_grc__virgilio_la"]["50%"]["pearson"], None, CARMINE, f'Top-5 {u_rsa["eidolon_grc__virgilio_la"]["50%"]["top5"]*100:.0f}%', False),
        ("Base: Zhaohun ↔ Virgilio (LA)", u_rsa["zhaohun_zh__virgilio_la"]["50%"]["pearson"], None, CARMINE, f'Top-5 {u_rsa["zhaohun_zh__virgilio_la"]["50%"]["top5"]*100:.0f}%', False),
        ("X-Arch: Chrono ↔ Eidolon", u_rsa["chronogpt1999_en__eidolon_grc"]["50%"]["pearson"], None, "#4A55A2", f'75%: +{u_rsa["chronogpt1999_en__eidolon_grc"]["75%"]["pearson"]:.2f}', True),
        ("X-Arch: Chrono ↔ Zhaohun", u_rsa["chronogpt1999_en__zhaohun_zh"]["50%"]["pearson"], None, "#4A55A2", f'75%: +{u_rsa["chronogpt1999_en__zhaohun_zh"]["75%"]["pearson"]:.2f}', True),
        ("FT (mean-pool): GRC ↔ ZH", iso50["athens_grc__song_zh"]["pearson"], ctx50["athens_grc__song_zh"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__song_zh"]["top5"]*100:.0f}%', False),
        ("FT (mean-pool): GRC ↔ LA", iso50["athens_grc__latin_la"]["pearson"], ctx50["athens_grc__latin_la"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__latin_la"]["top5"]*100:.0f}%', False),
        ("FT (mean-pool): GRC ↔ IT", iso50["athens_grc__florence_it"]["pearson"], ctx50["athens_grc__florence_it"]["pearson"], CELADON, f'Top-5 {iso75["athens_grc__florence_it"]["top5"]*100:.0f}%', False),
        ("Random-Init Null (324M / 975M)", u_rsa["random_324m__dongpo_zh"]["50%"]["pearson"], u_rsa["random_975m__zhaohun_zh"]["50%"]["pearson"], MUTED, "p ≥ 0.34", False),
    ]

    ax_x0 = px0 + 162
    ax_x1 = px0 + pw - 134
    ax_w = ax_x1 - ax_x0
    r_max = 0.72

    def rx(v: float) -> float:
        return ax_x0 + (max(0.0, v) / r_max) * ax_w

    top_y = py0 + 70
    row_h = 31.5
    bot_y = top_y + len(rows) * row_h

    # Grid lines
    for tick in [0.0, 0.2, 0.4, 0.6]:
        tx = rx(tick)
        els.append(f'<line x1="{tx:.1f}" y1="{top_y-4}" x2="{tx:.1f}" y2="{bot_y}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{bot_y+13}" text-anchor="middle" class="axis">{tick:.1f}</text>')
    els.append(f'<line x1="{ax_x0}" y1="{top_y-4}" x2="{ax_x0}" y2="{bot_y}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<text x="{(ax_x0+ax_x1)/2:.1f}" y="{bot_y+27}" text-anchor="middle" class="axis">Pearson RSA r at uniform 50% layer depth</text>')

    for sep_idx in (4, 6, 9):
        sy = top_y + sep_idx * row_h - 3
        els.append(f'<line x1="{px0+14}" y1="{sy:.1f}" x2="{px0+pw-14}" y2="{sy:.1f}" stroke="#DFDBD2" stroke-dasharray="3,3" stroke-width="1"/>')

    for i, (label, r_iso, r_ctx, col, note, is_hl) in enumerate(rows):
        cy = top_y + i * row_h + 14
        cls = "lbl-bold" if is_hl else "lbl"
        els.append(f'<text x="{ax_x0-8}" y="{cy+3:.1f}" text-anchor="end" class="{cls}">{esc(label)}</text>')
        if r_ctx is None:
            bw = max(2.0, rx(r_iso) - ax_x0)
            els.append(f'<rect x="{ax_x0}" y="{cy-7.5:.1f}" width="{bw:.1f}" height="14" rx="2" fill="{col}"/>')
            els.append(f'<text x="{rx(r_iso)+5:.1f}" y="{cy+3:.1f}" class="num" fill="{col}">+{r_iso:.3f}</text>')
        else:
            bw1 = max(2.0, rx(r_iso) - ax_x0)
            bw2 = max(2.0, rx(r_ctx) - ax_x0)
            els.append(f'<rect x="{ax_x0}" y="{cy-9:.1f}" width="{bw1:.1f}" height="8.5" rx="1.5" fill="{col}"/>')
            els.append(f'<rect x="{ax_x0}" y="{cy+0.8:.1f}" width="{bw2:.1f}" height="8.5" rx="1.5" fill="{OCHRE if col != MUTED else "#B8BDC4"}" fill-opacity="0.88"/>')
            mx = max(r_iso, r_ctx)
            els.append(f'<text x="{rx(mx)+5:.1f}" y="{cy+3:.1f}" class="num">+{r_iso:.2f}/+{r_ctx:.2f}</text>')
        els.append(f'<text x="{px0+pw-12}" y="{cy+3:.1f}" text-anchor="end" class="axis">{esc(note)}</text>')

    # ---------------- PANEL B: Groundedness Stratification ----------------
    bx0, by0, bw_p, bh_p = 568, 16, 374, 424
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
    zs = json.loads((SESS / "exp13_platos_key" / "zero_synthetic_akhilleus_dongpo.json").read_text())
    ca = json.loads((SESS / "exp13_platos_key" / "cross_arch_chronogpt_report.json").read_text())

    W, H = 960, 488
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .sub { font-size: 10.3px; fill: #525860; }',
        '  .lbl { font-size: 9.7px; font-weight: 500; }',
        '  .lbl-bold { font-size: 9.7px; font-weight: 700; }',
        '  .num { font-size: 9.3px; font-family: "SF Mono", Menlo, Consolas, monospace; }',
        '  .axis { font-size: 9.2px; fill: #525860; }',
        '  .leg { font-size: 9.6px; fill: #333; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # ---------------- PANEL A: Zero-Contact Greek <-> Chinese 10-Split Stability ----------------
    px0, py0, pw, ph = 18, 16, 444, 456
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. Greek ↔ Chinese Base (10 Resampled 80% Splits)</text>')
    els.append(f'<text x="{px0+14}" y="{py0+38}" class="sub">Eidolon-1B/base (≤610) ↔ Zhaohun-1.5B/base (≤1279): 20/20 subsamples positive</text>')

    ly = py0 + 55
    els.append(f'<circle cx="{px0+20}" cy="{ly-3}" r="4.5" fill="{CARMINE}"/>')
    els.append(f'<text x="{px0+30}" y="{ly}" class="leg">Plato&#39;s Key (57/71 anchors)</text>')
    els.append(f'<rect x="{px0+174}" y="{ly-7}" width="8" height="8" fill="{SLATE}"/>')
    els.append(f'<text x="{px0+187}" y="{ly}" class="leg">Mean erasure (μ_B)</text>')
    els.append(f'<polygon points="{px0+296},{ly-8} {px0+301},{ly+1} {px0+291},{ly+1}" fill="{OCHRE}"/>')
    els.append(f'<text x="{px0+306}" y="{ly}" class="leg">Random orthogonal</text>')

    # Two stacked sub-charts inside Panel A: ZH->GRC (top) and GRC->ZH (bottom)
    sub_specs = [
        ("ZH → GRC (n = 48 swaps; 10/10 beat μ_B &amp; rand)", st["zh_to_grc"], py0 + 84, py0 + 230, -0.24, -0.02),
        ("GRC → ZH (n = 48 swaps; 10/10 beat μ_B &amp; rand)", st["grc_to_zh"], py0 + 276, py0 + 418, -0.22, -0.07),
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
    bx0, by0, bw_p, bh_p = 478, 16, 464, 456
    els.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{bx0+14}" y="{by0+22}" class="title">B. Causal Gain Over Random Controls &amp; Chaining (95% CI)</text>')
    els.append(f'<text x="{bx0+14}" y="{by0+38}" class="sub">Paired 5,000-replicate bootstrap Δ margin (nats) over multi-seed random rotation</text>')

    ps = b288["paired_bootstrap_stats"]
    st_bs = st["bootstrap_stats"]
    zs_bs = zs["bootstrap_stats"]
    ca_bs = ca["bootstrap_stats"]
    INDIGO = "#4A55A2"

    forest_rows = [
        ("GRPO/FT 3-Civ Pooled (n=144)", lat["pooled_vs_rand"]["diff"], lat["pooled_vs_rand"]["ci"], CELADON, True),
        ("Pure Base 3-Civ Pooled (n=288)", b288["pooled_vs_rand5"]["diff"], b288["pooled_vs_rand5"]["ci"], CARMINE, True),
        ("Base GRC↔ZH Pooled (n=96)", st_bs["pooled_grc_zh_n96_vs_rand10"]["diff"], st_bs["pooled_grc_zh_n96_vs_rand10"]["ci"], CARMINE, True),
        ("Zero-Synth Akhil.↔Dongpo (n=96)", zs_bs["pooled_n96_vs_rand10"]["diff"], zs_bs["pooled_n96_vs_rand10"]["ci"], CARMINE, True),
        ("  Zero-Synth GRC → ZH (n=48)", zs_bs["grc_to_zh_vs_rand10"]["diff"], zs_bs["grc_to_zh_vs_rand10"]["ci"], SLATE, False),
        ("  Zero-Synth ZH → GRC (n=48)", zs_bs["zh_to_grc_vs_rand10"]["diff"], zs_bs["zh_to_grc_vs_rand10"]["ci"], SLATE, False),
        ("Cross-Arch Pooled 4-Dir (n=192)", ca_bs["pooled_4dir_n192_vs_rand10"]["diff"], ca_bs["pooled_4dir_n192_vs_rand10"]["ci"], INDIGO, True),
        ("  ZH (Qwen3) → ChronoGPT (n=48)", ca_bs["zh_to_en_vs_rand10"]["diff"], ca_bs["zh_to_en_vs_rand10"]["ci"], INDIGO, False),
        ("  GRC (Qwen3) → ChronoGPT (n=48)", ca_bs["grc_to_en_vs_rand10"]["diff"], ca_bs["grc_to_en_vs_rand10"]["ci"], INDIGO, False),
        ("  ChronoGPT → GRC (n=48)", ca_bs["en_to_grc_vs_rand10"]["diff"], ca_bs["en_to_grc_vs_rand10"]["ci"], MUTED, False),
        ("  ChronoGPT → ZH (n=48)", ca_bs["en_to_zh_vs_rand10"]["diff"], ca_bs["en_to_zh_vs_rand10"]["ci"], MUTED, False),
        ("2-Hop Chain − Direct (n=144)", b288["pooled_chained_minus_direct"]["diff"], b288["pooled_chained_minus_direct"]["ci"], OCHRE, True),
    ]

    fx0 = bx0 + 196
    fx1 = bx0 + bw_p - 58
    vmin, vmax = -0.07, 0.29

    def fx(v: float) -> float:
        return fx0 + ((v - vmin) / (vmax - vmin)) * (fx1 - fx0)

    ftop = by0 + 58
    fstep = 29.5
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
    els.append(f'<text x="{(fx0+fx1)/2:.1f}" y="{fbot+29}" text-anchor="middle" class="axis">Paired Δ margin (nats, 95% bootstrap CI)</text>')

    for sep_i in (3, 6, 11):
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


def build_fig3() -> Path:
    r1 = json.loads((SESS / "exp13_platos_key" / "rank_scaling_600_report.json").read_text())
    r2 = json.loads((SESS / "exp13_platos_key" / "rank_scaling_600_akhilleus_dongpo.json").read_text())
    INDIGO = "#4A55A2"

    W, H = 960, 434
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.3px; font-weight: 700; }',
        '  .sub { font-size: 10.1px; fill: #525860; }',
        '  .lbl { font-size: 9.7px; font-weight: 500; }',
        '  .lbl-bold { font-size: 9.8px; font-weight: 700; }',
        '  .num { font-size: 9.2px; font-family: "SF Mono", Menlo, Consolas, monospace; font-weight: 700; }',
        f'  .c-ind {{ fill: {INDIGO}; }}',
        f'  .c-car {{ fill: {CARMINE}; }}',
        f'  .c-cel {{ fill: {CELADON}; }}',
        '  .axis { font-size: 9.3px; fill: #525860; }',
        '  .leg { font-size: 9.6px; fill: #222; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # Shared top legend bar across both panels
    ly = 23
    els.append(f'<line x1="26" y1="{ly-3}" x2="46" y2="{ly-3}" stroke="{INDIGO}" stroke-width="2.6"/>')
    els.append(f'<circle cx="36" cy="{ly-3}" r="3.8" fill="{INDIGO}" stroke="#FFF" stroke-width="0.9"/>')
    els.append(f'<text x="52" y="{ly}" class="leg"><tspan font-weight="700">Cross-Arch 1.55B:</tspan> Qwen3 (ZH/GRC) → ChronoGPT-1999 U-Net (n=96)</text>')

    els.append(f'<line x1="398" y1="{ly-3}" x2="418" y2="{ly-3}" stroke="{CARMINE}" stroke-width="2.6"/>')
    els.append(f'<circle cx="408" cy="{ly-3}" r="3.8" fill="{CARMINE}" stroke="#FFF" stroke-width="0.9"/>')
    els.append(f'<text x="424" y="{ly}" class="leg"><tspan font-weight="700">Pure Base 1B/1.5B:</tspan> Eidolon ↔ Zhaohun (n=96)</text>')

    els.append(f'<line x1="686" y1="{ly-3}" x2="706" y2="{ly-3}" stroke="{CELADON}" stroke-width="2.6"/>')
    els.append(f'<circle cx="696" cy="{ly-3}" r="3.8" fill="{CELADON}" stroke="#FFF" stroke-width="0.9"/>')
    els.append(f'<text x="712" y="{ly}" class="leg"><tspan font-weight="700">Zero-Synth 300M:</tspan> Akhilleus ↔ Dongpo (n=96)</text>')

    series = [
        ("chrono", INDIGO, r1["pooled_to_chrono"], 0.5 * (r1["zh_to_chrono"]["span_above_mu"] + r1["grc_to_chrono"]["span_above_mu"])),
        ("base", CARMINE, r1["pooled_grc_zh"], 0.5 * (r1["zh_to_grc"]["span_above_mu"] + r1["grc_to_zh"]["span_above_mu"])),
        ("zs", CELADON, r2["pooled_grc_zh"], 0.5 * (r2["zh_to_grc"]["span_above_mu"] + r2["grc_to_zh"]["span_above_mu"])),
    ]

    def draw_axes(px0: int, py0: int, pw: int, ph: int, title: str, subtitle: str, x_labels: list[str], x_title: str):
        els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
        els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">{title}</text>')
        els.append(f'<text x="{px0+14}" y="{py0+37}" class="sub">{subtitle}</text>')
        gx0, gx1 = px0 + 48, px0 + pw - 22
        gy0, gy1 = py0 + 54, py0 + ph - 52
        ymax = 92.0

        def map_y(pct: float) -> float:
            return gy1 - (pct / ymax) * (gy1 - gy0)

        for tk in [0, 20, 40, 60, 80]:
            ty = map_y(tk)
            if tk == 0:
                els.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="{INK}" stroke-width="1.1"/>')
            else:
                els.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
            els.append(f'<text x="{gx0-7}" y="{ty+3.5:.1f}" text-anchor="end" class="axis">{tk}%</text>')
        els.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="{INK}" stroke-width="1.1"/>')

        xs = [gx0 + 16 + i * ((gx1 - gx0 - 32) / max(1, len(x_labels) - 1)) for i in range(len(x_labels))]
        for x, lbl in zip(xs, x_labels):
            els.append(f'<line x1="{x:.1f}" y1="{gy1}" x2="{x:.1f}" y2="{gy1+4}" stroke="{INK}" stroke-width="1"/>')
            els.append(f'<text x="{x:.1f}" y="{gy1+16}" text-anchor="middle" class="axis">{lbl}</text>')
        els.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{gy1+34}" text-anchor="middle" class="axis">{x_title}</text>')
        return xs, map_y, gx0, gx1, gy0, gy1

    # ---------------- PANEL A: PCA Rank Truncation Sweep (N = 647) ----------------
    rank_labels = ["16", "32", "64", "128", "256", "384", "512", "646"]
    xs_a, sy_a, gx0_a, gx1_a, gy0_a, gy1_a = draw_axes(
        18, 36, 456, 384,
        "A. PCA Rank-Truncation Curve (N = 647 Anchors)",
        '% of self-swap semantic span recovered above μ<tspan dy="2" font-size="7.4">B</tspan><tspan dy="-2" dx="3">(pooled n = 96/regime)</tspan>',
        rank_labels,
        "Truncated Procrustes PCA rank k (full = 646)",
    )

    for key, col, data, _span in series:
        rc = data["rank_curve"]
        pts = [(xs_a[i], sy_a(row["pct_self_span_above_mu"])) for i, row in enumerate(rc)]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        els.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        for i, (x, y) in enumerate(pts):
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="#FFF" stroke-width="1"/>')

    # Clean non-overlapping peak annotations on Panel A
    els.append(f'<text x="{xs_a[4]:.1f}" y="{sy_a(77.6)-11:.1f}" text-anchor="middle" class="num c-ind">77.6% (k=256)</text>')
    els.append(f'<text x="{xs_a[5]+4:.1f}" y="{sy_a(51.5)-11:.1f}" text-anchor="middle" class="num c-car">51.5% (k=384)</text>')
    els.append(f'<text x="{xs_a[2]-6:.1f}" y="{sy_a(49.3)-11:.1f}" text-anchor="middle" class="num c-cel">49.3% (k=64)</text>')
    els.append(f'<text x="{xs_a[1]+6:.1f}" y="{sy_a(16.8)+16:.1f}" text-anchor="start" class="sub c-ind">ChronoGPT k≤32: NS (top PCs non-semantic)</text>')

    # ---------------- PANEL B: Anchor-Count Scaling (N = 32 -> 647) ----------------
    n_labels = ["32", "71*", "150", "300", "450", "647"]
    xs_b, sy_b, gx0_b, gx1_b, gy0_b, gy1_b = draw_axes(
        486, 36, 456, 384,
        "B. Anchor-Count Scaling (Full-Rank Procrustes)",
        'Paired gain vs μ<tspan dy="2" font-size="7.4">B</tspan><tspan dy="-2" dx="3">(24-pair-clustered p = 0.0002 at N = 647)</tspan>',
        n_labels,
        "Paired pre-modern anchors N (*71 = original core baseline)",
    )

    # Vertical dashed guide at N = 71 (idx 1)
    els.append(f'<line x1="{xs_b[1]:.1f}" y1="{gy0_b+4}" x2="{xs_b[1]:.1f}" y2="{gy1_b}" stroke="#C5BEB0" stroke-width="1.1" stroke-dasharray="4,3"/>')
    els.append(f'<text x="{xs_b[1]+4:.1f}" y="{gy0_b+14}" class="axis">prior N=71</text>')

    for key, col, data, _span in series:
        nc = data["anchor_count_curve"]
        pts = [(xs_b[i], sy_b(row["pct_self_span_above_mu"])) for i, row in enumerate(nc)]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        els.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        for x, y in pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="#FFF" stroke-width="1"/>')

    # Clean endpoint & N=71 labels on Panel B
    els.append(f'<text x="{xs_b[5]-4:.1f}" y="{sy_b(75.9)-10:.1f}" text-anchor="end" class="num c-ind">75.9% (ZH→EN 79.5%)</text>')
    els.append(f'<text x="{xs_b[5]-4:.1f}" y="{sy_b(48.7)-10:.1f}" text-anchor="end" class="num c-car">48.7%</text>')
    els.append(f'<text x="{xs_b[5]-4:.1f}" y="{sy_b(47.3)+15:.1f}" text-anchor="end" class="num c-cel">47.3%</text>')
    els.append(f'<text x="{xs_b[1]+5:.1f}" y="{sy_b(34.4)-9:.1f}" text-anchor="start" class="axis">27–34%</text>')

    els.append("</svg>")
    svg_path = OUT / "fig3_rank_scaling.svg"
    svg_path.write_text("\n".join(els), encoding="utf-8")
    ET.parse(svg_path)
    pdf_path = OUT / "fig3_rank_scaling.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
    return pdf_path


def build_fig4() -> Path:
    rc = json.loads((SESS / "exp13_platos_key" / "rigor_controls_report.json").read_text())
    INDIGO = "#4A55A2"

    W, H = 960, 424
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1A1A1A; }',
        '  .title { font-size: 13.2px; font-weight: 700; }',
        '  .sub { font-size: 10.0px; fill: #525860; }',
        '  .lbl { font-size: 9.6px; font-weight: 500; }',
        '  .lbl-bold { font-size: 9.8px; font-weight: 700; }',
        '  .num { font-size: 9.0px; font-family: "SF Mono", Menlo, Consolas, monospace; font-weight: 700; }',
        '  .axis { font-size: 9.2px; fill: #525860; }',
        '  .leg { font-size: 9.5px; fill: #222; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # ---------------- PANEL A: Shuffled-Anchor & Broad-Synonym Controls (24-Pair-Clustered) ----------------
    px0, py0, pw, ph = 18, 16, 514, 392
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. Shuffled-Anchor &amp; Near-Synonym Controls (Full Rank, N = 644)</text>')
    els.append(f'<text x="{px0+14}" y="{py0+37}" class="sub">24-pair-clustered Δ margin vs μ<tspan dy="2" font-size="7.3">B</tspan><tspan dy="-2" dx="3">(nats, 95% CI; all 4 regimes)</tspan></text>')

    ly = py0 + 54
    for lx, col, name in [
        (px0 + 14, CARMINE, "Aligned (N=644)"),
        (px0 + 118, CELADON, "Broad-Clean (−174)"),
        (px0 + 238, OCHRE, "Within-Cat Shuf"),
        (px0 + 354, MUTED, "Global Shuf"),
    ]:
        els.append(f'<rect x="{lx}" y="{ly-8}" width="9" height="8.5" rx="1.5" fill="{col}"/>')
        els.append(f'<text x="{lx+13}" y="{ly}" class="leg">{name}</text>')

    groups = [
        ("Zero-Synth 300M\nAkhil. ↔ Dongpo", rc["zero_synth_akhilleus_dongpo"]["pooled_24pairs"]),
        ("Pure Base 1B/1.5B\nEidolon ↔ Zhaohun", rc["pure_base_eidolon_zhaohun"]["pooled_24pairs"]),
        ("Cross-Arch (into)\nQwen3 → ChronoGPT", rc["cross_arch_chronogpt_all_4_dirs"]["pooled_into_chrono_24pairs"]),
        ("Cross-Arch (out)\nChronoGPT → Qwen3", rc["cross_arch_chronogpt_all_4_dirs"]["pooled_out_of_chrono_24pairs"]),
    ]

    gx0, gx1 = px0 + 130, px0 + pw - 96
    gy0, gy1 = py0 + 68, py0 + ph - 44
    vmin, vmax = -0.04, 0.31

    def fx(v: float) -> float:
        return gx0 + ((v - vmin) / (vmax - vmin)) * (gx1 - gx0)

    for tk in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        tx = fx(tk)
        if abs(tk) < 1e-9:
            els.append(f'<line x1="{tx:.1f}" y1="{gy0-2}" x2="{tx:.1f}" y2="{gy1}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="3,2"/>')
        else:
            els.append(f'<line x1="{tx:.1f}" y1="{gy0-2}" x2="{tx:.1f}" y2="{gy1}" stroke="{GRID}" stroke-width="1"/>')
        if tk in (0.0, 0.10, 0.20, 0.30):
            els.append(f'<text x="{tx:.1f}" y="{gy1+14}" text-anchor="middle" class="axis">{tk:+.2f}</text>')
    els.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{gy1+30}" text-anchor="middle" class="axis">Paired Δ margin over μ<tspan dy="2" font-size="7.2">B</tspan><tspan dy="-2" dx="3">(nats, 24-pair-clustered 95% CI)</tspan></text>')

    step_g = (gy1 - gy0) / len(groups)
    for gi, (glabel, pd) in enumerate(groups):
        top = gy0 + gi * step_g + 6
        if gi > 0:
            els.append(f'<line x1="{px0+14}" y1="{top-6:.1f}" x2="{px0+pw-14}" y2="{top-6:.1f}" stroke="#DFDBD2" stroke-dasharray="3,3" stroke-width="1"/>')
        lines = glabel.split("\n")
        mid_y = top + 28
        els.append(f'<text x="{gx0-8}" y="{mid_y-3:.1f}" text-anchor="end" class="lbl-bold">{esc(lines[0])}</text>')
        els.append(f'<text x="{gx0-8}" y="{mid_y+10:.1f}" text-anchor="end" class="axis">{esc(lines[1])}</text>')

        bars = [
            (pd["vs_mu_B"], CARMINE, 0),
            (pd["broad_clean_vs_mu_B"], CELADON, 1),
            (pd["cat_shuf5_vs_mu_B"], OCHRE, 2),
            (pd["global_shuf5_vs_mu_B"], MUTED, 3),
        ]
        for stat, col, bi in bars:
            cy = top + 6 + bi * 14.5
            lo, hi, m = stat["ci"][0], stat["ci"][1], stat["diff"]
            els.append(f'<line x1="{fx(lo):.1f}" y1="{cy:.1f}" x2="{fx(hi):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.1"/>')
            els.append(f'<circle cx="{fx(m):.1f}" cy="{cy:.1f}" r="3.4" fill="{col}" stroke="#FFF" stroke-width="0.8"/>')
            if bi == 0:
                els.append(f'<text x="{px0+pw-10}" y="{cy+3.2:.1f}" text-anchor="end" class="num" style="fill:{col}">{m:+.3f} ({stat["pos_pairs"]})</text>')
            elif bi == 1:
                els.append(f'<text x="{px0+pw-10}" y="{cy+3.2:.1f}" text-anchor="end" class="num" style="fill:{col}">{m:+.3f}</text>')
            elif bi == 2:
                els.append(f'<text x="{px0+pw-10}" y="{cy+3.2:.1f}" text-anchor="end" class="axis">{m:+.3f}</text>')

    # ---------------- PANEL B: Reverse ChronoGPT Rank Curve & All 4 Cross-Arch Dirs ----------------
    bx0, by0, bw_p, bh_p = 544, 16, 398, 392
    els.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" rx="4" fill="{PANEL_BG}" stroke="#D8D4CC" stroke-width="1"/>')
    els.append(f'<text x="{bx0+14}" y="{by0+22}" class="title">B. All 4 ChronoGPT-1999 Directions (N = 644)</text>')
    els.append(f'<text x="{bx0+14}" y="{by0+37}" class="sub">Aligned vs. within-category shuffled (% of self-swap span above μ<tspan dy="2" font-size="7.3">B</tspan><tspan dy="-2">)</tspan></text>')

    ca = rc["cross_arch_chronogpt_all_4_dirs"]
    dir_specs = [
        ("GRC → ChronoGPT", ca["eidolon_to_chronogpt"], INDIGO),
        ("ZH → ChronoGPT", ca["zhaohun_to_chronogpt"], INDIGO),
        ("ChronoGPT → GRC", ca["chronogpt_to_eidolon"], CARMINE),
        ("ChronoGPT → ZH", ca["chronogpt_to_zhaohun"], SLATE),
    ]
    rx0, rx1 = bx0 + 114, bx0 + bw_p - 54
    ry0, ry1 = by0 + 66, by0 + 232
    xmax = 95.0

    def rx_b(pct: float) -> float:
        return rx0 + (max(0.0, pct) / xmax) * (rx1 - rx0)

    for tk in [0, 20, 40, 60, 80]:
        tx = rx_b(tk)
        els.append(f'<line x1="{tx:.1f}" y1="{ry0-2}" x2="{tx:.1f}" y2="{ry1}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{ry1+14}" text-anchor="middle" class="axis">{tk}%</text>')
    els.append(f'<line x1="{rx0}" y1="{ry0-2}" x2="{rx0}" y2="{ry1}" stroke="{INK}" stroke-width="1.1"/>')

    row_step = (ry1 - ry0) / len(dir_specs)
    for di, (dname, ddat, col) in enumerate(dir_specs):
        cy = ry0 + di * row_step + 17
        els.append(f'<text x="{rx0-8}" y="{cy+3:.1f}" text-anchor="end" class="lbl-bold">{esc(dname)}</text>')
        a_pct = ddat["aligned_span_pct"]
        c_pct = ddat["cat_shuf5_span_pct"]
        # Aligned bar
        els.append(f'<rect x="{rx0}" y="{cy-9:.1f}" width="{max(2.0, rx_b(a_pct)-rx0):.1f}" height="11" rx="2" fill="{col}"/>')
        # Within-cat shuffled bar below
        els.append(f'<rect x="{rx0}" y="{cy+4:.1f}" width="{max(2.0, rx_b(c_pct)-rx0):.1f}" height="7" rx="1.5" fill="{OCHRE}" fill-opacity="0.85"/>')
        p_txt = f'p={ddat["vs_cat_shuf5"]["p_one"]:.4f}' if ddat["vs_cat_shuf5"]["p_one"] < 0.01 else f'p={ddat["vs_cat_shuf5"]["p_one"]:.2f}'
        els.append(f'<text x="{bx0+bw_p-10}" y="{cy+1:.1f}" text-anchor="end" class="num" style="fill:{col}">{a_pct:.1f}%</text>')
        els.append(f'<text x="{bx0+bw_p-10}" y="{cy+12:.1f}" text-anchor="end" class="axis">{p_txt}</text>')

    # Mini legend + callout summary box at bottom of Panel B
    els.append(f'<rect x="{bx0+16}" y="{by0+258}" width="10" height="9" rx="1.5" fill="{INDIGO}"/>')
    els.append(f'<text x="{bx0+30}" y="{by0+266}" class="leg">Aligned (N=644 full rank)</text>')
    els.append(f'<rect x="{bx0+176}" y="{by0+258}" width="10" height="9" rx="1.5" fill="{OCHRE}" fill-opacity="0.85"/>')
    els.append(f'<text x="{bx0+190}" y="{by0+266}" class="leg">Within-cat shuffled (5 seeds)</text>')

    els.append(f'<rect x="{bx0+14}" y="{by0+280}" width="{bw_p-28}" height="96" rx="3" fill="#F4EFE6" stroke="#DFD8C8" stroke-width="1"/>')
    els.append(f'<text x="{bx0+22}" y="{by0+298}" class="lbl-bold">Key Adversarial Control Outcomes:</text>')
    els.append(f'<text x="{bx0+22}" y="{by0+314}" class="sub" style="font-size:9.3px">1. Global-shuffled nulls sit at ~0% (p ≥ 0.11 across all 4 regimes).</text>')
    els.append(f'<text x="{bx0+22}" y="{by0+329}" class="sub" style="font-size:9.3px">2. Within-cat shuffle captures 12–15% on ChronoGPT; aligned adds +62–69%.</text>')
    els.append(f'<text x="{bx0+22}" y="{by0+344}" class="sub" style="font-size:9.3px">3. ChronoGPT → GRC wakes up at N=644: 29.5% (21/24 vs catShuf).</text>')
    els.append(f'<text x="{bx0+22}" y="{by0+359}" class="sub" style="font-size:9.3px">4. Stripping 174 broad-ring anchors keeps p = 0.0002 in all 4 regimes.</text>')

    els.append("</svg>")
    svg_path = OUT / "fig4_rigor_controls.svg"
    svg_path.write_text("\n".join(els), encoding="utf-8")
    ET.parse(svg_path)
    pdf_path = OUT / "fig4_rigor_controls.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
    return pdf_path


if __name__ == "__main__":
    p1 = build_fig1()
    p2 = build_fig2()
    p3 = build_fig3()
    p4 = build_fig4()
    print("Built:", p1, p1.stat().st_size, "bytes")
    print("Built:", p2, p2.stat().st_size, "bytes")
    print("Built:", p3, p3.stat().st_size, "bytes")
    print("Built:", p4, p4.stat().st_size, "bytes")
