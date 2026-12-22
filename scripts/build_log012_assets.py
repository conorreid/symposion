#!/usr/bin/env python3
"""Enrich civilizational_meaning_atlas.json with a compact uint8 327x327 split RSM matrix
(upper triangle = Athens <=610 CE, lower triangle = Song China <=1279 CE) and generate
publication-grade static SVG charts for Log 012.
"""

from __future__ import annotations

import base64
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from symposion.meaning_atlas_pilot import extract_qwen_atlas, norm_rsm
from symposion.zero_synthetic_control import resolve_zero_synth

ROOT = Path("/Users/daidalos/Development/symposion")
ATLAS_PATH = ROOT / "sessions" / "exp14_meaning_atlas" / "civilizational_meaning_atlas.json"
SITE_CHARTS = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
SITE_ATLAS = Path("/Users/daidalos/Development/ordos/site/symposion/atlas")
SITE_CHARTS.mkdir(parents=True, exist_ok=True)
SITE_ATLAS.mkdir(parents=True, exist_ok=True)

CARMINE = "#C4253B"
CELADON = "#2C8C7B"
GOLD = "#D49B2A"
INK = "#121210"
SLATE = "#525860"
GRID = "#E4E0D8"
BG = "#FFFFFF"
PANEL = "#FAF8F4"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def add_split_rsm(atlas: dict) -> dict:
    nodes = atlas["nodes"]
    # Sort nodes by Athens cluster then universality for a crisp block-diagonal pixel matrix
    order = sorted(range(len(nodes)), key=lambda i: (nodes[i]["cl_grc"], -nodes[i]["r_zs"]))
    akh_id, akh_sub = resolve_zero_synth("grc")
    don_id, don_sub = resolve_zero_synth("zh")
    akh = extract_qwen_atlas("grc", akh_id, akh_sub, nodes)
    don = extract_qwen_atlas("zh", don_id, don_sub, nodes)
    S_grc = norm_rsm(akh["75%"])[np.ix_(order, order)]
    S_zh = norm_rsm(don["75%"])[np.ix_(order, order)]

    N = len(order)
    split = np.zeros((N, N), dtype=np.float32)
    iu = np.triu_indices(N, k=1)
    il = np.tril_indices(N, k=-1)
    split[iu] = S_grc[iu]
    split[il] = S_zh[il]
    np.fill_diagonal(split, 1.0)

    # Quantize [-0.5, 1.0] -> [0, 255]
    q = np.clip(np.round((split + 0.5) / 1.5 * 255.0), 0, 255).astype(np.uint8)
    atlas["rsm_order"] = order
    atlas["rsm_split_u8_b64"] = base64.b64encode(q.tobytes()).decode("ascii")
    return atlas


def build_fig_spectrum(atlas: dict) -> Path:
    nodes = atlas["nodes"]
    cats = atlas["category_summary"]

    W, H = 960, 426
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #121210; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .sub { font-size: 10.1px; fill: #525860; }',
        '  .lbl { font-size: 9.6px; font-weight: 500; }',
        '  .lbl-bold { font-size: 9.8px; font-weight: 700; }',
        '  .num { font-size: 9.1px; font-family: "SF Mono", Menlo, Consolas, monospace; font-weight: 700; }',
        '  .axis { font-size: 9.2px; fill: #525860; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # Panel A: Cross-model replication scatter (r_zs 300M 0%-synth vs r_1b 1B-1.5B)
    px0, py0, pw, ph = 18, 16, 462, 394
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="3" fill="{PANEL}" stroke="#D6D1C7" stroke-width="1"/>')
    els.append(f'<text x="{px0+14}" y="{py0+22}" class="title">A. Cross-Model Stability of Concept Universality (N = {atlas["n_concepts"]})</text>')
    els.append(f'<text x="{px0+14}" y="{py0+37}" class="sub">Zero-synth 300M (Akhilleus ↔ Dongpo) vs. 1B–1.5B (Eidolon ↔ Zhaohun): ρ = +{atlas["cross_model_universality_spearman"]:.3f}</text>')

    gx0, gx1 = px0 + 48, px0 + pw - 20
    gy0, gy1 = py0 + 54, py0 + ph - 48
    vmin, vmax = -0.10, 0.74

    def sx(v: float) -> float:
        return gx0 + ((v - vmin) / (vmax - vmin)) * (gx1 - gx0)

    def sy(v: float) -> float:
        return gy1 - ((v - vmin) / (vmax - vmin)) * (gy1 - gy0)

    for tk in [0.0, 0.2, 0.4, 0.6]:
        tx, ty = sx(tk), sy(tk)
        els.append(f'<line x1="{tx:.1f}" y1="{gy0}" x2="{tx:.1f}" y2="{gy1}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{gy1+14}" text-anchor="middle" class="axis">{tk:.1f}</text>')
        els.append(f'<text x="{gx0-6}" y="{ty+3.5:.1f}" text-anchor="end" class="axis">{tk:.1f}</text>')
    # Diagonal y=x guide
    els.append(f'<line x1="{sx(-0.05):.1f}" y1="{sy(-0.05):.1f}" x2="{sx(0.70):.1f}" y2="{sy(0.70):.1f}" stroke="#CFC9BC" stroke-dasharray="4,3" stroke-width="1.2"/>')
    els.append(f'<line x1="{gx0}" y1="{gy1}" x2="{gx1}" y2="{gy1}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{gy1+32}" text-anchor="middle" class="axis">Concept universality r (Akhilleus ↔ Dongpo, 300M 0% synth)</text>')

    callouts = {
        "spring": ("spring / 春", 6, -5, GOLD),
        "liver": ("liver / 肝", -8, 3, GOLD),
        "flattery": ("flattery / 諂", -8, -4, GOLD),
        "water": ("water / 水", 7, 4, GOLD),
        "timber": ("timber / 材", 6, 13, CARMINE),
        "slavery": ("slavery / 奴", 7, -3, CARMINE),
        "square": ("square / 衢", 7, 4, CARMINE),
        "road": ("road / 道", 7, -4, CARMINE),
        "shadow": ("shadow / 影", 7, -5, CARMINE),
    }

    for n in nodes:
        x, y = sx(n["r_zs"]), sy(n["r_1b"])
        is_c = n["en"] in callouts
        if n["r_zs"] >= 0.48:
            col = GOLD
        elif n["r_zs"] <= 0.14:
            col = CARMINE
        else:
            col = CELADON
        r_pt = 4.2 if is_c else 2.7
        op = "1.0" if is_c else "0.52"
        sw = ' stroke="#121210" stroke-width="0.9"' if is_c else ""
        els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_pt}" fill="{col}" fill-opacity="{op}"{sw}/>')

    for en, (lbl, dx, dy, col) in callouts.items():
        match = [n for n in nodes if n["en"] == en]
        if not match:
            continue
        n = match[0]
        x, y = sx(n["r_zs"]), sy(n["r_1b"])
        anc = "end" if dx < 0 else "start"
        els.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="{anc}" class="num" style="fill:{INK}">{esc(lbl)}</text>')

    # Panel B: Domain universality ranking
    bx0, by0, bw, bh = 492, 16, 450, 394
    els.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" rx="3" fill="{PANEL}" stroke="#D6D1C7" stroke-width="1"/>')
    els.append(f'<text x="{bx0+14}" y="{by0+22}" class="title">B. Semantic Domain Universality (Athens ≤610 ↔ Song ≤1279)</text>')
    els.append(f'<text x="{bx0+14}" y="{by0+37}" class="sub">Mean concept r across 327 attested concepts (frequency confound r = {atlas["frequency_confound_r"]:+.3f})</text>')

    pretty = {
        "mind_virtue_social": "Virtue, Affect & Mind",
        "core_48_pairs": "Elemental Opposites",
        "core_71": "Basic Pre-Modern Nouns",
        "qualities_actions": "Sensory Qualities",
        "animals_wild": "Wild Fauna",
        "body_medicine": "Anatomy & Humors",
        "plants_food": "Flora & Diet",
        "nature_cosmos": "Cosmos & Landforms",
        "kinship_roles": "Kinship & Roles",
        "war_ship_trade": "Warfare, Ships & Trade",
        "home_vessels": "Architecture & Vessels",
        "materials_crafts": "Materials & Tools",
    }
    ax0, ax1 = bx0 + 148, bx0 + bw - 58
    top_y = by0 + 58
    rh = 25.5
    rmax = 0.56

    def rx(v: float) -> float:
        return ax0 + (max(0.0, v) / rmax) * (ax1 - ax0)

    bot_y = top_y + len(cats) * rh
    for tk in [0.0, 0.2, 0.4]:
        tx = rx(tk)
        els.append(f'<line x1="{tx:.1f}" y1="{top_y-4}" x2="{tx:.1f}" y2="{bot_y}" stroke="{GRID}" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{bot_y+13}" text-anchor="middle" class="axis">{tk:.1f}</text>')
    els.append(f'<line x1="{ax0}" y1="{top_y-4}" x2="{ax0}" y2="{bot_y}" stroke="{INK}" stroke-width="1.1"/>')
    els.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{bot_y+27}" text-anchor="middle" class="axis">Mean concept RSM correlation r (300M 0%-synth / 1B–1.5B)</text>')

    for idx, c in enumerate(cats):
        cy = top_y + idx * rh + 12
        els.append(f'<text x="{ax0-8}" y="{cy+3:.1f}" text-anchor="end" class="lbl">{esc(pretty.get(c["cat"], c["cat"]))}</text>')
        w1 = max(2.0, rx(c["mean_r_zs"]) - ax0)
        w2 = max(2.0, rx(c["mean_r_1b"]) - ax0)
        els.append(f'<rect x="{ax0}" y="{cy-7.5:.1f}" width="{w1:.1f}" height="7.5" rx="1.5" fill="{CARMINE}"/>')
        els.append(f'<rect x="{ax0}" y="{cy+1.0:.1f}" width="{w2:.1f}" height="6.0" rx="1.5" fill="{CELADON}" fill-opacity="0.82"/>')
        els.append(f'<text x="{bx0+bw-10}" y="{cy+3:.1f}" text-anchor="end" class="num">+{c["mean_r_zs"]:.2f}/+{c["mean_r_1b"]:.2f}</text>')

    els.append("</svg>")
    out = SITE_CHARTS / "log012_universality_spectrum.svg"
    out.write_text("\n".join(els), encoding="utf-8")
    ET.parse(out)
    return out


def build_fig_rewired_stars(atlas: dict) -> Path:
    by_en = {n["en"]: n for n in atlas["nodes"]}
    # 6 showcase concepts: 2 Platonic anchors (top row left-mid) + 4 dramatic cultural rewirings
    cards = [
        ("spring", "PLATONIC ANCHOR", GOLD, "Identical seasonal wheel in both civilizations"),
        ("liver", "PLATONIC ANCHOR", GOLD, "Shared visceral organ cluster (humors ↔ zang-fu)"),
        ("slavery", "CULTURALLY REWIRED", CARMINE, "Athens: civic freedom/disgrace · Song: household kin"),
        ("shadow", "CULTURALLY REWIRED", CARMINE, "Athens: Homeric dust/memory · Song: Chan mirror/dream"),
        ("timber", "CULTURALLY REWIRED", CARMINE, "Athens: physical roof-beam · Song: scholar virtue/talent"),
        ("road", "CULTURALLY REWIRED", CARMINE, "Athens: river/night path · Song: cosmic law/heart/book"),
    ]
    W, H = 960, 444
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #121210; }',
        '  .title { font-size: 12.2px; font-weight: 700; }',
        '  .sub { font-size: 9.3px; fill: #525860; }',
        '  .badge { font-size: 8.3px; font-family: "SF Mono", Menlo, Consolas, monospace; font-weight: 700; }',
        '  .chip { font-size: 9.2px; font-family: "SF Mono", Menlo, Consolas, monospace; }',
        '  .head { font-size: 9.0px; font-weight: 700; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    cw, ch = 302, 200
    for idx, (en, tag, tcol, note) in enumerate(cards):
        n = by_en[en]
        col_i = idx % 3
        row_i = idx // 3
        x0 = 18 + col_i * (cw + 9)
        y0 = 16 + row_i * (ch + 12)
        els.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="3" fill="{PANEL}" stroke="#121210" stroke-width="1.3"/>')
        els.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="4" fill="{tcol}"/>')
        els.append(f'<text x="{x0+12}" y="{y0+24}" class="title">{esc(n["en"])}  ({esc(n["grc"])} · {esc(n["zh"])})</text>')
        els.append(f'<text x="{x0+cw-10}" y="{y0+23}" text-anchor="end" class="badge" style="fill:{tcol}">r={n["r_zs"]:+.2f}</text>')
        els.append(f'<text x="{x0+12}" y="{y0+38}" class="sub">{esc(note)}</text>')
        els.append(f'<line x1="{x0+10}" y1="{y0+46}" x2="{x0+cw-10}" y2="{y0+46}" stroke="#DDD8CE" stroke-width="1"/>')

        shared = set(n["shared_15"])
        # Left column: Athens <=610
        els.append(f'<text x="{x0+12}" y="{y0+62}" class="head" style="fill:{CARMINE}">ATHENS ≤610 (Akhilleus)</text>')
        for k, nb in enumerate(n["nn_grc"][:5]):
            cy = y0 + 79 + k * 21
            is_s = nb["en"] in shared
            c_col = GOLD if is_s else CARMINE
            els.append(f'<rect x="{x0+12}" y="{cy-8}" width="6" height="6" fill="{c_col}"/>')
            els.append(f'<text x="{x0+24}" y="{cy-2}" class="chip">{esc(nb["en"])}</text>')
            els.append(f'<text x="{x0+142}" y="{cy-2}" text-anchor="end" class="sub">{nb["w"]:.2f}</text>')

        # Divider
        els.append(f'<line x1="{x0+151}" y1="{y0+52}" x2="{x0+151}" y2="{y0+ch-10}" stroke="#DDD8CE" stroke-dasharray="2,2" stroke-width="1"/>')

        # Right column: Song China <=1279
        els.append(f'<text x="{x0+161}" y="{y0+62}" class="head" style="fill:{CELADON}">SONG CHINA ≤1279 (Dongpo)</text>')
        for k, nb in enumerate(n["nn_zh"][:5]):
            cy = y0 + 79 + k * 21
            is_s = nb["en"] in shared
            c_col = GOLD if is_s else CELADON
            els.append(f'<rect x="{x0+161}" y="{cy-8}" width="6" height="6" fill="{c_col}"/>')
            els.append(f'<text x="{x0+173}" y="{cy-2}" class="chip">{esc(nb["en"])}</text>')
            els.append(f'<text x="{x0+cw-12}" y="{cy-2}" text-anchor="end" class="sub">{nb["w"]:.2f}</text>')

    els.append("</svg>")
    out = SITE_CHARTS / "log012_rewired_stars.svg"
    out.write_text("\n".join(els), encoding="utf-8")
    ET.parse(out)
    return out


def main() -> None:
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    atlas = add_split_rsm(atlas)
    ATLAS_PATH.write_text(json.dumps(atlas, indent=2, ensure_ascii=False), encoding="utf-8")
    # Compact copy (no whitespace indentation) for fast web loading in /symposion/atlas/
    (SITE_ATLAS / "atlas_data.json").write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    f1 = build_fig_spectrum(atlas)
    f2 = build_fig_rewired_stars(atlas)
    print("Wrote:", SITE_ATLAS / "atlas_data.json", (SITE_ATLAS / "atlas_data.json").stat().st_size, "bytes")
    print("Wrote:", f1, f1.stat().st_size, "bytes")
    print("Wrote:", f2, f2.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
