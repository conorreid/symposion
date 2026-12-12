#!/usr/bin/env python3
"""Generate Log 011 SVG chart: Experiments #12 (48-concept Platonic RSA) & #13 (Plato's Key Functional Swaps)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

REP12 = Path("/Users/daidalos/Development/symposion/sessions/exp12_platonic/platonic_report.json")
REP13 = Path("/Users/daidalos/Development/symposion/sessions/exp13_platos_key/platos_key_latin_report.json")
OUT_SVG = Path("/Users/daidalos/Development/ordos/site/symposion/charts/exp12_13_platonic_key.svg")


def build_svg() -> None:
    d12 = json.loads(REP12.read_text(encoding="utf-8"))
    d13 = json.loads(REP13.read_text(encoding="utf-8"))

    W, H = 940, 425
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Experiments 12 and 13 Pre-Modern Platonic Representation Convergence and Plato\'s Key Functional Swaps">',
        '<style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #141414; }',
        '.panel { font-size: 13px; font-weight: 700; }',
        '.axis { font-size: 10.5px; fill: #444; }',
        '.lbl { font-size: 10.5px; font-weight: 600; }',
        '.val { font-size: 9.5px; font-weight: 700; }',
        '.sub { font-size: 10px; fill: #555; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # ---------- PANEL A (Left): Exp #12 48-Concept RSA (Isolated Single-Word vs Contextual, Depth 50%) ----------
    p.append('<text x="28" y="28" class="panel">A. Exp #12: 48-Concept Platonic RSA (Depth 50%, p=0.0001)</text>')
    # Legend A
    p.append('<rect x="28" y="38" width="11" height="11" fill="#1f1f1f" rx="1"/>')
    p.append('<text x="44" y="47.5" class="axis" font-weight="600">Isolated Single-Word (zero shared context)</text>')
    p.append('<rect x="275" y="38" width="11" height="11" fill="#9e1b32" rx="1"/>')
    p.append('<text x="291" y="47.5" class="axis" font-weight="600">Contextual</text>')

    x0, y_top, y_bot = 54, 72, 326
    ch = y_bot - y_top
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        yy = y_bot - (tick / 0.8) * ch
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + 392}" y2="{yy:.1f}" stroke="#ececec" stroke-width="1"/>')
        p.append(f'<text x="{x0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{tick:.1f}</text>')
    p.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x0 + 392}" y2="{y_bot}" stroke="#222" stroke-width="1.2"/>')

    pairs_a = [
        ("athens_grc__latin_la", "GRC–LA"),
        ("athens_grc__florence_it", "GRC–IT"),
        ("athens_grc__song_zh", "GRC–ZH"),
        ("song_zh__florence_it", "ZH–IT"),
        ("random_init_grc__song_zh", "Rand–ZH"),
    ]
    gw = 76
    bw = 24
    for i, (pkey, plbl) in enumerate(pairs_a):
        gx = x0 + 12 + i * gw
        v_iso = float(d12["modes"]["isolated"]["50%"][pkey]["pearson"])
        v_ctx = float(d12["modes"]["contextual"]["50%"][pkey]["pearson"])
        for j, (val, col) in enumerate(((v_iso, "#1f1f1f"), (v_ctx, "#9e1b32"))):
            bh = max(1.0, (val / 0.8) * ch)
            bx = gx + j * (bw + 4)
            by = y_bot - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="1"/>')
            p.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" fill="{col}">{val:.2f}</text>')
        p.append(f'<text x="{gx + 26:.1f}" y="{y_bot + 17}" text-anchor="middle" class="lbl">{plbl}</text>')

    # ---------- PANEL B (Right): Exp #13 Plato's Key Functional Swaps (Shift above No-Swap Baseline, nats) ----------
    p.append('<text x="488" y="28" class="panel">B. Exp #13: Plato\'s Key Causal Swaps (Δ nats over No-Swap)</text>')
    # Legend B
    leg_b = [
        ("Random Rot.", "#b5b5b5"),
        ("Mean μ_B", "#737373"),
        ("Direct Key", "#9e1b32"),
        ("2-Hop Chain", "#1f1f1f"),
        ("Self-Swap", "#d4a373"),
    ]
    lx = 488
    for lbl, col in leg_b:
        p.append(f'<rect x="{lx}" y="38" width="10" height="10" fill="{col}" rx="1"/>')
        p.append(f'<text x="{lx + 14}" y="47" class="axis" font-weight="600">{lbl}</text>')
        lx += 86 if "Random" in lbl else (76 if "Mean" in lbl else (82 if "Direct" in lbl else (90 if "Chain" in lbl else 75)))

    x1 = 516
    for tick in (0.0, 0.3, 0.6, 0.9, 1.2):
        yy = y_bot - (tick / 1.3) * ch
        p.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1 + 398}" y2="{yy:.1f}" stroke="#ececec" stroke-width="1"/>')
        p.append(f'<text x="{x1 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">+{tick:.1f}</text>')
    p.append(f'<line x1="{x1}" y1="{y_bot}" x2="{x1 + 398}" y2="{y_bot}" stroke="#222" stroke-width="1.2"/>')

    recs = [
        ("recipient_grc", "Eidolon (GRC)", "donor_zh_to_grc", "chained_la_zh_grc"),
        ("recipient_zh", "Zhaohun (ZH)", "donor_grc_to_zh", "chained_grc_la_zh"),
        ("recipient_la", "Virgilio (LATIN)", "donor_grc_to_la", "chained_zh_grc_la"),
    ]
    gw_b = 132
    bw_b = 20
    for ri, (rkey, rlbl, d_arm, c_arm) in enumerate(recs):
        gx = x1 + 10 + ri * gw_b
        rd = d13[rkey]
        base_m = float(rd["no_swap_baseline"]["mean_margin"])
        vals = [
            (float(rd["random_rotation_ctrl"]["mean_margin"]) - base_m, "#b5b5b5"),
            (float(rd["mean_erasure_ctrl"]["mean_margin"]) - base_m, "#737373"),
            (float(rd[d_arm]["mean_margin"]) - base_m, "#9e1b32"),
            (float(rd[c_arm]["mean_margin"]) - base_m, "#1f1f1f"),
            (float(rd["self_swap_ceiling"]["mean_margin"]) - base_m, "#d4a373"),
        ]
        for bi, (dv, col) in enumerate(vals):
            bh = max(1.0, (dv / 1.3) * ch)
            bx = gx + bi * (bw_b + 3)
            by = y_bot - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b}" height="{bh:.1f}" fill="{col}" rx="1"/>')
            if bi in (0, 2, 4):
                tcol = "#9e1b32" if bi == 2 else "#444"
                p.append(f'<text x="{bx + bw_b/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" fill="{tcol}">+{dv:.2f}</text>')
        p.append(f'<text x="{gx + 56:.1f}" y="{y_bot + 17}" text-anchor="middle" class="lbl">{rlbl}</text>')

    p.append(
        '<text x="28" y="376" class="sub">Left (Exp #12): Single-word probes (zero shared context words) achieve r=+0.50–0.57 (p=0.0001) vs random-init r=+0.04; Physical (r=0.62) &gt; Abstract (r=0.49).</text>'
    )
    p.append(
        '<text x="28" y="393" class="sub">Right (Exp #13): Closed-form Plato\'s Key swaps (79 anchors, GRC / ZH / LATIN) beat both mean erasure (+0.196 nats, p=0.0002) and random rotations (+0.177, p=0.0002),</text>'
    )
    p.append(
        '<text x="28" y="409" class="sub">Zero-contact base Greek&lt;-&gt;Chinese (n=96, 10 anchor splits x 10 seeds): 10/10 splits beat controls in both directions (+0.105 nats, p=0.0002); chain-direct CI [-0.001, +0.003].</text>'
    )
    p.append('</svg>')

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(p), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"Wrote & XML-validated -> {OUT_SVG}")


if __name__ == "__main__":
    build_svg()
