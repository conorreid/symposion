#!/usr/bin/env python3
"""Generate Log 010 SVG chart: Experiment #11 (On-Policy CoT-Intact vs CoT-Stripped vs Off-Policy)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

REPORT = Path("/Users/daidalos/Development/symposion/sessions/exp11_cot_cultivation/cot_cultivation_report.json")
OUT_SVG = Path("/Users/daidalos/Development/ordos/site/symposion/charts/exp11_cot_cultivation.svg")


def build_svg() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    W, H = 920, 410
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Experiment 11 On-Policy CoT-Intact vs CoT-Stripped vs Off-Policy Cultivation">',
        '<style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #141414; }',
        '.panel { font-size: 13px; font-weight: 700; }',
        '.axis { font-size: 10.5px; fill: #444; }',
        '.lbl { font-size: 11px; font-weight: 600; }',
        '.val { font-size: 9.5px; font-weight: 700; }',
        '.sub { font-size: 10px; fill: #555; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    arms = [
        ("base", "Base (frozen)", "#a3a3a3"),
        ("offpolicy_no_cot", "Off-Policy No-CoT (Exp #9)", "#1f1f1f"),
        ("onpolicy_stripped", "On-Policy, CoT-Stripped", "#6c757d"),
        ("onpolicy_cot_intact", "On-Policy, CoT-Intact", "#9e1b32"),
    ]
    # Legend
    lx = 36
    for _, label, color in arms:
        p.append(f'<rect x="{lx}" y="16" width="12" height="12" fill="{color}" rx="1"/>')
        p.append(f'<text x="{lx + 17}" y="26" class="axis" font-weight="600">{label}</text>')
        lx += 155 if "Base" in label else (225 if "Off-Policy" in label else 200)

    metrics = [
        ("ren_score", "Composite Ren"),
        ("listens", "Listens"),
        ("proportion", "Proportion"),
        ("faithful", "Faithful"),
    ]
    panels = [
        ("zhaohun", "A. Zhaohun (34.8-tok &lt;思&gt;) — CoT-Intact recovers +0.035 over Stripped", 56),
        ("eidolon", "B. Eidolon (61.9-tok &lt;λογισμός&gt;) — Answer-focused wins (0.702–0.705)", 496),
    ]

    y_top, y_bot = 82, 326
    chart_h = y_bot - y_top

    for shade, title, x0 in panels:
        p.append(f'<text x="{x0 - 16}" y="58" class="panel">{title}</text>')
        for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = y_bot - tick * chart_h
            p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + 388}" y2="{yy:.1f}" stroke="#ececec" stroke-width="1"/>')
            p.append(f'<text x="{x0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{tick:.2f}</text>')
        p.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x0 + 388}" y2="{y_bot}" stroke="#222" stroke-width="1.2"/>')

        sdata = data["shades"][shade]
        group_w = 94
        bar_w = 18
        gap = 3
        for mi, (mkey, mlabel) in enumerate(metrics):
            gx = x0 + 10 + mi * group_w
            for ai, (akey, _, color) in enumerate(arms):
                val = float(sdata[akey][mkey])
                bh = val * chart_h
                bx = gx + ai * (bar_w + gap)
                by = y_bot - bh
                p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{color}" rx="1"/>')
                if akey in ("base", "onpolicy_stripped", "onpolicy_cot_intact") and mkey in ("ren_score", "proportion", "faithful"):
                    fill = "#9e1b32" if akey == "onpolicy_cot_intact" else "#444"
                    p.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" fill="{fill}">{val:.2f}</text>')
            p.append(f'<text x="{gx + 40:.1f}" y="{y_bot + 18}" text-anchor="middle" class="lbl">{mlabel}</text>')

    p.append(
        '<text x="36" y="378" class="sub">Exact 2x2 decomposition on 10 unseen OOD relational dilemmas (greedy T=0, TypeSafe Jev-1.14.0, r=8, 24 steps, 35% classical replay).</text>'
    )
    p.append(
        '<text x="36" y="394" class="sub">Zhaohun: Off-Policy 0.664 -&gt; On-Policy Stripped 0.694 (+0.030) -&gt; CoT-Intact 0.729 (+0.035; Faithful 0.62, Proportion 0.81). Eidolon: CoT-Stripped 0.702 vs CoT-Intact 0.675.</text>'
    )
    p.append('</svg>')

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(p), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"Wrote & XML-validated -> {OUT_SVG}")


if __name__ == "__main__":
    build_svg()
