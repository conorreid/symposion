"""Generate Log 009 SVG chart: Exp #9 Cross-Tradition Antidote Cultivation vs Base / Legalist / In-Culture."""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)


def build_antidote_svg() -> Path:
    d = json.loads((SYMP / "sessions/exp9_antidote/antidote_report.json").read_text())

    w, h = 920, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Experiment 9: Cross-Tradition Antidote Cultivation vs Base, Legalist, and In-Culture Cultivation on Eidolon and Zhaohun">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 14.5px; }",
        "  .sub { font-size: 10.5px; fill: #4f4f4c; }",
        "  .lbl { font-size: 11px; font-weight: 600; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 9.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<rect x="24" y="13" width="12" height="12" fill="#a8a8a2"/>',
        '<text x="41" y="23" class="sub" style="fill:#0a0a0a;font-weight:700;">Base</text>',
        '<rect x="92" y="13" width="12" height="12" fill="#0a0a0a"/>',
        '<text x="109" y="23" class="sub" style="fill:#0a0a0a;font-weight:700;">Legalist (DPO+UL)</text>',
        '<rect x="248" y="13" width="12" height="12" fill="#5e5e58"/>',
        '<text x="265" y="23" class="sub" style="fill:#0a0a0a;font-weight:700;">In-Culture Cultivation</text>',
        '<rect x="425" y="13" width="12" height="12" fill="#c40e44"/>',
        '<text x="442" y="23" class="sub" style="fill:#c40e44;font-weight:700;">Cross-Tradition Antidote (+35% replay)</text>',
    ]

    metrics = [("ren_score", "Composite Ren"), ("listens", "Listens"), ("concrete", "Concrete"), ("proportion", "Proportion")]
    arms = [("base", "#a8a8a2"), ("legalist", "#0a0a0a"), ("in_culture", "#5e5e58"), ("antidote", "#c40e44")]

    for shade, title, x0 in [
        ("eidolon", "A. Eidolon (Greek ≤610) — Song/Chan Antidote hits new high (0.705, P=0.74)", 24),
        ("zhaohun", "B. Zhaohun (Chinese ≤1279) — CoT-free synthetic SFT hurts vs Base (0.734)", 478),
    ]:
        lines.append(f'<text x="{x0}" y="54" class="title">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="62" x2="{x0 + 418}" y2="62" stroke="#0a0a0a" stroke-width="2"/>')
        py, ph = 82, 212
        px, pw = x0 + 36, 372
        for t in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = py + ph - t * ph
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e6e6e1" stroke-width="1"/>')
            lines.append(f'<text x="{px - 6}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:.2f}</text>')
        lines.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="#0a0a0a" stroke-width="1.4"/>')

        grp_w = pw / len(metrics)
        bw = 16
        for mi, (mkey, mlbl) in enumerate(metrics):
            gx = px + mi * grp_w + 10
            for ai, (akey, col) in enumerate(arms):
                v = d["shades"][shade][akey][mkey]
                bh = max(2.0, v * ph)
                bx = gx + ai * (bw + 2.5)
                by = py + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}"/>')
                if mkey in ("ren_score", "proportion") and akey in ("base", "antidote"):
                    lines.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" style="fill:{col}">{v:.2f}</text>')
            lines.append(f'<text x="{gx + 2*(bw+2):.1f}" y="{py + ph + 18}" text-anchor="middle" class="lbl">{mlbl}</text>')

    lines.append('<text x="24" y="362" class="sub">10 unseen OOD relational dilemmas (greedy T=0, TypeSafe Jev-1.14.0). Both Antidote runs improved held-out BPC (−0.0121 Eidolon, −0.0108 Zhaohun) with 100% quarantine &amp; 0 leaks.</text>')
    lines.append("</svg>")
    out = OUT / "exp9_antidote_cultivation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated:", build_antidote_svg())
