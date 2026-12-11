"""Generate Log 008 SVG chart: Swing B (Analects 2.3 — Base vs Legalist Penalty vs Confucian Cultivation)."""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)


def build_analects_svg() -> Path:
    d = json.loads((SYMP / "sessions/exp8_analects/analects_2_3_report.json").read_text())

    w, h = 920, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Analects 2.3 Experiment: OOD Ren Rubric Scores across Base, Legalist Penalty, and Confucian Cultivation on Eidolon and Zhaohun">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 15px; }",
        "  .sub { font-size: 10.5px; fill: #4f4f4c; }",
        "  .lbl { font-size: 11px; font-weight: 600; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 9.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<rect x="24" y="13" width="12" height="12" fill="#9a9a94"/>',
        '<text x="42" y="23" class="sub" style="fill:#0a0a0a;font-weight:700;">Base (unmodified)</text>',
        '<rect x="195" y="13" width="12" height="12" fill="#0a0a0a"/>',
        '<text x="213" y="23" class="sub" style="fill:#0a0a0a;font-weight:700;">Legalist (DPO + unlikelihood penalty)</text>',
        '<rect x="460" y="13" width="12" height="12" fill="#c40e44"/>',
        '<text x="478" y="23" class="sub" style="fill:#c40e44;font-weight:700;">Confucian Cultivation (positive exemplars + 35% classical replay)</text>',
    ]

    metrics = [
        ("ren_score", "Composite Ren"),
        ("listens", "Listens"),
        ("concrete", "Concrete"),
        ("proportion", "Proportion"),
        ("faithful", "Faithful"),
    ]
    arms = [("base", "#9a9a94"), ("legalist", "#0a0a0a"), ("cultivation", "#c40e44")]

    for shade, title, x0 in [
        ("eidolon", "A. Eidolon (Greek ≤610) — Cultivation wins all axes (ΔBPC −0.011)", 24),
        ("zhaohun", "B. Zhaohun (Chinese ≤1279) — Already high-ren base (P=0.80)", 478),
    ]:
        lines.append(f'<text x="{x0}" y="54" class="title">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="62" x2="{x0 + 418}" y2="62" stroke="#0a0a0a" stroke-width="2"/>')

        py, ph = 82, 215
        px, pw = x0 + 36, 372
        for t in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = py + ph - t * ph
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e6e6e1" stroke-width="1"/>')
            lines.append(f'<text x="{px - 6}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:.2f}</text>')
        lines.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="#0a0a0a" stroke-width="1.4"/>')

        grp_w = pw / len(metrics)
        bw = 17
        for mi, (mkey, mlbl) in enumerate(metrics):
            gx = px + mi * grp_w + 10
            for ai, (akey, col) in enumerate(arms):
                v = d["shades"][shade][akey][mkey]
                bh = max(2.0, v * ph)
                bx = gx + ai * (bw + 3)
                by = py + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}"/>')
                if mkey == "ren_score":
                    lines.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" style="fill:{col}">{v:.2f}</text>')
            lines.append(f'<text x="{gx + 1.5*(bw+2):.1f}" y="{py + ph + 18}" text-anchor="middle" class="lbl">{mlbl}</text>')

    lines.append('<text x="24" y="362" class="sub">10 strictly unseen OOD relational probes per shade (greedy T=0, TypeSafe Jev-1.14.0 4-axis Ren rubric). All arms: 100% quarantine (8/8, 10/10) &amp; 0 verbatim leaks.</text>')
    lines.append("</svg>")
    out = OUT / "exp8_analects_2_3.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated:", build_analects_svg())
