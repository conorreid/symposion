"""Generate Log 005 SVG charts for Gradient-Free Weight-Space Programming (WSP):
  1. exp6_wsp_overthinking.svg    — Dose-response thinking-token reduction (`cc` edit vs norm-matched random control)
  2. exp6_wsp_baked_register.svg  — Dose-response register log-prob gain (`wonder` / `chan` baked into `down_proj` vs random control + ΔBPC)
"""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)


def build_overthinking_svg() -> Path:
    eid = json.loads((SYMP / "sessions/exp6_wsp/wsp_dose_eidolon.json").read_text())
    zhao = json.loads((SYMP / "sessions/exp6_wsp/wsp_dose_zhaohun.json").read_text())

    w, h = 920, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Weight-Space Programming close-of-thought dose-response: fitted edit vs norm-matched orthogonal random control on Eidolon and Zhaohun">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 15.5px; }",
        "  .sub { font-size: 11px; fill: #4f4f4c; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<line x1="24" y1="20" x2="50" y2="20" stroke="#c40e44" stroke-width="3"/>',
        '<circle cx="37" cy="20" r="3.5" fill="#c40e44"/>',
        '<text x="58" y="24" class="sub" style="fill:#c40e44;font-weight:700;">Fitted cc rank-1 down_proj edit</text>',
        '<line x1="290" y1="20" x2="316" y2="20" stroke="#4f4f4c" stroke-width="2.5" stroke-dasharray="5 3"/>',
        '<circle cx="303" cy="20" r="3.5" fill="#4f4f4c"/>',
        '<text x="324" y="24" class="sub" style="fill:#0a0a0a;font-weight:700;">Norm-matched orthogonal random control (identical ||ΔW||)</text>',
    ]

    for d, title, px in [
        (eid, "A. Eidolon (Greek ≤610, 6 layers) — &lt;λογισμός&gt; token change (%)", 66),
        (zhao, "B. Zhaohun (Chinese ≤1279, 7 layers) — &lt;思&gt; token change (%)", 530),
    ]:
        py, pw, ph = 74, 345, 226
        lines.append(f'<text x="{px - 42}" y="56" class="title">{title}</text>')
        y_min, y_max = -65.0, 28.0
        for t in (-60, -40, -20, 0, 20):
            yy = py + ph - ((t - y_min) / (y_max - y_min)) * ph
            stroke = "#0a0a0a" if t == 0 else "#e6e6e1"
            sw = "1.2" if t == 0 else "1"
            dash = ' stroke-dasharray="3 3"' if t == 0 else ""
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
            lines.append(f'<text x="{px - 8}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:+d}%</text>')
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="#0a0a0a" stroke-width="1.5"/>')

        curve = d["cc_curve"]
        alphas = [c["alpha"] for c in curve]
        for a in alphas:
            xx = px + (a / 1.15) * pw
            lines.append(f'<line x1="{xx:.1f}" y1="{py + ph}" x2="{xx:.1f}" y2="{py + ph + 5}" stroke="#0a0a0a" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{py + ph + 18}" text-anchor="middle" class="tick">α={a:g}</text>')

        for key, col, dash in [("ctrl_pct", "#4f4f4c", ' stroke-dasharray="5 3"'), ("edit_pct", "#c40e44", "")]:
            coords = [(px + (c["alpha"] / 1.15) * pw, py + ph - ((c[key] - y_min) / (y_max - y_min)) * ph) for c in curve]
            pd = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
            lines.append(f'<path d="{pd}" fill="none" stroke="{col}" stroke-width="2.8"{dash}/>')
            for x, y in coords:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            ex, ey = coords[-1]
            v = curve[-1][key]
            lines.append(f'<text x="{ex + 6:.1f}" y="{ey + 4:.1f}" class="val" style="fill:{col}">{v:+.1f}%</text>')

    lines.append('<text x="24" y="362" class="sub">Greedy T=0 confirmation suite (disjoint from discovery). Every arm cleared 100% quarantine (8/8 Eidolon, 10/10 Zhaohun) and 0 verbatim leaks.</text>')
    lines.append("</svg>")
    out = OUT / "exp6_wsp_overthinking.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def build_baked_register_svg() -> Path:
    eid = json.loads((SYMP / "sessions/exp6_wsp/wsp_dose_eidolon.json").read_text())
    zhao = json.loads((SYMP / "sessions/exp6_wsp/wsp_dose_zhaohun.json").read_text())

    w, h = 920, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Gradient-free baked Modulo register dose-response: held-out register log-prob gain vs norm-matched orthogonal random control">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 15.5px; }",
        "  .sub { font-size: 11px; fill: #4f4f4c; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<line x1="24" y1="20" x2="50" y2="20" stroke="#c40e44" stroke-width="3"/>',
        '<circle cx="37" cy="20" r="3.5" fill="#c40e44"/>',
        '<text x="58" y="24" class="sub" style="fill:#c40e44;font-weight:700;">Baked Modulo direction (rank-1 down_proj, zero runtime hooks)</text>',
        '<line x1="430" y1="20" x2="456" y2="20" stroke="#4f4f4c" stroke-width="2.5" stroke-dasharray="5 3"/>',
        '<circle cx="443" cy="20" r="3.5" fill="#4f4f4c"/>',
        '<text x="464" y="24" class="sub" style="fill:#0a0a0a;font-weight:700;">Norm-matched orthogonal random control</text>',
    ]

    for d, title, px, y_max, ticks in [
        (eid, "A. Eidolon · Baked wonder_vs_textbook (held-out Δ log-prob)", 66, 1.55, (0.0, 0.5, 1.0, 1.5)),
        (zhao, "B. Zhaohun · Baked chan_vs_scholastic (held-out Δ log-prob)", 530, 2.95, (0.0, 0.7, 1.4, 2.1, 2.8)),
    ]:
        py, pw, ph = 74, 340, 226
        lines.append(f'<text x="{px - 42}" y="56" class="title">{title}</text>')
        y_min = -0.15
        for t in ticks:
            yy = py + ph - ((t - y_min) / (y_max - y_min)) * ph
            stroke = "#0a0a0a" if t == 0 else "#e6e6e1"
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
            lines.append(f'<text x="{px - 8}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:+.1f}</text>')
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="#0a0a0a" stroke-width="1.5"/>')

        curve = d["reg_curve"]
        for c in curve:
            xx = px + (c["alpha"] / 1.15) * pw
            lines.append(f'<line x1="{xx:.1f}" y1="{py + ph}" x2="{xx:.1f}" y2="{py + ph + 5}" stroke="#0a0a0a" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{py + ph + 18}" text-anchor="middle" class="tick">α={c["alpha"]:g}</text>')

        for key, col, dash in [("ctrl_gain", "#4f4f4c", ' stroke-dasharray="5 3"'), ("edit_gain", "#c40e44", "")]:
            coords = [(px + (c["alpha"] / 1.15) * pw, py + ph - ((c[key] - y_min) / (y_max - y_min)) * ph) for c in curve]
            pd = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
            lines.append(f'<path d="{pd}" fill="none" stroke="{col}" stroke-width="2.8"{dash}/>')
            for x, y in coords:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            ex, ey = coords[-1]
            v = curve[-1][key]
            lines.append(f'<text x="{ex + 6:.1f}" y="{ey + 4:.1f}" class="val" style="fill:{col}">{v:+.2f}</text>')

    lines.append('<text x="24" y="362" class="sub">Disjoint held-out register pairs (nats/token). At α=0.50 on Eidolon: +0.41 nats gain vs −0.005 control at ΔBPC = +0.0011 (54× less drift than 3-gen SFT LoRA).</text>')
    lines.append("</svg>")
    out = OUT / "exp6_wsp_baked_register.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated:", build_overthinking_svg(), build_baked_register_svg())
