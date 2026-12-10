"""Generate Log 006 SVG chart: TypeSafe Jev-1.14.0 Verification with 95% Paired Bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)


def build_jev_verdict_svg() -> Path:
    eid = json.loads((SYMP / "sessions/exp7_jev_verdict/jev_wsp_eidolon.json").read_text())
    zhao = json.loads((SYMP / "sessions/exp7_jev_verdict/jev_wsp_zhaohun.json").read_text())

    w, h = 920, 410
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="TypeSafe Jev-1.14.0 paired bootstrap 95% CIs for Weight-Space Programming edits vs norm-matched random controls on Eidolon and Zhaohun">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 15px; }",
        "  .sub { font-size: 10.5px; fill: #4f4f4c; }",
        "  .lbl { font-size: 11px; font-weight: 600; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 10px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<circle cx="28" cy="18" r="4.5" fill="#c40e44"/>',
        '<line x1="16" y1="18" x2="40" y2="18" stroke="#c40e44" stroke-width="2.5"/>',
        '<text x="48" y="22" class="sub" style="fill:#c40e44;font-weight:700;">Fitted WSP edit (mean Δ Jev answers + 95% CI, n=32)</text>',
        '<circle cx="385" cy="18" r="4.5" fill="#4f4f4c"/>',
        '<line x1="373" y1="18" x2="397" y2="18" stroke="#4f4f4c" stroke-width="2.2"/>',
        '<text x="405" y="22" class="sub" style="fill:#0a0a0a;font-weight:700;">Norm-matched orthogonal random control</text>',
    ]

    arm_order = [
        ("cc_edit", "cc edit (α=0.50)", True),
        ("cc_ctrl", "cc random ctrl", False),
        ("reg_edit", "baked register edit", True),
        ("reg_ctrl", "register random ctrl", False),
        ("jev_qual_035", "Jev-quality (α=0.35)", True),
        ("jev_qual_065", "Jev-quality (α=0.65)", True),
        ("jev_qual_ctrl_a", "Jev-qual ctrl A", False),
        ("jev_qual_ctrl_b", "Jev-qual ctrl B", False),
    ]

    for d, title, x0 in [
        (eid, f"A. Eidolon (Greek ≤610, Base Jev={eid['arms']['base']['jev_answers_32']:.3f}, 20/20)", 20),
        (zhao, f"B. Zhaohun (Chinese ≤1279, Base Jev={zhao['arms']['base']['jev_answers_32']:.3f}, 17/20)", 475),
    ]:
        lines.append(f'<text x="{x0}" y="54" class="title">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="62" x2="{x0 + 425}" y2="62" stroke="#0a0a0a" stroke-width="2"/>')

        px = x0 + 132
        pw = 228
        y0 = 84
        step = 34
        v_min, v_max = -0.24, 0.14

        def _x(v: float) -> float:
            v = max(v_min, min(v_max, v))
            return px + ((v - v_min) / (v_max - v_min)) * pw

        # Grid + zero line
        for t in (-0.20, -0.10, 0.0, 0.10):
            xx = _x(t)
            stroke = "#0a0a0a" if t == 0.0 else "#e6e6e1"
            sw = "1.5" if t == 0.0 else "1"
            dash = ' stroke-dasharray="3 3"' if t == 0.0 else ""
            lines.append(f'<line x1="{xx:.1f}" y1="{y0 - 8}" x2="{xx:.1f}" y2="{y0 + len(arm_order) * step - 8}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
            lines.append(f'<text x="{xx:.1f}" y="{y0 + len(arm_order) * step + 8}" text-anchor="middle" class="tick">{t:+.2f}</text>')

        for i, (key, lbl, is_edit) in enumerate(arm_order):
            arm = d["arms"][key]
            mean_d, lo, hi = arm["delta_ans32_ci"]
            y = y0 + i * step + 8
            col = "#c40e44" if is_edit else "#4f4f4c"
            lines.append(f'<text x="{px - 8}" y="{y + 4}" text-anchor="end" class="lbl" style="fill:{col if is_edit else "#4f4f4c"}">{lbl}</text>')
            x_lo, x_m, x_hi = _x(lo), _x(mean_d), _x(hi)
            lines.append(f'<line x1="{x_lo:.1f}" y1="{y}" x2="{x_hi:.1f}" y2="{y}" stroke="{col}" stroke-width="2.4"/>')
            lines.append(f'<line x1="{x_lo:.1f}" y1="{y - 4}" x2="{x_lo:.1f}" y2="{y + 4}" stroke="{col}" stroke-width="1.6"/>')
            lines.append(f'<line x1="{x_hi:.1f}" y1="{y - 4}" x2="{x_hi:.1f}" y2="{y + 4}" stroke="{col}" stroke-width="1.6"/>')
            lines.append(f'<circle cx="{x_m:.1f}" cy="{y}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            th_tag = f" ({arm['delta_th_pct']:+.0f}% th)" if key in ("cc_edit", "cc_ctrl") else ""
            lines.append(f'<text x="{px + pw + 6}" y="{y + 4}" class="val" style="fill:{col}">{mean_d:+.3f}{th_tag}</text>')

    lines.append('<text x="20" y="394" class="sub">Greedy T=0, n=32 (20 fixed Nekyia QUESTIONS.md + 12 Symposion prompts), 2000-rep paired bootstrap. Every fitted quality CI straddles zero; Zhaohun cc hurts when &lt;思&gt; is cut −51%.</text>')
    lines.append("</svg>")
    out = OUT / "exp7_jev_verdict.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated:", build_jev_verdict_svg())
