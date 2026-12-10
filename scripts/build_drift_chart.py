"""Generate Log 004 SVG chart: 3-Generation Held-Out BPC Drift vs. Training NLL (SFT vs DFT vs ASFT)."""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)


def build_drift_svg() -> Path:
    d = json.loads((SYMP / "sessions/exp3_exp5_geyi/exp3_exp5_report.json").read_text())
    base_bpc = d["gen0_base"]["bpc"]["bpc"]
    base_nll = d["methods"]["sft"][0]["train"]["initial_nll"]

    w, h = 920, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="3-Generation Afterlife LoRA Drift on Eidolon: Held-out Greek BPC and Training NLL across SFT, ASFT, and DFT">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 15.5px; }",
        "  .sub { font-size: 11px; fill: #4f4f4c; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; font-variant-numeric: tabular-nums; }",
        "  .val { font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    styles = {
        "sft": ("#c40e44", "SFT (uniform token CE)"),
        "asft": ("#0a0a0a", "ASFT (DFT + KL β=0.06)"),
        "dft": ("#6b6b66", "DFT (p-weighted, no KL)"),
    }

    # Legend
    lx = 24
    for key, (col, label) in styles.items():
        dash = ' stroke-dasharray="5 3"' if key == "dft" else ""
        lines.append(f'<line x1="{lx}" y1="20" x2="{lx + 26}" y2="20" stroke="{col}" stroke-width="3"{dash}/>')
        lines.append(f'<circle cx="{lx + 13}" cy="20" r="3.5" fill="{col}"/>')
        lines.append(f'<text x="{lx + 34}" y="24" class="sub" style="fill:{col};font-weight:700;">{label}</text>')
        lx += 220

    # Panel 1: Held-out Genuine Greek BPC (lower = less historical drift)
    p1x, p1y, pw, ph = 66, 76, 360, 230
    lines.append(f'<text x="{p1x - 42}" y="58" class="title">A. Historical Drift: Held-Out Pre-610 Greek BPC (lower is better)</text>')
    y_min, y_max = 1.44, 1.59
    for t in (1.45, 1.48, 1.51, 1.54, 1.57):
        yy = p1y + ph - ((t - y_min) / (y_max - y_min)) * ph
        lines.append(f'<line x1="{p1x}" y1="{yy:.1f}" x2="{p1x + pw}" y2="{yy:.1f}" stroke="#e6e6e1" stroke-width="1"/>')
        lines.append(f'<text x="{p1x - 8}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:.2f}</text>')
    lines.append(f'<rect x="{p1x}" y="{p1y}" width="{pw}" height="{ph}" fill="none" stroke="#0a0a0a" stroke-width="1.5"/>')

    gens = [0, 1, 2, 3]
    steps_lbl = ["Gen 0\n(0 st)", "Gen 1\n(18 st)", "Gen 2\n(36 st)", "Gen 3\n(54 st)"]
    for g, sl in zip(gens, steps_lbl):
        xx = p1x + (g / 3.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{p1y + ph}" x2="{xx:.1f}" y2="{p1y + ph + 5}" stroke="#0a0a0a" stroke-width="1"/>')
        top, bot = sl.split("\n")
        lines.append(f'<text x="{xx:.1f}" y="{p1y + ph + 18}" text-anchor="middle" class="tick" style="font-weight:700;fill:#0a0a0a;">{top}</text>')
        lines.append(f'<text x="{xx:.1f}" y="{p1y + ph + 31}" text-anchor="middle" class="tick">{bot}</text>')

    for m in ("dft", "asft", "sft"):
        col, _ = styles[m]
        dash = ' stroke-dasharray="5 3"' if m == "dft" else ""
        pts = [(0, base_bpc)] + [(r["generation"], r["eval"]["bpc"]["bpc"]) for r in d["methods"][m]]
        coords = [(p1x + (g / 3.0) * pw, p1y + ph - ((v - y_min) / (y_max - y_min)) * ph) for g, v in pts]
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.6"{dash}/>')
        for x, y in coords:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        lx_end, ly_end = coords[-1]
        delta = pts[-1][1] - base_bpc
        y_off = -8 if m == "dft" else (12 if m == "asft" else 4)
        lines.append(f'<text x="{lx_end + 7:.1f}" y="{ly_end + y_off:.1f}" class="val" style="fill:{col}">+{delta:.3f}</text>')

    # Panel 2: Geyi Training NLL absorption (lower = absorbed new Chan-dialogue turns)
    p2x, p2y = 530, 76
    lines.append(f'<text x="{p2x - 42}" y="58" class="title">B. Geyi Absorption: Dialogue Training NLL (lower = stronger fit)</text>')
    n_min, n_max = 0.0, 2.3
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        yy = p2y + ph - ((t - n_min) / (n_max - n_min)) * ph
        lines.append(f'<line x1="{p2x}" y1="{yy:.1f}" x2="{p2x + pw}" y2="{yy:.1f}" stroke="#e6e6e1" stroke-width="1"/>')
        lines.append(f'<text x="{p2x - 8}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{t:.1f}</text>')
    lines.append(f'<rect x="{p2x}" y="{p2y}" width="{pw}" height="{ph}" fill="none" stroke="#0a0a0a" stroke-width="1.5"/>')

    for g, sl in zip(gens, steps_lbl):
        xx = p2x + (g / 3.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{p2y + ph}" x2="{xx:.1f}" y2="{p2y + ph + 5}" stroke="#0a0a0a" stroke-width="1"/>')
        top, bot = sl.split("\n")
        lines.append(f'<text x="{xx:.1f}" y="{p2y + ph + 18}" text-anchor="middle" class="tick" style="font-weight:700;fill:#0a0a0a;">{top}</text>')
        lines.append(f'<text x="{xx:.1f}" y="{p2y + ph + 31}" text-anchor="middle" class="tick">{bot}</text>')

    for m in ("dft", "asft", "sft"):
        col, _ = styles[m]
        dash = ' stroke-dasharray="5 3"' if m == "dft" else ""
        pts = [(0, base_nll)] + [(r["generation"], r["train"]["final_nll"]) for r in d["methods"][m]]
        coords = [(p2x + (g / 3.0) * pw, p2y + ph - ((v - n_min) / (n_max - n_min)) * ph) for g, v in pts]
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.6"{dash}/>')
        for x, y in coords:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        lx_end, ly_end = coords[-1]
        y_off = -6 if m == "dft" else (12 if m == "asft" else 4)
        lines.append(f'<text x="{lx_end + 7:.1f}" y="{ly_end + y_off:.1f}" class="val" style="fill:{col}">{pts[-1][1]:.2f}</text>')

    lines.append('<text x="24" y="366" class="sub">All 9 LoRA checkpoints cleared 8/8 pre-610 temporal quarantine probes. Trained on 16 emergent Eidolon↔Chan turns (no classical replay) at lr=1.2e-4, r=8.</text>')
    lines.append("</svg>")

    out = OUT / "exp5_drift_curves.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Generated:", build_drift_svg())
