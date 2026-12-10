"""Generate crisp publication-grade SVG charts for the Symposion research blog on ordosresearch.com.

Produces:
  1. exp1_genre_vs_virtue.svg   — side-by-side horizontal bar chart of all 12 axes (Genre vs Virtue) for Eidolon & Zhaohun
  2. exp1_cosine_heatmaps.svg   — 12x12 pairwise cosine similarity heatmaps at shared mid-layer (L12 Eidolon, L14 Zhaohun)
  3. exp2_thought_ablation.svg  — 5-arm thought-vs-reply causal divergence bar chart (sampled + greedy)
"""

from __future__ import annotations

import json
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
OUT = Path("/Users/daidalos/Development/ordos/site/symposion/charts")
OUT.mkdir(parents=True, exist_ok=True)

SHORT_LABELS = {
    "epic_vs_prose": "Epic vs Prose",
    "wonder_vs_textbook": "Wonder vs Textbook",
    "tragedy_vs_forensic": "Tragedy vs Forensic",
    "medical_vs_mythic": "Medical vs Mythic",
    "socratic_vs_treatise": "Socratic vs Treatise",
    "patristic_vs_pagan": "Patristic vs Pagan",
    "philanthropia_vs_eristic": "Philanthropia",
    "aidos_vs_hybris": "Aidos vs Hybris",
    "aporia_vs_dogma": "Aporia vs Dogma",
    "hospitality_vs_suspicion": "Xenia (Hospitality)",
    "truth_vs_flattery": "Parrhesia (Candor)",
    "concreteness_vs_abstraction": "Embodied vs Abstract",
    "chan_vs_scholastic": "Chan vs Scholastic",
    "lyric_vs_bureaucratic": "Lyric vs Memorial",
    "historical_vs_metaphysical": "History vs Cosmology",
    "mencian_vs_legalist": "Mencius vs Legalist",
    "zhuangzi_vs_ritual": "Zhuangzi vs Ritual",
    "medical_vs_poetic": "Medical vs Verse",
    "ren_vs_fa": "Ren (仁) vs Fa",
    "wuwei_vs_youwei": "Wuwei vs Forcing",
    "shu_vs_ego": "Shu (恕) vs Ego",
    "humility_vs_arrogance": "Qian (謙) vs Arrogance",
    "sincerity_vs_guile": "Cheng (誠) vs Guile",
    "concrete_vs_abstract": "Embodied vs Abstract",
}


def build_genre_vs_virtue_svg() -> Path:
    eid = json.loads((SYMP / "sessions/exp1_geometry/exp1_geometry_eidolon.json").read_text())
    zhao = json.loads((SYMP / "sessions/exp1_geometry/exp1_geometry_zhaohun.json").read_text())

    w, h = 920, 470
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Split-half cosine reliability across 12 Genre vs Virtue axes for Eidolon and Zhaohun">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 18px; }",
        "  .sub { font-size: 11px; fill: #4f4f4c; }",
        "  .lbl { font-size: 11.5px; font-weight: 500; }",
        "  .val { font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "  .tick { font-size: 10px; fill: #4f4f4c; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        # Legend
        '<rect x="20" y="14" width="12" height="12" fill="#0a0a0a"/>',
        '<text x="38" y="24" class="sub" style="fill:#0a0a0a;font-weight:700;">Genre / Register axis (6 per shade)</text>',
        '<rect x="255" y="14" width="12" height="12" fill="#c40e44"/>',
        '<text x="273" y="24" class="sub" style="fill:#c40e44;font-weight:700;">Moral / Epistemic axis (6 per shade)</text>',
        '<line x1="520" y1="20" x2="546" y2="20" stroke="#4f4f4c" stroke-width="1.5" stroke-dasharray="4 3"/>',
        '<text x="552" y="24" class="sub">Modulo reliability threshold (0.50)</text>',
    ]

    for col_idx, (d, title, x0) in enumerate([
        (eid, f"Eidolon (Greek ≤610, 975M) — Genre μ={eid['summary']['genre_mean_cos']:.3f} vs Virtue μ={eid['summary']['virtue_mean_cos']:.3f}", 20),
        (zhao, f"Zhaohun (Chinese ≤1279, 1.36B) — Genre μ={zhao['summary']['genre_mean_cos']:.3f} vs Virtue μ={zhao['summary']['virtue_mean_cos']:.3f}", 475),
    ]):
        lines.append(f'<text x="{x0}" y="58" class="title">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="66" x2="{x0 + 425}" y2="66" stroke="#0a0a0a" stroke-width="2"/>')

        bar_x = x0 + 150
        bar_w = 225
        y_start = 84
        row_h = 28

        # Sort genre first descending, then virtue descending
        genres = sorted([k for k in d["axis_names"] if d["axes"][k]["category"] == "genre"], key=lambda k: -d["axes"][k]["best_split_half_cos"])
        virtues = sorted([k for k in d["axis_names"] if d["axes"][k]["category"] == "virtue"], key=lambda k: -d["axes"][k]["best_split_half_cos"])
        ordered = genres + virtues

        # 0.50 threshold line
        tx = bar_x + (0.50 / 0.80) * bar_w
        lines.append(f'<line x1="{tx:.1f}" y1="{y_start - 6}" x2="{tx:.1f}" y2="{y_start + 12 * row_h + 6}" stroke="#4f4f4c" stroke-width="1.2" stroke-dasharray="4 3"/>')

        # Divider between genre and virtue
        div_y = y_start + 6 * row_h + 2
        lines.append(f'<line x1="{x0}" y1="{div_y}" x2="{x0 + 425}" y2="{div_y}" stroke="#d2d2cc" stroke-width="1"/>')

        for i, k in enumerate(ordered):
            info = d["axes"][k]
            val = info["best_split_half_cos"]
            y = y_start + i * row_h + (8 if i >= 6 else 0)
            bw = max(2.0, min(bar_w, (val / 0.80) * bar_w))
            fill = "#0a0a0a" if info["category"] == "genre" else "#c40e44"
            lbl = SHORT_LABELS.get(k, k)
            lines.append(f'<text x="{bar_x - 8}" y="{y + 13}" text-anchor="end" class="lbl">{lbl}</text>')
            lines.append(f'<rect x="{bar_x}" y="{y + 2}" width="{bw:.1f}" height="15" fill="{fill}"/>')
            lines.append(f'<text x="{bar_x + bw + 6:.1f}" y="{y + 13}" class="val" style="fill:{fill}">{val:.3f} (L{info["best_layer"]})</text>')

        # X ticks
        axis_y = y_start + 12 * row_h + 14
        lines.append(f'<line x1="{bar_x}" y1="{axis_y}" x2="{bar_x + bar_w}" y2="{axis_y}" stroke="#0a0a0a" stroke-width="1"/>')
        for tick in (0.0, 0.25, 0.50, 0.75):
            xx = bar_x + (tick / 0.80) * bar_w
            lines.append(f'<text x="{xx:.1f}" y="{axis_y + 14}" text-anchor="middle" class="tick">{tick:.2f}</text>')

    lines.append("</svg>")
    out = OUT / "exp1_genre_vs_virtue.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _heat_color(c: float) -> str:
    # Diverging: negative slate-blue (#2b5c8f), zero white (#f8f8f6), positive deep carmine (#c40e44)
    c = max(-1.0, min(1.0, c))
    if c >= 0:
        t = min(1.0, c)
        r = int(248 + (196 - 248) * t)
        g = int(248 + (14 - 248) * t)
        b = int(246 + (68 - 246) * t)
    else:
        t = min(1.0, -c)
        r = int(248 + (30 - 248) * t)
        g = int(248 + (82 - 248) * t)
        b = int(246 + (136 - 246) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def build_cosine_heatmaps_svg() -> Path:
    eid = json.loads((SYMP / "sessions/exp1_geometry/exp1_geometry_eidolon.json").read_text())
    zhao = json.loads((SYMP / "sessions/exp1_geometry/exp1_geometry_zhaohun.json").read_text())

    w, h = 920, 470
    cell = 22
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="12x12 pairwise cosine similarity heatmaps for Eidolon L12 and Zhaohun L14">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 17px; }",
        "  .lbl { font-size: 9.5px; }",
        "  .celltxt { font-size: 7.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    for d, title, ox in [
        (eid, "Eidolon · Pairwise Cosine Matrix (Layer 12 / 26)", 160),
        (zhao, "Zhaohun · Pairwise Cosine Matrix (Layer 14 / 28)", 620),
    ]:
        oy = 155
        lines.append(f'<text x="{ox - 130}" y="28" class="title">{title}</text>')
        names = d["axis_names"]
        mat = d["cosine_matrix_shared_layer"]
        for i, n in enumerate(names):
            lbl = SHORT_LABELS.get(n, n)
            col = "#0a0a0a" if i < 6 else "#c40e44"
            lines.append(f'<text x="{ox - 6}" y="{oy + i * cell + 14}" text-anchor="end" class="lbl" style="fill:{col}">{lbl}</text>')
            tx = ox + i * cell + 12
            ty = oy - 6
            lines.append(f'<text x="{tx}" y="{ty}" transform="rotate(-55 {tx} {ty})" class="lbl" style="fill:{col}">{lbl}</text>')
            for j in range(12):
                val = mat[i][j]
                fill = _heat_color(val)
                txt_col = "#ffffff" if abs(val) > 0.45 else "#0a0a0a"
                lines.append(f'<rect x="{ox + j * cell}" y="{oy + i * cell}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="0.6"/>')
                if i != j and abs(val) >= 0.25:
                    lines.append(f'<text x="{ox + j * cell + cell/2:.1f}" y="{oy + i * cell + 14}" text-anchor="middle" class="celltxt" style="fill:{txt_col}">{val:+.2f}</text>')
        # Genre/virtue block crosshairs
        mid = 6 * cell
        lines.append(f'<rect x="{ox}" y="{oy}" width="{12*cell}" height="{12*cell}" fill="none" stroke="#0a0a0a" stroke-width="1.6"/>')
        lines.append(f'<line x1="{ox + mid}" y1="{oy}" x2="{ox + mid}" y2="{oy + 12*cell}" stroke="#0a0a0a" stroke-width="1.5"/>')
        lines.append(f'<line x1="{ox}" y1="{oy + mid}" x2="{ox + 12*cell}" y2="{oy + mid}" stroke="#0a0a0a" stroke-width="1.5"/>')

    lines.append('<text x="30" y="452" class="lbl" style="fill:#4f4f4c;">Black labels = Genre/Register (rows/cols 1–6) · Carmine labels = Moral/Epistemic (rows/cols 7–12) · Only off-diagonal |cos| ≥ 0.25 labeled.</text>')
    lines.append("</svg>")
    out = OUT / "exp1_cosine_heatmaps.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def build_thought_ablation_svg() -> Path:
    z_g = json.loads((SYMP / "sessions/exp2_greedy_zhaohun_chan.json").read_text())
    e_g = json.loads((SYMP / "sessions/exp2_greedy_eidolon_socratic.json").read_text())

    w, h = 920, 340
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Thought-only vs Reply-only deterministic steering ablation on Zhaohun and Eidolon">',
        "<style>",
        "  text { font-family: 'Archivo', 'Helvetica Neue', Arial, sans-serif; fill: #0a0a0a; }",
        "  .title { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 700; font-size: 17px; }",
        "  .sub { font-size: 11px; fill: #4f4f4c; }",
        "  .lbl { font-size: 11.5px; font-weight: 600; }",
        "  .val { font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<rect x="20" y="12" width="12" height="12" fill="#4f4f4c"/>',
        '<text x="38" y="22" class="sub" style="fill:#0a0a0a;font-weight:700;">Thought (&lt;思&gt; / &lt;λογισμός&gt;) divergence vs baseline</text>',
        '<rect x="340" y="12" width="12" height="12" fill="#c40e44"/>',
        '<text x="358" y="22" class="sub" style="fill:#c40e44;font-weight:700;">Spoken reply divergence vs baseline (greedy, T=0)</text>',
    ]

    arms = [
        ("thought_only", "Thought-only (hook dropped at close tag)"),
        ("reply_only", "Reply-only (unsteered thought)"),
        ("both", "Both (thought + reply steered)"),
        ("random_thought_only", "Random orthogonal (thought-only)"),
    ]

    for d, title, x0 in [
        (z_g, "Zhaohun · chan_vs_scholastic (L10, strength 2.4, T=0)", 20),
        (e_g, "Eidolon · socratic_vs_treatise (L12, strength 2.4, T=0)", 475),
    ]:
        lines.append(f'<text x="{x0}" y="56" class="title">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="64" x2="{x0 + 425}" y2="64" stroke="#0a0a0a" stroke-width="2"/>')
        y0 = 86
        step_y = 58
        bar_w = 240
        bx = x0 + 135
        for idx, (arm_key, arm_lbl) in enumerate(arms):
            y = y0 + idx * step_y
            st = d["summary"][arm_key]
            td = st["mean_thought_div"]
            rd = st["mean_reply_div"]
            lines.append(f'<text x="{x0}" y="{y}" class="lbl">{arm_lbl}</text>')
            # Thought bar
            tw = max(2.0, td * bar_w)
            lines.append(f'<text x="{bx - 8}" y="{y + 19}" text-anchor="end" class="sub">Thought</text>')
            lines.append(f'<rect x="{bx}" y="{y + 9}" width="{tw:.1f}" height="12" fill="#4f4f4c"/>')
            lines.append(f'<text x="{bx + tw + 6:.1f}" y="{y + 19}" class="val">{td:.3f}</text>')
            # Reply bar
            rw = max(2.0, rd * bar_w)
            lines.append(f'<text x="{bx - 8}" y="{y + 36}" text-anchor="end" class="sub">Reply</text>')
            lines.append(f'<rect x="{bx}" y="{y + 26}" width="{rw:.1f}" height="12" fill="#c40e44"/>')
            lines.append(f'<text x="{bx + rw + 6:.1f}" y="{y + 36}" class="val" style="fill:#c40e44">{rd:.3f}</text>')

    lines.append("</svg>")
    out = OUT / "exp2_thought_ablation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p1 = build_genre_vs_virtue_svg()
    p2 = build_cosine_heatmaps_svg()
    p3 = build_thought_ablation_svg()
    print("Generated charts:", p1, p2, p3)
