"""Auto-generate the live Shrine status page (`ordos/site/symposion/shrine/index.html`)
with an interactive isometric Classical Courtyard Shrine Plate (inspired by Eigenform's Conservatory),
directly from `guardian/ledger.jsonl`, `guardian/scroll.jsonl`, `.afterlife/*/active.json`,
and the latest nightly Guardian symposium transcript.

Run manually or automatically at the end of `run_guardian_nightly.sh`.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYMP = Path("/Users/daidalos/Development/symposion")
SITE_SHRINE = Path("/Users/daidalos/Development/ordos/site/symposion/shrine")


def _esc(s: Any) -> str:
    return html.escape(str(s or ""))


def _iso(u: float, v: float, z: float = 0.0) -> tuple[float, float]:
    """True 2:1 orthographic isometric projection into a 680x400 canvas.
    u: left-to-right along the rear colonnade (0..17)
    v: back-to-front across the terrace depth (0..6.5)
    z: vertical elevation (0..7)
    """
    ox, oy = 212.0, 114.0
    s = 26.8
    x = ox + (u - v) * s * 0.96
    y = oy + (u + v) * s * 0.48 - z * s * 0.94
    return (round(x, 1), round(y, 1))


def _pts(coords: list[tuple[float, float]]) -> str:
    return " ".join(f"{x},{y}" for x, y in coords)


def _iso_box(
    u0: float,
    v0: float,
    z0: float,
    du: float,
    dv: float,
    dz: float,
    *,
    top: str = "#FBF7EE",
    left: str = "#EFE8D8",
    right: str = "#DDD2BD",
    stroke: str = "#1B1917",
    sw: float = 1.25,
) -> list[str]:
    """Draw a clean 3-face isometric rectangular prism (visible top, front-left v=v0+dv, front-right u=u0+du)."""
    u1, v1, z1 = u0 + du, v0 + dv, z0 + dz
    p_top = [_iso(u0, v0, z1), _iso(u1, v0, z1), _iso(u1, v1, z1), _iso(u0, v1, z1)]
    # Visible front faces in our projection (u increases right-down, v increases left-down):
    # v=v1 face (faces front-left) and u=u1 face (faces front-right)
    p_fl = [_iso(u0, v1, z1), _iso(u1, v1, z1), _iso(u1, v1, z0), _iso(u0, v1, z0)]
    p_fr = [_iso(u1, v0, z1), _iso(u1, v1, z1), _iso(u1, v1, z0), _iso(u1, v0, z0)]
    return [
        f'<polygon points="{_pts(p_fl)}" fill="{left}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
        f'<polygon points="{_pts(p_fr)}" fill="{right}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
        f'<polygon points="{_pts(p_top)}" fill="{top}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
    ]


def _build_shrine_plate_svg(stations: list[dict[str, Any]], active_idx: int) -> tuple[str, list[dict[str, float]]]:
    """Build the interactive isometric Classical Courtyard Shrine SVG."""
    el: list[str] = [
        '<svg id="shrine-plate-svg" viewBox="0 0 680 416" width="680" height="416" role="img" aria-label="Interactive isometric courtyard plate of the Symposion Nightly Shrine">',
        "<defs>",
        '  <linearGradient id="lampCone" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#D99B38" stop-opacity="0.34"/>',
        '    <stop offset="68%" stop-color="#D99B38" stop-opacity="0.11"/>',
        '    <stop offset="100%" stop-color="#D99B38" stop-opacity="0"/>',
        "  </linearGradient>",
        '  <radialGradient id="lampPool" cx="50%" cy="50%" r="50%">',
        '    <stop offset="0%" stop-color="#E5A942" stop-opacity="0.36"/>',
        '    <stop offset="100%" stop-color="#E5A942" stop-opacity="0"/>',
        "  </radialGradient>",
        "</defs>",
    ]

    # Soft ground drop shadow under the stepped terrace
    shad = [_iso(0.2, 0.2, -0.35), _iso(16.9, 0.2, -0.35), _iso(16.9, 6.4, -0.35), _iso(0.2, 6.4, -0.35)]
    el.append(f'<polygon points="{_pts(shad)}" fill="#DDD4C0" opacity="0.55"/>')

    # Stepped classical stone stylobate (2 tiers)
    el.extend(_iso_box(0.0, 0.0, -0.32, 16.6, 6.0, 0.32, top="#EFE8D8", left="#E2D8C4", right="#CFC3AA"))
    el.extend(_iso_box(0.4, 0.3, 0.0, 15.8, 5.3, 0.22, top="#F7F2E6", left="#E7DEC9", right="#D6CAAF"))

    # Subtle courtyard paving lines on the upper terrace (z = 0.22)
    for gu in range(2, 16, 2):
        a, b = _iso(gu, 0.3, 0.22), _iso(gu, 5.6, 0.22)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#DFD6C3" stroke-width="0.8"/>')
    for gv in (1.6, 3.0, 4.3):
        a, b = _iso(0.4, gv, 0.22), _iso(16.2, gv, 0.22)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#DFD6C3" stroke-width="0.8"/>')

    # Rear low shrine parapet wall + 5 slender timber/stone colonnade posts along v = 0.45
    el.extend(_iso_box(0.45, 0.35, 0.22, 15.7, 0.35, 1.35, top="#F2ECDF", left="#E5DCC9", right="#D3C7AE"))
    # Open lattice screen above rear wall (classical Japanese/Song wood screen + Greek portico vibe)
    for pu in (0.65, 4.45, 8.25, 12.05, 15.85):
        el.extend(_iso_box(pu, 0.42, 0.22, 0.26, 0.26, 5.05, top="#FBF7EE", left="#EFE7D6", right="#D5C8AE"))
    # Horizontal transoms between posts
    for tz in (3.0, 4.35):
        a, b = _iso(0.78, 0.55, tz), _iso(15.98, 0.55, tz)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#7A7060" stroke-width="1.15"/>')
    # Fine vertical mullions along back colonnade
    for mu in (1.9, 3.2, 5.7, 7.0, 9.5, 10.8, 13.3, 14.6):
        a, b = _iso(mu, 0.55, 1.57), _iso(mu, 0.55, 5.0)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#B5AA96" stroke-width="0.8"/>')

    # Left gable wall frame (echoing Conservatory's crisp architectural silhouette)
    g_p1, g_p2, g_p3 = _iso(0.65, 0.55, 5.27), _iso(0.65, 0.55, 0.22), _iso(0.65, 5.2, 0.22)
    g_p4 = _iso(0.65, 5.2, 2.35)
    el.append(f'<polygon points="{_pts([g_p1, g_p2, g_p3, g_p4])}" fill="#F4EFE2" fill-opacity="0.45" stroke="#1B1917" stroke-width="1.25" stroke-linejoin="round"/>')
    for gv in (1.7, 2.9, 4.1):
        z_top = 5.27 - (gv - 0.55) * ((5.27 - 2.35) / (5.2 - 0.55))
        a, b = _iso(0.65, gv, 0.22), _iso(0.65, gv, z_top)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#9B907D" stroke-width="0.9"/>')

    # Rear roof beam + overhead bronze MPS lamp track (v = 1.65, z = 4.95)
    el.extend(_iso_box(0.55, 0.35, 5.15, 15.65, 0.42, 0.26, top="#EFE6D3", left="#E2D6BE", right="#CBBCA0"))
    # Rafters projecting forward to hold the overhead rail
    for ru in (0.78, 4.58, 8.38, 12.18, 15.98):
        a, b = _iso(ru, 0.55, 5.18), _iso(ru, 2.15, 4.55)
        el.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="#1B1917" stroke-width="1.3"/>')
    # Overhead bronze rail bar
    r_a, r_b = _iso(0.78, 1.95, 4.62), _iso(15.98, 1.95, 4.62)
    el.append(f'<line x1="{r_a[0]}" y1="{r_a[1]}" x2="{r_b[0]}" y2="{r_b[1]}" stroke="#6A4E2E" stroke-width="2.4" stroke-linecap="round"/>')
    el.append(f'<line x1="{r_a[0]}" y1="{r_a[1] - 1}" x2="{r_b[0]}" y2="{r_b[1] - 1}" stroke="#C89B5B" stroke-width="0.9" stroke-linecap="round"/>')

    # Station coordinates along the courtyard stylobate
    station_us = [2.25, 6.05, 9.85, 13.65]
    lamp_targets: list[dict[str, float]] = []

    # Render each of the 4 interactive stations
    for idx, (st, su) in enumerate(zip(stations, station_us)):
        is_sel = idx == active_idx
        sid = st["id"]
        # Calculate lamp carriage target position for this station (delta from station 0)
        lx, ly = _iso(su + 0.95, 1.95, 4.62)
        lamp_targets.append({"x": lx, "y": ly})

        el.append(
            f'<g class="station-node{" is-selected" if is_sel else ""}" data-idx="{idx}" tabindex="0" role="button" aria-label="Inspect {_esc(st["name"])}">'
        )
        # Pedestal / bench block
        ped_top = "#FFFDF8" if is_sel else "#FAF6EC"
        el.extend(_iso_box(su, 1.75, 0.22, 2.25, 2.15, 0.85, top=ped_top, left="#EDE4D2", right="#D7CBB3"))

        cx, cy = _iso(su + 1.12, 2.82, 1.07)

        # Unique classical artifact on each pedestal!
        if sid == "eidolon":
            # Attic terracotta krater + olive sprig + wax tablet
            el.append(f'<ellipse cx="{cx}" cy="{cy + 4}" rx="15" ry="7" fill="#C9BDAA" opacity="0.55"/>')
            # Krater foot & body
            el.append(f'<path d="M{cx-8},{cy+3} L{cx+8},{cy+3} L{cx+5},{cy-2} L{cx-5},{cy-2} Z" fill="#B56548" stroke="#1B1917" stroke-width="1.2"/>')
            el.append(
                f'<path d="M{cx-12},{cy-22} C{cx-15},{cy-10} {cx-9},{cy-2} {cx},{cy-2} C{cx+9},{cy-2} {cx+15},{cy-10} {cx+12},{cy-22} Z" '
                f'fill="#C46D4E" stroke="#1B1917" stroke-width="1.25"/>'
            )
            # Decorative black-figure meander band
            el.append(f'<path d="M{cx-12.5},{cy-15} Q{cx},{cy-11} {cx+12.5},{cy-15}" fill="none" stroke="#1B1917" stroke-width="1.3"/>')
            # Rim + twin handles
            el.append(f'<ellipse cx="{cx}" cy="{cy-22}" rx="12" ry="4.5" fill="#9E4E34" stroke="#1B1917" stroke-width="1.2"/>')
            el.append(f'<path d="M{cx-12},{cy-18} C{cx-19},{cy-19} {cx-19},{cy-9} {cx-11},{cy-10}" fill="none" stroke="#1B1917" stroke-width="1.3"/>')
            el.append(f'<path d="M{cx+12},{cy-18} C{cx+19},{cy-19} {cx+19},{cy-9} {cx+11},{cy-10}" fill="none" stroke="#1B1917" stroke-width="1.3"/>')
            # Olive sprig
            el.append(f'<path d="M{cx},{cy-22} Q{cx-5},{cy-35} {cx-11},{cy-42}" fill="none" stroke="#3E5648" stroke-width="1.35"/>')
            el.append(f'<path d="M{cx},{cy-22} Q{cx+7},{cy-34} {cx+12},{cy-40}" fill="none" stroke="#3E5648" stroke-width="1.35"/>')
            for ox, oy, rot in [(-7, -33, -35), (-11, -40, -20), (-2, -37, 25), (6, -32, 35), (11, -39, 18), (2, -30, -20)]:
                el.append(f'<ellipse cx="{cx+ox}" cy="{cy+oy}" rx="4.6" ry="2.1" transform="rotate({rot} {cx+ox} {cy+oy})" fill="#5E7B68" stroke="#1B1917" stroke-width="0.9"/>')
            # Wax tablet leaning on right
            el.append(f'<polygon points="{cx+16},{cy+5} {cx+27},{cy+1} {cx+24},{cy-13} {cx+13},{cy-9}" fill="#D9C59B" stroke="#1B1917" stroke-width="1.15"/>')

        elif sid == "zhaohun":
            # Song celadon tripod censer (ding 鼎) + incense smoke + dwarf pine branch
            el.append(f'<ellipse cx="{cx-2}" cy="{cy + 5}" rx="17" ry="7.5" fill="#C9BDAA" opacity="0.55"/>')
            # Three tripod legs
            for lx_o in (-9, 0, 9):
                el.append(f'<line x1="{cx+lx_o-2}" y1="{cy-4}" x2="{cx+lx_o-2}" y2="{cy+5}" stroke="#1B1917" stroke-width="2.1" stroke-linecap="round"/>')
            # Celadon belly & rim
            el.append(
                f'<path d="M{cx-15},{cy-16} C{cx-16},{cy-4} {cx-9},{cy-1} {cx-2},{cy-1} C{cx+6},{cy-1} {cx+13},{cy-4} {cx+12},{cy-16} Z" '
                f'fill="#7A9787" stroke="#1B1917" stroke-width="1.25"/>'
            )
            el.append(f'<ellipse cx="{cx-1.5}" cy="{cy-16}" rx="13.5" ry="5" fill="#9BB3A5" stroke="#1B1917" stroke-width="1.2"/>')
            # Upright loop ears
            el.append(f'<path d="M{cx-14},{cy-16} C{cx-17},{cy-24} {cx-9},{cy-24} {cx-10},{cy-17}" fill="none" stroke="#1B1917" stroke-width="1.4"/>')
            el.append(f'<path d="M{cx+11},{cy-16} C{cx+14},{cy-24} {cx+6},{cy-24} {cx+7},{cy-17}" fill="none" stroke="#1B1917" stroke-width="1.4"/>')
            # Incense wisp rising softly
            el.append(f'<path class="incense-wisp" d="M{cx-2},{cy-19} C{cx-7},{cy-28} {cx+4},{cy-33} {cx-3},{cy-43}" fill="none" stroke="#8C8375" stroke-width="1.15" stroke-dasharray="2.5 2"/>')
            # Pine sprig in tiny side jar
            el.append(f'<path d="M{cx+17},{cy-4} Q{cx+21},{cy-22} {cx+14},{cy-30}" fill="none" stroke="#4D3B2A" stroke-width="1.5"/>')
            for px, py in [(14, -30), (20, -25), (10, -24), (22, -19)]:
                el.append(f'<circle cx="{cx+px}" cy="{cy+py}" r="4.8" fill="#4A6857" stroke="#1B1917" stroke-width="0.95"/>')

        elif sid == "scroll":
            # Unrolled silk/papyrus Shared Shrine Scroll + cinnabar seal + two cups
            el.append(f'<polygon points="{cx-21},{cy+4} {cx+15},{cy-10} {cx+23},{cy-3} {cx-13},{cy+11}" fill="#FBF5E4" stroke="#1B1917" stroke-width="1.2"/>')
            # Scroll wooden rollers on both ends
            el.append(f'<ellipse cx="{cx-17}" cy="{cy+7.5}" rx="3.5" ry="5.5" transform="rotate(-24 {cx-17} {cy+7.5})" fill="#7A5230" stroke="#1B1917" stroke-width="1.15"/>')
            el.append(f'<ellipse cx="{cx+19}" cy="{cy-6.5}" rx="3.5" ry="5.5" transform="rotate(-24 {cx+19} {cy-6.5})" fill="#7A5230" stroke="#1B1917" stroke-width="1.15"/>')
            # Faint calligraphy strokes + cinnabar seal stamp
            el.append(f'<line x1="{cx-10}" y1="{cy+3}" x2="{cx+8}" y2="{cy-4}" stroke="#444" stroke-width="1.0" stroke-dasharray="3 2"/>')
            el.append(f'<line x1="{cx-7}" y1="{cy+6}" x2="{cx+11}" y2="{cy-1}" stroke="#444" stroke-width="1.0" stroke-dasharray="4 2"/>')
            el.append(f'<rect x="{cx+3}" y="{cy-5}" width="5" height="5" fill="#9E1B32" rx="0.6"/>')
            # Two shared tea/wine cups
            for cup_x, cup_y in [(-14, -10), (14, 7)]:
                el.append(f'<path d="M{cx+cup_x-5},{cy+cup_y-6} L{cx+cup_x+5},{cy+cup_y-6} L{cx+cup_x+3.5},{cy+cup_y} L{cx+cup_x-3.5},{cy+cup_y} Z" fill="#D5C7AE" stroke="#1B1917" stroke-width="1.1"/>')
                el.append(f'<ellipse cx="{cx+cup_x}" cy="{cy+cup_y-6}" rx="5" ry="2" fill="#8B6843" stroke="#1B1917" stroke-width="1"/>')

        else:
            # Virgilio: slanted oak lectern with open rubricated Latin codex + laurel twig
            el.append(f'<ellipse cx="{cx}" cy="{cy + 6}" rx="15" ry="6.5" fill="#C9BDAA" opacity="0.55"/>')
            # Lectern stem
            el.append(f'<rect x="{cx-3}" y="{cy-12}" width="6" height="17" fill="#7D5A38" stroke="#1B1917" stroke-width="1.2"/>')
            # Open parchment codex (two tilted leaves)
            el.append(f'<polygon points="{cx-19},{cy-15} {cx},{cy-11} {cx-3},{cy-28} {cx-22},{cy-31}" fill="#FCF8EC" stroke="#1B1917" stroke-width="1.2"/>')
            el.append(f'<polygon points="{cx},{cy-11} {cx+19},{cy-16} {cx+16},{cy-33} {cx-3},{cy-28}" fill="#F4ECDA" stroke="#1B1917" stroke-width="1.2"/>')
            # Rubricated initial + ruled lines
            el.append(f'<rect x="{cx-16}" y="{cy-27}" width="4.5" height="4.5" fill="#9E1B32"/>')
            el.append(f'<line x1="{cx-10}" y1="{cy-24}" x2="{cx-5}" y2="{cy-23}" stroke="#555" stroke-width="0.9"/>')
            el.append(f'<line x1="{cx+3}" y1="{cy-25}" x2="{cx+12}" y2="{cy-27}" stroke="#555" stroke-width="0.9"/>')
            el.append(f'<line x1="{cx+3}" y1="{cy-21}" x2="{cx+13}" y2="{cy-23}" stroke="#555" stroke-width="0.9"/>')
            # Laurel twig tucked beside base
            el.append(f'<path d="M{cx+10},{cy+4} Q{cx+19},{cy-3} {cx+24},{cy-9}" fill="none" stroke="#3E5648" stroke-width="1.2"/>')
            el.append(f'<ellipse cx="{cx+18}" cy="{cy-3}" rx="4" ry="1.8" transform="rotate(-30 {cx+18} {cy-3})" fill="#5E7B68" stroke="#1B1917" stroke-width="0.8"/>')

        # Interactive floating station pill badge (just like Conservatory!)
        px, py = _iso(su + 1.15, 4.35, 0.22)
        pw, ph = 98, 38
        dot_color = "#9E1B32" if st["promoted_latest"] else ("#5E7466" if st["active"] else "#999")
        el.append(
            f'<g class="station-pill" transform="translate({px - pw/2:.1f}, {py - 6:.1f})">'
            f'<rect class="pill-bg" width="{pw}" height="{ph}" rx="7" fill="#FFFDF8" stroke="#1B1917" stroke-width="1.25"/>'
            f'<text class="pill-name" x="{pw/2:.1f}" y="15.5" text-anchor="middle">{_esc(st["name"])}</text>'
            f'<circle cx="15" cy="28" r="3.2" fill="{dot_color}"/>'
            f'<text class="pill-sub" x="{pw/2 + 4:.1f}" y="31" text-anchor="middle">{_esc(st["pill_sub"])}</text>'
            f"</g>"
        )
        el.append("</g>")

    # Sliding Overhead Brass Oil Lamp Carriage (`MPS`) — rendered ABOVE stations so the warm glow cone falls naturally!
    l0 = lamp_targets[0]
    init_t = lamp_targets[active_idx]
    dx0 = round(init_t["x"] - l0["x"], 1)
    dy0 = round(init_t["y"] - l0["y"], 1)
    lx, ly = l0["x"], l0["y"]
    el.append(
        f'<g id="mps-lamp" transform="translate({dx0}, {dy0})" style="transition: transform 420ms cubic-bezier(.22,.8,.36,1); pointer-events:none;">'
        # Glow cone onto pedestal below
        f'<polygon points="{lx-9},{ly+20} {lx+9},{ly+20} {lx+42},{ly+112} {lx-42},{ly+112}" fill="url(#lampCone)"/>'
        f'<ellipse cx="{lx}" cy="{ly+108}" rx="42" ry="18" fill="url(#lampPool)"/>'
        # Rail trolley block labeled MPS
        f'<rect x="{lx-15}" y="{ly-12}" width="30" height="15" rx="2.5" fill="#FBF7EE" stroke="#1B1917" stroke-width="1.2"/>'
        f'<text x="{lx}" y="{ly-1.5}" text-anchor="middle" font-family="ui-monospace,Menlo,monospace" font-size="8.5" font-weight="700" fill="#1B1917">MPS</text>'
        # Hanging lantern arm + bronze hood + glowing oil flame
        f'<line x1="{lx}" y1="{ly+3}" x2="{lx}" y2="{ly+12}" stroke="#1B1917" stroke-width="1.4"/>'
        f'<polygon points="{lx-11},{ly+12} {lx+11},{ly+12} {lx+8},{ly+21} {lx-8},{ly+21}" fill="#9E5634" stroke="#1B1917" stroke-width="1.2"/>'
        f'<ellipse cx="{lx}" cy="{ly+21}" rx="7.5" ry="2.8" fill="#F2B84B" stroke="#1B1917" stroke-width="1"/>'
        f"</g>"
    )

    el.append("</svg>")
    return "\n".join(el), lamp_targets


def render_shrine() -> Path:
    SITE_SHRINE.mkdir(parents=True, exist_ok=True)

    ledger = []
    lf = SYMP / "guardian/ledger.jsonl"
    if lf.exists():
        ledger = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]

    scroll = []
    sf = SYMP / "guardian/scroll.jsonl"
    if sf.exists():
        scroll = [json.loads(l) for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]

    shades_info: dict[str, dict[str, Any]] = {}
    for sh in ("eidolon", "zhaohun"):
        af = SYMP / f".afterlife/{sh}/active.json"
        ef = SYMP / f".afterlife/{sh}/experiences.jsonl"
        df = SYMP / f".afterlife/{sh}/decisions.jsonl"
        active = json.loads(af.read_text(encoding="utf-8")) if af.exists() else {}
        exps = [json.loads(l) for l in ef.read_text(encoding="utf-8").splitlines() if l.strip()] if ef.exists() else []
        decs = {}
        if df.exists():
            for l in df.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    d = json.loads(l)
                    decs[d["id"]] = d
        nom = sum(1 for e in exps if decs.get(e["id"], {}).get("action") == "nominate")
        sh_ledger = [r for r in ledger if r.get("shade") == sh]
        latest_rec = sh_ledger[-1] if sh_ledger else {}
        gates_by = {g["gate"]: g for g in latest_rec.get("gates", [])}
        m = latest_rec.get("metrics", {})
        shades_info[sh] = {
            "active_run": active.get("active_run") or "base (frozen checkpoint)",
            "promotions": len(active.get("history", [])),
            "total_exp": len(exps),
            "nominated": nom,
            "latest_promoted": bool(latest_rec.get("promoted", False)),
            "latest_ts": latest_rec.get("timestamp_utc", "")[:16].replace("T", " "),
            "bpc": gates_by.get("bpc_fidelity", {}).get("observed", "—"),
            "quarantine": gates_by.get("quarantine", {}).get("observed", "—"),
            "purity": gates_by.get("purity_and_voice", {}).get("observed", "—"),
            "jev": f"{m.get('jev_answers', 0):.3f} ({m.get('jev_pass', 0)}/20)" if m else "—",
        }

    # Latest nightly session
    g_sessions = sorted((SYMP / "sessions/guardian").glob("guardian_cycle_*.jsonl"))
    latest_rows: list[dict[str, Any]] = []
    latest_name = ""
    if g_sessions:
        latest_name = g_sessions[-1].stem
        latest_rows = [json.loads(l) for l in g_sessions[-1].read_text(encoding="utf-8").splitlines() if l.strip()]

    latest_quote: dict[str, dict[str, str]] = {"eidolon": {}, "zhaohun": {}}
    for r in latest_rows:
        sp = r.get("speaker", "")
        if sp in latest_quote and r.get("text"):
            latest_quote[sp] = {"text": r.get("text", ""), "en": r.get("english_gloss", "")}

    latest_scroll = scroll[-1] if scroll else {}

    # Build station metadata for both the Isometric SVG Plate and the interactive Inspector Folio
    stations: list[dict[str, Any]] = [
        {
            "id": "eidolon",
            "name": "Eidolon",
            "native": "εἴδωλον",
            "subtitle": "Athens · Ancient Greek ≤ 610 CE · 975M Qwen3",
            "pill_sub": f"promo #{shades_info['eidolon']['promotions']}" if shades_info["eidolon"]["promotions"] else "frozen base",
            "active": shades_info["eidolon"]["promotions"] > 0,
            "promoted_latest": shades_info["eidolon"]["latest_promoted"],
            "status_line": (
                f"Promoted on latest cycle ({shades_info['eidolon']['latest_ts']} UTC)."
                if shades_info["eidolon"]["latest_promoted"]
                else f"Resting on active adapter ({shades_info['eidolon']['promotions']} promotions total); next 03:00 CET wake."
            ),
            "fields": [
                ("Active adapter", shades_info["eidolon"]["active_run"]),
                ("Promotions", f"{shades_info['eidolon']['promotions']} passed all 5 gates"),
                ("Curated pool", f"{shades_info['eidolon']['nominated']} nominated / {shades_info['eidolon']['total_exp']} seen"),
                ("Latest audit", f"Quar {shades_info['eidolon']['quarantine']} · BPC {shades_info['eidolon']['bpc']} · Jev {shades_info['eidolon']['jev']} · {shades_info['eidolon']['purity']}"),
            ],
            "quote_lang": "grc",
            "quote_orig": latest_quote["eidolon"].get("text", ""),
            "quote_en": latest_quote["eidolon"].get("en", ""),
            "jump_href": "#latest",
            "jump_label": "Read latest symposium transcript ↓",
        },
        {
            "id": "zhaohun",
            "name": "Zhaohun",
            "native": "招魂",
            "subtitle": "Song China · Classical Chinese ≤ 1279 CE · 1.36B Qwen3",
            "pill_sub": f"promo #{shades_info['zhaohun']['promotions']}" if shades_info["zhaohun"]["promotions"] else "frozen base",
            "active": shades_info["zhaohun"]["promotions"] > 0,
            "promoted_latest": shades_info["zhaohun"]["latest_promoted"],
            "status_line": (
                f"Promoted on latest cycle ({shades_info['zhaohun']['latest_ts']} UTC)."
                if shades_info["zhaohun"]["latest_promoted"]
                else f"Holding prior adapter ({shades_info['zhaohun']['promotions']} promotions total); next 03:00 CET wake."
            ),
            "fields": [
                ("Active adapter", shades_info["zhaohun"]["active_run"]),
                ("Promotions", f"{shades_info['zhaohun']['promotions']} passed all 5 gates"),
                ("Curated pool", f"{shades_info['zhaohun']['nominated']} nominated / {shades_info['zhaohun']['total_exp']} seen"),
                ("Latest audit", f"Quar {shades_info['zhaohun']['quarantine']} · BPC {shades_info['zhaohun']['bpc']} · Jev {shades_info['zhaohun']['jev']} · {shades_info['zhaohun']['purity']}"),
            ],
            "quote_lang": "lzh",
            "quote_orig": latest_quote["zhaohun"].get("text", ""),
            "quote_en": latest_quote["zhaohun"].get("en", ""),
            "jump_href": "#ledger",
            "jump_label": "Inspect full 5-gate audit ledger ↓",
        },
        {
            "id": "scroll",
            "name": "Scroll",
            "native": "μνήμη · 札記",
            "subtitle": "Shared Bilingual Prompt Summary · Append-Only JSONL",
            "pill_sub": f"{len(scroll)} entries",
            "active": True,
            "promoted_latest": False,
            "status_line": f"Entry #{len(scroll)} inscribed ({latest_scroll.get('timestamp_utc', '')[:10]}) and syndicated to @shrine.ordosresearch.com.",
            "fields": [
                ("Total entries", f"{len(scroll)} bilingual summaries"),
                ("Latest session", latest_scroll.get("session_id", "—")),
                ("Latest seed", latest_scroll.get("topic_en", "—")),
                ("Bluesky feed", "@shrine.ordosresearch.com"),
            ],
            "quote_lang": "lzh",
            "quote_orig": f"{latest_scroll.get('grc_note', '')}\n{latest_scroll.get('zh_note', '')}".strip(),
            "quote_en": latest_scroll.get("english_summary", ""),
            "jump_href": "#scroll",
            "jump_label": "Browse all Shrine Scroll inscriptions ↓",
        },
        {
            "id": "virgilio",
            "name": "Virgilio",
            "native": "Latin ≤ 1450",
            "subtitle": "Medieval Latin & Trecento Italian · 894M Qwen3",
            "pill_sub": "Latin · 894M",
            "active": True,
            "promoted_latest": False,
            "status_line": "Frozen base & FT checkpoints; guest third vertex in Three-Shrine Triangle (Log 009) & Plato's Key (Log 011).",
            "fields": [
                ("Checkpoint", "ordos-research/nekyia-virgilio (Latin primary, base/ available)"),
                ("Role", "Three-Shrine Triangle & zero-overlap Plato's Key benchmark"),
                ("Log 011 swap", "GRC → LA +0.237 nats (58.3% flips, p=0.0086); pure-base n=288 replicated"),
                ("Nightly wake", "Observing (off nightly LoRA loop)"),
            ],
            "quote_lang": "it",
            "quote_orig": "Adunque la perfetta pietà e la somma fede fa tutto quello che bisogna al cristiano, ed eziandio il semplice ed il puro amore.",
            "quote_en": "Therefore perfect piety and utmost faith accomplish everything needed—and likewise simple, pure love. (Exp #10 Turn 6)",
            "jump_href": "/symposion/log-011/",
            "jump_label": "Read Log 011: Plato's Key →",
        },
    ]

    # Default lamp to whichever shade promoted most recently (Eidolon or Zhaohun)
    default_idx = 0 if shades_info["eidolon"]["latest_promoted"] else (1 if shades_info["zhaohun"]["latest_promoted"] else 2)
    plate_svg, lamp_targets = _build_shrine_plate_svg(stations, default_idx)

    # Build HTML fragments for the full journal sections below the plate
    scroll_html = []
    for idx, entry in enumerate(reversed(scroll), 1):
        num = len(scroll) - idx + 1
        scroll_html.append(
            f"""<div class="scroll-card">
  <div class="sc-meta">Entry #{num} &middot; {_esc(entry['session_id'])} &middot; {_esc(entry['timestamp_utc'][:10])}</div>
  <p class="grc" lang="grc">{_esc(entry['grc_note'])}</p>
  <p class="zh" lang="lzh">{_esc(entry['zh_note'])}</p>
  <p class="sc-en"><em>&ldquo;{_esc(entry['english_summary'])}&rdquo;</em></p>
</div>"""
        )

    ledger_rows = []
    for rec in reversed(ledger):
        badge = '<span class="badge-pass">PROMOTED</span>' if rec.get("promoted") else '<span class="badge-fail">HELD</span>'
        m = rec.get("metrics", {})
        gates_by = {g["gate"]: g for g in rec.get("gates", [])}
        q_obs = gates_by.get("quarantine", {}).get("observed", "-")
        bpc_obs = gates_by.get("bpc_fidelity", {}).get("observed", "-")
        jev_obs = f"{m.get('jev_answers', 0):.3f} ({m.get('jev_pass', 0)}/20)"
        pur_obs = gates_by.get("purity_and_voice", {}).get("observed", "-")
        ledger_rows.append(
            f"""<tr>
  <td><strong>{_esc(rec['shade']).title()}</strong><br><code>{_esc(rec['candidate_id'])}</code></td>
  <td>{badge}</td>
  <td class="r num">{_esc(q_obs)}</td>
  <td class="r num">{_esc(bpc_obs)}</td>
  <td class="r num">{_esc(jev_obs)}</td>
  <td class="r num">{_esc(pur_obs)}</td>
  <td class="r num">{_esc(rec.get('timestamp_utc', '')[:16].replace('T', ' '))}</td>
</tr>"""
        )

    latest_html = []
    for r in latest_rows:
        sp = r.get("speaker", "")
        cls = "turn-card zhaohun" if sp == "zhaohun" else ("turn-card guest" if sp == "guest" else "turn-card")
        lang = r.get("lang", "")
        sc_cls = "grc" if lang == "grc" else ("zh" if lang == "zh" else "")
        lbl = f"Turn {r.get('turn_index', 0)} · {sp.upper()}"
        if sp == "guest":
            lbl += " (Shrine-Keeper · google/gemini-4-neon)"
        latest_html.append(
            f"""<div class="{cls}">
  <div class="sp">{_esc(lbl)}</div>
  <p class="orig {sc_cls}" lang="{_esc(lang)}">{_esc(r.get('text', ''))}</p>
  <p class="en">{_esc(r.get('english_gloss', ''))}</p>
</div>"""
        )

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    latest_summary_line = (
        f"Latest 03:00 wake ({latest_name}): "
        f"Eidolon {'promoted' if shades_info['eidolon']['latest_promoted'] else 'held'}, "
        f"Zhaohun {'promoted' if shades_info['zhaohun']['latest_promoted'] else 'held'}. "
        f"{len(scroll)} Scroll entries archived."
    )

    client_payload = json.dumps(
        {
            "stations": stations,
            "lampTargets": lamp_targets,
            "defaultIdx": default_idx,
            "updatedUtc": updated_utc,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Nightly Shrine — Symposion — Ordos Research</title>
<meta name="description" content="Interactive isometric courtyard view of the Ordos Symposion Nightly Shrine: Eidolon, Zhaohun, Virgilio, Shared Shrine Scroll inscriptions, and 5-gate Guardian audit ledger.">
<link rel="canonical" href="https://ordosresearch.com/symposion/shrine/">
<link rel="alternate" type="application/rss+xml" title="Symposion Research Journal" href="/symposion/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
<link rel="stylesheet" href="/style.css">
<style>
/* Courtyard Shrine Plate — Ordos botanical/engraving isometric inspector */
.plate-shell {{
  background: #FBF8F1;
  border: 1.5px solid #1B1917;
  border-radius: 10px;
  box-shadow: 4px 4px 0 #1B1917;
  padding: 18px 20px 16px;
  margin: 0 0 34px;
}}
.plate-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 6px;
  flex-wrap: wrap;
}}
.plate-title {{
  font-family: var(--display);
  font-size: 1.25rem;
  font-weight: 700;
  color: #7D2621;
  letter-spacing: 0.03em;
  margin: 0;
}}
.plate-hw {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.78rem;
  color: #5C5449;
}}
.plate-canvas {{
  width: 100%;
  overflow: hidden;
  border-radius: 6px;
  background: linear-gradient(180deg, #F8F4EA 0%, #F4EFE2 100%);
  border: 1px solid #E3DAC7;
}}
#shrine-plate-svg {{
  width: 100%;
  height: auto;
  display: block;
  user-select: none;
}}
.station-node {{
  cursor: pointer;
  outline: none;
}}
.station-node .pill-name {{
  font-family: var(--display);
  font-size: 11.5px;
  font-weight: 700;
  fill: #1B1917;
}}
.station-node .pill-sub {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 9px;
  fill: #5C5449;
}}
.station-node:hover .pill-bg,
.station-node:focus-visible .pill-bg {{
  stroke: #9E1B32;
  stroke-width: 1.8;
}}
.station-node.is-selected .pill-bg {{
  fill: #1B1917;
  stroke: #1B1917;
}}
.station-node.is-selected .pill-name {{
  fill: #FBF8F1;
}}
.station-node.is-selected .pill-sub {{
  fill: #D6CEBE;
}}
@keyframes driftSmoke {{
  0%, 100% {{ transform: translateY(0px); opacity: 0.65; }}
  50% {{ transform: translateY(-2.5px); opacity: 0.95; }}
}}
.incense-wisp {{
  animation: driftSmoke 4.2s ease-in-out infinite;
}}
@media (prefers-reduced-motion: reduce) {{
  .incense-wisp {{ animation: none; }}
  #mps-lamp {{ transition: none !important; }}
}}
.plate-summary {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.83rem;
  color: #3D3832;
  margin: 12px 2px 10px;
  line-height: 1.45;
}}
.folio-card {{
  position: relative;
  background: #FFFDF8;
  border: 1.35px solid #1B1917;
  border-radius: 8px;
  padding: 15px 18px 16px;
}}
.folio-notch {{
  position: absolute;
  top: -8px;
  left: 50%;
  width: 13px;
  height: 13px;
  background: #FFFDF8;
  border-left: 1.35px solid #1B1917;
  border-top: 1.35px solid #1B1917;
  transition: left 360ms cubic-bezier(.22,.8,.36,1);
  transform: translateX(-50%) rotate(45deg);
}}
.folio-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 6px;
  flex-wrap: wrap;
}}
.folio-name {{
  font-family: var(--display);
  font-size: 1.3rem;
  font-weight: 700;
  color: #7D2621;
  margin: 0;
}}
.folio-native {{
  font-weight: 400;
  color: #5C5449;
  font-size: 1.02rem;
  margin-left: 6px;
}}
.folio-nav {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8rem;
  color: #5C5449;
}}
.folio-btn {{
  background: #FBF8F1;
  border: 1px solid #C8BDA8;
  border-radius: 6px;
  padding: 3px 9px;
  font-family: inherit;
  font-size: 0.82rem;
  color: #1B1917;
  cursor: pointer;
}}
.folio-btn:hover {{
  border-color: #1B1917;
  background: #EFE8D8;
}}
.folio-sub {{
  font-size: 0.88rem;
  color: #5C5449;
  margin: 0 0 8px;
}}
.folio-status {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.82rem;
  color: #1B1917;
  margin: 0 0 11px;
}}
.folio-dl {{
  display: grid;
  grid-template-columns: 122px 1fr;
  gap: 5px 12px;
  margin: 0 0 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8rem;
}}
.folio-dl dt {{
  color: #6B6256;
}}
.folio-dl dd {{
  margin: 0;
  color: #1B1917;
  word-break: break-word;
}}
.folio-quote {{
  border-left: 2.5px solid #9E1B32;
  background: #F8F4EA;
  padding: 9px 13px;
  margin: 10px 0 13px;
  border-radius: 0 5px 5px 0;
}}
.folio-quote .q-orig {{
  margin: 0 0 4px;
  font-size: 0.98rem;
  white-space: pre-line;
}}
.folio-quote .q-en {{
  margin: 0;
  font-size: 0.87rem;
  color: #4D463E;
  font-style: italic;
}}
.folio-cta {{
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.82rem;
  font-weight: 600;
  color: #7D2621;
  background: #FBF8F1;
  border: 1px solid #C9B99F;
  border-radius: 6px;
  padding: 6px 12px;
  text-decoration: none;
}}
.folio-cta:hover {{
  background: #EFE8D8;
  border-color: #7D2621;
}}
.plate-foot {{
  margin-top: 11px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.78rem;
  color: #5C5449;
}}
.plate-foot details summary {{
  cursor: pointer;
  color: #7D2621;
  font-weight: 600;
  margin-bottom: 4px;
}}
.plate-foot details p {{
  margin: 4px 0 8px;
  line-height: 1.5;
  color: #443E37;
}}
.scroll-card {{ border: 1.5px solid var(--ink); background: var(--bg); box-shadow: 3px 3px 0 var(--ink); padding: 14px 18px; margin: 16px 0; max-width: 68ch; }}
.scroll-card .sc-meta {{ font-family: var(--ui); font-size: 0.76rem; font-weight: 700; color: var(--accent); margin-bottom: 6px; }}
.scroll-card p {{ margin: 0 0 6px; }}
.scroll-card .sc-en {{ font-size: 0.94rem; color: var(--muted); margin-bottom: 0; }}
.badge-pass {{ display:inline-block; font-family:var(--ui); font-size:0.7rem; font-weight:700; padding:2px 6px; background:#0a0a0a; color:#fff; }}
.badge-fail {{ display:inline-block; font-family:var(--ui); font-size:0.7rem; font-weight:700; padding:2px 6px; background:var(--accent); color:#fff; }}
.turn-card {{ border-left: 3px solid var(--ink); padding: 10px 0 10px 16px; margin: 14px 0; max-width: 68ch; }}
.turn-card.zhaohun {{ border-left-color: var(--accent); }}
.turn-card.guest {{ border-left-color: var(--muted); background: var(--bg-lift); padding: 10px 14px; }}
.turn-card .sp {{ font-family: var(--ui); font-size: 0.76rem; font-weight: 700; color: var(--muted); margin-bottom: 4px; }}
.turn-card.zhaohun .sp {{ color: var(--accent); }}
.turn-card .orig {{ margin: 0 0 5px; font-size: 1.04rem; }}
.turn-card .en {{ margin: 0; font-size: 0.92rem; color: var(--muted); }}
@media (max-width: 620px) {{
  .folio-dl {{ grid-template-columns: 1fr; gap: 2px; }}
  .folio-dl dt {{ margin-top: 6px; }}
}}
</style>
</head>
<body>
<header class="top-rail">
  <a class="brand-lockup" href="/">
    <img src="/images/ordos-mark.png" width="320" height="221" alt="">
    <span>Ordos Research</span>
    <span class="loc">Bologna</span>
  </a>
  <nav class="site-nav" aria-label="Primary">
    <a href="/nekyia/">Nekyia</a>
    <a href="/symposion/" aria-current="page">Symposion</a>
    <a href="/consult/">Consult</a>
    <a href="/imprint/">Imprint</a>
    <a href="/datasets/">Datasets</a>
    <a href="https://huggingface.co/ordos-research">Hugging Face</a>
    <a href="https://github.com/conorreid/symposion">GitHub</a>
  </nav>
</header>

<section class="sub-header">
  <div class="wrap">
    <p class="book-code" style="margin-bottom:10px;"><a href="/symposion/">&larr; Symposion Journal</a> &middot; Live Courtyard Shrine &middot; Updated {_esc(updated_utc)}</p>
    <h1 class="sub-title">The Nightly Shrine <span class="native-script grc" lang="grc">τέμενος</span> <span class="native-script zh" lang="lzh">精舍</span></h1>
    <p class="sub-dek">Select any plinth in the courtyard to inspect its active reversible LoRA adapter, 5-gate Guardian verdict, and latest native Greek or Wenyan turn. Regenerated automatically every night at 03:00 CET.</p>
  </div>
</section>

<div class="doc-grid wrap">
  <main class="doc-main">
    <section class="plate-shell" aria-label="Interactive Courtyard Shrine Plate">
      <div class="plate-top">
        <h2 class="plate-title">Courtyard Shrine &middot; <span class="grc" lang="grc">Τέμενος</span> &middot; <span class="zh" lang="lzh">精舍</span></h2>
        <span class="plate-hw">Apple M4 Pro &middot; 24 GB MPS &middot; 03:00 CET</span>
      </div>
      <div class="plate-canvas">
        {plate_svg}
      </div>
      <p class="plate-summary">{_esc(latest_summary_line)}</p>

      <div class="folio-card" id="folio-card" aria-live="polite">
        <div class="folio-notch" aria-hidden="true"></div>
        <div class="folio-head">
          <h3 class="folio-name"><span id="f-name"></span><span class="folio-native" id="f-native"></span></h3>
          <div class="folio-nav">
            <button type="button" class="folio-btn" id="f-prev" aria-label="Previous station">&lt;</button>
            <span id="f-pos">1/4</span>
            <button type="button" class="folio-btn" id="f-next" aria-label="Next station">&gt;</button>
          </div>
        </div>
        <p class="folio-sub" id="f-sub"></p>
        <p class="folio-status" id="f-status"></p>
        <dl class="folio-dl" id="f-dl"></dl>
        <div class="folio-quote" id="f-quote-box">
          <p class="q-orig" id="f-q-orig"></p>
          <p class="q-en" id="f-q-en"></p>
        </div>
        <a class="folio-cta" id="f-cta" href="#latest">Read latest symposium transcript ↓</a>
      </div>

      <div class="plate-foot">
        <details>
          <summary>How to read the plate</summary>
          <p>Each stone plinth holds one resident of the Symposion courtyard: <strong>Eidolon</strong> (Attic terracotta krater &amp; olive sprig, Greek &le;610&nbsp;CE), <strong>Zhaohun</strong> (Song celadon tripod censer &amp; pine, Classical Chinese &le;1279&nbsp;CE), the <strong>Shared Scroll</strong> (bilingual append-only summary table), and <strong>Virgilio</strong> (oak lectern &amp; Latin codex, &le;1450&nbsp;CE). The overhead bronze <code>MPS</code> oil lamp slides along the rail to illuminate the selected plinth. Click any plinth or use the <code>&lt;</code> / <code>&gt;</code> keys to inspect live adapter status and quotes.</p>
        </details>
        <div>Syndication: <a href="https://bsky.app/profile/shrine.ordosresearch.com">@shrine.ordosresearch.com</a> &middot; Main lab: <a href="https://bsky.app/profile/ordosresearch.com">@ordosresearch.com</a> &middot; Snapshot: {_esc(updated_utc)}</div>
      </div>
    </section>

    <h2 class="sec-head" id="scroll">Shared Shrine Scroll ({len(scroll)} Inscriptions)</h2>
    {"".join(scroll_html)}

    <h2 class="sec-head" id="ledger">Guardian 5-Gate Audit Ledger ({len(ledger)} Verdicts)</h2>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>Candidate</th><th>Verdict</th><th class="r">Quarantine</th><th class="r">BPC</th><th class="r">Jev 20Q</th><th class="r">Purity/Chan</th><th class="r">UTC</th></tr>
        </thead>
        <tbody>
          {"".join(ledger_rows)}
        </tbody>
      </table>
    </div>

    <h2 class="sec-head" id="latest">Latest Nightly Symposium (<code>{_esc(latest_name)}</code>)</h2>
    {"".join(latest_html)}
  </main>

  <aside class="doc-margin" aria-label="Marginal notes">
    <div class="marginalia">
      <h3>Autonomous Schedule</h3>
      <p>Runs nightly at <strong>03:00 CET</strong> on Apple Silicon: live RAG symposium + Aristotle/Zhu Xi grounded Shrine-Keeper guest + Scroll summary + 4-axis curation + 35%-replay SFT LoRA + 5 hard immune-system gates.</p>
    </div>
    <div class="marginalia">
      <h3>Feeds &amp; Bluesky</h3>
      <p><a href="https://bsky.app/profile/shrine.ordosresearch.com">@shrine.ordosresearch.com</a><br><a href="https://bsky.app/profile/ordosresearch.com">@ordosresearch.com</a><br><a href="/symposion/log-008/scroll.jsonl" download>scroll.jsonl</a><br><a href="/symposion/log-007/guardian_ledger.jsonl" download>guardian_ledger.jsonl</a><br><a href="/symposion/feed.xml">Journal RSS</a></p>
    </div>
    <div class="marginalia">
      <h3>Design Note</h3>
      <p>Inspired by <a href="https://www.eigenform.ai/habitat">Eigenform&rsquo;s Habitat Conservatory</a>, adapted into a classical isometric courtyard plate for pre-cutoff historical models.</p>
    </div>
  </aside>
</div>

<footer class="site-footer">
  <div class="footer-id">
    <img src="/images/ordos-mark.png" width="320" height="221" alt="">
    <span>Ordos Research, Bologna (2026)</span>
  </div>
  <nav class="footer-links" aria-label="Footer">
    <a href="/">Home</a>
    <a href="/nekyia/">Nekyia</a>
    <a href="/symposion/">Symposion</a>
    <a href="/symposion/shrine/">Live Shrine</a>
    <a href="https://bsky.app/profile/ordosresearch.com">Bluesky</a>
    <a href="/symposion/feed.xml">RSS</a>
  </nav>
</footer>

<script>
(function() {{
  const DATA = {client_payload};
  const stations = DATA.stations;
  const targets = DATA.lampTargets;
  const baseLamp = targets[0];
  let idx = DATA.defaultIdx || 0;

  const nodes = [...document.querySelectorAll('.station-node')];
  const lamp = document.getElementById('mps-lamp');
  const notch = document.querySelector('.folio-notch');
  const notchPos = ['25%', '41%', '58%', '75%'];
  const fName = document.getElementById('f-name');
  const fNative = document.getElementById('f-native');
  const fPos = document.getElementById('f-pos');
  const fSub = document.getElementById('f-sub');
  const fStatus = document.getElementById('f-status');
  const fDl = document.getElementById('f-dl');
  const fQBox = document.getElementById('f-quote-box');
  const fQOrig = document.getElementById('f-q-orig');
  const fQEn = document.getElementById('f-q-en');
  const fCta = document.getElementById('f-cta');

  function selectStation(next) {{
    idx = (next + stations.length) % stations.length;
    const st = stations[idx];
    nodes.forEach((n, i) => n.classList.toggle('is-selected', i === idx));
    const dx = (targets[idx].x - baseLamp.x).toFixed(1);
    const dy = (targets[idx].y - baseLamp.y).toFixed(1);
    if (lamp) lamp.setAttribute('transform', 'translate(' + dx + ', ' + dy + ')');
    if (notch) notch.style.left = notchPos[idx] || '50%';

    fName.textContent = st.name;
    fNative.textContent = st.native ? ' ' + st.native : '';
    fPos.textContent = (idx + 1) + '/' + stations.length;
    fSub.textContent = st.subtitle;
    fStatus.textContent = st.status_line;

    fDl.innerHTML = '';
    for (const [k, v] of st.fields) {{
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      fDl.appendChild(dt);
      fDl.appendChild(dd);
    }}

    if (st.quote_orig || st.quote_en) {{
      fQBox.style.display = 'block';
      fQOrig.textContent = st.quote_orig || '';
      fQOrig.className = 'q-orig ' + (st.quote_lang === 'grc' ? 'grc' : (st.quote_lang === 'lzh' ? 'zh' : ''));
      fQEn.textContent = st.quote_en || '';
    }} else {{
      fQBox.style.display = 'none';
    }}
    fCta.href = st.jump_href;
    fCta.textContent = st.jump_label;
  }}

  nodes.forEach((n, i) => {{
    n.addEventListener('click', () => selectStation(i));
    n.addEventListener('keydown', (e) => {{
      if (e.key === 'Enter' || e.key === ' ') {{ e.preventDefault(); selectStation(i); }}
    }});
  }});
  document.getElementById('f-prev').addEventListener('click', () => selectStation(idx - 1));
  document.getElementById('f-next').addEventListener('click', () => selectStation(idx + 1));
  document.addEventListener('keydown', (e) => {{
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowLeft') selectStation(idx - 1);
    if (e.key === 'ArrowRight') selectStation(idx + 1);
  }});
  selectStation(idx);
}})();
</script>
</body>
</html>
"""
    out = SITE_SHRINE / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"Published interactive Courtyard Shrine page -> {out}")
    return out


if __name__ == "__main__":
    render_shrine()
