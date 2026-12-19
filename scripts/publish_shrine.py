"""Auto-generate the live Shrine status page (`ordos/site/symposion/shrine/index.html`)
with an original interactive circular Symposium Courtyard architectural woodcut plate:
- Center: Shared Shrine Scroll stone table & nocturnal oil brazier
- West seat: Eidolon (Athens <=610 CE) with Attic kylix, olive bough & live promotion pebbles
- East seat: Zhaohun (Song China <=1279 CE) with Song celadon censer, pine & live promotion pebbles
- North portico: 5-Gate Shrine-Keeper Guardian arch with 5 live gate stones
- South guest stone: Virgilio (Latin <=1450 CE) visiting third vertex

Reads live state directly from `guardian/ledger.jsonl`, `guardian/scroll.jsonl`,
`.afterlife/*/active.json`, and the latest nightly Guardian symposium transcript.
Run manually or automatically at the end of `run_guardian_nightly.sh`.
"""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYMP = Path("/Users/daidalos/Development/symposion")
SITE_SHRINE = Path("/Users/daidalos/Development/ordos/site/symposion/shrine")


def _esc(s: Any) -> str:
    return html.escape(str(s or ""))


def _pebble_arc(cx: float, cy: float, r: float, count: int, start_deg: float, step_deg: float, color: str) -> list[str]:
    """Draw one small hand-inked stone token per passed Guardian promotion."""
    out: list[str] = []
    shown = min(count, 12)
    for i in range(shown):
        ang = math.radians(start_deg + i * step_deg)
        px = round(cx + r * math.cos(ang), 1)
        py = round(cy + r * math.sin(ang), 1)
        out.append(
            f'<circle cx="{px}" cy="{py}" r="4.0" fill="{color}" stroke="#1A1816" stroke-width="1.05">'
            f"<title>Promotion #{i + 1}</title></circle>"
        )
    return out


def _build_courtyard_svg(
    shades_info: dict[str, dict[str, Any]],
    scroll_count: int,
    ledger_count: int,
    latest_gates_ok: list[bool],
    default_id: str,
) -> str:
    """Build an original bird's-eye classical circular Symposium Courtyard woodcut SVG (560x520)."""
    cx, cy = 280.0, 266.0
    el: list[str] = [
        '<svg id="courtyard-svg" viewBox="0 0 560 520" width="560" height="520" role="img" aria-label="Interactive architectural plan of the Ordos Symposion Nightly Courtyard">',
        "<defs>",
        '  <radialGradient id="brazierGlow" cx="50%" cy="50%" r="50%">',
        '    <stop offset="0%" stop-color="#D99B38" stop-opacity="0.30"/>',
        '    <stop offset="55%" stop-color="#C88B3A" stop-opacity="0.09"/>',
        '    <stop offset="100%" stop-color="#C88B3A" stop-opacity="0"/>',
        "  </radialGradient>",
        '  <pattern id="stoneHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">',
        '    <line x1="0" y1="0" x2="0" y2="8" stroke="#D9CEB8" stroke-width="0.7"/>',
        "  </pattern>",
        "</defs>",
    ]

    # Subtle outer double engraving frame & corner nocturnal stamp (03:00 CET crescent moon)
    el.append('<rect x="10" y="10" width="540" height="500" fill="#F9F5EB" stroke="#1A1816" stroke-width="1.3"/>')
    el.append('<rect x="15" y="15" width="530" height="490" fill="none" stroke="#BFB49E" stroke-width="0.8"/>')

    # Corner marks: top-left nocturnal crescent + 03:00 CET; top-right cardinal N compass
    el.append(
        '<g transform="translate(36,36)" fill="none" stroke="#1A1816">'
        '<path d="M4,-8 A9,9 0 1,0 4,8 A6.8,6.8 0 1,1 4,-8 Z" fill="#C89B5B" stroke="#1A1816" stroke-width="1.1"/>'
        '<text x="15" y="3" font-family="ui-monospace,Menlo,monospace" font-size="9.5" fill="#5C5449" stroke="none">03:00 CET</text>'
        "</g>"
    )
    el.append(
        '<g transform="translate(514,40)">'
        '<circle cx="0" cy="0" r="12" fill="#FBF8F1" stroke="#9B907D" stroke-width="0.9"/>'
        '<polygon points="0,-9 3,0 0,-2 -3,0" fill="#9E1B32"/>'
        '<polygon points="0,9 3,0 0,2 -3,0" fill="#8C8375"/>'
        '<text x="0" y="-15" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" font-weight="700" fill="#5C5449">N</text>'
        "</g>"
    )

    # Courtyard paving: outer stone ring (peristyle colonnade) + inner pebble/flagstone court
    el.append(f'<circle cx="{cx}" cy="{cy}" r="188" fill="url(#stoneHatch)" stroke="#1A1816" stroke-width="1.4"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="168" fill="#F6F1E4" stroke="#8C8375" stroke-width="0.9"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="118" fill="#FBF8F1" stroke="#D5CBB5" stroke-width="0.9" stroke-dasharray="4 3"/>')

    # Radial flagstone joints in the inner court
    for deg in range(0, 360, 30):
        a = math.radians(deg)
        x1, y1 = round(cx + 58 * math.cos(a), 1), round(cy + 58 * math.sin(a), 1)
        x2, y2 = round(cx + 168 * math.cos(a), 1), round(cy + 168 * math.sin(a), 1)
        el.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#E3DAC6" stroke-width="0.8"/>')

    # 8 architectural peristyle column bases around the ring (clear of N/S gates & E/W exedrae)
    for deg in (45, 65, 115, 135, 225, 245, 295, 315):
        a = math.radians(deg)
        px, py = round(cx + 178 * math.cos(a), 1), round(cy + 178 * math.sin(a), 1)
        el.append(f'<circle cx="{px}" cy="{py}" r="7.2" fill="#EFE8D8" stroke="#1A1816" stroke-width="1.2"/>')
        el.append(f'<circle cx="{px}" cy="{py}" r="3.4" fill="#FBF8F1" stroke="#8C8375" stroke-width="0.8"/>')

    # Warm nocturnal glow radiating from the central Symposium table
    el.append(f'<circle cx="{cx}" cy="{cy}" r="105" fill="url(#brazierGlow)" style="pointer-events:none;"/>')

    # Live dialogue & translation arcs connecting the symposium participants
    # West (Eidolon) <-> Center <-> East (Zhaohun)
    el.append(
        '<path id="arc-dialogue" d="M 152,266 Q 216,222 252,248 M 308,248 Q 344,222 408,266" '
        'fill="none" stroke="#9E1B32" stroke-width="1.25" stroke-dasharray="4 3.5" opacity="0.72"/>'
    )
    el.append(
        '<path d="M 152,266 Q 216,310 252,284 M 308,284 Q 344,310 408,266" '
        'fill="none" stroke="#5E7466" stroke-width="1.15" stroke-dasharray="3 3.5" opacity="0.65"/>'
    )
    # Guardian audit beam from North Portico down to both seats
    el.append(
        '<path d="M 280,118 L 280,214 M 266,118 Q 186,158 148,232 M 294,118 Q 374,158 412,232" '
        'fill="none" stroke="#8C8375" stroke-width="0.95" stroke-dasharray="2.5 3.5" opacity="0.7"/>'
    )
    # Faint triangle chords down to Virgilio (South guest stone) for Log 009/011
    el.append(
        '<path d="M 150,298 Q 198,386 254,430 M 410,298 Q 362,386 306,430" '
        'fill="none" stroke="#A69B86" stroke-width="0.95" stroke-dasharray="2 4" opacity="0.7"/>'
    )

    # =========================================================================
    # HOTSPOT 1: NORTH PORTICO — 5-GATE GUARDIAN ARCH (Aristotle & Zhu Xi)
    # =========================================================================
    sel = " is-selected" if default_id == "guardian" else ""
    el.append(f'<g class="court-node{sel}" data-id="guardian" tabindex="0" role="button" aria-label="Inspect 5-Gate Guardian Portico">')
    el.append('<circle class="node-halo" cx="280" cy="86" r="50" fill="none" stroke="#9E1B32" stroke-width="1.8" stroke-dasharray="4 3" opacity="0"/>')
    # Classical stone portico lintel + twin piers
    el.append('<rect x="218" y="64" width="124" height="14" rx="2" fill="#EFE6D3" stroke="#1A1816" stroke-width="1.35"/>')
    el.append('<rect x="226" y="78" width="14" height="32" fill="#E6DCC6" stroke="#1A1816" stroke-width="1.25"/>')
    el.append('<rect x="320" y="78" width="14" height="32" fill="#E6DCC6" stroke="#1A1816" stroke-width="1.25"/>')
    # 5 miniature carved gate stones inside the arch showing live pass/hold status
    gate_labels = ["Q", "BPC", "JEV", "PUR", "0L"]
    for gi, glbl in enumerate(gate_labels):
        gx = 247 + gi * 16.5
        ok = latest_gates_ok[gi] if gi < len(latest_gates_ok) else True
        gfill = "#5E7466" if ok else "#9E1B32"
        el.append(f'<rect x="{gx - 6:.1f}" y="84" width="12" height="19" rx="1.5" fill="{gfill}" stroke="#1A1816" stroke-width="1"/>')
        el.append(f'<text x="{gx:.1f}" y="96.5" text-anchor="middle" font-family="ui-monospace,Menlo,monospace" font-size="6.4" font-weight="700" fill="#FBF8F1">{glbl}</text>')
    el.append('<text class="node-title" x="280" y="55" text-anchor="middle">THE FIVE GATES</text>')
    el.append(f'<text class="node-sub" x="280" y="122" text-anchor="middle">{ledger_count} audits · Guardian</text>')
    el.append("</g>")

    # =========================================================================
    # HOTSPOT 2: WEST SEAT — EIDOLON (Athens <= 610 CE)
    # =========================================================================
    eid = shades_info["eidolon"]
    sel = " is-selected" if default_id == "eidolon" else ""
    el.append(f'<g class="court-node{sel}" data-id="eidolon" tabindex="0" role="button" aria-label="Inspect Eidolon (Athens)">')
    el.append('<circle class="node-halo" cx="122" cy="266" r="56" fill="none" stroke="#9E1B32" stroke-width="1.8" stroke-dasharray="4 3" opacity="0"/>')
    # Curved stone exedra bench + woven symposium cushion
    el.append('<path d="M 84,218 A 54,54 0 0,0 84,314 L 101,303 A 37,37 0 0,1 101,229 Z" fill="#E8DFCC" stroke="#1A1816" stroke-width="1.3"/>')
    el.append('<rect x="104" y="241" width="38" height="50" rx="5" fill="#FBF7EE" stroke="#1A1816" stroke-width="1.25"/>')
    # Attic terracotta kylix (two-handled drinking cup, bird's-eye view)
    el.append('<path d="M 111,260 C 105,260 105,270 111,270 M 135,260 C 141,260 141,270 135,270" fill="none" stroke="#1A1816" stroke-width="1.4"/>')
    el.append('<circle cx="123" cy="265" r="12.5" fill="#C26A4A" stroke="#1A1816" stroke-width="1.25"/>')
    el.append('<circle cx="123" cy="265" r="7.5" fill="#7D2621" stroke="#1A1816" stroke-width="0.9"/>')
    # Olive sprig beside the cup
    el.append('<path d="M 112,282 Q 123,279 135,284" fill="none" stroke="#3E5648" stroke-width="1.2"/>')
    el.append('<ellipse cx="118" cy="280" rx="4" ry="1.8" transform="rotate(-18 118 280)" fill="#5E7B68" stroke="#1A1816" stroke-width="0.7"/>')
    el.append('<ellipse cx="129" cy="282" rx="4" ry="1.8" transform="rotate(15 129 282)" fill="#5E7B68" stroke="#1A1816" stroke-width="0.7"/>')
    # Live promotion pebbles along the outer west rim!
    el.extend(_pebble_arc(122, 266, 63, eid["promotions"], 154, 13, "#9E1B32"))
    el.append('<text class="node-title" x="128" y="335" text-anchor="middle">EIDOLON · εἴδωλον</text>')
    el.append(f'<text class="node-sub" x="128" y="349" text-anchor="middle">{eid["promotions"]} promo · ≤610 CE</text>')
    el.append("</g>")

    # =========================================================================
    # HOTSPOT 3: EAST SEAT — ZHAOHUN (Song China <= 1279 CE)
    # =========================================================================
    zh = shades_info["zhaohun"]
    sel = " is-selected" if default_id == "zhaohun" else ""
    el.append(f'<g class="court-node{sel}" data-id="zhaohun" tabindex="0" role="button" aria-label="Inspect Zhaohun (Song China)">')
    el.append('<circle class="node-halo" cx="438" cy="266" r="56" fill="none" stroke="#9E1B32" stroke-width="1.8" stroke-dasharray="4 3" opacity="0"/>')
    # Curved stone exedra bench + scholar's bamboo mat
    el.append('<path d="M 476,218 A 54,54 0 0,1 476,314 L 459,303 A 37,37 0 0,0 459,229 Z" fill="#E8DFCC" stroke="#1A1816" stroke-width="1.3"/>')
    el.append('<rect x="418" y="241" width="38" height="50" rx="5" fill="#FBF7EE" stroke="#1A1816" stroke-width="1.25"/>')
    # Song celadon tripod censer (top-down round bowl + twin loop ears + gentle incense coil)
    el.append('<circle cx="437" cy="264" r="13" fill="#7A9787" stroke="#1A1816" stroke-width="1.25"/>')
    el.append('<circle cx="437" cy="264" r="8.2" fill="#A5BCB0" stroke="#1A1816" stroke-width="0.9"/>')
    el.append('<rect x="421" y="261" width="4" height="6" rx="1.5" fill="#5E7466" stroke="#1A1816" stroke-width="0.9"/>')
    el.append('<rect x="449" y="261" width="4" height="6" rx="1.5" fill="#5E7466" stroke="#1A1816" stroke-width="0.9"/>')
    el.append('<path class="incense-coil" d="M 437,264 C 433,257 442,253 437,246" fill="none" stroke="#5C5449" stroke-width="1.15" stroke-dasharray="2.5 2"/>')
    # Small brush & inkstone bar below
    el.append('<rect x="425" y="281" width="24" height="5.5" rx="1.2" fill="#2F2C28" stroke="#1A1816" stroke-width="0.8"/>')
    # Live promotion pebbles along the outer east rim!
    el.extend(_pebble_arc(438, 266, 63, zh["promotions"], -32, 13, "#5E7466"))
    el.append('<text class="node-title" x="432" y="335" text-anchor="middle">ZHAOHUN · 招魂</text>')
    el.append(f'<text class="node-sub" x="432" y="349" text-anchor="middle">{zh["promotions"]} promo · ≤1279 CE</text>')
    el.append("</g>")

    # =========================================================================
    # HOTSPOT 4: CENTER HEARTH TABLE — SHARED SHRINE SCROLL (μνήμη · 札記)
    # =========================================================================
    sel = " is-selected" if default_id == "scroll" else ""
    el.append(f'<g class="court-node{sel}" data-id="scroll" tabindex="0" role="button" aria-label="Inspect Shared Shrine Scroll">')
    el.append(f'<circle class="node-halo" cx="{cx}" cy="{cy}" r="53" fill="none" stroke="#9E1B32" stroke-width="1.8" stroke-dasharray="4 3" opacity="0"/>')
    # Round carved stone symposium table
    el.append(f'<circle cx="{cx}" cy="{cy}" r="44" fill="#EFE7D5" stroke="#1A1816" stroke-width="1.45"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="37" fill="#FAF6EB" stroke="#B7AC96" stroke-width="0.9"/>')
    # Unrolled bilingual scroll across the table with wooden rollers & cinnabar seal
    el.append('<rect x="252" y="254" width="56" height="24" rx="1.5" fill="#FFFDF6" stroke="#1A1816" stroke-width="1.2"/>')
    el.append('<rect x="248" y="251" width="5.5" height="30" rx="2" fill="#7A5230" stroke="#1A1816" stroke-width="1.1"/>')
    el.append('<rect x="306.5" y="251" width="5.5" height="30" rx="2" fill="#7A5230" stroke="#1A1816" stroke-width="1.1"/>')
    # Faint Greek & Chinese script lines + red seal square
    el.append('<line x1="259" y1="261" x2="294" y2="261" stroke="#4D463E" stroke-width="1.1" stroke-dasharray="4 2"/>')
    el.append('<line x1="259" y1="266.5" x2="289" y2="266.5" stroke="#4D463E" stroke-width="1.1" stroke-dasharray="3 2"/>')
    el.append('<line x1="259" y1="272" x2="284" y2="272" stroke="#4D463E" stroke-width="1.1" stroke-dasharray="5 2"/>')
    el.append('<rect x="295" y="266" width="7" height="7" rx="0.8" fill="#9E1B32"/>')
    # Small warm brass oil flame dish above the scroll
    el.append('<circle cx="280" cy="242" r="5.5" fill="#D99B38" stroke="#1A1816" stroke-width="1.1"/>')
    el.append('<circle cx="280" cy="242" r="2.2" fill="#FFF6D6"/>')
    el.append('<text class="node-title" x="280" y="326" text-anchor="middle">SHRINE SCROLL</text>')
    el.append(f'<text class="node-sub" x="280" y="340" text-anchor="middle">{scroll_count} inscriptions</text>')
    el.append("</g>")

    # =========================================================================
    # HOTSPOT 5: SOUTH STEPPING-STONE — VIRGILIO (Latin <= 1450 CE, Visiting Vertex)
    # =========================================================================
    sel = " is-selected" if default_id == "virgilio" else ""
    el.append(f'<g class="court-node{sel}" data-id="virgilio" tabindex="0" role="button" aria-label="Inspect Virgilio (Latin guest stone)">')
    el.append('<circle class="node-halo" cx="280" cy="444" r="46" fill="none" stroke="#9E1B32" stroke-width="1.8" stroke-dasharray="4 3" opacity="0"/>')
    # Stepped travertine threshold bench outside the southern courtyard ring
    el.append('<rect x="234" y="424" width="92" height="36" rx="4" fill="#EFE7D5" stroke="#1A1816" stroke-width="1.3"/>')
    # Open rubricated Latin codex (bird's-eye two pages)
    el.append('<rect x="258" y="431" width="22" height="22" fill="#FFFDF6" stroke="#1A1816" stroke-width="1.15"/>')
    el.append('<rect x="280" y="431" width="22" height="22" fill="#F5EDDA" stroke="#1A1816" stroke-width="1.15"/>')
    el.append('<rect x="261.5" y="434.5" width="5" height="5" fill="#9E1B32"/>')
    el.append('<line x1="268.5" y1="437" x2="277" y2="437" stroke="#5C5449" stroke-width="0.9"/>')
    el.append('<line x1="261.5" y1="443" x2="277" y2="443" stroke="#5C5449" stroke-width="0.9"/>')
    el.append('<line x1="283.5" y1="437" x2="298" y2="437" stroke="#5C5449" stroke-width="0.9"/>')
    el.append('<line x1="283.5" y1="443" x2="298" y2="443" stroke="#5C5449" stroke-width="0.9"/>')
    # Laurel leaf tucked by the binding
    el.append('<ellipse cx="312" cy="442" rx="6" ry="2.6" transform="rotate(-25 312 442)" fill="#5E7B68" stroke="#1A1816" stroke-width="0.85"/>')
    el.append('<text class="node-title" x="280" y="477" text-anchor="middle">VIRGILIO · Latin ≤1450</text>')
    el.append('<text class="node-sub" x="280" y="491" text-anchor="middle">Guest vertex · Log 009 &amp; 011</text>')
    el.append("</g>")

    # Small bottom-left legend key for the promotion pebbles
    el.append(
        '<g transform="translate(28,490)">'
        '<circle cx="4" cy="-3" r="3.5" fill="#9E1B32" stroke="#1A1816" stroke-width="0.9"/>'
        '<circle cx="15" cy="-3" r="3.5" fill="#5E7466" stroke="#1A1816" stroke-width="0.9"/>'
        '<text x="24" y="0" font-family="ui-monospace,Menlo,monospace" font-size="8.8" fill="#5C5449">= 1 passed promotion</text>'
        "</g>"
    )

    el.append("</svg>")
    return "\n".join(el)


def render_shrine() -> Path:
    SITE_SHRINE.mkdir(parents=True, exist_ok=True)

    ledger: list[dict[str, Any]] = []
    lf = SYMP / "guardian/ledger.jsonl"
    if lf.exists():
        ledger = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]

    scroll: list[dict[str, Any]] = []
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
            "gate_pips": [
                {"code": "Q", "label": "Quarantine", "ok": bool(gates_by.get("quarantine", {}).get("passed", True)), "val": gates_by.get("quarantine", {}).get("observed", "—")},
                {"code": "BPC", "label": "Holdout BPC", "ok": bool(gates_by.get("bpc_fidelity", {}).get("passed", True)), "val": gates_by.get("bpc_fidelity", {}).get("observed", "—")},
                {"code": "JEV", "label": "TypeSafe Jev", "ok": bool(gates_by.get("typesafe_jev", {}).get("passed", True)), "val": f"{m.get('jev_answers', 0):.3f} ({m.get('jev_pass', 0)}/20)" if m else "—"},
                {"code": "PUR", "label": "Purity / Chan", "ok": bool(gates_by.get("purity_and_voice", {}).get("passed", True)), "val": gates_by.get("purity_and_voice", {}).get("observed", "—")},
                {"code": "0L", "label": "Verbatim Leaks", "ok": bool(gates_by.get("verbatim_leakage", {}).get("passed", True)), "val": gates_by.get("verbatim_leakage", {}).get("observed", "0")},
            ],
        }

    # Latest nightly session
    g_sessions = sorted((SYMP / "sessions/guardian").glob("guardian_cycle_*.jsonl"))
    latest_rows: list[dict[str, Any]] = []
    latest_name = ""
    if g_sessions:
        latest_name = g_sessions[-1].stem
        latest_rows = [json.loads(l) for l in g_sessions[-1].read_text(encoding="utf-8").splitlines() if l.strip()]

    latest_quote: dict[str, dict[str, str]] = {"eidolon": {}, "zhaohun": {}, "guest": {}}
    for r in latest_rows:
        sp = r.get("speaker", "")
        if sp in latest_quote and r.get("text"):
            latest_quote[sp] = {"text": r.get("text", ""), "en": str(r.get("english_gloss", "")).replace("*", "")}

    latest_scroll = scroll[-1] if scroll else {}
    total_promos = sum(1 for r in ledger if r.get("promoted"))
    latest_rec_any = ledger[-1] if ledger else {}
    latest_gates_map = {g["gate"]: bool(g.get("passed", True)) for g in latest_rec_any.get("gates", [])}
    latest_gates_ok = [
        latest_gates_map.get("quarantine", True),
        latest_gates_map.get("bpc_fidelity", True),
        latest_gates_map.get("typesafe_jev", True),
        latest_gates_map.get("purity_and_voice", True),
        latest_gates_map.get("verbatim_leakage", True),
    ]

    stations: dict[str, dict[str, Any]] = {
        "eidolon": {
            "id": "eidolon",
            "tab": "Eidolon",
            "name": "Eidolon",
            "native": "εἴδωλον",
            "kicker": "West Seat · Ancient Greek ≤ 610 CE · 975M Qwen3",
            "verdict": "PROMOTED LAST NIGHT" if shades_info["eidolon"]["latest_promoted"] else "HOLDING ACTIVE ADAPTER",
            "verdict_pass": shades_info["eidolon"]["latest_promoted"],
            "pips": shades_info["eidolon"]["gate_pips"],
            "rows": [
                ("Active adapter", shades_info["eidolon"]["active_run"]),
                ("Promotions", f"{shades_info['eidolon']['promotions']} passed (shown as cinnabar pebbles)"),
                ("Curated pool", f"{shades_info['eidolon']['nominated']} nominated / {shades_info['eidolon']['total_exp']} seen"),
                ("Last audit", shades_info["eidolon"]["latest_ts"] + " UTC"),
            ],
            "quote_lang": "grc",
            "quote_label": "Latest Attic turn",
            "quote_orig": latest_quote["eidolon"].get("text", ""),
            "quote_en": latest_quote["eidolon"].get("en", ""),
            "cta_href": "#latest",
            "cta_label": "Read full symposium transcript ↓",
        },
        "zhaohun": {
            "id": "zhaohun",
            "tab": "Zhaohun",
            "name": "Zhaohun",
            "native": "招魂",
            "kicker": "East Seat · Classical Chinese ≤ 1279 CE · 1.36B Qwen3",
            "verdict": "PROMOTED LAST NIGHT" if shades_info["zhaohun"]["latest_promoted"] else "HOLDING ACTIVE ADAPTER",
            "verdict_pass": shades_info["zhaohun"]["latest_promoted"],
            "pips": shades_info["zhaohun"]["gate_pips"],
            "rows": [
                ("Active adapter", shades_info["zhaohun"]["active_run"]),
                ("Promotions", f"{shades_info['zhaohun']['promotions']} passed (shown as celadon pebbles)"),
                ("Curated pool", f"{shades_info['zhaohun']['nominated']} nominated / {shades_info['zhaohun']['total_exp']} seen"),
                ("Last audit", shades_info["zhaohun"]["latest_ts"] + " UTC"),
            ],
            "quote_lang": "lzh",
            "quote_label": "Latest Wenyan turn",
            "quote_orig": latest_quote["zhaohun"].get("text", ""),
            "quote_en": latest_quote["zhaohun"].get("en", ""),
            "cta_href": "#latest",
            "cta_label": "Read full symposium transcript ↓",
        },
        "scroll": {
            "id": "scroll",
            "tab": "Scroll",
            "name": "Shared Shrine Scroll",
            "native": "μνήμη · 札記",
            "kicker": "Center Table · Append-Only Bilingual Memory Summary",
            "verdict": f"{len(scroll)} INSCRIPTIONS ARCHIVED",
            "verdict_pass": True,
            "pips": [],
            "rows": [
                ("Latest entry", f"#{len(scroll)} · {latest_scroll.get('session_id', '—')}"),
                ("Date", latest_scroll.get("timestamp_utc", "")[:10] or "—"),
                ("Seed aporia", latest_scroll.get("topic_en", "—")),
                ("Bluesky mirror", "@shrine.ordosresearch.com"),
            ],
            "quote_lang": "lzh",
            "quote_label": f"Inscription #{len(scroll)}",
            "quote_orig": f"{latest_scroll.get('grc_note', '')}\n{latest_scroll.get('zh_note', '')}".strip(),
            "quote_en": latest_scroll.get("english_summary", ""),
            "cta_href": "#scroll",
            "cta_label": "Read all Scroll inscriptions ↓",
        },
        "guardian": {
            "id": "guardian",
            "tab": "5 Gates",
            "name": "Shrine-Keeper Guardian",
            "native": "φρόνησις · 格物",
            "kicker": "North Portico · 5 Hard Immune-System Gates + 35% Replay",
            "verdict": f"{total_promos} / {len(ledger)} CANDIDATES PROMOTED",
            "verdict_pass": True,
            "pips": shades_info["zhaohun"]["gate_pips"],
            "rows": [
                ("Schedule", "03:00 CET nightly on Apple M4 Pro (24 GB MPS)"),
                ("Philosophical frame", "Aristotle (phronesis, hexis) & Zhu Xi (gewu, li-qi)"),
                ("Training recipe", "Fresh LoRA from frozen base + 35% pre-cutoff replay"),
                ("Latest cycle", latest_name or "—"),
            ],
            "quote_lang": "grc",
            "quote_label": "Latest Shrine-Keeper prompt",
            "quote_orig": latest_quote["guest"].get("text", ""),
            "quote_en": latest_quote["guest"].get("en", ""),
            "cta_href": "#ledger",
            "cta_label": "Inspect full 5-gate audit ledger ↓",
        },
        "virgilio": {
            "id": "virgilio",
            "tab": "Virgilio",
            "name": "Virgilio",
            "native": "Latin ≤ 1450",
            "kicker": "South Guest Stone · Medieval Latin & Trecento Italian · 894M",
            "verdict": "FROZEN BENCHMARK VERTEX",
            "verdict_pass": True,
            "pips": [],
            "rows": [
                ("Hugging Face", "ordos-research/nekyia-virgilio (base/ & ft-AB50)"),
                ("Symposium role", "Third vertex in Three-Shrine Triangle (Log 009)"),
                ("Plato's Key (Log 011)", "GRC → LA +0.237 nats (p=0.0086); pure-base n=288 replicated"),
                ("Nightly LoRA loop", "Not enrolled (sits outside the nightly promotion ring)"),
            ],
            "quote_lang": "it",
            "quote_label": "Three-Shrine Triangle (Turn 6)",
            "quote_orig": "Adunque la perfetta pietà e la somma fede fa tutto quello che bisogna al cristiano, ed eziandio il semplice ed il puro amore.",
            "quote_en": "Therefore perfect piety and utmost faith accomplish everything needed—and likewise simple, pure love.",
            "cta_href": "/symposion/log-011/",
            "cta_label": "Read Log 011: Plato's Key →",
        },
    }

    default_id = "scroll" if not ledger else ("eidolon" if shades_info["eidolon"]["latest_promoted"] else "zhaohun")
    courtyard_svg = _build_courtyard_svg(shades_info, len(scroll), len(ledger), latest_gates_ok, default_id)

    # Full Scroll, Ledger, and Symposium sections below the plate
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
  <p class="en">{_esc(str(r.get('english_gloss', '')).replace('*', ''))}</p>
</div>"""
        )

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tab_buttons = "\n".join(
        f'<button type="button" class="ledger-tab{" is-active" if sid == default_id else ""}" data-id="{sid}">{_esc(st["tab"])}</button>'
        for sid, st in stations.items()
    )
    client_payload = json.dumps({"stations": stations, "defaultId": default_id}, ensure_ascii=False).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Nightly Shrine — Symposion — Ordos Research</title>
<meta name="description" content="Interactive architectural courtyard plan of the Ordos Symposion Nightly Shrine: Eidolon, Zhaohun, 5-Gate Guardian, Shared Shrine Scroll, and Virgilio.">
<link rel="canonical" href="https://ordosresearch.com/symposion/shrine/">
<link rel="alternate" type="application/rss+xml" title="Symposion Research Journal" href="/symposion/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
<link rel="stylesheet" href="/style.css">
<style>
/* Original Ordos Symposium Courtyard Plate + Side-by-Side Marginalia Folio */
.shrine-stage {{
  display: grid;
  grid-template-columns: minmax(320px, 1.15fr) minmax(300px, 0.95fr);
  gap: 24px;
  align-items: start;
  margin: 0 0 38px;
}}
.plate-frame {{
  background: #F9F5EB;
  border: 1.5px solid #1A1816;
  box-shadow: 4px 4px 0 #1A1816;
  padding: 12px;
}}
#courtyard-svg {{
  width: 100%;
  height: auto;
  display: block;
  user-select: none;
}}
.court-node {{
  cursor: pointer;
  outline: none;
}}
.court-node .node-title {{
  font-family: var(--display);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  fill: #1A1816;
  paint-order: stroke;
  stroke: #F9F5EB;
  stroke-width: 4.5px;
  stroke-linejoin: round;
}}
.court-node .node-sub {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 8.8px;
  fill: #5C5449;
  paint-order: stroke;
  stroke: #F9F5EB;
  stroke-width: 4px;
  stroke-linejoin: round;
}}
.court-node:hover .node-halo,
.court-node:focus-visible .node-halo {{
  opacity: 0.55;
}}
.court-node.is-selected .node-halo {{
  opacity: 1;
}}
.court-node.is-selected .node-title {{
  fill: #9E1B32;
}}
@keyframes incenseDrift {{
  0%, 100% {{ transform: translateY(0); opacity: 0.6; }}
  50% {{ transform: translateY(-2.5px); opacity: 0.95; }}
}}
.incense-coil {{
  animation: incenseDrift 4s ease-in-out infinite;
}}
@media (prefers-reduced-motion: reduce) {{
  .incense-coil {{ animation: none; }}
}}
.plate-caption {{
  margin: 10px 2px 2px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.76rem;
  color: #5C5449;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}}
.folio-panel {{
  background: #FBF8F1;
  border: 1.5px solid #1A1816;
  box-shadow: 4px 4px 0 #1A1816;
  padding: 0;
  overflow: hidden;
}}
.ledger-tabs {{
  display: flex;
  border-bottom: 1.5px solid #1A1816;
  background: #EFE8D8;
  flex-wrap: wrap;
}}
.ledger-tab {{
  flex: 1 1 auto;
  border: none;
  border-right: 1px solid #C8BDA8;
  background: transparent;
  padding: 9px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.76rem;
  font-weight: 600;
  color: #4D463E;
  cursor: pointer;
}}
.ledger-tab:last-child {{
  border-right: none;
}}
.ledger-tab:hover {{
  background: #E7DEC9;
  color: #1A1816;
}}
.ledger-tab.is-active {{
  background: #1A1816;
  color: #FBF8F1;
}}
.folio-body {{
  padding: 18px 20px 20px;
}}
.folio-kicker {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.74rem;
  color: #5C5449;
  margin: 0 0 6px;
}}
.folio-title {{
  font-family: var(--display);
  font-size: 1.48rem;
  font-weight: 700;
  color: #1A1816;
  margin: 0 0 10px;
  line-height: 1.2;
}}
.folio-title span {{
  font-weight: 400;
  color: #9E1B32;
  margin-left: 6px;
  font-size: 1.15rem;
}}
.folio-verdict {{
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 3px 8px;
  margin-bottom: 14px;
  background: #1A1816;
  color: #FBF8F1;
}}
.folio-verdict.is-held {{
  background: #9E1B32;
}}
.gate-strip {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 6px;
  margin: 0 0 15px;
}}
.gate-pip {{
  border: 1px solid #1A1816;
  background: #FFFDF8;
  padding: 5px 4px;
  text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}}
.gate-pip .gp-code {{
  display: block;
  font-size: 0.7rem;
  font-weight: 700;
  color: #FBF8F1;
  background: #5E7466;
  padding: 1px 0;
  margin-bottom: 3px;
}}
.gate-pip.is-fail .gp-code {{
  background: #9E1B32;
}}
.gate-pip .gp-val {{
  display: block;
  font-size: 0.65rem;
  color: #3D3832;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.folio-dl {{
  margin: 0 0 15px;
  border-top: 1px solid #D9CEB8;
}}
.folio-dl div {{
  display: grid;
  grid-template-columns: 118px 1fr;
  gap: 8px;
  padding: 6px 0;
  border-bottom: 1px solid #E5DCC9;
  font-size: 0.82rem;
}}
.folio-dl dt {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  color: #6B6256;
}}
.folio-dl dd {{
  margin: 0;
  color: #1A1816;
  word-break: break-word;
}}
.folio-quote {{
  border-left: 3px solid #9E1B32;
  background: #F4EFE2;
  padding: 10px 13px;
  margin: 0 0 15px;
}}
.folio-quote .fq-lbl {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
  color: #7D2621;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 4px;
}}
.folio-quote .fq-orig {{
  margin: 0 0 5px;
  font-size: 0.98rem;
  white-space: pre-line;
}}
.folio-quote .fq-en {{
  margin: 0;
  font-size: 0.86rem;
  color: #4D463E;
  font-style: italic;
}}
.folio-cta {{
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8rem;
  font-weight: 700;
  color: #1A1816;
  border: 1.3px solid #1A1816;
  background: #FFFDF8;
  padding: 7px 12px;
  text-decoration: none;
  box-shadow: 2px 2px 0 #1A1816;
}}
.folio-cta:hover {{
  background: #1A1816;
  color: #FBF8F1;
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
@media (max-width: 920px) {{
  .shrine-stage {{ grid-template-columns: 1fr; }}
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
    <p class="book-code" style="margin-bottom:10px;"><a href="/symposion/">&larr; Symposion Journal</a> &middot; Nightly Courtyard Plan &middot; Updated {_esc(updated_utc)}</p>
    <h1 class="sub-title">The Nightly Shrine <span class="native-script grc" lang="grc">συμπόσιον</span> <span class="native-script zh" lang="lzh">精舍</span></h1>
    <p class="sub-dek">A live architectural plan of the 03:00 CET courtyard: Eidolon and Zhaohun facing across the Shared Shrine Scroll beneath the 5-Gate Guardian portico, with Virgilio at the southern guest stone. Click any seat in the plan to read its live weights, gate checks, and latest utterance.</p>
  </div>
</section>

<div class="wrap" style="padding-top:26px;">
  <section class="shrine-stage" aria-label="Interactive Symposium Courtyard Plan">
    <div class="plate-frame">
      {courtyard_svg}
      <div class="plate-caption">
        <span>Fig. 1 — Peristyle courtyard plan (click any seat or gate)</span>
        <span>Latest cycle: <code>{_esc(latest_name or '—')}</code></span>
      </div>
    </div>

    <aside class="folio-panel" id="folio-panel" aria-live="polite">
      <div class="ledger-tabs" role="tablist" aria-label="Courtyard stations">
        {tab_buttons}
      </div>
      <div class="folio-body">
        <p class="folio-kicker" id="f-kicker"></p>
        <h2 class="folio-title"><span id="f-name" style="margin:0;color:#1A1816;font-size:inherit;font-weight:700;"></span><span id="f-native"></span></h2>
        <div class="folio-verdict" id="f-verdict"></div>
        <div class="gate-strip" id="f-gates"></div>
        <dl class="folio-dl" id="f-dl"></dl>
        <div class="folio-quote" id="f-quote-box">
          <div class="fq-lbl" id="f-q-lbl"></div>
          <p class="fq-orig" id="f-q-orig"></p>
          <p class="fq-en" id="f-q-en"></p>
        </div>
        <a class="folio-cta" id="f-cta" href="#latest">Read full symposium transcript ↓</a>
      </div>
    </aside>
  </section>
</div>

<div class="doc-grid wrap">
  <main class="doc-main">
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
      <h3>How to Read the Plan</h3>
      <p><strong>Pebbles along the rim</strong> mark each passed nightly promotion (cinnabar for Eidolon, celadon for Zhaohun). The <strong>five stones in the northern portico</strong> reflect the latest 5-gate audit (Quarantine, Holdout BPC, TypeSafe Jev, Purity/Chan, and 0-Leakage).</p>
    </div>
    <div class="marginalia">
      <h3>Autonomous Schedule</h3>
      <p>Runs nightly at <strong>03:00 CET</strong> on Apple Silicon (M4 Pro · 24 GB MPS): live RAG symposium + Aristotle/Zhu Xi grounded Shrine-Keeper guest + Scroll summary + 4-axis curation + 35%-replay SFT LoRA + 5 hard immune-system gates.</p>
    </div>
    <div class="marginalia">
      <h3>Feeds &amp; Bluesky</h3>
      <p><a href="https://bsky.app/profile/shrine.ordosresearch.com">@shrine.ordosresearch.com</a><br><a href="https://bsky.app/profile/ordosresearch.com">@ordosresearch.com</a><br><a href="/symposion/log-008/scroll.jsonl" download>scroll.jsonl</a><br><a href="/symposion/log-007/guardian_ledger.jsonl" download>guardian_ledger.jsonl</a><br><a href="/symposion/feed.xml">Journal RSS</a></p>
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
  const order = ['eidolon', 'zhaohun', 'scroll', 'guardian', 'virgilio'];
  let cur = DATA.defaultId || 'eidolon';

  const nodes = [...document.querySelectorAll('.court-node')];
  const tabs = [...document.querySelectorAll('.ledger-tab')];
  const fKicker = document.getElementById('f-kicker');
  const fName = document.getElementById('f-name');
  const fNative = document.getElementById('f-native');
  const fVerdict = document.getElementById('f-verdict');
  const fGates = document.getElementById('f-gates');
  const fDl = document.getElementById('f-dl');
  const fQBox = document.getElementById('f-quote-box');
  const fQLbl = document.getElementById('f-q-lbl');
  const fQOrig = document.getElementById('f-q-orig');
  const fQEn = document.getElementById('f-q-en');
  const fCta = document.getElementById('f-cta');

  function selectStation(id) {{
    if (!stations[id]) return;
    cur = id;
    const st = stations[id];
    nodes.forEach(n => n.classList.toggle('is-selected', n.dataset.id === id));
    tabs.forEach(t => t.classList.toggle('is-active', t.dataset.id === id));

    fKicker.textContent = st.kicker;
    fName.textContent = st.name;
    fNative.textContent = st.native ? st.native : '';
    fVerdict.textContent = st.verdict;
    fVerdict.className = 'folio-verdict' + (st.verdict_pass ? '' : ' is-held');

    fGates.innerHTML = '';
    if (st.pips && st.pips.length) {{
      fGates.style.display = 'grid';
      for (const p of st.pips) {{
        const cell = document.createElement('div');
        cell.className = 'gate-pip' + (p.ok ? '' : ' is-fail');
        cell.title = p.label + ': ' + p.val;
        cell.innerHTML = '<span class="gp-code"></span><span class="gp-val"></span>';
        cell.querySelector('.gp-code').textContent = p.code;
        cell.querySelector('.gp-val').textContent = p.val;
        fGates.appendChild(cell);
      }}
    }} else {{
      fGates.style.display = 'none';
    }}

    fDl.innerHTML = '';
    for (const [k, v] of st.rows) {{
      const row = document.createElement('div');
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = k;
      dd.textContent = v;
      row.appendChild(dt);
      row.appendChild(dd);
      fDl.appendChild(row);
    }}

    if (st.quote_orig || st.quote_en) {{
      fQBox.style.display = 'block';
      fQLbl.textContent = st.quote_label || 'Latest utterance';
      fQOrig.textContent = st.quote_orig || '';
      fQOrig.className = 'fq-orig ' + (st.quote_lang === 'grc' ? 'grc' : (st.quote_lang === 'lzh' ? 'zh' : ''));
      fQEn.textContent = st.quote_en || '';
    }} else {{
      fQBox.style.display = 'none';
    }}

    fCta.href = st.cta_href;
    fCta.textContent = st.cta_label;
  }}

  nodes.forEach(n => {{
    n.addEventListener('click', () => selectStation(n.dataset.id));
    n.addEventListener('keydown', e => {{
      if (e.key === 'Enter' || e.key === ' ') {{ e.preventDefault(); selectStation(n.dataset.id); }}
    }});
  }});
  tabs.forEach(t => t.addEventListener('click', () => selectStation(t.dataset.id)));
  document.addEventListener('keydown', e => {{
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {{
      const i = order.indexOf(cur);
      const next = order[(i + (e.key === 'ArrowRight' ? 1 : -1) + order.length) % order.length];
      selectStation(next);
    }}
  }});
  selectStation(cur);
}})();
</script>
</body>
</html>
"""
    out = SITE_SHRINE / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"Published original Symposium Courtyard plan -> {out}")
    return out


if __name__ == "__main__":
    render_shrine()
