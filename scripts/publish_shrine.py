"""Auto-generate the live Shrine status page (`ordos/site/symposion/shrine/index.html`)
featuring a breathing Ghibli-inspired animated GBA pixel-art Nocturnal Courtyard scene
(rendered via crisp 320x180 pixel canvas from `pixels/build_shrine_scene.py` sprites)
paired with a live Inspector Folio for Eidolon, Zhaohun, Shared Shrine Scroll,
the 5-Gate Shrine-Keeper Owl Pavilion, and Virgilio.

Reads live state directly from `guardian/ledger.jsonl`, `guardian/scroll.jsonl`,
`.afterlife/*/active.json`, and the latest nightly Guardian symposium transcript.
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
            "kicker": "Attic Olive Bonsai · Ancient Greek ≤ 610 CE · 975M Qwen3",
            "verdict": "PROMOTED LAST NIGHT" if shades_info["eidolon"]["latest_promoted"] else "HOLDING ACTIVE ADAPTER",
            "verdict_pass": shades_info["eidolon"]["latest_promoted"],
            "pips": shades_info["eidolon"]["gate_pips"],
            "rows": [
                ("Active adapter", shades_info["eidolon"]["active_run"]),
                ("Promotions", f"{shades_info['eidolon']['promotions']} passed all 5 gates"),
                ("Curated pool", f"{shades_info['eidolon']['nominated']} nominated / {shades_info['eidolon']['total_exp']} seen"),
                ("Last audit", shades_info["eidolon"]["latest_ts"] + " UTC"),
            ],
            "quote_lang": "grc",
            "quote_label": "Latest Attic turn",
            "quote_orig": latest_quote["eidolon"].get("text", ""),
            "quote_en": latest_quote["eidolon"].get("en", ""),
            "cta_href": "#latest",
            "cta_label": "Read full symposium transcript ↓",
            "px_anchor": [112, 102],
            "hitbox": [96, 102, 34, 38],
        },
        "zhaohun": {
            "id": "zhaohun",
            "tab": "Zhaohun",
            "name": "Zhaohun",
            "native": "招魂",
            "kicker": "Song Pine & Plum Bonsai · Classical Chinese ≤ 1279 CE · 1.36B Qwen3",
            "verdict": "PROMOTED LAST NIGHT" if shades_info["zhaohun"]["latest_promoted"] else "HOLDING ACTIVE ADAPTER",
            "verdict_pass": shades_info["zhaohun"]["latest_promoted"],
            "pips": shades_info["zhaohun"]["gate_pips"],
            "rows": [
                ("Active adapter", shades_info["zhaohun"]["active_run"]),
                ("Promotions", f"{shades_info['zhaohun']['promotions']} passed all 5 gates"),
                ("Curated pool", f"{shades_info['zhaohun']['nominated']} nominated / {shades_info['zhaohun']['total_exp']} seen"),
                ("Last audit", shades_info["zhaohun"]["latest_ts"] + " UTC"),
            ],
            "quote_lang": "lzh",
            "quote_label": "Latest Wenyan turn",
            "quote_orig": latest_quote["zhaohun"].get("text", ""),
            "quote_en": latest_quote["zhaohun"].get("en", ""),
            "cta_href": "#latest",
            "cta_label": "Read full symposium transcript ↓",
            "px_anchor": [208, 102],
            "hitbox": [192, 102, 34, 38],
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
            "px_anchor": [160, 114],
            "hitbox": [134, 112, 52, 30],
        },
        "guardian": {
            "id": "guardian",
            "tab": "5 Gates",
            "name": "Shrine-Keeper Guardian",
            "native": "φρόνησις · 格物",
            "kicker": "The Five-Lantern Pavilion · Owl Keeper · 5 Hard Gates + 35% Replay",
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
            "px_anchor": [160, 32],
            "hitbox": [108, 32, 104, 70],
        },
        "virgilio": {
            "id": "virgilio",
            "tab": "Virgilio",
            "name": "Virgilio",
            "native": "Latin ≤ 1450",
            "kicker": "Tuscan Bay Laurel · Medieval Latin & Trecento Italian · 894M",
            "verdict": "VISITING THIRD VERTEX",
            "verdict_pass": True,
            "pips": [],
            "rows": [
                ("Hugging Face", "ordos-research/nekyia-virgilio (base/ & ft-AB50)"),
                ("Symposium role", "Three-Shrine Triangle (Log 009) & Plato's Key (Log 011)"),
                ("Plato's Key", "GRC → LA +0.237 nats (p=0.0086); pure-base n=288 replicated"),
                ("Nightly loop", "Visiting bench (frozen checkpoint)"),
            ],
            "quote_lang": "it",
            "quote_label": "Three-Shrine Triangle (Turn 6)",
            "quote_orig": "Adunque la perfetta pietà e la somma fede fa tutto quello che bisogna al cristiano, ed eziandio il semplice ed il puro amore.",
            "quote_en": "Therefore perfect piety and utmost faith accomplish everything needed—and likewise simple, pure love.",
            "cta_href": "/symposion/log-011/",
            "cta_label": "Read Log 011: Plato's Key →",
            "px_anchor": [232, 124],
            "hitbox": [214, 124, 36, 42],
        },
    }

    default_id = "eidolon" if shades_info["eidolon"]["latest_promoted"] else ("zhaohun" if shades_info["zhaohun"]["latest_promoted"] else "scroll")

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

    rsa_drift_path = SYMP / "guardian/rsa_drift.jsonl"
    rsa_snaps: list[dict[str, Any]] = []
    if rsa_drift_path.exists():
        raw_rsa = rsa_drift_path.read_text(encoding="utf-8")
        rsa_snaps = [json.loads(l) for l in raw_rsa.splitlines() if l.strip()]
        (SITE_SHRINE / "rsa_drift.jsonl").write_text(raw_rsa, encoding="utf-8")
    rsa_section_html = ""
    if rsa_snaps:
        rsa_rows = []
        for s in reversed(rsa_snaps):
            m50 = s.get("depth50_isolated", {})
            l75 = s.get("depth75_loo", {})
            st = s.get("strata_50pct", {})
            rsa_rows.append(
                f"""<tr>
  <td class="num">{_esc(s.get('timestamp_utc', '')[:10])}</td>
  <td class="r num">{s.get('cycles', 0)} ({s.get('eidolon_promos', 0)}E / {s.get('zhaohun_promos', 0)}Z)</td>
  <td class="r num"><code>{m50.get('pearson', 0):+.4f}</code></td>
  <td class="r num">{l75.get('top1', 0)*100:.1f}% / {l75.get('top5', 0)*100:.1f}%</td>
  <td class="r num">{st.get('physical', 0):+.2f} / {st.get('affect', 0):+.2f} / {st.get('abstract', 0):+.2f}</td>
</tr>"""
            )
        rsa_section_html = f"""
    <h2 class="sec-head" id="rsa-drift">Monthly Longitudinal RSA Drift ({len(rsa_snaps)} Snapshot{'s' if len(rsa_snaps) != 1 else ''})</h2>
    <p style="font-size:.9rem; color:#444; margin-bottom:10px;">48-concept isolated single-word RSA (depth 50%) and LOO Procrustes retrieval (depth 75%) between the active Eidolon and Zhaohun adapters, logged once every 28 days (<a href="/symposion/shrine/rsa_drift.jsonl" download>rsa_drift.jsonl</a>).</p>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>Date (UTC)</th><th class="r">Cycles (Promos)</th><th class="r">Isolated RSA r</th><th class="r">LOO Top-1 / Top-5</th><th class="r">Phys / Aff / Abs</th></tr>
        </thead>
        <tbody>
          {"".join(rsa_rows)}
        </tbody>
      </table>
    </div>
"""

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
        f'<button type="button" class="shrine-tab{" is-active" if sid == default_id else ""}" data-id="{sid}">{_esc(st["tab"])}</button>'
        for sid, st in stations.items()
    )
    client_payload = json.dumps(
        {
            "stations": stations,
            "defaultId": default_id,
            "gatesOk": latest_gates_ok,
            "eidPromos": shades_info["eidolon"]["promotions"],
            "zhPromos": shades_info["zhaohun"]["promotions"],
            "scrollCount": len(scroll),
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Nightly Shrine — Symposion — Ordos Research</title>
<meta name="description" content="Living pixel-art nocturnal courtyard of the Ordos Symposion Nightly Shrine: Eidolon, Zhaohun, Virgilio, the Shrine-Keeper owl, Shared Scroll, and 5-gate Guardian audit ledger.">
<link rel="canonical" href="https://ordosresearch.com/symposion/shrine/">
<link rel="alternate" type="application/rss+xml" title="Symposion Research Journal" href="/symposion/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
<link rel="stylesheet" href="/style.css">
<style>
.shrine-stage {{
  max-width: 840px;
  margin: 0 auto 38px;
}}
.pixel-window {{
  background: #1B2038;
  border: 2px solid #1A1816;
  box-shadow: 5px 5px 0 #1A1816;
  border-radius: 6px;
  overflow: hidden;
}}
.pixel-topbar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 8px 14px;
  background: #232A46;
  border-bottom: 1.5px solid #14182B;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.77rem;
  color: #E8DFC8;
  flex-wrap: wrap;
}}
.pixel-topbar .pt-live {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-weight: 700;
  color: #F7D37B;
}}
.pixel-topbar .pt-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #7BD48E;
  box-shadow: 0 0 6px #7BD48E;
}}
.canvas-wrap {{
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #19203C;
}}
#shrine-canvas {{
  width: 100%;
  height: 100%;
  display: block;
  image-rendering: pixelated;
  image-rendering: crisp-edges;
  cursor: pointer;
}}
.pixel-hintbar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 8px 14px;
  background: #F4EFE2;
  border-top: 1.5px solid #1A1816;
  flex-wrap: wrap;
}}
.shrine-tabs {{
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}}
.shrine-tab {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.78rem;
  font-weight: 700;
  padding: 5px 11px;
  border: 1.3px solid #1A1816;
  border-radius: 4px;
  background: #FFFDF8;
  color: #1A1816;
  cursor: pointer;
}}
.shrine-tab:hover {{
  background: #E8DFCC;
}}
.shrine-tab.is-active {{
  background: #1A1816;
  color: #FBF8F1;
}}
.pixel-meta {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  color: #5C5449;
}}
.folio-card {{
  margin-top: 16px;
  background: #FBF8F1;
  border: 1.5px solid #1A1816;
  box-shadow: 4px 4px 0 #1A1816;
  border-radius: 6px;
  padding: 18px 22px 20px;
  display: grid;
  grid-template-columns: minmax(260px, 1fr) minmax(260px, 1.05fr);
  gap: 22px;
  align-items: start;
}}
.folio-kicker {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  color: #5C5449;
  margin: 0 0 4px;
}}
.folio-title {{
  font-family: var(--display);
  font-size: 1.5rem;
  font-weight: 700;
  color: #1A1816;
  margin: 0 0 8px;
}}
.folio-title span {{
  font-weight: 400;
  color: #9E1B32;
  margin-left: 7px;
  font-size: 1.15rem;
}}
.folio-verdict {{
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 3px 9px;
  margin-bottom: 13px;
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
  margin: 0 0 14px;
}}
.gate-pip {{
  border: 1px solid #1A1816;
  background: #FFFDF8;
  padding: 4px 3px;
  text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}}
.gate-pip .gp-code {{
  display: block;
  font-size: 0.68rem;
  font-weight: 700;
  color: #FBF8F1;
  background: #4F735E;
  padding: 1px 0;
  margin-bottom: 2px;
}}
.gate-pip.is-fail .gp-code {{
  background: #9E1B32;
}}
.gate-pip .gp-val {{
  display: block;
  font-size: 0.64rem;
  color: #3D3832;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.folio-dl {{
  margin: 0;
  border-top: 1px solid #D9CEB8;
}}
.folio-dl div {{
  display: grid;
  grid-template-columns: 112px 1fr;
  gap: 8px;
  padding: 6px 0;
  border-bottom: 1px solid #E5DCC9;
  font-size: 0.82rem;
}}
.folio-dl dt {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.74rem;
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
  padding: 12px 15px;
  margin: 0 0 14px;
}}
.folio-quote .fq-lbl {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
  color: #7D2621;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 5px;
}}
.folio-quote .fq-orig {{
  margin: 0 0 7px;
  font-size: 1.01rem;
  white-space: pre-line;
}}
.folio-quote .fq-en {{
  margin: 0;
  font-size: 0.88rem;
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
@media (max-width: 780px) {{
  .folio-card {{ grid-template-columns: 1fr; }}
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
    <p class="book-code" style="margin-bottom:10px;"><a href="/symposion/">&larr; Symposion Journal</a> &middot; <a href="/symposion/atlas/">Meaning Atlas</a> &middot; Living Pixel Courtyard &middot; Updated {_esc(updated_utc)}</p>
    <h1 class="sub-title">The Nightly Shrine <span class="native-script grc" lang="grc">συμπόσιον</span> <span class="native-script zh" lang="lzh">精舍</span></h1>
    <p class="sub-dek">Every night at 03:00 CET, the Attic olive (Eidolon) and Song pine-plum bonsai (Zhaohun) are tended around the Shared Scroll beneath the five-lantern Guardian pavilion, with the Tuscan laurel (Virgilio) on the garden bench. Click any specimen in the garden to inspect its live adapter and latest turn, or <a href="/symposion/atlas/">explore the 327-concept Civilizational Meaning Atlas &rarr;</a></p>
  </div>
</section>

<div class="wrap" style="padding-top:24px;">
  <section class="shrine-stage" aria-label="Animated Pixel-Art Symposion Shrine">
    <div class="pixel-window">
      <div class="pixel-topbar">
        <span class="pt-live"><span class="pt-dot"></span> SYMPOSION COURTYARD · 03:00 CET</span>
        <span>Eidolon ({shades_info['eidolon']['promotions']} promos) · Zhaohun ({shades_info['zhaohun']['promotions']} promos) · {len(scroll)} Scroll entries</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="shrine-canvas" width="320" height="180" aria-label="Interactive animated pixel-art courtyard with Eidolon, Zhaohun, Shared Scroll table, Virgilio, and the 5-lantern Shrine-Keeper owl pavilion"></canvas>
      </div>
      <div class="pixel-hintbar">
        <div class="shrine-tabs" role="tablist" aria-label="Inspect courtyard resident">
          {tab_buttons}
        </div>
        <span class="pixel-meta">Click any plant, scroll, or pavilion · Latest: <code>{_esc(latest_name or '—')}</code></span>
      </div>
    </div>

    <div class="folio-card" id="folio-card" aria-live="polite">
      <div class="folio-left">
        <p class="folio-kicker" id="f-kicker"></p>
        <h2 class="folio-title"><span id="f-name" style="margin:0;color:#1A1816;font-size:inherit;font-weight:700;"></span><span id="f-native"></span></h2>
        <div class="folio-verdict" id="f-verdict"></div>
        <div class="gate-strip" id="f-gates"></div>
        <dl class="folio-dl" id="f-dl"></dl>
      </div>
      <div class="folio-right">
        <div class="folio-quote" id="f-quote-box">
          <div class="fq-lbl" id="f-q-lbl"></div>
          <p class="fq-orig" id="f-q-orig"></p>
          <p class="fq-en" id="f-q-en"></p>
        </div>
        <a class="folio-cta" id="f-cta" href="#latest">Read full symposium transcript ↓</a>
      </div>
    </div>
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
    {rsa_section_html}
    <h2 class="sec-head" id="latest">Latest Nightly Symposium (<code>{_esc(latest_name)}</code>)</h2>
    {"".join(latest_html)}
  </main>

  <aside class="doc-margin" aria-label="Marginal notes">
    <div class="marginalia">
      <h3>Inside the Garden</h3>
      <p>The <strong>five hanging lanterns</strong> under the eaves glow warm amber when all five Guardian gates pass (Quarantine, BPC, TypeSafe Jev, Purity/Chan, and 0-Leaks). The <strong>owl on the ridge</strong> watches the nightly Aristotle &amp; Zhu Xi prompt; <strong>Virgilio</strong> reads from the stone bench as the visiting third vertex.</p>
    </div>
    <div class="marginalia">
      <h3>Autonomous Schedule</h3>
      <p>Runs nightly at <strong>03:00 CET</strong> on Apple Silicon (M4 Pro · 24 GB MPS): live RAG symposium + Shrine-Keeper guest + Scroll summary + 4-axis curation + 35%-replay SFT LoRA + 5 hard immune-system gates.</p>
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
  let hoverId = null;

  const tabs = [...document.querySelectorAll('.shrine-tab')];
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

  tabs.forEach(t => t.addEventListener('click', () => selectStation(t.dataset.id)));
  document.addEventListener('keydown', e => {{
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {{
      const i = order.indexOf(cur);
      selectStation(order[(i + (e.key === 'ArrowRight' ? 1 : -1) + order.length) % order.length]);
    }}
  }});
  selectStation(cur);

  // =========================================================================
  // Living Breathing 320x180 Ghibli Pixel-Art Courtyard Renderer
  // =========================================================================
  const canvas = document.getElementById('shrine-canvas');
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;

  const assetNames = ['bg_shrine', 'foliage_frames', 'eidolon', 'zhaohun', 'virgilio', 'owl', 'table_scroll'];
  const imgs = {{}};
  let loaded = 0;

  assetNames.forEach(name => {{
    const im = new Image();
    im.onload = () => {{
      imgs[name] = im;
      loaded++;
      if (loaded === assetNames.length) startLoop();
    }};
    im.src = '/symposion/shrine/assets/' + name + '.png?v=3';
  }});

  // Ambient Ghibli stars, drifting golden fireflies, and falling olive/pine leaves
  const stars = [
    {{ x: 22, y: 15, p: 0.2 }}, {{ x: 46, y: 10, p: 1.7 }}, {{ x: 112, y: 14, p: 3.1 }},
    {{ x: 142, y: 24, p: 0.9 }}, {{ x: 168, y: 11, p: 2.4 }}, {{ x: 196, y: 16, p: 4.0 }},
    {{ x: 222, y: 31, p: 1.1 }}, {{ x: 286, y: 13, p: 2.8 }}, {{ x: 304, y: 25, p: 0.5 }},
  ];
  const fireflies = [
    {{ bx: 48, by: 104, rx: 14, ry: 7, sp: 0.55, ph: 0.2 }},
    {{ bx: 84, by: 148, rx: 16, ry: 6, sp: 0.42, ph: 1.9 }},
    {{ bx: 126, by: 96, rx: 12, ry: 6, sp: 0.48, ph: 3.4 }},
    {{ bx: 194, by: 98, rx: 14, ry: 6, sp: 0.51, ph: 4.7 }},
    {{ bx: 248, by: 118, rx: 15, ry: 8, sp: 0.44, ph: 2.5 }},
    {{ bx: 280, by: 150, rx: 14, ry: 6, sp: 0.58, ph: 0.8 }},
    {{ bx: 30, by: 146, rx: 12, ry: 6, sp: 0.47, ph: 5.1 }},
    {{ bx: 162, by: 158, rx: 18, ry: 5, sp: 0.39, ph: 2.1 }},
  ];
  const leaves = [
    {{ x: 42, y: 58, vx: 4.5, vy: 5.2, col: '#88B488', ph: 0 }},
    {{ x: 268, y: 56, vx: -4.2, vy: 4.8, col: '#629478', ph: 2.2 }},
    {{ x: 64, y: 48, vx: 3.8, vy: 4.6, col: '#A4CC9A', ph: 4.1 }},
  ];

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function plantFrame(t, seed, isSelected) {{
    // Smooth 4-frame gentle night-breeze sway (selected specimen sways slightly livelier with sparkle)
    const rate = isSelected ? 2.0 : 1.15;
    return Math.floor((t * rate + seed) % 4);
  }}

  function drawPointer(x, y, t, isHover) {{
    const bob = reducedMotion ? 0 : Math.round(Math.sin(t * 5.0));
    const py = Math.round(y + bob);
    // Cute crisp GBA floating golden triangle pointer
    ctx.fillStyle = '#1A1816';
    ctx.fillRect(x - 4, py - 5, 9, 2);
    ctx.fillRect(x - 3, py - 3, 7, 2);
    ctx.fillRect(x - 2, py - 1, 5, 2);
    ctx.fillRect(x - 1, py + 1, 3, 1);
    ctx.fillStyle = isHover ? '#FFF5C4' : '#F8C95E';
    ctx.fillRect(x - 3, py - 4, 7, 1);
    ctx.fillRect(x - 2, py - 3, 5, 2);
    ctx.fillRect(x - 1, py - 1, 3, 1);
  }}

  function renderFrame(ts) {{
    const t = reducedMotion ? 0 : ts * 0.001;
    ctx.clearRect(0, 0, 320, 180);

    // 1. Base nocturnal courtyard
    ctx.drawImage(imgs.bg_shrine, 0, 0);

    // 2. Twinkling night stars
    for (const s of stars) {{
      const glow = 0.45 + 0.55 * Math.sin(t * 2.1 + s.p);
      ctx.fillStyle = glow > 0.72 ? 'rgba(255,248,216,0.95)' : 'rgba(218,224,248,0.5)';
      ctx.fillRect(s.x, s.y, 1, 1);
      if (glow > 0.90) {{
        ctx.fillStyle = 'rgba(255,246,204,0.38)';
        ctx.fillRect(s.x - 1, s.y, 3, 1);
        ctx.fillRect(s.x, s.y - 1, 1, 3);
      }}
    }}

    // 3. Softly breathing warm glow inside the shoji shrine window & stone lantern
    const winPulse = 0.06 + 0.05 * Math.sin(t * 2.4);
    ctx.fillStyle = 'rgba(255,214,122,' + winPulse.toFixed(3) + ')';
    ctx.fillRect(142, 78, 36, 18);
    ctx.fillRect(59, 118, 7, 5);

    // 4. 5 Live Hanging Guardian Lanterns under the eaves (swaying softly!)
    const gatesOk = DATA.gatesOk || [true, true, true, true, true];
    for (let i = 0; i < 5; i++) {{
      const sway = reducedMotion ? 0 : Math.round(Math.sin(t * 1.6 + i * 0.7) * 0.65);
      const lx = 126 + i * 17 + sway;
      const ok = gatesOk[i] !== false;
      // Halo
      ctx.fillStyle = ok ? 'rgba(255,204,98,0.16)' : 'rgba(220,76,84,0.22)';
      ctx.fillRect(lx - 4, 73, 9, 10);
      // Cord + lantern body
      ctx.fillStyle = '#3E2E26';
      ctx.fillRect(126 + i * 17, 72, 1, 3);
      ctx.fillStyle = ok ? '#F4B64A' : '#C93A48';
      ctx.fillRect(lx - 2, 75, 5, 6);
      ctx.fillStyle = ok ? '#FFF0B4' : '#FF969A';
      ctx.fillRect(lx - 1, 76, 3, 4);
    }}

    // 5. Swaying Ghibli Olive & Song Pine Canopies (4-frame breeze loop)
    const folF = Math.floor(t * 1.2) % 4;
    ctx.drawImage(imgs.foliage_frames, folF * 320, 0, 320, 180, 0, 0, 320, 180);

    // 6. Perched Shrine-Keeper Owl on the ridge (blinks & puffs!)
    const owlCyc = (t * 0.9) % 7.0;
    const owlF = owlCyc > 6.6 ? 2 : (cur === 'guardian' && owlCyc > 2.2 && owlCyc < 3.1 ? 3 : (Math.floor(t * 0.8) % 2));
    ctx.drawImage(imgs.owl, owlF * 14, 0, 14, 14, 153, 35, 14, 14);

    // 7. Tsukubai water basin gentle droplet & pixel ripple!
    const dropPhase = (t * 0.9) % 2.2;
    if (dropPhase < 0.55) {{
      const dy = Math.round(135 + dropPhase * 7);
      ctx.fillStyle = '#C8EEFA';
      ctx.fillRect(265, dy, 1, 2);
    }} else if (dropPhase < 1.3) {{
      const rr = Math.round((dropPhase - 0.55) * 8);
      ctx.fillStyle = 'rgba(218,244,252,0.55)';
      ctx.fillRect(265 - rr, 139, 1, 1);
      ctx.fillRect(265 + rr, 139, 1, 1);
      ctx.fillRect(265, 139 - Math.max(1, Math.floor(rr / 2)), 1, 1);
    }}

    // 8. Animated Potted Classical Plants & Center Scroll Table!
    const eidF = plantFrame(t, 0.2, cur === 'eidolon');
    const zhF = plantFrame(t, 1.9, cur === 'zhaohun');
    const virgF = plantFrame(t, 3.3, cur === 'virgilio');
    const tblF = Math.floor(t * 3.8) % 4;

    ctx.drawImage(imgs.eidolon, eidF * 28, 0, 28, 32, 98, 104, 28, 32);
    ctx.drawImage(imgs.zhaohun, zhF * 28, 0, 28, 32, 194, 104, 28, 32);
    ctx.drawImage(imgs.table_scroll, tblF * 48, 0, 48, 28, 136, 115, 48, 28);
    ctx.drawImage(imgs.virgilio, virgF * 28, 0, 28, 32, 218, 127, 28, 32);

    // 9. Tiny drifting olive & pine leaves in the night breeze
    if (!reducedMotion) {{
      for (const lf of leaves) {{
        const lt = (t * 0.45 + lf.ph) % 5.5;
        const lx = Math.round(lf.x + lt * lf.vx + Math.sin(lt * 2.6) * 4);
        const ly = Math.round(lf.y + lt * lf.vy);
        if (ly < 166) {{
          ctx.fillStyle = lf.col;
          ctx.fillRect(lx, ly, 2, 1);
        }}
      }}
    }}

    // 10. Warm Ghibli Golden Fireflies (Hotaru!) floating peacefully across the garden
    for (const f of fireflies) {{
      const fx = Math.round(f.bx + Math.cos(t * f.sp + f.ph) * f.rx);
      const fy = Math.round(f.by + Math.sin(t * f.sp * 1.3 + f.ph) * f.ry);
      const pulse = 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(t * 2.8 + f.ph * 2.0));
      if (pulse > 0.35) {{
        ctx.fillStyle = 'rgba(255,234,132,' + (pulse * 0.32).toFixed(2) + ')';
        ctx.fillRect(fx - 1, fy - 1, 3, 3);
        ctx.fillStyle = 'rgba(255,248,186,' + pulse.toFixed(2) + ')';
        ctx.fillRect(fx, fy, 1, 1);
      }}
    }}

    // 11. Selection / hover GBA floating golden pointer above the active resident
    const selSt = stations[cur];
    if (selSt && selSt.px_anchor) {{
      drawPointer(selSt.px_anchor[0], selSt.px_anchor[1], t, false);
    }}
    if (hoverId && hoverId !== cur && stations[hoverId]) {{
      const hSt = stations[hoverId];
      drawPointer(hSt.px_anchor[0], hSt.px_anchor[1], t, true);
    }}

    if (!reducedMotion) requestAnimationFrame(renderFrame);
  }}

  function startLoop() {{
    requestAnimationFrame(renderFrame);
  }}

  function hitTest(evt) {{
    const rect = canvas.getBoundingClientRect();
    const px = (evt.clientX - rect.left) * (320 / rect.width);
    const py = (evt.clientY - rect.top) * (180 / rect.height);
    for (const id of ['virgilio', 'eidolon', 'zhaohun', 'scroll', 'guardian']) {{
      const hb = stations[id].hitbox;
      if (px >= hb[0] && px <= hb[0] + hb[2] && py >= hb[1] && py <= hb[1] + hb[3]) return id;
    }}
    return null;
  }}

  canvas.addEventListener('mousemove', e => {{
    hoverId = hitTest(e);
    canvas.style.cursor = hoverId ? 'pointer' : 'default';
  }});
  canvas.addEventListener('mouseleave', () => {{ hoverId = null; }});
  canvas.addEventListener('click', e => {{
    const hit = hitTest(e);
    if (hit) {{
      selectStation(hit);
      if (reducedMotion) renderFrame(0);
    }}
  }});
}})();
</script>
</body>
</html>
"""
    out = SITE_SHRINE / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"Published living Ghibli pixel-art Shrine page -> {out}")
    return out


if __name__ == "__main__":
    render_shrine()
