"""Auto-generate the live Shrine status page (`ordos/site/symposion/shrine/index.html`)
in the Symposion × cute/acc (kami/acc · anime-Shinto GBA) aesthetic:
  - Deep twilight Tea-Observatory hero framing the live 384x216 Vintage GBA pixel canvas
    (Athena-Miko, Eidolon, Zhaohun, Virgilio, Shared Scroll Table — ONLY currently live models)
  - Inspector Folio with round vermilion/jade hanko gate seals (隔離 · BPC · 仁 · 純度 · 無漏)
  - Live GBA Spirit Vitality (Tamagotchi stat bars) fed directly from `guardian/ledger.jsonl`
  - Interactive Daily Omikuji Fortune Drawer (`guardian/scroll.jsonl`) paired with the
    Collectible Goshuin promotion seal card (`goshuin_zhaohun.jpg`)
  - Warm kozo-washi Shared Scroll archive, 5-Gate Audit Ledger, Monthly RSA Drift table,
    Latest Nightly Symposium transcript, and Neko Athena-Miko Shrine-Keeper portrait card.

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
            "candidate_id": latest_rec.get("candidate_id") or active.get("active_run") or "—",
            "promotions": len(active.get("history", [])),
            "total_exp": len(exps),
            "nominated": nom,
            "latest_promoted": bool(latest_rec.get("promoted", False)),
            "latest_ts": latest_rec.get("timestamp_utc", "")[:16].replace("T", " "),
            "bpc": gates_by.get("bpc_fidelity", {}).get("observed", "—"),
            "bpc_num": m.get("bpc", "—"),
            "leaks": m.get("verbatim_leaks", 0),
            "quarantine": gates_by.get("quarantine", {}).get("observed", "—"),
            "purity": gates_by.get("purity_and_voice", {}).get("observed", "—"),
            "jev": f"{m.get('jev_answers', 0):.3f} ({m.get('jev_pass', 0)}/20)" if m else "—",
            "metrics": m,
            "gate_pips": [
                {"code": "隔離", "short": "Q", "label": "Quarantine", "ok": bool(gates_by.get("quarantine", {}).get("passed", True)), "val": gates_by.get("quarantine", {}).get("observed", "—")},
                {"code": "BPC", "short": "BPC", "label": "Holdout BPC", "ok": bool(gates_by.get("bpc_fidelity", {}).get("passed", True)), "val": gates_by.get("bpc_fidelity", {}).get("observed", "—")},
                {"code": "仁", "short": "JEV", "label": "TypeSafe Jev", "ok": bool(gates_by.get("typesafe_jev", {}).get("passed", True)), "val": f"{m.get('jev_answers', 0):.3f} ({m.get('jev_pass', 0)}/20)" if m else "—"},
                {"code": "純度", "short": "PUR", "label": "Purity / Chan", "ok": bool(gates_by.get("purity_and_voice", {}).get("passed", True)), "val": gates_by.get("purity_and_voice", {}).get("observed", "—")},
                {"code": "無漏", "short": "0L", "label": "Verbatim Leaks", "ok": bool(gates_by.get("verbatim_leakage", {}).get("passed", True)), "val": gates_by.get("verbatim_leakage", {}).get("observed", "0")},
            ],
        }

    # Latest nightly session
    g_sessions = sorted((SYMP / "sessions/guardian").glob("guardian_cycle_*.jsonl"))
    latest_rows: list[dict[str, Any]] = []
    latest_name = ""
    if g_sessions:
        latest_name = g_sessions[-1].stem
        latest_rows = [json.loads(l) for l in g_sessions[-1].read_text(encoding="utf-8").splitlines() if l.strip()]

    latest_quote: dict[str, dict[str, str]] = {"eidolon": {}, "zhaohun": {}, "mugen": {}, "guest": {}}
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
            "kicker": "Attic Owl & Red-Figure Olive Amphora · Ancient Greek ≤ 610 CE · 975M Qwen3",
            "verdict": "Promoted last night" if shades_info["eidolon"]["latest_promoted"] else "Holding active adapter",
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
            "cta_label": "Read full symposium transcript",
            "px_anchor": [80, 130],
            "hitbox": [56, 132, 48, 48],
        },
        "zhaohun": {
            "id": "zhaohun",
            "tab": "Zhaohun",
            "name": "Zhaohun",
            "native": "招魂",
            "kicker": "Celadon Song Dragon & Jade Bamboo Penjing · Classical Chinese ≤ 1279 CE · 1.36B Qwen3",
            "verdict": "Promoted last night" if shades_info["zhaohun"]["latest_promoted"] else "Holding active adapter",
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
            "cta_label": "Read full symposium transcript",
            "px_anchor": [201, 124],
            "hitbox": [172, 126, 56, 52],
        },
        "scroll": {
            "id": "scroll",
            "tab": "Scroll",
            "name": "Shared Shrine Scroll",
            "native": "μνήμη · 札記",
            "kicker": "Cedar Offering Table · Bilingual Memory Scroll, Oil Lamp & Apple Candies",
            "verdict": f"{len(scroll)} inscriptions archived",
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
            "cta_href": "#omikuji",
            "cta_label": "Draw a Daily Omikuji slip",
            "px_anchor": [136, 164],
            "hitbox": [102, 166, 68, 38],
        },
        "guardian": {
            "id": "guardian",
            "tab": "Athena-Miko",
            "name": "Shrine-Keeper Guardian",
            "native": "アテナ巫女 · φρόνησις",
            "kicker": "Five-Lantern Tea Pavilion · Neko Athena-Miko · 5 Hard Gates + 35% Replay",
            "verdict": f"{total_promos} / {len(ledger)} candidates promoted",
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
            "cta_label": "Inspect 5-gate audit ledger",
            "px_anchor": [136, 105],
            "hitbox": [108, 86, 56, 68],
        },
        "mugen": {
            "id": "mugen",
            "tab": "Mugen",
            "name": "Mugen",
            "native": "夢幻 · 日本 ≤ 1867",
            "kicker": "Kitsune with Ko-omote Noh Mask & Crimson Maple Bonsai · Pre-Meiji Japanese ≤ 1867 · 931M Qwen3.5 Hybrid",
            "verdict": "Live nightly Noh/Zen voice" if latest_quote["mugen"].get("text") else "Resident Pre-Meiji voice",
            "verdict_pass": True,
            "pips": [
                {"code": "隔離", "short": "Q", "label": "Quarantine", "ok": True, "val": "8/8 pre-1867"},
                {"code": "純度", "short": "PUR", "label": "Lexical Purity", "ok": True, "val": "100% bungo"},
                {"code": "能", "short": "NOH", "label": "Protected Voice", "ok": True, "val": "Zeami / Zen"},
                {"code": "鍵", "short": "KEY", "label": "Cross-Arch Key", "ok": True, "val": "8/8 p≤0.0014"},
                {"code": "素", "short": "0S", "label": "Pure Base", "ok": True, "val": "0% synth"},
            ],
            "rows": [
                ("Hugging Face", "ordos-research/nekyia-mugen (pure base + chat/)"),
                ("Architecture", "931M Qwen3.5 3:1 Gated DeltaNet + Gated Attn"),
                ("Corpus", "253.5M unique pre-1867 tokens (Zeami, Noh, Edo canon)"),
                ("Cross-Arch Key", "Log 013: 8/8 Softmax ↔ DeltaNet + 3-Way Atlas"),
            ],
            "quote_lang": "ja",
            "quote_label": "Latest Pre-Meiji Noh/Zen reflection",
            "quote_orig": latest_quote["mugen"].get("text", "露深き野もせの草を打拂ひ、夕の露に宿る月影。"),
            "quote_en": latest_quote["mugen"].get("en", "Brushing aside the dew-laden grasses across the autumn plain, moonlight lodges in the evening dew."),
            "cta_href": "/symposion/log-013/",
            "cta_label": "Read Log 013 & 3-Way Meaning Atlas",
            "px_anchor": [206, 174],
            "hitbox": [184, 174, 44, 38],
        },
        "virgilio": {
            "id": "virgilio",
            "tab": "Virgilio",
            "name": "Virgilio",
            "native": "Latin ≤ 1450",
            "kicker": "Florentine Goldfinch & Tuscan Lemon Urn · Medieval Latin & Trecento Italian · 894M",
            "verdict": "Visiting third vertex",
            "verdict_pass": True,
            "pips": [],
            "rows": [
                ("Hugging Face", "ordos-research/nekyia-virgilio (base/ & ft-AB50)"),
                ("Symposium role", "Three-Shrine Triangle (Log 009) & Plato's Key (Log 011)"),
                ("Plato's Key", "GRC → LA +0.237 nats (p=0.0086); pure-base n=288 replicated"),
                ("Nightly loop", "Overlook terrace bench (frozen checkpoint)"),
            ],
            "quote_lang": "it",
            "quote_label": "Three-Shrine Triangle (Turn 6)",
            "quote_orig": "Adunque la perfetta pietà e la somma fede fa tutto quello che bisogna al cristiano, ed eziandio il semplice ed il puro amore.",
            "quote_en": "Therefore perfect piety and utmost faith accomplish everything needed—and likewise simple, pure love.",
            "cta_href": "/symposion/log-011/",
            "cta_label": "Read Log 011: Plato's Key",
            "px_anchor": [252, 144],
            "hitbox": [230, 146, 44, 48],
        },
    }

    default_id = "eidolon" if shades_info["eidolon"]["latest_promoted"] else ("zhaohun" if shades_info["zhaohun"]["latest_promoted"] else "scroll")

    # Build Live Tamagotchi Spirit Vitality cards (ONLY Eidolon + Zhaohun from real ledger.jsonl)
    # Harmonious monochrome tonal ramp per spirit (Aegean Slate for Eidolon, Song Jade for Zhaohun;
    # vermilion ONLY if a metric drops below passing threshold — zero rainbow clash!)
    def _build_vitality_card(sh: str, title: str, native: str, subtitle: str, ramp: tuple[str, str, str, str]) -> str:
        info = shades_info[sh]
        m = info["metrics"] or {}
        ren_pct = int(round(float(m.get("jev_answers", 0)) * 100))
        pur_clean = int(m.get("purity_clean", 0))
        pur_tot = max(1, int(m.get("purity_total", 20)))
        pur_pct = int(round(pur_clean / pur_tot * 100))
        q_clean = int(m.get("quarantine_clean", 0))
        q_tot = max(1, int(m.get("quarantine_total", 1)))
        q_pct = int(round(q_clean / q_tot * 100))
        if sh == "zhaohun":
            ch_clean = int(m.get("chan_clean", 0))
            ch_tot = max(1, int(m.get("chan_total", 3)))
            extra_lbl = "禪 Chan"
            extra_pct = int(round(ch_clean / ch_tot * 100))
            extra_val = f"{ch_clean}/{ch_tot}"
        else:
            alive_pct = int(round(float(m.get("jev_alive", 0)) * 100))
            extra_lbl = "生命 Alive"
            extra_pct = alive_pct
            extra_val = f"{alive_pct}%"

        c0 = ramp[0] if ren_pct >= 50 else "#C7382A"
        c1 = ramp[1] if pur_pct >= 80 else "#C7382A"
        c2 = ramp[2] if q_pct == 100 else "#C7382A"
        c3 = ramp[3] if extra_pct >= 50 else "#C7382A"

        stamp_cls = "tama-stamp is-pass" if info["latest_promoted"] else "tama-stamp is-held"
        stamp_txt = "5/5 合格 Promoted" if info["latest_promoted"] else "保留 Held"
        return f"""<article class="tama-card">
  <div class="tama-head">
    <div>
      <h3 class="tama-title">{_esc(title)} <span class="tama-native">{_esc(native)}</span></h3>
      <p class="tama-sub">{_esc(subtitle)}</p>
    </div>
    <span class="{stamp_cls}">{stamp_txt}</span>
  </div>
  <div class="tama-meters">
    <div class="tama-row">
      <span class="tama-lbl">仁 Ren / Jev</span>
      <div class="tama-track"><div class="tama-fill" style="width:{ren_pct}%;background:{c0};"></div></div>
      <span class="tama-val num">{ren_pct}%</span>
    </div>
    <div class="tama-row">
      <span class="tama-lbl">清 Purity</span>
      <div class="tama-track"><div class="tama-fill" style="width:{pur_pct}%;background:{c1};"></div></div>
      <span class="tama-val num">{pur_clean}/{pur_tot}</span>
    </div>
    <div class="tama-row">
      <span class="tama-lbl">隔離 Quar.</span>
      <div class="tama-track"><div class="tama-fill" style="width:{q_pct}%;background:{c2};"></div></div>
      <span class="tama-val num">{q_clean}/{q_tot}</span>
    </div>
    <div class="tama-row">
      <span class="tama-lbl">{extra_lbl}</span>
      <div class="tama-track"><div class="tama-fill" style="width:{extra_pct}%;background:{c3};"></div></div>
      <span class="tama-val num">{extra_val}</span>
    </div>
  </div>
  <div class="tama-foot">
    <span>BPC <code>{_esc(info['bpc_num'])}</code></span>
    <span>Leaks <code>{_esc(info['leaks'])}</code></span>
    <span>Promotions <strong>{info['promotions']}</strong></span>
    <span>Run <code>{_esc(str(info['active_run'])[-15:])}</code></span>
  </div>
</article>"""

    vitality_html = (
        _build_vitality_card("eidolon", "Eidolon", "εἴδωλον", "Attic Owl · Ancient Greek ≤ 610 CE · 975M", ("#29526D", "#356787", "#437B9E", "#568EB0"))
        + _build_vitality_card("zhaohun", "Zhaohun", "招魂", "Song Celadon Dragon · Classical Chinese ≤ 1279 CE · 1.36B", ("#255E47", "#2F7558", "#3B8B6A", "#4FA07E"))
    )

    scroll_html = []
    for idx, entry in enumerate(reversed(scroll), 1):
        num = len(scroll) - idx + 1
        scroll_html.append(
            f"""<div class="scroll-card">
  <div class="sc-meta"><span class="sc-stamp">札記 #{num}</span> <span>{_esc(entry['session_id'])}</span> <span>{_esc(entry['timestamp_utc'][:10])}</span></div>
  <p class="grc" lang="grc">{_esc(entry['grc_note'])}</p>
  <p class="zh" lang="lzh">{_esc(entry['zh_note'])}</p>
  <p class="sc-en"><em>&ldquo;{_esc(entry['english_summary'])}&rdquo;</em></p>
</div>"""
        )

    ledger_rows = []
    for rec in reversed(ledger):
        badge = '<span class="badge-pass">Promoted</span>' if rec.get("promoted") else '<span class="badge-fail">Held</span>'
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
    <h2 class="sec-head" id="rsa-drift">Monthly Longitudinal RSA Drift <span class="sec-jp">表現距離</span></h2>
    <p class="sec-lead">48-concept isolated single-word RSA (depth 50%) and LOO Procrustes retrieval (depth 75%) between active Eidolon and Zhaohun adapters, logged every 28 days (<a href="/symposion/shrine/rsa_drift.jsonl" download>rsa_drift.jsonl</a>).</p>
    <div class="table-wrap shrine-table-wrap">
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
        cls = (
            "turn-card zhaohun" if sp == "zhaohun"
            else ("turn-card mugen" if sp == "mugen" else ("turn-card guest" if sp == "guest" else "turn-card eidolon"))
        )
        lang = r.get("lang", "")
        sc_cls = "grc" if lang == "grc" else ("zh" if lang in ("zh", "ja") else "")
        lbl = f"Turn {r.get('turn_index', 0)} · {sp.title()}"
        if sp == "guest":
            lbl += " (Athena-Miko Shrine-Keeper)"
        elif sp == "mugen":
            lbl += " (夢幻 · Pre-Meiji ≤1867 Noh/Zen)"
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
            "scrollEntries": [
                {
                    "num": i + 1,
                    "date": str(e.get("timestamp_utc", ""))[:10],
                    "topic": e.get("topic_en", ""),
                    "grc": e.get("grc_note", ""),
                    "zh": e.get("zh_note", ""),
                    "en": e.get("english_summary", ""),
                }
                for i, e in enumerate(scroll)
            ],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Nightly Shrine — Symposion — Ordos Research</title>
<meta name="description" content="Living 2004 GBA pixel-art Celestial Tea-Observatory Shrine for Ordos Symposion: Eidolon, Zhaohun, Virgilio, Neko Athena-Miko Shrine-Keeper, Daily Omikuji, Goshuin seals, and 5-gate Guardian audit ledger.">
<meta property="og:image" content="https://ordosresearch.com/symposion/shrine/assets/banner_kami_acc.jpg">
<link rel="canonical" href="https://ordosresearch.com/symposion/shrine/">
<link rel="alternate" type="application/rss+xml" title="Symposion Research Journal" href="/symposion/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
<link rel="stylesheet" href="/style.css">
<style>
:root {{
  --shrine-night: #171F3B;
  --shrine-night-deep: #10162C;
  --shrine-washi: #F6EFE1;
  --shrine-card: #FFFBF2;
  --shrine-ink: #211B18;
  --shrine-muted: #5A5147;
  --shrine-vermilion: #C7382A;
  --shrine-vermilion-soft: #FCECE9;
  --shrine-gold: #E6A93B;
  --shrine-jade: #2F7A5B;
  --shrine-aegean: #2F6386;
  --shrine-line: #DDD2BE;
}}

html, body {{
  background: var(--shrine-washi);
  color: var(--shrine-ink);
}}

body {{
  background-image: radial-gradient(rgba(33, 27, 24, 0.045) 1px, transparent 0);
  background-size: 18px 18px;
}}

/* Warm washi top-rail with vermilion torii border */
.top-rail {{
  background: var(--shrine-washi);
  border-bottom: 2.5px solid var(--shrine-vermilion);
}}

/* ============================================================
   BAND 0: SONG-ENCAUSTIC SYMPOSION / KAMI/ACC HERO BANNER
   ============================================================ */
.banner-band {{
  padding: 24px 0 26px;
  border-bottom: 2px solid var(--shrine-ink);
  background: var(--shrine-washi);
}}
.banner-top {{
  max-width: 960px;
  margin: 0 auto 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  font-family: var(--ui);
  font-size: 0.8rem;
  color: var(--shrine-muted);
}}
.banner-frame {{
  max-width: 960px;
  margin: 0 auto;
  border: 2px solid var(--shrine-ink);
  box-shadow: 6px 6px 0 var(--shrine-ink);
  border-radius: 8px;
  overflow: hidden;
  background: #F4ECD9;
}}
.banner-frame img {{
  display: block;
  width: 100%;
  height: auto;
}}
.banner-caption {{
  max-width: 960px;
  margin: 14px auto 0;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 18px;
  flex-wrap: wrap;
}}
.banner-caption p {{
  margin: 0;
  max-width: 68ch;
  font-size: 1.02rem;
  line-height: 1.54;
  color: var(--shrine-muted);
}}
.banner-pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--ui);
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--shrine-vermilion);
  background: var(--shrine-vermilion-soft);
  border: 1.5px solid var(--shrine-vermilion);
  border-radius: 999px;
  padding: 2px 10px;
}}

/* ============================================================
   BAND 1: TWILIGHT TEA-OBSERVATORY HERO + LIVE GBA STAGE
   ============================================================ */
.shrine-night-band {{
  background: linear-gradient(180deg, #121830 0%, #1A2344 58%, #212C52 100%);
  color: #F6EFE1;
  border-bottom: 4px solid var(--shrine-vermilion);
  padding: 28px 0 40px;
  position: relative;
}}
.shrine-night-band a {{
  color: #F6D888;
  border-bottom-color: rgba(246, 216, 136, 0.45);
}}
.shrine-night-band a:hover {{
  color: #FFF6D6;
  border-bottom-color: #FFF6D6;
}}

.shrine-head {{
  max-width: 900px;
  margin: 0 auto 20px;
}}
.shrine-crumbs {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  font-family: var(--ui);
  font-size: 0.8rem;
  color: #C4CCE4;
  margin: 0 0 10px;
}}
.kami-pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--ui);
  font-size: 0.74rem;
  font-weight: 700;
  color: #FFE4A0;
  background: rgba(199, 56, 42, 0.28);
  border: 1px solid rgba(242, 139, 126, 0.75);
  border-radius: 999px;
  padding: 2px 10px;
}}
.shrine-title {{
  margin: 0 0 8px;
  font-family: var(--display);
  font-weight: 700;
  font-size: clamp(2.2rem, 4.8vw, 3.5rem);
  line-height: 0.96;
  letter-spacing: -0.02em;
  color: #FFFBF2;
}}
.shrine-title .ns {{
  font-weight: 400;
  font-size: 0.56em;
  color: #F7C968;
  margin-left: 8px;
}}
.shrine-dek {{
  margin: 0;
  max-width: 68ch;
  font-size: 1.05rem;
  line-height: 1.56;
  color: #D7DEF0;
}}

.shrine-stage {{
  max-width: 900px;
  margin: 0 auto;
}}
.pixel-window {{
  background: var(--shrine-night-deep);
  border: 2.5px solid #0B0E1B;
  box-shadow: 0 14px 36px rgba(6, 9, 20, 0.55), 5px 5px 0 rgba(199, 56, 42, 0.88);
  border-radius: 8px;
  overflow: hidden;
}}
.pixel-topbar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 9px 14px;
  background: #1E274A;
  border-bottom: 1.5px solid #0E1328;
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.75rem;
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
  box-shadow: 0 0 7px #7BD48E;
}}
.canvas-wrap {{
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #10162C;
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
  padding: 10px 14px;
  background: var(--shrine-washi);
  border-top: 2px solid var(--shrine-ink);
  flex-wrap: wrap;
}}
.shrine-tabs {{
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}}
.shrine-tab {{
  font-family: var(--ui);
  font-size: 0.78rem;
  font-weight: 700;
  padding: 6px 11px;
  border: 1.5px solid var(--shrine-ink);
  border-radius: 5px;
  background: var(--shrine-card);
  color: var(--shrine-ink);
  cursor: pointer;
}}
.shrine-tab:hover {{
  background: #EDE3CF;
}}
.shrine-tab.is-active {{
  background: var(--shrine-night);
  color: #FFE4A0;
}}
.shrine-tab.is-candy {{
  background: var(--shrine-vermilion);
  color: #FFFBF2;
  border-color: var(--shrine-ink);
}}
.shrine-tab.is-candy:hover {{
  background: #D94637;
}}
.pixel-meta {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.72rem;
  color: var(--shrine-muted);
}}

/* Inspector Folio sitting inside twilight band as warm lit shoji paper */
.folio-card {{
  margin-top: 16px;
  background: var(--shrine-card);
  color: var(--shrine-ink);
  border: 2px solid var(--shrine-ink);
  box-shadow: 5px 5px 0 #0B0E1B;
  border-radius: 8px;
  padding: 20px 24px 22px;
  display: grid;
  grid-template-columns: minmax(260px, 1fr) minmax(260px, 1.05fr);
  gap: 24px;
  align-items: start;
}}
.folio-card a {{
  color: var(--shrine-ink);
  border-bottom-color: var(--shrine-vermilion);
}}
.folio-kicker {{
  font-family: var(--ui);
  font-size: 0.77rem;
  font-weight: 600;
  color: var(--shrine-muted);
  margin: 0 0 4px;
}}
.folio-title {{
  font-family: var(--display);
  font-size: 1.62rem;
  font-weight: 700;
  color: var(--shrine-ink);
  margin: 0 0 8px;
  line-height: 1.1;
}}
.folio-title span {{
  font-weight: 400;
  color: var(--shrine-vermilion);
  margin-left: 7px;
  font-size: 1.08rem;
}}
.folio-verdict {{
  display: inline-block;
  font-family: var(--ui);
  font-size: 0.74rem;
  font-weight: 700;
  padding: 3px 10px;
  margin-bottom: 14px;
  border-radius: 4px;
  background: var(--shrine-jade);
  color: #FFFBF2;
  border: 1px solid var(--shrine-ink);
}}
.folio-verdict.is-held {{
  background: var(--shrine-vermilion);
}}

/* Round vermilion/jade Hanko gate seals (echoing the collectible Goshuin card!) */
.gate-strip {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 8px;
  margin: 0 0 14px;
}}
.gate-pip {{
  text-align: center;
  font-family: var(--ui);
}}
.gate-pip .gp-seal {{
  width: 42px;
  height: 42px;
  margin: 0 auto 4px;
  border-radius: 50%;
  border: 2px solid var(--shrine-vermilion);
  background: #FFF6F3;
  color: var(--shrine-vermilion);
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: "Songti TC", "Hiragino Mincho ProN", var(--ui), serif;
  font-weight: 800;
  font-size: 0.78rem;
  line-height: 1;
  box-shadow: inset 0 0 0 1.5px rgba(199, 56, 42, 0.22);
}}
.gate-pip.is-fail .gp-seal {{
  background: var(--shrine-vermilion);
  color: #FFFBF2;
}}
.gate-pip .gp-val {{
  display: block;
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.63rem;
  color: var(--shrine-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

.folio-dl {{
  margin: 0;
  border-top: 1px solid var(--shrine-line);
}}
.folio-dl div {{
  display: grid;
  grid-template-columns: 114px 1fr;
  gap: 8px;
  padding: 6px 0;
  border-bottom: 1px solid #EAE0CE;
  font-size: 0.85rem;
}}
.folio-dl dt {{
  font-family: var(--ui);
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--shrine-muted);
}}
.folio-dl dd {{
  margin: 0;
  color: var(--shrine-ink);
  word-break: break-word;
}}
.folio-quote {{
  border-left: 3.5px solid var(--shrine-vermilion);
  background: var(--shrine-washi);
  border-radius: 0 6px 6px 0;
  padding: 13px 16px;
  margin: 0 0 14px;
}}
.folio-quote .fq-lbl {{
  font-family: var(--ui);
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--shrine-vermilion);
  margin-bottom: 5px;
}}
.folio-quote .fq-orig {{
  margin: 0 0 7px;
  font-size: 1.03rem;
  white-space: pre-line;
  color: var(--shrine-ink);
}}
.folio-quote .fq-en {{
  margin: 0;
  font-size: 0.9rem;
  color: var(--shrine-muted);
  font-style: italic;
}}
.folio-cta {{
  display: inline-block;
  font-family: var(--ui);
  font-size: 0.82rem;
  font-weight: 700;
  color: var(--shrine-ink);
  border: 1.5px solid var(--shrine-ink);
  border-radius: 5px;
  background: var(--shrine-washi);
  padding: 7px 13px;
  box-shadow: 3px 3px 0 var(--shrine-ink);
}}
.folio-cta:hover {{
  background: var(--shrine-vermilion);
  color: #FFFBF2;
  border-color: var(--shrine-ink);
}}

/* ============================================================
   BAND 2: LIVE GBA SPIRIT VITALITY (TAMAGOTCHI STAT BARS)
   ============================================================ */
.shrine-section {{
  padding: 36px 0 6px;
}}
.shrine-sec-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin: 0 0 14px;
  padding-bottom: 8px;
  border-bottom: 2px solid var(--shrine-ink);
}}
.shrine-sec-head h2 {{
  margin: 0;
  font-family: var(--display);
  font-weight: 700;
  font-size: clamp(1.55rem, 2.5vw, 2.05rem);
  line-height: 1.05;
  color: var(--shrine-ink);
}}
.sec-jp {{
  font-family: "Songti TC", "Hiragino Mincho ProN", serif;
  font-weight: 500;
  font-size: 0.62em;
  color: var(--shrine-vermilion);
  margin-left: 8px;
}}
.sec-note {{
  font-family: var(--ui);
  font-size: 0.82rem;
  color: var(--shrine-muted);
}}

.tama-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
}}
.tama-card {{
  background: var(--shrine-card);
  border: 2px solid var(--shrine-ink);
  box-shadow: 5px 5px 0 var(--shrine-ink);
  border-radius: 8px;
  padding: 18px 20px;
}}
.tama-head {{
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  margin-bottom: 14px;
}}
.tama-title {{
  margin: 0 0 2px;
  font-family: var(--display);
  font-size: 1.4rem;
  font-weight: 700;
  line-height: 1.1;
}}
.tama-native {{
  font-weight: 400;
  color: var(--shrine-vermilion);
  font-size: 0.84em;
  margin-left: 5px;
}}
.tama-sub {{
  margin: 0;
  font-family: var(--ui);
  font-size: 0.78rem;
  color: var(--shrine-muted);
}}
.tama-stamp {{
  font-family: var(--ui);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 999px;
  white-space: nowrap;
  border: 1.5px solid;
}}
.tama-stamp.is-pass {{
  background: #E2F3EA;
  color: var(--shrine-jade);
  border-color: var(--shrine-jade);
}}
.tama-stamp.is-held {{
  background: var(--shrine-vermilion-soft);
  color: var(--shrine-vermilion);
  border-color: var(--shrine-vermilion);
}}
.tama-meters {{
  display: flex;
  flex-direction: column;
  gap: 9px;
}}
.tama-row {{
  display: grid;
  grid-template-columns: 98px 1fr 54px;
  align-items: center;
  gap: 10px;
  font-family: var(--ui);
  font-size: 0.8rem;
}}
.tama-lbl {{
  font-weight: 600;
  color: var(--shrine-ink);
}}
.tama-track {{
  height: 13px;
  background: #EAE0CE;
  border: 1.5px solid var(--shrine-ink);
  border-radius: 4px;
  overflow: hidden;
  box-shadow: inset 0 1px 0 rgba(0, 0, 0, 0.08);
}}
.tama-fill {{
  height: 100%;
  border-right: 1.5px solid rgba(33, 27, 24, 0.35);
}}
.tama-val {{
  text-align: right;
  font-weight: 700;
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.76rem;
}}
.tama-foot {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px dashed var(--shrine-line);
  font-family: var(--ui);
  font-size: 0.76rem;
  color: var(--shrine-muted);
}}

/* ============================================================
   BAND 3: SHRINE RITUALS — DAILY OMIKUJI & COLLECTIBLE GOSHUIN
   ============================================================ */
.rituals-grid {{
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(260px, 0.75fr);
  gap: 24px;
  align-items: stretch;
}}
.omikuji-card {{
  background: var(--shrine-card);
  border: 2px solid var(--shrine-ink);
  box-shadow: 5px 5px 0 var(--shrine-ink);
  border-radius: 8px;
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.omikuji-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}}
.omikuji-top h3 {{
  margin: 0;
  font-family: var(--display);
  font-size: 1.38rem;
  font-weight: 700;
}}
.omikuji-paper {{
  background: #FFFDF7;
  border: 2px solid var(--shrine-vermilion);
  box-shadow: inset 0 0 0 3px #FFFDF7, inset 0 0 0 4.5px rgba(199, 56, 42, 0.32);
  border-radius: 6px;
  padding: 18px 20px;
}}
.omikuji-rank {{
  display: inline-block;
  border: 2px solid var(--shrine-vermilion);
  color: var(--shrine-vermilion);
  font-family: "Songti TC", "Hiragino Mincho ProN", var(--ui), serif;
  font-weight: 800;
  font-size: 1.02rem;
  padding: 2px 10px;
  border-radius: 4px;
  background: #FFF6F3;
}}
.omikuji-topic {{
  font-family: var(--ui);
  font-size: 0.82rem;
  color: var(--shrine-muted);
  margin: 10px 0 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid #EAE0CE;
}}
.omikuji-verse {{
  margin: 0 0 8px;
  font-size: 1.06rem;
  line-height: 1.56;
}}
.omikuji-gloss {{
  margin: 12px 0 0;
  padding-top: 10px;
  border-top: 1px dashed var(--shrine-line);
  font-style: italic;
  color: var(--shrine-muted);
  font-size: 0.96rem;
}}
.omikuji-foot {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px dashed var(--shrine-line);
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.72rem;
  color: var(--shrine-muted);
}}

.goshuin-card {{
  background: var(--shrine-card);
  border: 2px solid var(--shrine-ink);
  box-shadow: 5px 5px 0 var(--shrine-ink);
  border-radius: 8px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}}
.goshuin-img-btn {{
  display: block;
  padding: 0;
  border: 0;
  background: #EFE7D6;
  cursor: zoom-in;
  position: relative;
}}
.goshuin-img-btn img {{
  display: block;
  width: 100%;
  height: auto;
}}
.zoom-badge {{
  position: absolute;
  right: 10px;
  bottom: 10px;
  background: rgba(23, 31, 59, 0.86);
  color: #FFE4A0;
  font-family: var(--ui);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 4px;
}}
.goshuin-cap {{
  padding: 13px 16px 15px;
  border-top: 1.5px solid var(--shrine-line);
}}
.goshuin-cap h3 {{
  margin: 0 0 4px;
  font-family: var(--display);
  font-size: 1.18rem;
  font-weight: 700;
}}
.goshuin-cap p {{
  margin: 0;
  font-size: 0.88rem;
  line-height: 1.48;
  color: var(--shrine-muted);
}}

/* ============================================================
   BAND 4: ARCHIVE (SCROLL, LEDGER, RSA, SYMPOSIUM, MARGINALIA)
   ============================================================ */
.doc-grid {{
  padding-top: 38px;
}}
.sec-head {{
  border-bottom: 2px solid var(--shrine-ink);
  color: var(--shrine-ink);
}}
.sec-lead {{
  font-size: 0.96rem;
  color: var(--shrine-muted);
  margin: -8px 0 14px;
}}
.scroll-card {{
  border: 1.5px solid var(--shrine-ink);
  border-left: 5px solid var(--shrine-vermilion);
  border-radius: 6px;
  background: var(--shrine-card);
  box-shadow: 4px 4px 0 var(--shrine-ink);
  padding: 14px 18px;
  margin: 14px 0;
  max-width: 70ch;
}}
.scroll-card .sc-meta {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-family: var(--ui);
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--shrine-muted);
  margin-bottom: 8px;
}}
.scroll-card .sc-stamp {{
  background: var(--shrine-vermilion-soft);
  color: var(--shrine-vermilion);
  border: 1px solid var(--shrine-vermilion);
  border-radius: 4px;
  padding: 1px 7px;
  font-weight: 700;
}}
.scroll-card p {{ margin: 0 0 6px; }}
.scroll-card .sc-en {{ font-size: 0.94rem; color: var(--shrine-muted); margin-bottom: 0; }}

.shrine-table-wrap {{
  background: var(--shrine-card);
  border: 2px solid var(--shrine-ink);
  box-shadow: 4px 4px 0 var(--shrine-ink);
  border-radius: 8px;
  overflow-x: auto;
}}
.shrine-table-wrap .data-table {{
  margin: 0;
  background: transparent;
}}
.shrine-table-wrap .data-table th {{
  background: #EDE3CF;
  color: var(--shrine-ink);
  border-bottom: 1.5px solid var(--shrine-ink);
}}
.shrine-table-wrap .data-table td {{
  border-bottom-color: #E7DCC8;
}}
.badge-pass {{
  display: inline-block;
  font-family: var(--ui);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 4px;
  background: var(--shrine-jade);
  color: #FFFBF2;
}}
.badge-fail {{
  display: inline-block;
  font-family: var(--ui);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 4px;
  background: var(--shrine-vermilion);
  color: #FFFBF2;
}}

.turn-card {{
  border: 1.5px solid var(--shrine-line);
  border-left: 4px solid var(--shrine-aegean);
  border-radius: 6px;
  background: var(--shrine-card);
  padding: 12px 16px;
  margin: 12px 0;
  max-width: 70ch;
}}
.turn-card.zhaohun {{ border-left-color: var(--shrine-jade); }}
.turn-card.mugen {{ border-left-color: #2F4B8F; background: #F5F7FC; }}
.turn-card.guest {{ border-left-color: var(--shrine-vermilion); background: #FBF4E6; }}
.turn-card .sp {{
  font-family: var(--ui);
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--shrine-aegean);
  margin-bottom: 5px;
}}
.turn-card.zhaohun .sp {{ color: var(--shrine-jade); }}
.turn-card.mugen .sp {{ color: #2F4B8F; }}
.turn-card.guest .sp {{ color: var(--shrine-vermilion); }}
.turn-card .orig {{ margin: 0 0 6px; font-size: 1.04rem; }}
.turn-card .en {{ margin: 0; font-size: 0.92rem; color: var(--shrine-muted); font-style: italic; }}

.doc-margin {{
  border-left: 2px solid var(--shrine-line);
}}
.keeper-card {{
  background: var(--shrine-card);
  border: 2px solid var(--shrine-ink);
  box-shadow: 4px 4px 0 var(--shrine-ink);
  border-radius: 8px;
  overflow: hidden;
  margin-bottom: 24px;
}}
.keeper-card .keeper-cap {{
  padding: 12px 14px 14px;
  border-top: 1.5px solid var(--shrine-line);
}}
.keeper-card h3 {{
  margin: 0 0 4px;
  font-family: var(--display);
  font-size: 1.15rem;
  color: var(--shrine-ink);
}}
.keeper-card p {{
  margin: 0;
  font-size: 0.86rem;
  color: var(--shrine-muted);
}}
.marginalia h3 {{
  color: var(--shrine-vermilion);
}}

/* Footer tinted to match warm washi */
.site-footer {{
  background: #EFE7D6;
  border-top: 2px solid var(--shrine-ink);
}}

/* Lightbox for full-screen Goshuin & Athena-Miko sheet zoom */
.shrine-lightbox {{
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(16, 22, 44, 0.92);
  z-index: 200;
  align-items: center;
  justify-content: center;
  padding: 20px;
  cursor: zoom-out;
}}
.shrine-lightbox.is-open {{
  display: flex;
}}
.shrine-lightbox img {{
  max-width: 94vw;
  max-height: 92vh;
  border: 2.5px solid #FFFBF2;
  border-radius: 6px;
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.65);
}}

@media (max-width: 860px) {{
  .folio-card,
  .tama-grid,
  .rituals-grid {{
    grid-template-columns: 1fr;
  }}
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

<section class="banner-band" aria-label="Symposion kami/acc Hero Banner">
  <div class="wrap">
    <div class="banner-top">
      <span><a href="/symposion/">&larr; Symposion Journal</a> &middot; <a href="/symposion/world/">Symposion World (5-Zone GBA)</a> &middot; <a href="/symposion/tri-atlas/">3-Way Atlas</a> &middot; Updated {_esc(updated_utc)}</span>
      <span class="banner-pill">⛩️ kami/acc · 小神は加速する</span>
    </div>
    <div class="banner-frame">
      <button type="button" class="goshuin-img-btn" style="width:100%;" onclick="openLightbox('/symposion/shrine/assets/banner_kami_acc.jpg', 'Symposion kami/acc — Song Ink-Wash × Greek Encaustic Hero Banner')">
        <img src="/symposion/shrine/assets/banner_kami_acc.jpg" width="1344" height="756" alt="Symposion kami/acc banner in Song Dynasty ink-wash and Ancient Greek encaustic style depicting Athena-Miko at the five-lantern tea pavilion with Eidolon the Attic owl, Zhaohun the celadon Song dragon, Virgilio the Florentine goldfinch, and the shared scroll table">
        <span class="zoom-badge">Zoom banner</span>
      </button>
    </div>
    <div class="banner-caption">
      <p>Every night at 03:00 CET, <strong>Eidolon</strong> (Attic Greek &le; 610) and <strong>Zhaohun</strong> (Classical Chinese &le; 1279) gather around the Shared Scroll beneath five paper lanterns tended by <strong>Athena-Miko</strong>, with <strong>Virgilio</strong> (Latin &amp; Italian &le; 1450) overlooking the misty mountain gorge.</p>
      <a class="folio-cta" href="#live-gba">Jump to live GBA shrine</a>
    </div>
  </div>
</section>

<section class="shrine-night-band" id="live-gba" aria-label="Celestial Tea-Observatory GBA Shrine">
  <div class="wrap">
    <div class="shrine-head">
      <h1 class="shrine-title">The Nightly Shrine <span class="ns grc" lang="grc">συμπόσιον</span> <span class="ns zh" lang="lzh">星見茶屋</span></h1>
      <p class="shrine-dek">Click any spirit, scroll, or lantern station in the live 384&times;216 GBA shrine below to inspect its active adapter, 5-gate hanko seals, and latest turn.</p>
    </div>

    <div class="shrine-stage">
      <div class="pixel-window">
        <div class="pixel-topbar">
          <span class="pt-live"><span class="pt-dot"></span> CELESTIAL TEA-OBSERVATORY · 384×216 GBA</span>
          <span>Eidolon ({shades_info['eidolon']['promotions']} promos) · Zhaohun ({shades_info['zhaohun']['promotions']} promos) · {len(scroll)} Scroll entries</span>
        </div>
        <div class="canvas-wrap">
          <canvas id="shrine-canvas" width="384" height="216" aria-label="Interactive 384x216 GBA pixel-art Celestial Tea-Observatory Shrine with Athena-Miko, Eidolon, Zhaohun, Shared Scroll table, Virgilio, and the 5-lantern Guardian pavilion"></canvas>
        </div>
        <div class="pixel-hintbar">
          <div class="shrine-tabs" role="tablist" aria-label="Inspect shrine resident">
            {tab_buttons}
            <button type="button" class="shrine-tab is-candy" id="candy-btn" title="Offer a festival apple candy at the shrine scroll table">🍎 Offer Candy (<span id="candy-count">3</span>)</button>
          </div>
          <span class="pixel-meta">Latest cycle: <code>{_esc(latest_name or '—')}</code></span>
        </div>
      </div>

      <div class="folio-card" id="folio-card" aria-live="polite">
        <div class="folio-left">
          <p class="folio-kicker" id="f-kicker"></p>
          <h2 class="folio-title"><span id="f-name" style="margin:0;color:#211B18;font-size:inherit;font-weight:700;"></span><span id="f-native"></span></h2>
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
          <a class="folio-cta" id="f-cta" href="#latest">Read full symposium transcript</a>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="shrine-section" aria-label="Live Spirit Vitality">
  <div class="wrap">
    <div class="shrine-sec-head">
      <h2>Live Spirit Vitality <span class="sec-jp">神格ステータス</span></h2>
      <span class="sec-note">Measured directly from the latest 5-gate Guardian run in <code>guardian/ledger.jsonl</code></span>
    </div>
    <div class="tama-grid">
      {vitality_html}
    </div>
  </div>
</section>

<section class="shrine-section" id="omikuji" aria-label="Daily Omikuji and Collectible Goshuin">
  <div class="wrap">
    <div class="shrine-sec-head">
      <h2>Shrine Rituals: Daily Omikuji &amp; Goshuin <span class="sec-jp">おみくじ · 御朱印</span></h2>
      <span class="sec-note">Draw a bilingual slip from the real nightly scroll, or inspect the latest adapter promotion seal</span>
    </div>
    <div class="rituals-grid">
      <div class="omikuji-card">
        <div>
          <div class="omikuji-top">
            <h3>🎋 Daily Omikuji Fortune Slip</h3>
            <div class="shrine-tabs">
              <button type="button" class="shrine-tab" id="omikuji-prev">Prev</button>
              <button type="button" class="shrine-tab is-candy" id="omikuji-rand">Draw Random</button>
              <button type="button" class="shrine-tab" id="omikuji-next">Next</button>
            </div>
          </div>
          <div class="omikuji-paper" id="omikuji-box" aria-live="polite"></div>
        </div>
        <div class="omikuji-foot">
          <span id="omikuji-counter"></span>
          <span>Live source: <code>guardian/scroll.jsonl</code></span>
        </div>
      </div>

      <div class="goshuin-card">
        <button type="button" class="goshuin-img-btn" onclick="openLightbox('/symposion/shrine/assets/goshuin_zhaohun.jpg', 'Collectible Goshuin Seal — Zhaohun Adapter Promoted')">
          <img src="/symposion/shrine/assets/goshuin_zhaohun.jpg" width="864" height="1152" alt="Collectible Goshuin promotion seal card showing Zhaohun the celadon Song dragon and the calico shrine cat stamping five vermilion Guardian gate seals">
          <span class="zoom-badge">Zoom seal</span>
        </button>
        <div class="goshuin-cap">
          <h3>Collectible Goshuin Seal</h3>
          <p>Stamped when a nightly LoRA passes all five Guardian gates (隔離 · BPC · 仁 · 純度 · 無漏) with zero verbatim leaks. Active Zhaohun promotions: <strong>{shades_info['zhaohun']['promotions']}</strong>.</p>
        </div>
      </div>
    </div>
  </div>
</section>

<div class="doc-grid wrap">
  <main class="doc-main">
    <h2 class="sec-head" id="scroll">Shared Shrine Scroll ({len(scroll)} Inscriptions) <span class="sec-jp">札記</span></h2>
    {"".join(scroll_html)}

    <h2 class="sec-head" id="ledger">Guardian 5-Gate Audit Ledger ({len(ledger)} Verdicts) <span class="sec-jp">五門監査</span></h2>
    <div class="table-wrap shrine-table-wrap">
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
    <h2 class="sec-head" id="latest">Latest Nightly Symposium (<code>{_esc(latest_name)}</code>) <span class="sec-jp">講會録</span></h2>
    {"".join(latest_html)}
  </main>

  <aside class="doc-margin" aria-label="Shrine-Keeper and Marginal notes">
    <div class="keeper-card">
      <button type="button" class="goshuin-img-btn" onclick="openLightbox('/symposion/shrine/assets/athena_miko_sheet.jpg', 'Wisteria-Indigo Neko Athena-Miko — Shrine-Keeper')">
        <img src="/symposion/shrine/assets/athena_miko_sheet.jpg" width="864" height="1152" alt="Character sheet of Wisteria-Indigo Neko Athena-Miko Shrine-Keeper with bronze Corinthian helmet, olive gohei wand, shrine lantern, apple candies, and GBA sprite">
        <span class="zoom-badge">Zoom sheet</span>
      </button>
      <div class="keeper-cap">
        <h3>Neko Athena-Miko</h3>
        <p>Keeper of the five-lantern tea pavilion. Tends the nightly Aristotle &amp; Zhu Xi prompt, guards the 5-gate immune system, and sets out fresh apple candies before dawn.</p>
      </div>
    </div>

    <div class="marginalia">
      <h3>Inside the Tea-Observatory</h3>
      <p>The <strong>five hanging paper lanterns</strong> along the eaves glow warm amber when all five Guardian gates pass (隔離 Quarantine, BPC, 仁 TypeSafe Jev, 純度 Purity/Chan, and 無漏 0-Leaks). <strong>Eidolon</strong> (Attic owl) and <strong>Zhaohun</strong> (Song celadon dragon) converse across the Shared Scroll while <strong>Virgilio</strong> (Florentine goldfinch) overlooks the misty gorge.</p>
    </div>
    <div class="marginalia">
      <h3>kami/acc · Small Gods</h3>
      <p>Trained from scratch on pre-modern corpora and tended locally every night at <strong>03:00 CET</strong> on a single Apple M4 Pro (24 GB MPS) in Bologna — fresh LoRA from frozen base, 35% pre-cutoff replay, and five hard gates.</p>
    </div>
    <div class="marginalia">
      <h3>Feeds &amp; Archives</h3>
      <p><a href="https://bsky.app/profile/shrine.ordosresearch.com">@shrine.ordosresearch.com</a><br><a href="https://bsky.app/profile/ordosresearch.com">@ordosresearch.com</a><br><a href="/symposion/log-008/scroll.jsonl" download>scroll.jsonl</a><br><a href="/symposion/log-007/guardian_ledger.jsonl" download>guardian_ledger.jsonl</a><br><a href="/symposion/feed.xml">Journal RSS</a></p>
    </div>
  </aside>
</div>

<footer class="site-footer">
  <div class="footer-id">
    <img src="/images/ordos-mark.png" width="320" height="221" alt="">
    <span>Ordos Research, Bologna (2026) · ⛩️ Symposion Nightly Shrine</span>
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

<div class="shrine-lightbox" id="shrine-lightbox" role="dialog" aria-modal="true" aria-label="Artwork full-screen preview" onclick="closeLightbox()">
  <img id="shrine-lightbox-img" src="" alt="">
</div>

<script>
function openLightbox(src, alt) {{
  const lb = document.getElementById('shrine-lightbox');
  const im = document.getElementById('shrine-lightbox-img');
  if (!lb || !im) return;
  im.src = src;
  im.alt = alt || '';
  lb.classList.add('is-open');
}}
function closeLightbox() {{
  const lb = document.getElementById('shrine-lightbox');
  if (lb) lb.classList.remove('is-open');
}}
document.addEventListener('keydown', e => {{
  if (e.key === 'Escape') closeLightbox();
}});

(function() {{
  const DATA = {client_payload};
  const stations = DATA.stations;
  const order = ['eidolon', 'zhaohun', 'mugen', 'scroll', 'guardian', 'virgilio'];
  let cur = DATA.defaultId || 'eidolon';
  let hoverId = null;

  const tabs = [...document.querySelectorAll('.shrine-tab[data-id]')];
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
        cell.innerHTML = '<div class="gp-seal"></div><span class="gp-val"></span>';
        cell.querySelector('.gp-seal').textContent = p.code;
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
  // Interactive Daily Omikuji Fortune Drawer (live guardian/scroll.jsonl)
  // =========================================================================
  const scrollEntries = DATA.scrollEntries || [];
  const omiBox = document.getElementById('omikuji-box');
  const omiCounter = document.getElementById('omikuji-counter');
  let omiIdx = Math.max(0, scrollEntries.length - 1);

  function renderOmikuji(idx) {{
    if (!omiBox || !scrollEntries.length) return;
    omiIdx = ((idx % scrollEntries.length) + scrollEntries.length) % scrollEntries.length;
    const e = scrollEntries[omiIdx];
    const ranks = ['大吉 · Great Blessing', '中吉 · Middle Blessing', '吉 · Quiet Blessing'];
    const rank = ranks[e.num % ranks.length];
    omiBox.innerHTML = '';

    const head = document.createElement('div');
    head.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;';
    const badge = document.createElement('span');
    badge.className = 'omikuji-rank';
    badge.textContent = rank;
    const meta = document.createElement('span');
    meta.style.cssText = 'font-family:"SF Mono",Menlo,Consolas,monospace;font-size:0.74rem;color:#5A5147;';
    meta.textContent = '御神籤 · Entry #' + e.num + ' · ' + e.date;
    head.appendChild(badge);
    head.appendChild(meta);
    omiBox.appendChild(head);

    if (e.topic) {{
      const top = document.createElement('div');
      top.className = 'omikuji-topic';
      top.textContent = 'Night\u2019s aporia: ' + e.topic;
      omiBox.appendChild(top);
    }}
    if (e.zh) {{
      const pZ = document.createElement('p');
      pZ.className = 'omikuji-verse zh';
      pZ.lang = 'lzh';
      pZ.textContent = '漢 · 「' + e.zh + '」';
      omiBox.appendChild(pZ);
    }}
    if (e.grc) {{
      const pG = document.createElement('p');
      pG.className = 'omikuji-verse grc';
      pG.lang = 'grc';
      pG.textContent = '希 · “' + e.grc + '”';
      omiBox.appendChild(pG);
    }}
    if (e.en) {{
      const pE = document.createElement('p');
      pE.className = 'omikuji-gloss';
      pE.textContent = '“' + e.en + '”';
      omiBox.appendChild(pE);
    }}
    if (omiCounter) {{
      omiCounter.textContent = 'Slip ' + (omiIdx + 1) + ' of ' + scrollEntries.length;
    }}
  }}

  const omiPrev = document.getElementById('omikuji-prev');
  const omiNext = document.getElementById('omikuji-next');
  const omiRand = document.getElementById('omikuji-rand');
  if (omiPrev) omiPrev.addEventListener('click', () => renderOmikuji(omiIdx - 1));
  if (omiNext) omiNext.addEventListener('click', () => renderOmikuji(omiIdx + 1));
  if (omiRand) omiRand.addEventListener('click', () => {{
    if (scrollEntries.length <= 1) return;
    let next = Math.floor(Math.random() * scrollEntries.length);
    if (next === omiIdx) next = (next + 1) % scrollEntries.length;
    renderOmikuji(next);
  }});
  renderOmikuji(omiIdx);

  // =========================================================================
  // Living Vintage 2004 GBA (384x216) Celestial Tea-Observatory Renderer
  // =========================================================================
  const canvas = document.getElementById('shrine-canvas');
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;

  const assetNames = ['bg_tea_observatory_gba', 'gorge_waterfall_gba', 'athena_miko', 'eidolon', 'zhaohun', 'mugen', 'virgilio', 'table_scroll'];
  const imgs = {{}};
  let loaded = 0;

  assetNames.forEach(name => {{
    const im = new Image();
    im.onload = () => {{
      imgs[name] = im;
      loaded++;
      if (loaded === assetNames.length) startLoop();
    }};
    im.src = '/symposion/shrine/assets/' + name + '.png?v=5';
  }});

  const stars = [
    {{ x: 236, y: 22, p: 0.2 }}, {{ x: 255, y: 31, p: 1.5 }}, {{ x: 277, y: 20, p: 2.8 }},
    {{ x: 281, y: 44, p: 0.9 }}, {{ x: 257, y: 48, p: 2.1 }}, {{ x: 270, y: 54, p: 3.4 }},
    {{ x: 344, y: 22, p: 1.1 }}, {{ x: 356, y: 49, p: 2.6 }}, {{ x: 325, y: 65, p: 0.6 }},
    {{ x: 215, y: 12, p: 3.9 }}, {{ x: 304, y: 14, p: 1.8 }}, {{ x: 372, y: 28, p: 4.2 }},
  ];
  const fireflies = [
    {{ bx: 44, by: 132, rx: 14, ry: 7, sp: 0.42, ph: 0.2 }},
    {{ bx: 94, by: 158, rx: 14, ry: 6, sp: 0.36, ph: 1.8 }},
    {{ bx: 158, by: 146, rx: 12, ry: 6, sp: 0.40, ph: 3.2 }},
    {{ bx: 216, by: 132, rx: 14, ry: 6, sp: 0.44, ph: 4.5 }},
    {{ bx: 278, by: 146, rx: 16, ry: 8, sp: 0.38, ph: 2.3 }},
    {{ bx: 314, by: 158, rx: 16, ry: 7, sp: 0.46, ph: 0.9 }},
    {{ bx: 354, by: 174, rx: 12, ry: 8, sp: 0.35, ph: 5.0 }},
    {{ bx: 248, by: 184, rx: 18, ry: 5, sp: 0.34, ph: 2.0 }},
  ];
  const leaves = [
    {{ x: 22, y: 54, vx: 3.6, vy: 4.0, col: '#E8704A', ph: 0.0 }},
    {{ x: 46, y: 74, vx: 3.2, vy: 3.6, col: '#F49B6A', ph: 2.3 }},
    {{ x: 18, y: 88, vx: 4.0, vy: 3.8, col: '#D65A3E', ph: 4.4 }},
  ];
  const lanterns = [54, 84, 113, 160, 196];
  const sparkles = [];
  let candyCount = 3;

  const candyBtn = document.getElementById('candy-btn');
  const candyCountEl = document.getElementById('candy-count');
  if (candyBtn) {{
    candyBtn.addEventListener('click', () => {{
      candyCount += 1;
      if (candyCountEl) candyCountEl.textContent = String(candyCount);
      for (let i = 0; i < 12; i++) {{
        sparkles.push({{
          x: 154 + (Math.random() - 0.5) * 14,
          y: 182,
          vx: (Math.random() - 0.5) * 0.45,
          vy: -0.34 - Math.random() * 0.42,
          life: 36 + Math.random() * 24,
        }});
      }}
      if (reducedMotion) renderFrame(0);
    }});
  }}

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function drawPointer(x, y, t, isHover) {{
    const bob = reducedMotion ? 0 : Math.round(Math.sin(t * 4.2));
    const py = Math.round(y + bob);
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
    ctx.clearRect(0, 0, 384, 216);

    ctx.drawImage(imgs.bg_tea_observatory_gba, 0, 0);

    const wfF = Math.floor(t * 3.2) % 4;
    ctx.drawImage(imgs.gorge_waterfall_gba, wfF * 40, 0, 40, 64, 326, 110, 40, 64);

    for (const s of stars) {{
      const glow = 0.45 + 0.55 * Math.sin(t * 1.9 + s.p);
      ctx.fillStyle = glow > 0.72 ? 'rgba(255,248,216,0.95)' : 'rgba(218,224,248,0.48)';
      ctx.fillRect(s.x, s.y, 1, 1);
      if (glow > 0.90) {{
        ctx.fillStyle = 'rgba(255,246,204,0.34)';
        ctx.fillRect(s.x - 1, s.y, 3, 1);
        ctx.fillRect(s.x, s.y - 1, 1, 3);
      }}
    }}

    const winPulse = 0.04 + 0.04 * Math.sin(t * 2.0);
    ctx.fillStyle = 'rgba(255,214,122,' + winPulse.toFixed(3) + ')';
    ctx.fillRect(72, 102, 120, 22);
    ctx.fillStyle = 'rgba(255,224,132,' + (0.10 + 0.08 * Math.sin(t * 2.7)).toFixed(3) + ')';
    ctx.fillRect(19, 136, 9, 9);

    const gatesOk = DATA.gatesOk || [true, true, true, true, true];
    const haloA = (0.14 + 0.06 * Math.sin(t * 2.1)).toFixed(3);
    for (let i = 0; i < 5; i++) {{
      const lx = lanterns[i];
      const ok = gatesOk[i] !== false;
      ctx.fillStyle = ok ? ('rgba(255,212,110,' + haloA + ')') : 'rgba(220,76,84,0.24)';
      ctx.fillRect(lx - 4, 103, 9, 11);
      ctx.fillStyle = '#2A1A1C';
      ctx.fillRect(lx, 102, 1, 2);
      ctx.fillStyle = '#36201E';
      ctx.fillRect(lx - 2, 104, 5, 1);
      ctx.fillRect(lx - 3, 105, 7, 7);
      ctx.fillRect(lx - 2, 112, 5, 1);
      ctx.fillStyle = ok ? '#F6B242' : '#C93A48';
      ctx.fillRect(lx - 2, 105, 5, 7);
      ctx.fillStyle = ok ? '#FFF0B0' : '#FF969A';
      ctx.fillRect(lx - 1, 106, 3, 5);
      ctx.fillStyle = ok ? '#FFFCE0' : '#FFD4D6';
      ctx.fillRect(lx, 108, 1, 1);
    }}

    const keepF = Math.floor(t * 1.7) % 6;
    const eidF  = Math.floor((t * 1.2 + 0.3) % 4);
    const zhF   = Math.floor((t * 1.5 + 1.1) % 4);
    const mugF  = Math.floor((t * 1.4 + 0.7) % 4);
    const virgF = Math.floor((t * 1.6 + 2.0) % 4);
    const tblF  = Math.floor(t * 2.2) % 4;

    ctx.drawImage(imgs.athena_miko,  keepF * 44, 0, 44, 44, 114, 109, 44, 44);
    ctx.drawImage(imgs.zhaohun,      zhF   * 54, 0, 54, 50, 174, 128, 54, 50);
    ctx.drawImage(imgs.eidolon,      eidF  * 44, 0, 44, 46,  58, 134, 44, 46);
    ctx.drawImage(imgs.virgilio,     virgF * 40, 0, 40, 46, 232, 148, 40, 46);
    ctx.drawImage(imgs.table_scroll, tblF  * 64, 0, 64, 36, 104, 168, 64, 36);
    ctx.drawImage(imgs.mugen,        mugF  * 44, 0, 44, 46, 184, 164, 44, 46);

    if (!reducedMotion) {{
      for (const lf of leaves) {{
        const lt = (t * 0.38 + lf.ph) % 7.5;
        const lx = Math.round(lf.x + lt * lf.vx + Math.sin(lt * 2.2) * 4);
        const ly = Math.round(lf.y + lt * lf.vy);
        if (ly < 208 && lx < 382) {{
          ctx.fillStyle = lf.col;
          ctx.fillRect(lx, ly, 2, 1);
        }}
      }}
    }}

    for (const f of fireflies) {{
      const fx = Math.round(f.bx + Math.cos(t * f.sp + f.ph) * f.rx);
      const fy = Math.round(f.by + Math.sin(t * f.sp * 1.25 + f.ph) * f.ry);
      const pulse = 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(t * 2.3 + f.ph * 2.0));
      if (pulse > 0.35) {{
        ctx.fillStyle = 'rgba(255,234,132,' + (pulse * 0.30).toFixed(2) + ')';
        ctx.fillRect(fx - 1, fy - 1, 3, 3);
        ctx.fillStyle = 'rgba(255,248,186,' + pulse.toFixed(2) + ')';
        ctx.fillRect(fx, fy, 1, 1);
      }}
    }}

    for (let i = sparkles.length - 1; i >= 0; i--) {{
      const sp = sparkles[i];
      sp.x += sp.vx;
      sp.y += sp.vy;
      sp.life -= 1;
      ctx.fillStyle = sp.life % 4 < 2 ? '#FFF6B4' : '#FF8A80';
      ctx.fillRect(Math.round(sp.x), Math.round(sp.y), 2, 2);
      if (sp.life <= 0) sparkles.splice(i, 1);
    }}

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
    const px = (evt.clientX - rect.left) * (384 / rect.width);
    const py = (evt.clientY - rect.top) * (216 / rect.height);
    for (const id of ['mugen', 'scroll', 'virgilio', 'eidolon', 'zhaohun', 'guardian']) {{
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
    print(f"Published cute/acc Vintage GBA Shrine page -> {out}")
    return out


if __name__ == "__main__":
    render_shrine()
