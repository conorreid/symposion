"""Auto-generate the live Shrine status page (`ordos/site/symposion/shrine/index.html`)
directly from `guardian/ledger.jsonl`, `guardian/scroll.jsonl`, `.afterlife/*/active.json`,
and the latest nightly Guardian symposium transcript.

Run manually or automatically at the end of `run_guardian_nightly.sh`.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

SYMP = Path("/Users/daidalos/Development/symposion")
SITE_SHRINE = Path("/Users/daidalos/Development/ordos/site/symposion/shrine")


def _esc(s: str) -> str:
    return html.escape(str(s or ""))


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

    shades_info = {}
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
        shades_info[sh] = {
            "active_run": active.get("active_run") or "base (frozen checkpoint)",
            "promotions": len(active.get("history", [])),
            "total_exp": len(exps),
            "nominated": nom,
        }

    # Latest nightly session
    g_sessions = sorted((SYMP / "sessions/guardian").glob("guardian_cycle_*.jsonl"))
    latest_rows = []
    latest_name = ""
    if g_sessions:
        latest_name = g_sessions[-1].stem
        latest_rows = [json.loads(l) for l in g_sessions[-1].read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build HTML fragments
    scroll_html = []
    for idx, entry in enumerate(reversed(scroll), 1):
        num = len(scroll) - idx + 1
        scroll_html.append(
            f"""<div class="scroll-card">
  <div class="sc-meta">ENTRY #{num} &middot; {_esc(entry['session_id'])} &middot; {_esc(entry['timestamp_utc'][:10])}</div>
  <p class="grc" lang="grc">{_esc(entry['grc_note'])}</p>
  <p class="zh" lang="lzh">{_esc(entry['zh_note'])}</p>
  <p class="sc-en"><em>&ldquo;{_esc(entry['english_summary'])}&rdquo;</em></p>
</div>"""
        )

    ledger_rows = []
    for rec in reversed(ledger):
        badge = '<span class="badge-pass">PROMOTED</span>' if rec.get("promoted") else '<span class="badge-fail">REJECTED</span>'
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
            lbl += " (google/gemini-4-neon)"
        latest_html.append(
            f"""<div class="{cls}">
  <div class="sp">{_esc(lbl)}</div>
  <p class="orig {sc_cls}" lang="{_esc(lang)}">{_esc(r.get('text', ''))}</p>
  <p class="en">{_esc(r.get('english_gloss', ''))}</p>
</div>"""
        )

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Shrine — Symposion — Ordos Research</title>
<meta name="description" content="Live status of the Ordos Symposion Shrine: active Guardian-promoted adapters, append-only 5-gate audit ledger, Shared Shrine Scroll inscriptions, and the latest nightly symposium.">
<link rel="canonical" href="https://ordosresearch.com/symposion/shrine/">
<link rel="alternate" type="application/rss+xml" title="Symposion Research Journal" href="/symposion/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
<link rel="stylesheet" href="/style.css">
<style>
.status-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; margin: 20px 0 32px; }}
.status-card {{ border: 2px solid var(--ink); background: var(--bg-lift); box-shadow: 4px 4px 0 var(--ink); padding: 16px 18px; }}
.status-card h3 {{ margin: 0 0 8px; font-family: var(--display); font-size: 1.45rem; }}
.status-card p {{ margin: 4px 0; font-size: 0.94rem; }}
.scroll-card {{ border: 2px solid var(--ink); background: var(--bg); box-shadow: 3px 3px 0 var(--ink); padding: 14px 18px; margin: 16px 0; max-width: 68ch; }}
.scroll-card .sc-meta {{ font-family: var(--ui); font-size: 0.74rem; font-weight: 700; color: var(--accent); margin-bottom: 6px; }}
.scroll-card p {{ margin: 0 0 6px; }}
.scroll-card .sc-en {{ font-size: 0.94rem; color: var(--muted); margin-bottom: 0; }}
.badge-pass {{ display:inline-block; font-family:var(--ui); font-size:0.7rem; font-weight:700; padding:2px 6px; background:#0a0a0a; color:#fff; }}
.badge-fail {{ display:inline-block; font-family:var(--ui); font-size:0.7rem; font-weight:700; padding:2px 6px; background:var(--accent); color:#fff; }}
.turn-card {{ border-left: 3px solid var(--ink); padding: 10px 0 10px 16px; margin: 14px 0; max-width: 68ch; }}
.turn-card.zhaohun {{ border-left-color: var(--accent); }}
.turn-card.guest {{ border-left-color: var(--muted); background: var(--bg-lift); padding: 10px 14px; }}
.turn-card .sp {{ font-family: var(--ui); font-size: 0.74rem; font-weight: 700; color: var(--muted); margin-bottom: 4px; }}
.turn-card.zhaohun .sp {{ color: var(--accent); }}
.turn-card .orig {{ margin: 0 0 5px; font-size: 1.04rem; }}
.turn-card .en {{ margin: 0; font-size: 0.92rem; color: var(--muted); }}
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
    <a href="https://github.com/conorreid/nekyia">GitHub</a>
  </nav>
</header>

<section class="sub-header">
  <div class="wrap">
    <p class="book-code" style="margin-bottom:10px;"><a href="/symposion/">&larr; Symposion Journal</a> &middot; AUTO-GENERATED LIVE SHRINE &middot; UPDATED {_esc(updated_utc)}</p>
    <h1 class="sub-title">The Nightly Shrine <span class="native-script grc" lang="grc">τέμενος</span> <span class="native-script zh" lang="lzh">精舍</span></h1>
    <p class="sub-dek">Generated directly from <code>guardian/ledger.jsonl</code>, <code>guardian/scroll.jsonl</code>, and active Afterlife stores after each 03:00 autonomous cycle (<code>com.conor.symposion-guardian</code>).</p>
  </div>
</section>

<div class="doc-grid wrap">
  <main class="doc-main">
    <h2 class="sec-head" id="active">Active Shades</h2>
    <div class="status-grid">
      <div class="status-card">
        <h3>Eidolon <span class="grc" lang="grc">εἴδωλον</span></h3>
        <p><strong>Active:</strong> <code>{_esc(shades_info['eidolon']['active_run'])}</code></p>
        <p><strong>Curated pool:</strong> {shades_info['eidolon']['nominated']} nominated / {shades_info['eidolon']['total_exp']} seen</p>
        <p><strong>Promotions:</strong> {shades_info['eidolon']['promotions']}</p>
      </div>
      <div class="status-card">
        <h3>Zhaohun <span class="zh" lang="lzh">招魂</span></h3>
        <p><strong>Active:</strong> <code>{_esc(shades_info['zhaohun']['active_run'])}</code></p>
        <p><strong>Curated pool:</strong> {shades_info['zhaohun']['nominated']} nominated / {shades_info['zhaohun']['total_exp']} seen</p>
        <p><strong>Promotions:</strong> {shades_info['zhaohun']['promotions']}</p>
      </div>
    </div>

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
      <p>Runs nightly at <strong>03:00</strong> on Apple Silicon via <code>launchd</code>: live RAG symposium + <code>google/gemini-4-neon</code> sparing third guest + Shrine Scroll recall/inscription + 4-axis <em>Ren</em> curation + 35%-replay SFT LoRA + 5 hard immune-system gates.</p>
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
    <a href="/symposion/feed.xml">RSS</a>
  </nav>
</footer>
</body>
</html>
"""
    out = SITE_SHRINE / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Published Shrine page ->", render_shrine())
