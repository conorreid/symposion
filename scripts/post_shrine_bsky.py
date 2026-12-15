#!/usr/bin/env python3
"""Post the latest Symposion Nightly Shrine scroll entry to @shrine.ordosresearch.com on Bluesky.

Idempotent: tracks the last posted session_id in guardian/bsky_last_posted.txt so reruns never double-post.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from symposion.bsky import post_text  # noqa: E402

SCROLL = ROOT / "guardian" / "scroll.jsonl"
LEDGER = ROOT / "guardian" / "ledger.jsonl"
STATE = ROOT / "guardian" / "bsky_last_posted.txt"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def format_shrine_post(scroll_entries: list[dict], ledger_rows: list[dict]) -> tuple[str, str]:
    latest = scroll_entries[-1]
    sid = latest["session_id"]
    entry_num = len(scroll_entries)

    # Check promotion outcomes for this session_id
    outcomes = {}
    for row in ledger_rows:
        if sid in (row.get("candidate_id") or ""):
            outcomes[row["shade"]] = "promoted" if row.get("promoted") else "held"
    status_parts = [f"{sh.title()} {st}" for sh, st in outcomes.items()]
    status_str = " · ".join(status_parts) if status_parts else "5-gate audit logged"

    summary = (latest.get("english_summary") or "").strip()
    zh = (latest.get("zh_note") or "").strip()
    url = "https://ordosresearch.com/symposion/shrine/"

    # Keep cleanly within Bluesky's 300-grapheme limit
    text = f"Shrine Entry #{entry_num} ({status_str})\n\n「{zh}」\n\"{summary}\"\n\n{url}"
    if len(text) > 298:
        # Trim quote cleanly if ever long
        avail = 298 - len(f"Shrine Entry #{entry_num} ({status_str})\n\n「{zh}」\n\"...\"\n\n{url}")
        if avail > 30:
            text = f"Shrine Entry #{entry_num} ({status_str})\n\n「{zh}」\n\"{summary[:avail].rstrip()}...\"\n\n{url}"
        else:
            text = f"Shrine Entry #{entry_num} ({status_str})\n\n\"{summary[:180].rstrip()}\"\n\n{url}"
    return sid, text


def main() -> int:
    scroll = _load_jsonl(SCROLL)
    if not scroll:
        print("No scroll entries yet; skipping Bluesky post.")
        return 0
    ledger = _load_jsonl(LEDGER)
    sid, text = format_shrine_post(scroll, ledger)
    last = STATE.read_text(encoding="utf-8").strip() if STATE.exists() else ""
    if last == sid:
        print(f"Already posted session {sid} to @shrine.ordosresearch.com; skipping.")
        return 0
    res = post_text(text, account="shrine")
    STATE.write_text(sid + "\n", encoding="utf-8")
    print(f"Posted Shrine Entry #{len(scroll)} ({sid}) -> {res.get('uri')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
