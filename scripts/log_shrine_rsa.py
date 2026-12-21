#!/usr/bin/env python3
"""Lightweight monthly longitudinal RSA tracker for the Symposion Nightly Shrine.

Measures 48-concept isolated single-word representational similarity (depth 50% RSA +
depth 75% LOO Procrustes retrieval + 4-stratum breakdown) between the currently active
Eidolon and Zhaohun checkpoints (frozen base + active Guardian LoRA adapter), appending
one timestamped snapshot to `guardian/rsa_drift.jsonl`.

By default, runs only if no snapshot exists yet or >= 28 days have elapsed since the
previous snapshot (so nightly guardian runs skip in <0.1s on non-measurement nights).
Use `--force` to take an immediate snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from symposion.afterlife import AfterlifeStore
from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES, mantel, procrustes_loo, rsm
from symposion.shades import DEFAULT_MODELS

DRIFT_PATH = ROOT / "guardian" / "rsa_drift.jsonl"
LEDGER_PATH = ROOT / "guardian" / "ledger.jsonl"


def read_snapshots(path: Path = DRIFT_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def should_run(min_days: float, force: bool, path: Path = DRIFT_PATH) -> tuple[bool, str]:
    if force:
        return True, "forced"
    snaps = read_snapshots(path)
    if not snaps:
        return True, "initial baseline"
    last_ts = snaps[-1].get("timestamp_utc", "")
    try:
        dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
    except Exception:
        return True, "unparseable previous timestamp"
    if age_days >= min_days:
        return True, f"last snapshot {age_days:.1f}d ago (>= {min_days}d)"
    return False, f"last snapshot {age_days:.1f}d ago (< {min_days}d)"


def extract_active_isolated(shade: str, adapter_path: str | None) -> dict[str, np.ndarray]:
    lang = "grc" if shade == "eidolon" else "zh"
    model_path = DEFAULT_MODELS[shade]
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)
    model = model.to(dev).eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    depths = {"50%": max(1, round(n_layers * 0.50)), "75%": max(1, round(n_layers * 0.75))}
    hdr = HEADERS[lang]

    out: dict[str, list[np.ndarray]] = {"50%": [], "75%": []}
    for c in CONCEPTS_48:
        ids = tok.encode(hdr + ISOLATED_FRAMES[lang](c[lang]), add_special_tokens=False)
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True).hidden_states
        for k, li in depths.items():
            out[k].append(hs[li][0, -1].float().cpu().numpy())

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def stratum_rsa(H_a: np.ndarray, H_b: np.ndarray) -> dict[str, float]:
    Ra = rsm(H_a)
    Rb = rsm(H_b)
    n = len(CONCEPTS_48)
    per_stratum: dict[str, list[float]] = {"physical": [], "craft": [], "affect": [], "abstract": []}
    for i, c in enumerate(CONCEPTS_48):
        mask = np.arange(n) != i
        va = Ra[i, mask]
        vb = Rb[i, mask]
        r_val = float(np.corrcoef(va, vb)[0, 1])
        per_stratum[c["stratum"]].append(r_val)
    return {k: round(float(np.mean(v)), 4) for k, v in per_stratum.items()}


def count_ledger_stats() -> tuple[int, int, int]:
    if not LEDGER_PATH.exists():
        return 0, 0, 0
    rows = [json.loads(l) for l in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    eid_p = sum(1 for r in rows if r.get("shade") == "eidolon" and r.get("promoted"))
    zhao_p = sum(1 for r in rows if r.get("shade") == "zhaohun" and r.get("promoted"))
    return len(rows) // 2, eid_p, zhao_p


def take_snapshot(path: Path = DRIFT_PATH) -> dict[str, Any]:
    t0 = time.time()
    eid_store = AfterlifeStore("eidolon", root=ROOT / ".afterlife")
    zhao_store = AfterlifeStore("zhaohun", root=ROOT / ".afterlife")
    eid_ad = eid_store.active_adapter_path()
    zhao_ad = zhao_store.active_adapter_path()

    H_eid = extract_active_isolated("eidolon", eid_ad)
    H_zhao = extract_active_isolated("zhaohun", zhao_ad)

    m50 = mantel(rsm(H_eid["50%"]), rsm(H_zhao["50%"]), n_perm=5000)
    loo75 = procrustes_loo(H_eid["75%"], H_zhao["75%"])
    strata = stratum_rsa(H_eid["50%"], H_zhao["50%"])
    cycles, eid_promos, zhao_promos = count_ledger_stats()

    rec = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cycles": cycles,
        "eidolon_promos": eid_promos,
        "zhaohun_promos": zhao_promos,
        "eidolon_adapter": Path(eid_ad).parent.name if eid_ad else "base",
        "zhaohun_adapter": Path(zhao_ad).parent.name if zhao_ad else "base",
        "depth50_isolated": m50,
        "depth75_loo": loo75,
        "strata_50pct": strata,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[RSA-Drift] Logged snapshot: r={m50['pearson']:+.4f} (p={m50['p']:.4f}), "
        f"LOO Top-5={loo75['top5']*100:.1f}%, strata={strata} ({rec['elapsed_sec']}s)"
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Monthly longitudinal RSA snapshot for Symposion Shrine.")
    ap.add_argument("--min-days", type=float, default=28.0, help="Minimum days between snapshots (default: 28).")
    ap.add_argument("--force", action="store_true", help="Take snapshot immediately regardless of elapsed days.")
    args = ap.parse_args()

    ok, reason = should_run(args.min_days, args.force)
    if not ok:
        print(f"[RSA-Drift] Skip ({reason})")
        return
    print(f"[RSA-Drift] Running monthly 48-concept isolated RSA snapshot ({reason})...", flush=True)
    take_snapshot()


if __name__ == "__main__":
    main()
