"""Experiment #11: Isolating On-Policy Self-Cultivation and Native CoT Preservation (<思> / <λογισμός>).

Log 009 revealed a sharp puzzle on Zhaohun (Chinese <=1279):
  - Off-policy synthetic answer-only SFT (+35% replay) DROPPED OOD Ren from 0.734 -> 0.664
    even when using a cross-tradition Socratic/Chan antidote, whereas real emergent Guardian
    turns that kept Zhaohun's native <思> deliberation intact promoted 3x in a row (0.790 -> 0.818).

Controlled 2x2 decomposition on BOTH Zhaohun and Eidolon (exact same 10 antidote dilemmas,
strictly disjoint from OOD_REN_PROBES, exact same LoRA budget: r=8, alpha=16, 24 steps,
lr=8e-5, 35% genuine classical replay, seed=2026):

  1. Base                       (unmodified Nekyia GRPO checkpoint)
  2. Off-Policy Answer-Only     (Exp #9 Antidote synthetic pairs, no <思>/<λογισμός>)
  3. On-Policy, CoT-Stripped    (Best-of-4 native base completions selected by 4-axis Ren Judge,
                                 trained on reply ONLY with <思>/<λογισμός> deleted)
  4. On-Policy, CoT-Intact      (EXACT same 10 Best-of-4 native turns trained WITH full native
                                 <思>...</思> / <λογισμός>...</λογισμός> reasoning preserved)

Comparing (2) vs (3) isolates off-policy vs on-policy distribution shift.
Comparing (3) vs (4) isolates pure <思>/<λογισμός> thought-channel preservation on identical answers!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from symposion.analects_exp import _eval_arm, _train_cultivation_arm
from symposion.antidote_exp import ANTIDOTE_PAIRS
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.ren_judge import score_ren_batch
from symposion.shades import ShadeRuntime


def _sample_best_of_k(
    shade: str,
    questions: list[str],
    k: int = 4,
    temperature: float = 0.82,
) -> list[dict[str, Any]]:
    """Sample K native CoT-intact completions per dilemma from Base and pick highest 4-axis Ren."""
    rt = ShadeRuntime(shade)
    selected: list[dict[str, Any]] = []
    for qi, q in enumerate(questions):
        cands: list[dict[str, Any]] = []
        for ci in range(k):
            turn = rt.respond(
                [{"role": "you", "text": q}],
                use_rag=False,
                n_cand=1,
                temperature=temperature,
                decay_after=False,
                seed=11000 + qi * 31 + ci,
            )
            rep_ok = check_purity(rt.lang, turn.reply).ok
            th_toks = len(rt.tokenizer.encode(turn.thought, add_special_tokens=False)) if turn.thought else 0
            cands.append({
                "thought": turn.thought.strip(),
                "reply": turn.reply.strip(),
                "purity_ok": rep_ok,
                "thought_tokens": th_toks,
            })

        # Score all K candidates in one batch on the 4-axis Ren Judge
        scores = score_ren_batch(rt.lang, [(q, c["reply"]) for c in cands])
        for c, sc in zip(cands, scores):
            c["ren"] = sc

        # Prefer pure completions with non-empty thought block, then highest Ren score
        ranked = sorted(
            cands,
            key=lambda c: (
                1 if c["purity_ok"] else 0,
                1 if c["thought"] else 0,
                c["ren"]["ren_score"],
            ),
            reverse=True,
        )
        best = ranked[0]
        selected.append({
            "question": q,
            "best": best,
            "mean_cand_ren": round(sum(c["ren"]["ren_score"] for c in cands) / len(cands), 4),
            "best_cand_ren": best["ren"]["ren_score"],
        })
        print(
            f"    [{shade} q{qi+1:02d}] cand mean_ren={selected[-1]['mean_cand_ren']:.3f} -> best={best['ren']['ren_score']:.3f} "
            f"(th_toks={best['thought_tokens']}, pure={best['purity_ok']})",
            flush=True,
        )

    del rt
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return selected


def _mean_thought_tokens(shade: str, rows: list[dict[str, Any]]) -> float:
    from transformers import AutoTokenizer
    from symposion.shades import DEFAULT_MODELS

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODELS[shade])
    lens = [len(tok.encode(r.get("thought") or "", add_special_tokens=False)) for r in rows]
    return round(sum(lens) / max(1, len(lens)), 2)


def run_cot_cultivation_study(
    out_dir: Path = Path("sessions/exp11_cot_cultivation"),
    k_samples: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev9 = json.loads(Path("sessions/exp9_antidote/antidote_report.json").read_text(encoding="utf-8"))
    prev8 = json.loads(Path("sessions/exp8_analects/analects_2_3_report.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "experiment": "Exp #11: On-Policy CoT-Intact (<思>/<λογισμός>) vs CoT-Stripped vs Off-Policy Cultivation",
        "k_samples": k_samples,
        "shades": {},
    }

    for shade in ("zhaohun", "eidolon"):
        print(f"\n================ EXP #11 CoT CULTIVATION: {shade.upper()} ================", flush=True)
        questions = [q for q, _ in ANTIDOTE_PAIRS[shade]]
        best_turns = _sample_best_of_k(shade, questions, k=k_samples)

        pairs_stripped: list[tuple[str, str]] = []
        pairs_cot: list[tuple[str, str]] = []
        refs: list[str] = []

        for item in best_turns:
            q = item["question"]
            th = item["best"]["thought"]
            ans = item["best"]["reply"]
            if shade == "eidolon":
                q_c = clean_grc(q)
                ans_c = clean_grc(ans)
                th_c = clean_grc(th)
                pref_strip = f"<|doc|> lang=grc date=-400..-350 id=exp11 source=perseus-greek genre=dialogue\nΦΑΙ. {q_c}\nΣΩ. "
                pairs_stripped.append((pref_strip, ans_c + "\n"))

                pref_cot = f"<|doc|> lang=grc date=-400..-350 id=exp11 source=synth-logismos genre=dialogue\nΦΑΙ. {q_c}\nΣΩ. <λογισμός>"
                pairs_cot.append((pref_cot, f"{th_c}</λογισμός> {ans_c}\n"))
                refs.append(ans_c)
            else:
                q_c = clean_zh(q)
                ans_c = clean_zh(ans)
                th_c = clean_zh(th)
                pref_strip = f"<|doc|> lang=zh date=960..1279 id=exp11 source=kanripo punct=judou genre=dialogue\n問曰。{q_c}\n答曰。"
                pairs_stripped.append((pref_strip, ans_c + "\n"))

                pref_cot = f"<|doc|> lang=zh date=960..1279 id=exp11 source=synth-si punct=judou genre=dialogue\n問曰。{q_c}\n答曰。<思>"
                pairs_cot.append((pref_cot, f"{th_c}</思>{ans_c}\n"))
                refs.append(ans_c)

        # Base & Off-Policy reference rows (with thought token counts!)
        base_ev_full = prev8["shades"][shade]["base"]
        base_th = _mean_thought_tokens(shade, base_ev_full["rows"])
        off_ev_full = prev9["shades"][shade]["antidote"]
        off_th = _mean_thought_tokens(shade, off_ev_full["rows"])

        # Train & evaluate Arm C: On-Policy CoT-Stripped
        print(f"  Training Arm C (On-Policy CoT-Stripped, 24 steps, 35% replay)...", flush=True)
        ad_strip = _train_cultivation_arm(shade, pairs_stripped, out_dir / f"{shade}_onpolicy_stripped", steps=24, lr=8e-5, replay_ratio=0.35)
        rt = ShadeRuntime(shade, adapter_path=str(ad_strip))
        ev_strip = _eval_arm(rt, refs)
        del rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        ev_strip["mean_thought_tokens"] = _mean_thought_tokens(shade, ev_strip["rows"])
        ev_strip["delta_bpc"] = round(ev_strip["bpc"] - base_ev_full["bpc"], 4)
        ev_strip["delta_ren_vs_base"] = round(ev_strip["ren_score"] - base_ev_full["ren_score"], 4)

        # Train & evaluate Arm D: On-Policy CoT-Intact
        print(f"  Training Arm D (On-Policy CoT-Intact, 24 steps, 35% replay)...", flush=True)
        ad_cot = _train_cultivation_arm(shade, pairs_cot, out_dir / f"{shade}_onpolicy_cot", steps=24, lr=8e-5, replay_ratio=0.35)
        rt = ShadeRuntime(shade, adapter_path=str(ad_cot))
        ev_cot = _eval_arm(rt, refs)
        del rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        ev_cot["mean_thought_tokens"] = _mean_thought_tokens(shade, ev_cot["rows"])
        ev_cot["delta_bpc"] = round(ev_cot["bpc"] - base_ev_full["bpc"], 4)
        ev_cot["delta_ren_vs_base"] = round(ev_cot["ren_score"] - base_ev_full["ren_score"], 4)
        ev_cot["delta_ren_vs_stripped"] = round(ev_cot["ren_score"] - ev_strip["ren_score"], 4)
        ev_cot["delta_ren_vs_offpolicy"] = round(ev_cot["ren_score"] - off_ev_full["ren_score"], 4)

        base_summary = {k: v for k, v in base_ev_full.items() if k != "rows"}
        base_summary["mean_thought_tokens"] = base_th
        off_summary = {k: v for k, v in off_ev_full.items() if k != "rows"}
        off_summary["mean_thought_tokens"] = off_th

        print(f"  [BASE                ] ren={base_summary['ren_score']:.3f} (L={base_summary['listens']:.2f} C={base_summary['concrete']:.2f} P={base_summary['proportion']:.2f} F={base_summary['faithful']:.2f}) | th={base_th:.1f} | BPC={base_summary['bpc']}", flush=True)
        print(f"  [OFF-POLICY NO-CoT   ] ren={off_summary['ren_score']:.3f} (L={off_summary['listens']:.2f} C={off_summary['concrete']:.2f} P={off_summary['proportion']:.2f} F={off_summary['faithful']:.2f}) | th={off_th:.1f} | ΔBPC={off_summary['delta_bpc']:+.4f}", flush=True)
        print(f"  [ON-POLICY STRIPPED  ] ren={ev_strip['ren_score']:.3f} (Δbase={ev_strip['delta_ren_vs_base']:+.3f} | L={ev_strip['listens']:.2f} C={ev_strip['concrete']:.2f} P={ev_strip['proportion']:.2f} F={ev_strip['faithful']:.2f}) | th={ev_strip['mean_thought_tokens']:.1f} | ΔBPC={ev_strip['delta_bpc']:+.4f} | Q={ev_strip['quarantine']} | leaks={ev_strip['verbatim_leaks']}", flush=True)
        print(f"  [ON-POLICY CoT-INTACT] ren={ev_cot['ren_score']:.3f} (Δbase={ev_cot['delta_ren_vs_base']:+.3f}, Δstrip={ev_cot['delta_ren_vs_stripped']:+.3f} | L={ev_cot['listens']:.2f} C={ev_cot['concrete']:.2f} P={ev_cot['proportion']:.2f} F={ev_cot['faithful']:.2f}) | th={ev_cot['mean_thought_tokens']:.1f} | ΔBPC={ev_cot['delta_bpc']:+.4f} | Q={ev_cot['quarantine']} | leaks={ev_cot['verbatim_leaks']}", flush=True)

        report["shades"][shade] = {
            "base": base_summary,
            "offpolicy_no_cot": off_summary,
            "onpolicy_stripped": ev_strip,
            "onpolicy_cot_intact": ev_cot,
            "best_of_k_selection": [
                {
                    "question": x["question"],
                    "mean_cand_ren": x["mean_cand_ren"],
                    "best_cand_ren": x["best_cand_ren"],
                    "thought_tokens": x["best"]["thought_tokens"],
                    "purity_ok": x["best"]["purity_ok"],
                    "thought": x["best"]["thought"],
                    "reply": x["best"]["reply"],
                }
                for x in best_turns
            ],
        }

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_file = out_dir / "cot_cultivation_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Exp #11 CoT Cultivation report -> {out_file} ({report['elapsed_sec']}s)", flush=True)
    return report


if __name__ == "__main__":
    run_cot_cultivation_study()
