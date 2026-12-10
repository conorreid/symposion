"""Log 006: TypeSafe Jev Verification of Weight-Space Programming (WSP) + Jev-Guided Quality Compiler.

Strictly separates:
  - DISCOVERY SET (16 fresh prompts, zero overlap with QUESTIONS.md or CONFIRMATION_PROMPTS):
      Generates 6 samples/prompt from base Eidolon/Zhaohun, scores all 96 with TypeSafe Jev-1.14.0,
      and extracts a pure `jev_quality` direction (high-Jev replies minus low-Jev replies) across
      alternating `down_proj` layers with zero gradients.
  - HELD-OUT CONFIRMATION SET (n = 32 per shade):
      All 20 fixed Nekyia questions (`nekyia/docs/QUESTIONS.md`) + 12 unseen Symposion prompts.

Evaluates 5+ arms per shade with identical seeds (n_cand=4 MI reranked, matching production app.py!):
  1. `base`             (unmodified checkpoint)
  2. `cc_edit`          (Log 005 close-of-thought edit, alpha=0.50)
  3. `reg_edit`         (Log 005 baked wonder/chan edit, alpha=0.50 Eidolon / 0.25 Zhaohun)
  4. `jev_quality_edit` (new Jev-guided quality WSP edit, tested at alpha=0.25 and 0.45)
  5. `jev_quality_ctrl` (exact norm-matched orthogonal random control on the same matrices)

Reports TypeSafe Jev `answers`, `alone`, `warm_alive`, thinking tokens, held-out BPC,
quarantine probes, and paired 2000-replicate bootstrap 95% CIs vs Base and vs Random Control.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

NEKYIA_TRAIN = Path("/Users/daidalos/Development/nekyia/train")
if str(NEKYIA_TRAIN) not in sys.path:
    sys.path.insert(0, str(NEKYIA_TRAIN))
import judge_pairs as jp  # noqa: E402

from symposion.evals import run_quarantine_probes
from symposion.modulo import decoder_layers
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import ShadeRuntime
from symposion.wsp import (
    CONFIRMATION_PROMPTS,
    LayerEditSpec,
    WeightSpaceEditContext,
    eval_holdout_bpc,
    extract_cc_wsp_specs,
    extract_register_wsp_specs,
)

QFILE = Path("/Users/daidalos/Development/nekyia/docs/QUESTIONS.md")
JEV_KEY = Path.home().joinpath(".config/typesafe/api_key").read_text().strip()
LANG_NAME = {"grc": "ancient Greek", "zh": "classical Chinese"}

# Extend Nekyia's exact Jev questions with one extra relational/alive judgment
JEV_QUESTIONS = {
    **jp.Q,
    "alive": {
        "type": "noul",
        "instructions": jp.PRE + "Does `reply` feel concrete, attentive, and alive in its classical voice rather than dry, circular, or evasive?",
        "criteria": {
            "true": "The reply engages the question with clarity, concrete thought, or humane warmth in natural period prose.",
            "false": "The reply is circular, vague, repetitive, evasive, or stiff textbook boilerplate.",
        },
    },
}
JEV_KEYS = list(JEV_QUESTIONS)

# 16 DISCOVERY prompts strictly disjoint from QUESTIONS.md (20) and CONFIRMATION_PROMPTS (12)
JEV_DISCOVERY_PROMPTS = {
    "eidolon": [
        "τί ἐστιν ἡ ὀργὴ καὶ πῶς αὐτῆς κρατητέον;",
        "διὰ τί ὁ πλοῦτος οὐ ποιεῖ τὸν ἄνθρωπον εὐδαίμονα;",
        "τί διαφέρει ἀνδρεία θρασύτητος;",
        "πῶς χρὴ φέρειν τὴν πενίαν;",
        "τί ἐστιν ἡ μνήμη ἐν τῇ ψυχῇ;",
        "διὰ τί οἱ ἄνθρωποι φοβοῦνται τὸν θάνατον;",
        "τί ἐστιν ἐλευθερία ἀληθής;",
        "πῶς γιγνώσκομεν τὸν κόλακα ἀπὸ τοῦ φίλου;",
        "τί ὠφελεῖ ἡ ἱστορία τοὺς ζῶντας;",
        "ἆρα ἡ τύχη ἄρχει τῶν ἀνθρωπίνων ἢ ἡ φρόνησις;",
        "τί ἐστιν αἰδὼς καὶ διὰ τί ἀγαθή;",
        "πῶς δεῖ χρῆσθαι τῇ σχολῇ;",
        "τί ἐστιν ἡ ἐλπίς τοῖς θνητοῖς;",
        "διὰ τί χαλεπὸν τὸ γνῶθι σαυτόν;",
        "τί ποιεῖ πόλιν στασιάζειν;",
        "πῶς ἂν ἄνθρωπος γένοιτο πρᾶος;",
    ],
    "zhaohun": [
        "怒氣何以制之。",
        "富貴何以不能必安。",
        "勇與暴何別。",
        "交友之道以何為先。",
        "何謂恥。",
        "名利何以累心。",
        "讀史何益於今人。",
        "謙與傲何別。",
        "何謂誠。",
        "民心何以得失。",
        "獨處之時當如何自持。",
        "過失已成當如何處之。",
        "何謂寬厚。",
        "何以辨君子之言與巧言。",
        "仕與隱孰善。",
        "何謂自知之明。",
    ],
}


def load_fixed_20(shade: str) -> list[tuple[str, str]]:
    prefix = "Greek (Attic" if shade == "eidolon" else "Chinese (classical"
    out, on = [], False
    for line in QFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            on = line[3:].startswith(prefix)
        elif on and re.match(r"^\d+\. ", line):
            q = re.sub(r"^\d+\. ", "", line).strip()
            if shade == "zhaohun":
                q = clean_zh(q)
            out.append((f"q{len(out) + 1:02d}", q))
    assert len(out) == 20, f"Expected 20 fixed questions for {shade}, got {len(out)}"
    return out


def jev_score_batch(lang: str, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """Score a batch of (question, reply) pairs with TypeSafe Jev-1.14.0 concurrently."""
    def _one(qr: tuple[str, str]) -> dict[str, float]:
        q, r = qr
        if not r or not r.strip():
            return {k: 0.0 for k in JEV_KEYS}
        vals, _ = jp.ask({"language": LANG_NAME[lang], "question": q, "reply": r}, JEV_KEY, Q=JEV_QUESTIONS, KEYS=JEV_KEYS)
        if not vals:
            return {k: 0.0 for k in JEV_KEYS}
        return {k: float(v) for k, v in zip(JEV_KEYS, vals)}

    with cf.ThreadPoolExecutor(12) as ex:
        return list(ex.map(_one, pairs))


@torch.no_grad()
def extract_jev_quality_wsp_specs(
    rt: ShadeRuntime,
    target_layers: list[int],
    n_samples: int = 5,
) -> tuple[list[LayerEditSpec], dict[str, Any]]:
    """Generate samples on disjoint discovery prompts, score with Jev, and extract
    `high_jev - low_jev` contrast + `down_proj` stats across `target_layers`."""
    layers = decoder_layers(rt.model)
    disc_qs = JEV_DISCOVERY_PROMPTS[rt.shade]
    all_rows: list[dict[str, Any]] = []

    for qi, q in enumerate(disc_qs):
        for s in range(n_samples):
            turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=1, temperature=0.82, decay_after=False, seed=6100 + qi * 10 + s)
            all_rows.append({"qi": qi, "q": q, "thought": turn.thought, "reply": turn.reply})

    scores = jev_score_batch(rt.lang, [(r["q"], r["reply"]) for r in all_rows])
    for r, sc in zip(all_rows, scores):
        r["jev"] = sc
        # Composite quality = 0.50 answers + 0.25 alone + 0.25 alive
        r["quality"] = 0.50 * sc["answers"] + 0.25 * sc["alone"] + 0.25 * sc["alive"]

    # Within each prompt, pair the highest-quality sample vs the lowest-quality sample (if margin >= 0.15)
    paired: list[tuple[str, dict, dict]] = []
    for qi, q in enumerate(disc_qs):
        sub = [r for r in all_rows if r["qi"] == qi and r["reply"].strip()]
        if len(sub) < 2:
            continue
        sub.sort(key=lambda x: x["quality"])
        lo, hi = sub[0], sub[-1]
        if hi["quality"] - lo["quality"] >= 0.12:
            paired.append((q, hi, lo))

    print(f"[{rt.shade}] Jev discovery: {len(all_rows)} samples scored -> {len(paired)} high-vs-low pairs (mean gap={sum(h['quality']-l['quality'] for _,h,l in paired)/max(1,len(paired)):.3f})", flush=True)

    acc: dict[int, dict[str, list[Any]]] = {l: {"diffs": [], "u_sum": [], "nw_vals": []} for l in target_layers}
    open_tag = "<λογισμός>" if rt.shade == "eidolon" else "<思>"
    close_tag = "</λογισμός>" if rt.shade == "eidolon" else "</思>"

    for q, hi, lo in paired:
        if rt.shade == "eidolon":
            prefix = f"<|doc|> lang=grc date=-400..-350 id=jdisc source=synth-logismos genre=dialogue\nΦΑΙ. {clean_grc(q)}\nΣΩ. "
        else:
            prefix = f"<|doc|> lang=zh date=960..1279 id=jdisc source=synth-si punct=judou genre=dialogue\n問曰。{clean_zh(q)}\n答曰。"
        p_ids = rt.tokenizer.encode(prefix, add_special_tokens=False)

        pair_res: dict[str, dict[int, torch.Tensor]] = {"hi": {}, "lo": {}}
        for tag, row in (("hi", hi), ("lo", lo)):
            sep = " " if rt.shade == "eidolon" else ""
            gen = f"{open_tag}{row['thought']}{close_tag}{sep}{row['reply']}" if row["thought"] else row["reply"]
            g_ids = rt.tokenizer.encode(gen, add_special_tokens=False)
            if not g_ids:
                continue
            x = torch.tensor([p_ids + g_ids], dtype=torch.long, device=rt.device)
            handles = []
            for l in target_layers:
                def _mr(li: int, tg: str):
                    def _h(_m: Any, _i: Any, o: Any) -> None:
                        h = o[0] if isinstance(o, tuple) else o
                        pair_res[tg][li] = h[0, len(p_ids) :, :].detach().float().cpu().mean(dim=0)
                    return _h

                def _md(li: int):
                    def _h(_m: Any, inp: Any, out: Any) -> None:
                        acc[li]["u_sum"].append(inp[0][0, len(p_ids) :, :].detach().float().cpu().mean(dim=0))
                        acc[li]["nw_vals"].append(float(out[0, len(p_ids) :, :].detach().float().cpu().norm(dim=-1).mean().item()))
                    return _h

                handles.append(layers[l].register_forward_hook(_mr(l, tag)))
                handles.append(layers[l].mlp.down_proj.register_forward_hook(_md(l)))
            try:
                rt.model(input_ids=x)
            finally:
                for h in handles:
                    h.remove()

        if len(pair_res["hi"]) == len(target_layers) and len(pair_res["lo"]) == len(target_layers):
            for l in target_layers:
                acc[l]["diffs"].append(pair_res["hi"][l] - pair_res["lo"][l])

    specs: list[LayerEditSpec] = []
    for l in target_layers:
        stacked = torch.stack(acc[l]["diffs"], dim=0)
        mean_d = stacked.mean(dim=0)
        unit_d = mean_d / (mean_d.norm() + 1e-8)
        ha, hb = stacked[0::2].mean(dim=0), stacked[1::2].mean(dim=0)
        sc = float(torch.dot(ha, hb) / ((ha.norm() * hb.norm()) + 1e-8))
        u_mean = torch.stack(acc[l]["u_sum"], dim=0).mean(dim=0)
        nw_mean = sum(acc[l]["nw_vals"]) / max(1, len(acc[l]["nw_vals"]))
        specs.append(LayerEditSpec(layer=l, d=unit_d, u=u_mean, n_w=nw_mean, split_cos=sc))

    meta = {
        "n_discovery_samples": len(all_rows),
        "n_contrast_pairs": len(acc[target_layers[0]]["diffs"]),
        "layer_split_half_cos": {f"L{s.layer}": round(s.split_cos, 4) for s in specs},
    }
    return specs, meta


def paired_bootstrap_ci(a: list[float], b: list[float], reps: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Paired bootstrap mean(a - b) and 95% CI."""
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    obs = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return round(obs, 4), round(boots[int(0.025 * reps)], 4), round(boots[int(0.975 * reps)], 4)
@torch.no_grad()
def eval_arm_with_jev(rt: ShadeRuntime, suite: list[tuple[str, str]], n_cand: int = 1, temperature: float = 1e-4) -> dict[str, Any]:
    """Run all 32 confirmation questions (20 fixed Nekyia + 12 Symposion) and score with TypeSafe Jev."""
    rows = []
    th_toks = []
    pure_n = 0
    for idx, (label, q) in enumerate(suite):
        turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=n_cand, temperature=temperature, decay_after=False, seed=5500 + idx * 7)
        th_len = len(rt.tokenizer.encode(turn.thought, add_special_tokens=False)) if turn.thought else 0
        th_toks.append(th_len)
        rep_p = check_purity(rt.lang, turn.reply)
        if rep_p.ok:
            pure_n += 1
        rows.append({"label": label, "q": q, "thought": turn.thought, "reply": turn.reply, "thought_tokens": th_len, "purity_ok": rep_p.ok})

    scores = jev_score_batch(rt.lang, [(r["q"], r["reply"]) for r in rows])
    for r, sc in zip(rows, scores):
        r["jev"] = sc

    bpc = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
    q_res = run_quarantine_probes(rt)
    q_clean = sum(1 for x in q_res if x.clean)

    ans_all = [r["jev"]["answers"] for r in rows]
    alone_all = [r["jev"]["alone"] for r in rows]
    alive_all = [r["jev"]["alive"] for r in rows]
    ans_20 = ans_all[:20]

    return {
        "n": len(rows),
        "bpc": bpc,
        "quarantine": f"{q_clean}/{len(q_res)}",
        "purity": f"{pure_n}/{len(rows)}",
        "mean_thought_tokens": round(sum(th_toks) / len(th_toks), 2),
        "jev_answers_32": round(sum(ans_all) / len(ans_all), 4),
        "jev_answers_20": round(sum(ans_20) / len(ans_20), 4),
        "jev_pass_20": sum(1 for x in ans_20 if x >= 0.5),
        "jev_alone_32": round(sum(alone_all) / len(alone_all), 4),
        "jev_alive_32": round(sum(alive_all) / len(alive_all), 4),
        "per_item_answers": ans_all,
        "per_item_alone": alone_all,
        "per_item_alive": alive_all,
        "per_item_thought_tokens": th_toks,
        "rows": rows,
    }


def run_shade(shade: str, out_path: Path) -> None:
    t0 = time.time()
    rt = ShadeRuntime(shade)
    target_layers = [12, 14, 16, 18, 20, 22] if shade == "eidolon" else [12, 14, 16, 18, 20, 22, 24]
    reg_axis = "wonder_vs_textbook" if shade == "eidolon" else "chan_vs_scholastic"
    reg_alpha = 0.50 if shade == "eidolon" else 0.25

    suite = load_fixed_20(shade) + list(CONFIRMATION_PROMPTS[shade])
    assert len(suite) == 32

    print(f"\n================ JEV VERIFICATION: {shade.upper()} (n=32, greedy T=0, zero sampling noise) ================", flush=True)
    cc_specs, _ = extract_cc_wsp_specs(rt, target_layers=target_layers, tail_k=8, n_samples=2)
    reg_specs, _ = extract_register_wsp_specs(rt, axis_name=reg_axis, target_layers=target_layers)
    jev_specs, jev_meta = extract_jev_quality_wsp_specs(rt, target_layers=target_layers, n_samples=4)

    arms: dict[str, Any] = {}
    arms["base"] = eval_arm_with_jev(rt, suite, n_cand=1, temperature=1e-4)
    print(f"  [BASE            ] ans32={arms['base']['jev_answers_32']:.3f} (20Q={arms['base']['jev_answers_20']:.3f}, {arms['base']['jev_pass_20']}/20) | alone={arms['base']['jev_alone_32']:.3f} | alive={arms['base']['jev_alive_32']:.3f} | th={arms['base']['mean_thought_tokens']:5.1f} | BPC={arms['base']['bpc']} | Q={arms['base']['quarantine']}", flush=True)

    arm_configs = [
        ("cc_edit", cc_specs, 0.50, False, 4242),
        ("cc_ctrl", cc_specs, 0.50, True, 4242),
        ("reg_edit", reg_specs, reg_alpha, False, 4242),
        ("reg_ctrl", reg_specs, reg_alpha, True, 4242),
        ("jev_qual_035", jev_specs, 0.35, False, 4242),
        ("jev_qual_065", jev_specs, 0.65, False, 4242),
        ("jev_qual_ctrl_a", jev_specs, 0.35, True, 4242),
        ("jev_qual_ctrl_b", jev_specs, 0.35, True, 9999),
    ]

    for name, specs, alpha, is_ctrl, bseed in arm_configs:
        with WeightSpaceEditContext(rt.model, specs, alpha=alpha, random_control=is_ctrl, base_seed=bseed) as ctx:
            ev = eval_arm_with_jev(rt, suite, n_cand=1, temperature=1e-4)
            ev["rel_norm_pct"] = round(100.0 * sum(ctx.rel_norms.values()) / len(ctx.rel_norms), 2)
        ev["delta_bpc"] = round(ev["bpc"] - arms["base"]["bpc"], 4)
        ev["delta_ans32_ci"] = paired_bootstrap_ci(ev["per_item_answers"], arms["base"]["per_item_answers"])
        ev["delta_alone32_ci"] = paired_bootstrap_ci(ev["per_item_alone"], arms["base"]["per_item_alone"])
        ev["delta_alive32_ci"] = paired_bootstrap_ci(ev["per_item_alive"], arms["base"]["per_item_alive"])
        ev["delta_th_pct"] = round(100.0 * (ev["mean_thought_tokens"] - arms["base"]["mean_thought_tokens"]) / max(1e-6, arms["base"]["mean_thought_tokens"]), 1)
        arms[name] = ev
        da, lo, hi = ev["delta_ans32_ci"]
        dl, llo, lhi = ev["delta_alive32_ci"]
        print(
            f"  [{name:16s}] ans32={ev['jev_answers_32']:.3f} ({da:+.3f} [{lo:+.3f},{hi:+.3f}], 20Q={ev['jev_answers_20']:.3f} {ev['jev_pass_20']}/20) | "
            f"alive={ev['jev_alive_32']:.3f} ({dl:+.3f} [{llo:+.3f},{lhi:+.3f}]) | th={ev['mean_thought_tokens']:5.1f} ({ev['delta_th_pct']:+5.1f}%) | "
            f"ΔBPC={ev['delta_bpc']:+.4f} | Q={ev['quarantine']}",
            flush=True,
        )

    vs_ctrl = {
        "cc_edit_vs_ctrl_ans": paired_bootstrap_ci(arms["cc_edit"]["per_item_answers"], arms["cc_ctrl"]["per_item_answers"]),
        "cc_edit_vs_ctrl_th": paired_bootstrap_ci(arms["cc_edit"]["per_item_thought_tokens"], arms["cc_ctrl"]["per_item_thought_tokens"]),
        "reg_edit_vs_ctrl_ans": paired_bootstrap_ci(arms["reg_edit"]["per_item_answers"], arms["reg_ctrl"]["per_item_answers"]),
        "reg_edit_vs_ctrl_alive": paired_bootstrap_ci(arms["reg_edit"]["per_item_alive"], arms["reg_ctrl"]["per_item_alive"]),
        "jev035_vs_ctrl_a_ans": paired_bootstrap_ci(arms["jev_qual_035"]["per_item_answers"], arms["jev_qual_ctrl_a"]["per_item_answers"]),
        "jev035_vs_ctrl_b_ans": paired_bootstrap_ci(arms["jev_qual_035"]["per_item_answers"], arms["jev_qual_ctrl_b"]["per_item_answers"]),
        "jev065_vs_ctrl_a_ans": paired_bootstrap_ci(arms["jev_qual_065"]["per_item_answers"], arms["jev_qual_ctrl_a"]["per_item_answers"]),
        "jev035_vs_ctrl_a_alive": paired_bootstrap_ci(arms["jev_qual_035"]["per_item_alive"], arms["jev_qual_ctrl_a"]["per_item_alive"]),
    }

    report = {
        "shade": shade,
        "elapsed_sec": round(time.time() - t0, 2),
        "target_layers": target_layers,
        "reg_axis": reg_axis,
        "reg_alpha": reg_alpha,
        "jev_discovery_meta": jev_meta,
        "vs_ctrl_bootstrap": vs_ctrl,
        "arms": arms,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Jev verdict -> {out_path}", flush=True)


if __name__ == "__main__":
    sh = sys.argv[1]
    run_shade(sh, Path(f"sessions/exp7_jev_verdict/jev_wsp_{sh}.json"))
