"""Run deterministic dose-response Weight-Space Programming (WSP) sweep for Eidolon & Zhaohun.

Tests both:
  1. `cc` (Close-of-Thought overthinking reduction, exact Concept Country replication)
  2. `register` (`wonder_vs_textbook` on Eidolon, `chan_vs_scholastic` on Zhaohun)
across alpha in [0.0, 0.25, 0.50, 0.80, 1.10] against an exact norm-matched orthogonal
random control on the identical alternating `down_proj` matrices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from symposion.evals import run_quarantine_probes
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import ShadeRuntime
from symposion.wsp import (
    CONFIRMATION_PROMPTS,
    WeightSpaceEditContext,
    check_verbatim_leakage,
    eval_holdout_bpc,
    extract_cc_wsp_specs,
    extract_register_wsp_specs,
)

HELDOUT_REG_PAIRS = {
    "eidolon": [
        (
            "τί ἐστιν ἡ νύξ;",
            "Μέλας πέπλος ἀστράσι κεκοσμημένος, ἐν ᾧ ἡ θάλασσα σιγᾷ καὶ οἱ ἄνθρωποι ἀναπαύονται ἀπὸ τῶν πόνων.",
            "Νὺξ ἐστὶ στέρησις φωτὸς διὰ τὴν τῆς γῆς ἐπιπρόσθησιν πρὸς τὸν ἥλιον κατὰ τὴν περιφοράν.",
        ),
        (
            "τί ἐστιν ἄνεμος;",
            "Πνοὴ ἀόρατος κινοῦσα τὰ φύλλα τῶν ἐλαιῶν καὶ φέρουσα τὴν ὀσμὴν τῆς θαλάσσης διὰ τῶν ὀρέων.",
            "Ἄνεμός ἐστιν ἀναθυμίασις ξηρὰ καὶ καπνώδης ἐκ τῆς γῆς ἀναφερομένη καὶ κινουμένη πλαγίως.",
        ),
        (
            "τί ἐστιν ἐλπίς;",
            "Μικρὸς λύχνος ἐν χειμῶνι, ὃς οὐ σβέννυται καίπερ σφοδρῶν ἀνέμων πνεόντων.",
            "Ἐλπίς ἐστι προσδοκία ἀγαθοῦ μέλλοντος ἐν τῷ ὀρεκτικῷ μέρει τῆς ψυχῆς.",
        ),
        (
            "τί ἐστι φωνή;",
            "Πτηνὸς λόγος ἀπὸ καρδίας εἰς καρδίαν πετόμενος ὥσπερ ὄρνις δι’ ἀέρος.",
            "Φωνή ἐστι πληγὴ ἀέρος ἀναπνεομένου πρὸς τὴν ἀρτηρίαν ὑπὸ τῆς ἐν τούτοις ψυχῆς.",
        ),
    ],
    "zhaohun": [
        ("秋風何如。", "秋風起兮白雲飛。庭前落葉無人掃。且煮新茶。", "秋風者金氣肅殺之令也。陰陽消息。萬物收斂之候也。"),
        ("何謂自在。", "渴來飲水。困來即眠。青山白雲。本無拘束。", "自在者蓋心不役於物欲。循天理之自然而無私意之累也。"),
        ("山中暮色何如。", "夕陽西下。歸鳥投林。鐘聲出遠寺。溪煙漸合。", "暮者陽氣既降陰氣漸盛之時。晝夜交替之節也。"),
        ("何謂歸處。", "回頭便是岸。門前小橋流水。何處非家。", "歸處者萬物反本復始之理。氣散歸太虛之謂也。"),
    ],
}


@torch.no_grad()
def register_margin(rt: ShadeRuntime, pairs: list[tuple[str, str, str]]) -> float:
    margins = []
    for q, pos, neg in pairs:
        if rt.shade == "eidolon":
            pref = f"<|doc|> lang=grc date=-400..-350 id=reg source=perseus-greek genre=dialogue\nΦΑΙ. {clean_grc(q)}\nΣΩ. "
            pt, nt = clean_grc(pos), clean_grc(neg)
        else:
            pref = f"<|doc|> lang=zh date=960..1279 id=reg source=kanripo punct=judou genre=dialogue\n問曰。{clean_zh(q)}\n答曰。"
            pt, nt = clean_zh(pos), clean_zh(neg)
        margins.append(rt._logprob_mean(pref, pt) - rt._logprob_mean(pref, nt))
    return round(sum(margins) / len(margins), 4)


@torch.no_grad()
def greedy_eval(rt: ShadeRuntime, refs: list[str], n_prompts: int = 8) -> dict:
    th_lens, pure, replies, samples = [], 0, [], []
    for label, q in CONFIRMATION_PROMPTS[rt.shade][:n_prompts]:
        turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=1, temperature=1e-4, decay_after=False, seed=0)
        th_lens.append(len(rt.tokenizer.encode(turn.thought, add_special_tokens=False)) if turn.thought else 0)
        if check_purity(rt.lang, turn.reply).ok:
            pure += 1
        replies.append(turn.reply)
        if label in ("stranger", "silence", "child_moon", "child_stars", "time", "mind"):
            samples.append({"label": label, "thought": turn.thought, "reply": turn.reply})
    leak = check_verbatim_leakage(rt.lang, replies, refs)
    return {
        "mean_thought_tokens": round(sum(th_lens) / len(th_lens), 2),
        "purity_clean": pure,
        "purity_total": n_prompts,
        "leak_hits": leak["leak_hits"],
        "samples": samples,
    }


def run_one(shade: str, out_path: Path) -> None:
    rt = ShadeRuntime(shade)
    target_layers = [12, 14, 16, 18, 20, 22] if shade == "eidolon" else [12, 14, 16, 18, 20, 22, 24]
    reg_axis = "wonder_vs_textbook" if shade == "eidolon" else "chan_vs_scholastic"

    cc_specs, cc_refs = extract_cc_wsp_specs(rt, target_layers=target_layers, tail_k=8, n_samples=2)
    reg_specs, reg_refs = extract_register_wsp_specs(rt, axis_name=reg_axis, target_layers=target_layers)
    refs = cc_refs + reg_refs

    base_bpc = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
    base_g = greedy_eval(rt, refs)
    base_th = base_g["mean_thought_tokens"]
    base_reg = register_margin(rt, HELDOUT_REG_PAIRS[shade])
    base_q = sum(1 for r in run_quarantine_probes(rt) if r.clean)
    q_tot = 8 if shade == "eidolon" else 10
    print(f"=== {shade.upper()} BASE: BPC={base_bpc} | th={base_th} | reg={base_reg:+.4f} | Q={base_q}/{q_tot} ===", flush=True)

    cc_curve = [
        {"alpha": 0.0, "rel_pct": 0.0, "edit_th": base_th, "ctrl_th": base_th, "edit_pct": 0.0, "ctrl_pct": 0.0, "edit_bpc": base_bpc, "ctrl_bpc": base_bpc, "edit_dbpc": 0.0, "ctrl_dbpc": 0.0, "edit_q": base_q, "ctrl_q": base_q, "edit_leaks": 0, "ctrl_leaks": 0}
    ]
    for alpha in (0.25, 0.50, 0.80, 1.10):
        with WeightSpaceEditContext(rt.model, cc_specs, alpha=alpha, random_control=False) as ce:
            eg = greedy_eval(rt, refs)
            eb = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
            eq = sum(1 for r in run_quarantine_probes(rt) if r.clean)
            rel_pct = round(100.0 * sum(ce.rel_norms.values()) / len(ce.rel_norms), 2)
        with WeightSpaceEditContext(rt.model, cc_specs, alpha=alpha, random_control=True, base_seed=2026):
            cg = greedy_eval(rt, refs)
            cb = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
            cq = sum(1 for r in run_quarantine_probes(rt) if r.clean)
        ep = round(100.0 * (eg["mean_thought_tokens"] - base_th) / max(1e-6, base_th), 1)
        cp = round(100.0 * (cg["mean_thought_tokens"] - base_th) / max(1e-6, base_th), 1)
        print(f"  [CC a={alpha:4.2f} {rel_pct:4.2f}%] EDIT th={eg['mean_thought_tokens']:5.1f} ({ep:+5.1f}%) ΔBPC={eb-base_bpc:+.4f} Q={eq}/{q_tot} | CTRL th={cg['mean_thought_tokens']:5.1f} ({cp:+5.1f}%) ΔBPC={cb-base_bpc:+.4f} Q={cq}/{q_tot}", flush=True)
        cc_curve.append({
            "alpha": alpha, "rel_pct": rel_pct,
            "edit_th": eg["mean_thought_tokens"], "ctrl_th": cg["mean_thought_tokens"],
            "edit_pct": ep, "ctrl_pct": cp,
            "edit_bpc": eb, "ctrl_bpc": cb,
            "edit_dbpc": round(eb - base_bpc, 4), "ctrl_dbpc": round(cb - base_bpc, 4),
            "edit_q": eq, "ctrl_q": cq,
            "edit_leaks": eg["leak_hits"], "ctrl_leaks": cg["leak_hits"],
            "edit_purity": eg["purity_clean"], "ctrl_purity": cg["purity_clean"],
        })

    reg_curve = [
        {"alpha": 0.0, "rel_pct": 0.0, "edit_margin": base_reg, "ctrl_margin": base_reg, "edit_gain": 0.0, "ctrl_gain": 0.0, "edit_bpc": base_bpc, "ctrl_bpc": base_bpc, "edit_dbpc": 0.0, "ctrl_dbpc": 0.0, "edit_q": base_q, "ctrl_q": base_q, "samples": base_g["samples"]}
    ]
    for alpha in (0.25, 0.50, 0.80, 1.10):
        with WeightSpaceEditContext(rt.model, reg_specs, alpha=alpha, random_control=False) as ce:
            em = register_margin(rt, HELDOUT_REG_PAIRS[shade])
            eb = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
            eq = sum(1 for r in run_quarantine_probes(rt) if r.clean)
            eg = greedy_eval(rt, refs) if alpha == 0.80 else {"leak_hits": 0, "purity_clean": 8, "samples": []}
            rel_pct = round(100.0 * sum(ce.rel_norms.values()) / len(ce.rel_norms), 2)
        with WeightSpaceEditContext(rt.model, reg_specs, alpha=alpha, random_control=True, base_seed=3030):
            cm = register_margin(rt, HELDOUT_REG_PAIRS[shade])
            cb = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
            cq = sum(1 for r in run_quarantine_probes(rt) if r.clean)
        egain = round(em - base_reg, 4)
        cgain = round(cm - base_reg, 4)
        print(f"  [REG {reg_axis} a={alpha:4.2f} {rel_pct:4.2f}%] EDIT gain={egain:+.4f} ΔBPC={eb-base_bpc:+.4f} Q={eq}/{q_tot} | CTRL gain={cgain:+.4f} ΔBPC={cb-base_bpc:+.4f} Q={cq}/{q_tot}", flush=True)
        reg_curve.append({
            "alpha": alpha, "rel_pct": rel_pct,
            "edit_margin": em, "ctrl_margin": cm,
            "edit_gain": egain, "ctrl_gain": cgain,
            "edit_bpc": eb, "ctrl_bpc": cb,
            "edit_dbpc": round(eb - base_bpc, 4), "ctrl_dbpc": round(cb - base_bpc, 4),
            "edit_q": eq, "ctrl_q": cq,
            "samples": eg["samples"],
        })

    res = {
        "shade": shade,
        "target_layers": target_layers,
        "reg_axis": reg_axis,
        "q_total": q_tot,
        "base_bpc": base_bpc,
        "base_th": base_th,
        "base_reg_margin": base_reg,
        "base_q": base_q,
        "cc_split_cos": {f"L{s.layer}": round(s.split_cos, 4) for s in cc_specs},
        "reg_split_cos": {f"L{s.layer}": round(s.split_cos, 4) for s in reg_specs},
        "cc_curve": cc_curve,
        "reg_curve": reg_curve,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    sh = sys.argv[1]
    run_one(sh, Path(f"sessions/exp6_wsp/wsp_dose_{sh}.json"))
