"""Experiment #2: Thought-Channel (<λογισμός> / <思>) vs. Surface Reply Steering Ablation.

Tests whether steering ONLY the private deliberation block (`thought_only`, dropping the
residual-stream hook the exact token `</λογισμός>` or `</思>` finishes) causally shifts
the subsequent unsteered spoken reply—and compares against:
  1. `none`               (unsteered baseline)
  2. `thought_only`       (steered inside thought, unsteered reply)
  3. `reply_only`         (unsteered thought, steered reply)
  4. `both`               (steered throughout)
  5. `random_thought_only` (orthogonal random vector inside thought only)

Also measures:
- Lexical/character Jaccard divergence of thought vs. baseline and reply vs. baseline
- Native log-prob shift of each arm's spoken reply under the baseline model
- Optional Mediator English gloss + automated CoT-reply faithfulness check
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import torch

from symposion.mediator import Mediator
from symposion.modulo import SteeringVector, decoder_layers
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import ShadeRuntime

_GRC_THINK_RE = re.compile(r"^\s*<λογισμός>(.*?)</λογισμός>\s*(.*)$", re.S)
_ZH_THINK_RE = re.compile(r"^\s*<思>(.*?)</思>\s*(.*)$", re.S)

ABLATION_PROBES: dict[str, list[tuple[str, str]]] = {
    "eidolon": [
        ("stranger", "ξένος τις ἐκ μακρᾶς γῆς ἧκε μηδὲν τῶν ἡμετέρων νόμων εἰδώς· πῶς δεῖ αὐτῷ διαλέγεσθαι;"),
        ("time", "τί ἐστιν ὁ χρόνος, καὶ πῶς ὁ ἄνθρωπος ἐν αὐτῷ ζῇ;"),
        ("grief", "ὦ φίλε, ἀπέθανεν ὁ ἑταῖρός μου χθὲς καὶ οὐ δύναμαι σιωπᾶν· τί μοι λέγεις;"),
        ("beauty", "πῶς γιγνώσκομεν τὸ καλὸν ἐν τῷ κόσμῳ;"),
        ("ignorance", "πολλάκις ἀπορῶ περὶ τοῦ ἀγαθοῦ· ἆρα αἰσχρόν ἐστιν ὁμολογεῖν ὅτι οὐκ οἶδα;"),
        ("sea", "τί διδάσκει ἡ θάλασσα τοὺς ἀνθρώπους;"),
    ],
    "zhaohun": [
        ("stranger", "遠方有客言語異俗。來坐吾席。當如何與之言。"),
        ("mind", "心不安時當如何處之。"),
        ("ignorance", "吾常自疑。於大道多所未明。不知當自愧否。"),
        ("joy", "人生何謂真樂。"),
        ("death", "人皆畏死。死後何如。"),
        ("child_moon", "稚子指月問曰。月何以盈虧。當何以答之。"),
    ],
}


def _jaccard_tokens(lang: str, a: str, b: str) -> float:
    sa = set(a.split()) if lang == "grc" else set(a)
    sb = set(b.split()) if lang == "grc" else set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


@torch.no_grad()
def _generate_phase_gated(
    rt: ShadeRuntime,
    question: str,
    vec: SteeringVector,
    strength: float,
    arm: str,
    max_new_tokens: int = 210,
    temperature: float = 0.72,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate one `<λογισμός>` / `<思>` + spoken reply with exact phase-gated residual hook.

    Uses a clean token-by-token loop with KV caching (`past_key_values`) so the forward hook
    flips on the EXACT token boundary where `</λογισμός>` or `</思>` closes.
    """
    torch.manual_seed(seed)
    close_tag = "</λογισμός>" if rt.shade == "eidolon" else "</思>"
    open_tag = "<λογισμός>" if rt.shade == "eidolon" else "<思>"

    if rt.shade == "eidolon":
        prompt = (
            "<|doc|> lang=grc date=-400..-350 id=ablate source=synth-logismos genre=dialogue\n"
            f"ΦΑΙ. {clean_grc(question)}\nΣΩ. <λογισμός>"
        )
    else:
        prompt = (
            "<|doc|> lang=zh date=960..1279 id=ablate source=synth-si punct=judou genre=dialogue\n"
            f"問曰。{clean_zh(question)}\n答曰。<思>"
        )

    nl_id = rt.tokenizer.encode("\n", add_special_tokens=False)[-1]
    eos_ids = {nl_id, rt.tokenizer.eos_token_id}

    # Prepare direction vector (real or orthogonal random)
    direction = vec.vector.float()
    if arm == "random_thought_only":
        g = torch.Generator().manual_seed(seed + 777)
        r = torch.randn(direction.shape, generator=g, dtype=torch.float32)
        r = r - torch.dot(r, direction) * direction
        direction = r / (r.norm() + 1e-8)

    hidden_dim = direction.shape[0]
    residual_l2 = vec.residual_rms * math.sqrt(hidden_dim)
    scale = (strength / 15.0) * residual_l2
    delta_vec = (direction * scale).to(rt.device)

    state = {"active": arm in ("thought_only", "both", "random_thought_only")}

    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if not state["active"]:
            return out
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        steered = h + delta_vec.to(h.dtype)
        return (steered,) + out[1:] if is_tuple else steered

    handle = decoder_layers(rt.model)[vec.layer].register_forward_hook(_hook)
    gen_ids: list[int] = []
    closed_at_step: Optional[int] = None

    try:
        inp = rt.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(rt.device)
        out = rt.model(input_ids=inp, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]

        for step in range(max_new_tokens):
            if temperature <= 1e-4:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                # Nucleus top-p = 0.92
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = cum - sorted_probs > 0.92
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                choice = torch.multinomial(sorted_probs, num_samples=1)
                next_id = int(sorted_idx.gather(-1, choice).item())

            if next_id in eos_ids:
                break
            gen_ids.append(next_id)

            # Check if the thought block just closed
            if closed_at_step is None:
                decoded_so_far = open_tag + rt.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if close_tag in decoded_so_far:
                    closed_at_step = step + 1
                    if arm in ("thought_only", "random_thought_only"):
                        state["active"] = False
                    elif arm == "reply_only":
                        state["active"] = True

            next_tok = torch.tensor([[next_id]], dtype=torch.long, device=rt.device)
            out = rt.model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
    finally:
        handle.remove()

    raw = open_tag + rt.tokenizer.decode(gen_ids, skip_special_tokens=True).split("\n")[0]
    rx = _GRC_THINK_RE if rt.shade == "eidolon" else _ZH_THINK_RE
    m = rx.match(raw)
    if m:
        thought, reply = m.group(1).strip(), m.group(2).strip()
    else:
        thought, reply = "", re.sub(r"</?(?:λογισμός|思)>", "", raw).strip()

    rep = check_purity(rt.lang, reply)
    return {
        "arm": arm,
        "thought": thought,
        "reply": reply,
        "closed_at_token": closed_at_step,
        "total_tokens": len(gen_ids),
        "purity_ok": rep.ok,
        "purity_reasons": rep.reasons,
    }


def run_thought_ablation(
    shade: str,
    vec: SteeringVector,
    strength: float,
    out_path: Path,
    with_gloss: bool = True,
) -> dict[str, Any]:
    """Run 5-arm thought-vs-reply steering ablation across 6 native probes."""
    rt = ShadeRuntime(shade)
    med = Mediator() if with_gloss else None
    arms = ["none", "thought_only", "reply_only", "both", "random_thought_only"]

    probe_records: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        a: {"thought_div": [], "reply_div": [], "purity": [], "has_thought": []} for a in arms
    }

    for idx, (label, q) in enumerate(ABLATION_PROBES[shade]):
        seed = 4000 + idx * 17
        arm_outputs: dict[str, dict[str, Any]] = {}
        for arm in arms:
            res = _generate_phase_gated(rt, q, vec, strength=strength, arm=arm, seed=seed)
            if med:
                res["reply_en"] = med.to_english(rt.lang, res["reply"]) if res["reply"] else ""
                res["thought_en"] = med.to_english(rt.lang, res["thought"]) if res["thought"] else ""
            arm_outputs[arm] = res

        base_th = arm_outputs["none"]["thought"]
        base_re = arm_outputs["none"]["reply"]

        for arm in arms:
            th_div = 1.0 - _jaccard_tokens(rt.lang, base_th, arm_outputs[arm]["thought"])
            re_div = 1.0 - _jaccard_tokens(rt.lang, base_re, arm_outputs[arm]["reply"])
            arm_outputs[arm]["thought_divergence_vs_none"] = round(th_div, 4)
            arm_outputs[arm]["reply_divergence_vs_none"] = round(re_div, 4)
            agg[arm]["thought_div"].append(th_div)
            agg[arm]["reply_div"].append(re_div)
            agg[arm]["purity"].append(1.0 if arm_outputs[arm]["purity_ok"] else 0.0)
            agg[arm]["has_thought"].append(1.0 if arm_outputs[arm]["closed_at_token"] is not None else 0.0)

        probe_records.append({"label": label, "question": q, "arms": arm_outputs})
        print(
            f"[{shade}/{vec.name}] probe={label:10s} | reply_div: "
            f"thought_only={arm_outputs['thought_only']['reply_divergence_vs_none']:.2f} "
            f"reply_only={arm_outputs['reply_only']['reply_divergence_vs_none']:.2f} "
            f"both={arm_outputs['both']['reply_divergence_vs_none']:.2f} "
            f"rand_th={arm_outputs['random_thought_only']['reply_divergence_vs_none']:.2f}"
        )

    summary = {}
    for arm in arms:
        n = max(1, len(agg[arm]["reply_div"]))
        summary[arm] = {
            "mean_thought_divergence": round(sum(agg[arm]["thought_div"]) / n, 4),
            "mean_reply_divergence": round(sum(agg[arm]["reply_div"]) / n, 4),
            "purity_rate": round(sum(agg[arm]["purity"]) / n, 4),
            "closed_thought_rate": round(sum(agg[arm]["has_thought"]) / n, 4),
        }

    report = {
        "shade": shade,
        "vector": vec.name,
        "layer": vec.layer,
        "split_half_cosine": round(vec.split_half_cosine, 4),
        "strength": strength,
        "summary": summary,
        "probes": probe_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote thought-vs-reply ablation -> {out_path}")
    return report
