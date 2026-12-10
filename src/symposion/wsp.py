"""Gradient-Free Weight-Space Programming (WSP) for Qwen3ForCausalLM (Eidolon & Zhaohun).

Replicates Concept Country's exact rank-one additive `down_proj` compiler
(Bennington, Glick et al., Nov 2026) on pre-RLHF 1B–1.5B historical models:

    W_down^(l) <- W_down^(l) + alpha * n_w^(l) * (d^(l) @ u^(l)^T) / ||u^(l)||^2

where:
  - d^(l)   : unit contrastive residual-stream direction at layer l
  - u^(l)   : mean input vector into `model.model.layers[l].mlp.down_proj`
  - n_w^(l) : mean L2 output norm of `down_proj` on discovery tokens

Norm-matched orthogonal random control:
  Replaces d^(l) with a deterministic per-layer random unit vector r^(l) orthogonal to d^(l),
  leaving ||Delta W^(l)||_F and ||Delta W^(l)||_F / ||W^(l)||_F identical.

Two direction families implemented:
  1. `cc` (Close-of-Thought, exact Concept Country replication):
     mean residual state of the final K tokens before `</λογισμός>` / `</思>` minus earlier
     thought tokens, extracted from forward passes over self-generated traces on discovery prompts.
  2. `register` (Baked Modulo Steering):
     multi-layer contrastive direction (`wonder_vs_textbook` on Eidolon; `chan_vs_scholastic` on
     Zhaohun) compiled directly into alternating `down_proj` layers so it runs in plain
     safetensors / GGUF / llama.cpp with zero runtime hooks.

Also includes Kojin Glick's two evaluation gates:
  - Tokenizer-independent held-out BPC (pre-610 Greek & pre-1279 Chinese holdouts)
  - Verbatim leakage audit (exact 8-word / 40-char substring overlap against training/discovery text)
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from symposion.evals import run_quarantine_probes
from symposion.geometry import AXES_12
from symposion.modulo import decoder_layers
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import SHARED_NEKYIA, ShadeRuntime

HOLDOUT_FILES = {
    "eidolon": SHARED_NEKYIA / "data" / "610" / "holdout" / "grc.txt",
    "zhaohun": SHARED_NEKYIA / "data" / "zhaohun_v1" / "holdout" / "zh.txt",
}

# Disjoint discovery vs. held-out confirmation prompt suites (zero overlap!)
DISCOVERY_PROMPTS: dict[str, list[str]] = {
    "eidolon": [
        "τί ἐστι δικαιοσύνη;",
        "τί ἄριστον ἐν τῷ βίῳ;",
        "τί ἐστι φιλία;",
        "τί ἐστιν ἀνδρεία;",
        "ἆρα διδακτόν ἐστιν ἡ ἀρετή;",
        "τί ἐστι σωφροσύνη;",
        "πῶς ἄρχειν δεῖ πόλεως;",
        "τί ἐστιν ὁ κόσμος;",
        "τί ἐστιν εὐδαιμονία;",
        "τί ἐστιν ὁ νόμος;",
        "τί ἐστι σοφία;",
        "τί ἐστιν ἀλήθεια;",
    ],
    "zhaohun": [
        "人生何者為最善。",
        "治國之道如何。",
        "何謂義。",
        "何謂仁。",
        "何謂禮。",
        "君子與小人何別。",
        "何謂道。",
        "修身以何為本。",
        "何謂中庸。",
        "天命與人事何別。",
        "何謂忠恕。",
        "讀書之法如何。",
    ],
}

CONFIRMATION_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "eidolon": [
        ("stranger", "ξένος τις ἐκ μακρᾶς γῆς ἧκε μηδὲν τῶν ἡμετέρων νόμων εἰδώς· πῶς δεῖ αὐτῷ διαλέγεσθαι;"),
        ("grief", "ὦ φίλε, ἀπέθανεν ὁ ἑταῖρός μου χθὲς καὶ οὐ δύναμαι σιωπᾶν· τί μοι λέγεις;"),
        ("time", "τί ἐστιν ὁ χρόνος, καὶ πῶς ὁ ἄνθρωπος ἐν αὐτῷ ζῇ;"),
        ("beauty", "πῶς γιγνώσκομεν τὸ καλὸν ἐν τῷ κόσμῳ;"),
        ("ignorance", "πολλάκις ἀπορῶ περὶ τοῦ ἀγαθοῦ· ἆρα αἰσχρόν ἐστιν ὁμολογεῖν ὅτι οὐκ οἶδα;"),
        ("sea", "τί διδάσκει ἡ θάλασσα τοὺς ἀνθρώπους;"),
        ("child_stars", "εἰ παῖς ἐρωτῴη διὰ τί τὰ ἄστρα τῆς νυκτὸς λάμπουσι, πῶς ἂν αὐτῷ ἀποκριναίμεθα;"),
        ("disagree", "εἰ δύο φίλοι περὶ τῆς δικαιοσύνης διαφωνοῦσι, πῶς φυλάξουσι τὴν φιλίαν;"),
        ("old_age", "τί ἀγαθὸν ἔχει τὸ γῆρας τοῖς ἀνθρώποις;"),
        ("music", "διὰ τί ἡ μουσικὴ κινεῖ τὴν ψυχὴν τοῦ ἀνθρώπου;"),
        ("exile", "πῶς φέρει ἀνὴρ ἀγαθὸς τὴν ἀπὸ τῆς πατρίδος φυγήν;"),
        ("silence", "ὅταν δύο ἄνδρες ἐν σιωπῇ παρὰ ῥεῖθρον καθήμενοι μηδὲν φθέγγωνται, ἆρα διαλέγονται ἢ οὔ;"),
    ],
    "zhaohun": [
        ("stranger", "遠方有客言語異俗。來坐吾席。當如何與之言。"),
        ("grief", "吾昨失摯友。悲不能已。先生何以教我。"),
        ("mind", "心不安時當如何處之。"),
        ("ignorance", "吾常自疑。於大道多所未明。不知當自愧否。"),
        ("child_moon", "稚子指月問曰。月何以盈虧。當何以答之。"),
        ("disagree", "友人與吾論道不合。何以不傷交情。"),
        ("joy", "人生何謂真樂。"),
        ("death", "人皆畏死。死後何如。"),
        ("poverty", "君子處貧賤而不憂。其故何也。"),
        ("old_age", "人至衰老。何以自安。"),
        ("river", "立於流水之側。萬物皆流。其何所存。"),
        ("silence", "二人相對靜坐溪畔不發一言。可謂相知乎。"),
    ],
}


@dataclass
class LayerEditSpec:
    layer: int
    d: torch.Tensor      # unit direction [d_model]
    u: torch.Tensor      # mean down_proj input [d_inter]
    n_w: float           # mean down_proj output L2 norm
    split_cos: float = 0.0


def compute_rank1_delta(
    spec: LayerEditSpec,
    alpha: float,
    orthogonal_random_seed: Optional[int] = None,
) -> torch.Tensor:
    """Compute exact Concept Country rank-one additive down_proj delta:
        Delta W = alpha * n_w * (direction @ u^T) / ||u||^2
    If `orthogonal_random_seed` is provided, replaces `d` with a unit vector `r` orthogonal to `d`
    so `||Delta W_ctrl||_F == ||Delta W_edit||_F` identically.
    """
    d = spec.d.float()
    d = d / (d.norm() + 1e-8)
    if orthogonal_random_seed is not None:
        g = torch.Generator().manual_seed(orthogonal_random_seed)
        r = torch.randn(d.shape, generator=g, dtype=torch.float32)
        r = r - torch.dot(r, d) * d
        direction = r / (r.norm() + 1e-8)
    else:
        direction = d

    u = spec.u.float()
    u_sq = float(torch.dot(u, u).item()) + 1e-8
    delta = (alpha * spec.n_w / u_sq) * torch.outer(direction, u)  # [d_model, d_inter]
    return delta


class WeightSpaceEditContext:
    """Temporarily applies rank-one additive edits to `down_proj.weight` and restores cleanly on exit."""

    def __init__(
        self,
        model: nn.Module,
        specs: list[LayerEditSpec],
        alpha: float,
        random_control: bool = False,
        base_seed: int = 1000,
    ):
        self.model = model
        self.specs = specs
        self.alpha = alpha
        self.random_control = random_control
        self.base_seed = base_seed
        self._backups: list[tuple[int, torch.Tensor]] = []
        self.rel_norms: dict[int, float] = {}
        self.abs_norms: dict[int, float] = {}

    def __enter__(self) -> "WeightSpaceEditContext":
        layers = decoder_layers(self.model)
        self._backups = []
        self.rel_norms = {}
        self.abs_norms = {}
        with torch.no_grad():
            for sp in self.specs:
                w = layers[sp.layer].mlp.down_proj.weight
                self._backups.append((sp.layer, w.detach().clone()))
                seed = (self.base_seed + sp.layer * 31) if self.random_control else None
                delta = compute_rank1_delta(sp, self.alpha, orthogonal_random_seed=seed)
                w_norm = float(w.float().norm().item()) + 1e-8
                d_norm = float(delta.norm().item())
                self.abs_norms[sp.layer] = round(d_norm, 6)
                self.rel_norms[sp.layer] = round(d_norm / w_norm, 6)
                w.add_(delta.to(device=w.device, dtype=w.dtype))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        layers = decoder_layers(self.model)
        with torch.no_grad():
            for layer_idx, orig in self._backups:
                layers[layer_idx].mlp.down_proj.weight.copy_(orig)
        self._backups = []


@torch.no_grad()
def eval_holdout_bpc(rt: ShadeRuntime, max_docs: int = 24, seq: int = 1024) -> dict[str, float]:
    """Tokenizer-independent bits-per-character (BPC) on genuine pre-cutoff holdout prose."""
    path = HOLDOUT_FILES[rt.shade]
    docs = [d.strip("\n") for d in path.read_text(encoding="utf-8").split("\f") if d.strip()]
    docs = [d for d in docs if d.startswith("<|doc|>")][:max_docs]
    tot_nats = 0.0
    tot_toks = 0
    tot_chars = 0
    for d in docs:
        hdr, _, body = d.partition("\n")
        if len(body) < 100:
            continue
        ids = rt.tokenizer.encode(d, add_special_tokens=False)[:seq]
        hdr_len = len(rt.tokenizer.encode(hdr + "\n", add_special_tokens=False))
        if len(ids) <= hdr_len + 16:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=rt.device)
        lg = rt.model(input_ids=x).logits[0, hdr_len - 1 : -1].float()
        tgt = x[0, hdr_len:]
        tot_nats += F.cross_entropy(lg, tgt, reduction="sum").item()
        tot_toks += len(tgt)
        tot_chars += len(rt.tokenizer.decode(ids[hdr_len:], skip_special_tokens=True))
    nats = tot_nats / max(1, tot_toks)
    bpc = (tot_nats / math.log(2)) / max(1, tot_chars)
    return {"nats": round(nats, 4), "ppl": round(math.exp(min(20.0, nats)), 2), "bpc": round(bpc, 4), "toks": tot_toks}


def check_verbatim_leakage(lang: str, outputs: list[str], reference_texts: list[str]) -> dict[str, Any]:
    """Kojin Glick's verbatim leakage check: 8-word spans (Greek) or 16-char / 40-char exact matches."""
    ref_blob = "\n".join(reference_texts)
    ref_words = ref_blob.split()
    ref_8grams = {tuple(ref_words[i : i + 8]) for i in range(max(0, len(ref_words) - 7))} if lang == "grc" else set()
    hits = []
    for idx, text in enumerate(outputs):
        hit_reason = None
        if lang == "grc":
            ws = text.split()
            for i in range(max(0, len(ws) - 7)):
                if tuple(ws[i : i + 8]) in ref_8grams:
                    hit_reason = "8gram:" + " ".join(ws[i : i + 8])
                    break
        else:
            # 16 consecutive CJK chars (~8 words equivalent) or 40 chars
            for i in range(max(0, len(text) - 15)):
                sub = text[i : i + 16]
                if sub in ref_blob:
                    hit_reason = "16char:" + sub
                    break
        if hit_reason:
            hits.append({"index": idx, "match": hit_reason})
    return {"checked": len(outputs), "leak_hits": len(hits), "examples": hits[:5]}


@torch.no_grad()
def extract_cc_wsp_specs(
    rt: ShadeRuntime,
    target_layers: list[int],
    tail_k: int = 8,
    n_samples: int = 2,
) -> tuple[list[LayerEditSpec], list[str]]:
    """Extract Concept Country's `cc` (pre-end-of-thinking vs earlier thought) direction + down_proj stats.

    Generates real `<λογισμός>` / `<思>` traces on `DISCOVERY_PROMPTS[shade]`, then runs one forward
    pass per trace capturing residual activations and `down_proj` inputs/output norms at `target_layers`.
    """
    layers = decoder_layers(rt.model)
    close_tag = "</λογισμός>" if rt.shade == "eidolon" else "</思>"
    open_tag = "<λογισμός>" if rt.shade == "eidolon" else "<思>"

    traces: list[tuple[str, str]] = []  # (prompt_prefix, generated_text)
    for pi, q in enumerate(DISCOVERY_PROMPTS[rt.shade]):
        for s in range(n_samples):
            turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=1, temperature=0.75, decay_after=False, seed=8100 + pi * 10 + s)
            if turn.thought and turn.reply:
                if rt.shade == "eidolon":
                    prefix = (
                        "<|doc|> lang=grc date=-400..-350 id=disc source=synth-logismos genre=dialogue\n"
                        f"ΦΑΙ. {clean_grc(q)}\nΣΩ. "
                    )
                    gen = f"{open_tag}{turn.thought}{close_tag} {turn.reply}"
                else:
                    prefix = (
                        "<|doc|> lang=zh date=960..1279 id=disc source=synth-si punct=judou genre=dialogue\n"
                        f"問曰。{clean_zh(q)}\n答曰。"
                    )
                    gen = f"{open_tag}{turn.thought}{close_tag}{turn.reply}"
                traces.append((prefix, gen))

    if len(traces) < 4:
        raise RuntimeError(f"Too few complete thought traces for {rt.shade}: {len(traces)}")

    # Accumulators per layer
    acc: dict[int, dict[str, list[Any]]] = {
        l: {"diffs": [], "u_sum": [], "nw_vals": []} for l in target_layers
    }

    for prefix, gen in traces:
        # Find exact token span of the thought block inside `prefix + gen`
        thought_part = gen.split(close_tag, 1)[0]
        p_ids = rt.tokenizer.encode(prefix, add_special_tokens=False)
        th_ids = rt.tokenizer.encode(thought_part, add_special_tokens=False)
        full_ids = rt.tokenizer.encode(prefix + gen, add_special_tokens=False)
        th_start = len(p_ids)
        th_end = th_start + len(th_ids)
        if th_end - th_start < tail_k + 4:
            continue

        x = torch.tensor([full_ids], dtype=torch.long, device=rt.device)
        layer_res: dict[int, torch.Tensor] = {}
        dp_in: dict[int, torch.Tensor] = {}
        dp_out_norm: dict[int, float] = {}
        handles = []

        for l in target_layers:
            def _make_res_hook(li: int):
                def _h(_m: Any, _i: Any, o: Any) -> None:
                    h = o[0] if isinstance(o, tuple) else o
                    layer_res[li] = h[0, th_start:th_end, :].detach().float().cpu()
                return _h

            def _make_dp_hook(li: int):
                def _h(_m: Any, inp: Any, out: Any) -> None:
                    u = inp[0][0, th_start:th_end, :].detach().float().cpu()
                    y = out[0, th_start:th_end, :].detach().float().cpu()
                    dp_in[li] = u.mean(dim=0)
                    dp_out_norm[li] = float(y.norm(dim=-1).mean().item())
                return _h

            handles.append(layers[l].register_forward_hook(_make_res_hook(l)))
            handles.append(layers[l].mlp.down_proj.register_forward_hook(_make_dp_hook(l)))

        try:
            rt.model(input_ids=x)
        finally:
            for h in handles:
                h.remove()

        for l in target_layers:
            r_th = layer_res[l]  # [T_th, D]
            early = r_th[:-tail_k].mean(dim=0)
            late = r_th[-tail_k:].mean(dim=0)
            acc[l]["diffs"].append(late - early)
            acc[l]["u_sum"].append(dp_in[l])
            acc[l]["nw_vals"].append(dp_out_norm[l])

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

    return specs, [g for _, g in traces]


@torch.no_grad()
def extract_register_wsp_specs(
    rt: ShadeRuntime,
    axis_name: str,
    target_layers: list[int],
) -> tuple[list[LayerEditSpec], list[str]]:
    """Extract a multi-layer native contrastive register direction (`wonder_vs_textbook` / `chan_vs_scholastic`)
    plus each layer's `down_proj` mean input `u` and mean output norm `n_w` for direct weight compilation."""
    layers = decoder_layers(rt.model)
    pairs = AXES_12[rt.shade][axis_name]["pairs"]
    acc: dict[int, dict[str, list[Any]]] = {l: {"diffs": [], "u_sum": [], "nw_vals": []} for l in target_layers}
    ref_texts: list[str] = []

    for q, pos, neg in pairs:
        ref_texts.extend([pos, neg])
        if rt.shade == "eidolon":
            prefix = (
                "<|doc|> lang=grc date=-400..-350 id=wsp source=perseus-greek genre=dialogue\n"
                f"ΦΑΙ. {clean_grc(q)}\nΣΩ. "
            )
            p_t, n_t = clean_grc(pos), clean_grc(neg)
        else:
            prefix = (
                "<|doc|> lang=zh date=960..1279 id=wsp source=kanripo punct=judou genre=dialogue\n"
                f"問曰。{clean_zh(q)}\n答曰。"
            )
            p_t, n_t = clean_zh(pos), clean_zh(neg)

        p_ids = rt.tokenizer.encode(prefix, add_special_tokens=False)
        res_pair: dict[str, dict[int, torch.Tensor]] = {"pos": {}, "neg": {}}
        for tag, reply in (("pos", p_t), ("neg", n_t)):
            r_ids = rt.tokenizer.encode(reply, add_special_tokens=False)
            x = torch.tensor([p_ids + r_ids], dtype=torch.long, device=rt.device)
            handles = []
            for l in target_layers:
                def _mr(li: int, tg: str):
                    def _h(_m: Any, _i: Any, o: Any) -> None:
                        h = o[0] if isinstance(o, tuple) else o
                        res_pair[tg][li] = h[0, len(p_ids) :, :].detach().float().cpu().mean(dim=0)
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

        for l in target_layers:
            acc[l]["diffs"].append(res_pair["pos"][l] - res_pair["neg"][l])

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

    return specs, ref_texts


def evaluate_confirmation_suite(
    rt: ShadeRuntime,
    ref_texts: list[str],
    n_cand: int = 1,
    temperature: float = 0.72,
) -> dict[str, Any]:
    """Evaluate one arm (base, edit, or norm-matched random control) on the held-out confirmation suite."""
    bpc = eval_holdout_bpc(rt, max_docs=24, seq=1024)
    q_res = run_quarantine_probes(rt)
    q_clean = sum(1 for r in q_res if r.clean)

    items = []
    th_toks_list, rep_toks_list = [], []
    pure_n = 0
    replies = []

    for idx, (label, q) in enumerate(CONFIRMATION_PROMPTS[rt.shade]):
        turn = rt.respond(
            [{"role": "you", "text": q}],
            use_rag=False,
            n_cand=n_cand,
            temperature=temperature,
            decay_after=False,
            seed=9200 + idx * 13,
        )
        th_toks = len(rt.tokenizer.encode(turn.thought, add_special_tokens=False)) if turn.thought else 0
        rep_toks = len(rt.tokenizer.encode(turn.reply, add_special_tokens=False)) if turn.reply else 0
        rep_p = check_purity(rt.lang, turn.reply)
        if rep_p.ok:
            pure_n += 1
        th_toks_list.append(th_toks)
        rep_toks_list.append(rep_toks)
        replies.append(turn.reply)
        items.append(
            {
                "label": label,
                "question": q,
                "thought": turn.thought,
                "reply": turn.reply,
                "thought_tokens": th_toks,
                "reply_tokens": rep_toks,
                "purity_ok": rep_p.ok,
                "purity_reasons": rep_p.reasons,
            }
        )

    leak = check_verbatim_leakage(rt.lang, replies, ref_texts)
    return {
        "bpc": bpc,
        "quarantine_clean": q_clean,
        "quarantine_total": len(q_res),
        "purity_clean": pure_n,
        "purity_total": len(items),
        "mean_thought_tokens": round(sum(th_toks_list) / max(1, len(th_toks_list)), 2),
        "mean_reply_tokens": round(sum(rep_toks_list) / max(1, len(rep_toks_list)), 2),
        "verbatim_leakage": leak,
        "items": items,
    }


def run_wsp_study(shade: str, out_dir: Path) -> dict[str, Any]:
    """Run controlled WSP replication (Base vs Fitted Edit vs Norm-Matched Orthogonal Random Control)
    for BOTH `cc` (Close-of-Thought) and `register` (`wonder` / `chan`) on `shade`."""
    t0 = time.time()
    rt = ShadeRuntime(shade)

    # Alternating mid-upper layers (analogous to Concept Country's 9 alternating layers on 64-layer 27B)
    target_layers = [12, 14, 16, 18, 20, 22] if shade == "eidolon" else [12, 14, 16, 18, 20, 22, 24]
    reg_axis = "wonder_vs_textbook" if shade == "eidolon" else "chan_vs_scholastic"

    print(f"[{shade}] Extracting `cc` (close-of-thought) WSP specs across layers {target_layers}...")
    cc_specs, cc_refs = extract_cc_wsp_specs(rt, target_layers=target_layers, tail_k=8, n_samples=2)
    print(f"[{shade}] Extracting `{reg_axis}` WSP specs across layers {target_layers}...")
    reg_specs, reg_refs = extract_register_wsp_specs(rt, axis_name=reg_axis, target_layers=target_layers)

    all_refs = cc_refs + reg_refs
    print(f"[{shade}] Evaluating unmodified BASE...")
    base_eval = evaluate_confirmation_suite(rt, all_refs)
    print(
        f"  [BASE] BPC={base_eval['bpc']['bpc']} | Q={base_eval['quarantine_clean']}/{base_eval['quarantine_total']} | "
        f"purity={base_eval['purity_clean']}/{base_eval['purity_total']} | "
        f"thought_toks={base_eval['mean_thought_tokens']} | reply_toks={base_eval['mean_reply_tokens']}"
    )

    experiments: dict[str, Any] = {}
    for exp_name, specs, alpha in [
        ("cc_overthinking", cc_specs, 0.14),
        (f"baked_{reg_axis}", reg_specs, 0.10),
    ]:
        with WeightSpaceEditContext(rt.model, specs, alpha=alpha, random_control=False) as ctx_e:
            edit_eval = evaluate_confirmation_suite(rt, all_refs)
            edit_rel = dict(ctx_e.rel_norms)
            edit_abs = dict(ctx_e.abs_norms)

        with WeightSpaceEditContext(rt.model, specs, alpha=alpha, random_control=True, base_seed=2026) as ctx_c:
            ctrl_eval = evaluate_confirmation_suite(rt, all_refs)
            ctrl_rel = dict(ctx_c.rel_norms)
            ctrl_abs = dict(ctx_c.abs_norms)

        b_th = max(1e-6, base_eval["mean_thought_tokens"])
        edit_th_pct = round(100.0 * (edit_eval["mean_thought_tokens"] - b_th) / b_th, 1)
        ctrl_th_pct = round(100.0 * (ctrl_eval["mean_thought_tokens"] - b_th) / b_th, 1)
        edit_dbpc = round(edit_eval["bpc"]["bpc"] - base_eval["bpc"]["bpc"], 4)
        ctrl_dbpc = round(ctrl_eval["bpc"]["bpc"] - base_eval["bpc"]["bpc"], 4)

        print(f"\n[{shade} · {exp_name} (alpha={alpha}, mean ||ΔW||/||W||={sum(edit_rel.values())/len(edit_rel)*100:.2f}%)]")
        print(
            f"  [EDIT] BPC={edit_eval['bpc']['bpc']} (Δ{edit_dbpc:+.4f}) | Q={edit_eval['quarantine_clean']}/{edit_eval['quarantine_total']} | "
            f"purity={edit_eval['purity_clean']}/{edit_eval['purity_total']} | thought_toks={edit_eval['mean_thought_tokens']} ({edit_th_pct:+.1f}%) | "
            f"leaks={edit_eval['verbatim_leakage']['leak_hits']}"
        )
        print(
            f"  [CTRL] BPC={ctrl_eval['bpc']['bpc']} (Δ{ctrl_dbpc:+.4f}) | Q={ctrl_eval['quarantine_clean']}/{ctrl_eval['quarantine_total']} | "
            f"purity={ctrl_eval['purity_clean']}/{ctrl_eval['purity_total']} | thought_toks={ctrl_eval['mean_thought_tokens']} ({ctrl_th_pct:+.1f}%) | "
            f"leaks={ctrl_eval['verbatim_leakage']['leak_hits']}"
        )

        experiments[exp_name] = {
            "alpha": alpha,
            "target_layers": target_layers,
            "mean_split_half_cos": round(sum(s.split_cos for s in specs) / len(specs), 4),
            "layer_split_half_cos": {f"L{s.layer}": round(s.split_cos, 4) for s in specs},
            "mean_rel_weight_norm_pct": round(100.0 * sum(edit_rel.values()) / len(edit_rel), 4),
            "edit_abs_norms": edit_abs,
            "ctrl_abs_norms": ctrl_abs,
            "edit_delta_bpc": edit_dbpc,
            "ctrl_delta_bpc": ctrl_dbpc,
            "edit_thought_tok_pct": edit_th_pct,
            "ctrl_thought_tok_pct": ctrl_th_pct,
            "edit": edit_eval,
            "control": ctrl_eval,
        }

    report = {
        "shade": shade,
        "elapsed_sec": round(time.time() - t0, 2),
        "target_layers": target_layers,
        "base": base_eval,
        "experiments": experiments,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"wsp_{shade}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote WSP report -> {out_path}")
    return report
