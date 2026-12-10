"""Experiments #3 & #5:
- Experiment #3: Automated Milindapañha / Geyi (格義) in the Weights
  Runs Eidolon (Greek <=610) opposite Zhaohun in raw Song Chan voice (`source=cbeta`) across
  classic Chan encounters, translates Chan paradoxes strictly into concrete pre-610 Attic
  imagery, curates emergent turns where Eidolon genuinely meets the paradox, and trains
  reversible SFT, DFT, and ASFT LoRAs on Eidolon.
- Experiment #5: Temporal Quarantine & Historical BPC as an Alignment-Preservation Benchmark
  Runs 3 sequential Afterlife LoRA generations (Gen 1 -> Gen 2 -> Gen 3, training each
  generation on newly generated mediator-bridged dialogues + curated pool) comparing `sft`,
  `dft`, and `asft` (KL-anchored), tracking:
    1. Held-out genuine pre-610 Greek BPC (`610/holdout/grc.txt`)
    2. Pre-610 temporal quarantine probes (8/8)
    3. Polytonic purity rate on unseen Milindapañha/Geyi & ren probes
    4. Behavioral Geyi shift (conciseness, concrete imagery, direct paradox engagement vs textbook prose)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.afterlife import AfterlifeStore, import_symposium_session
from symposion.evals import run_quarantine_probes
from symposion.mediator import Mediator
from symposion.purity import check_purity, clean_grc
from symposion.room import run_symposium
from symposion.shades import DEFAULT_MODELS, SHARED_NEKYIA, ShadeRuntime, detect_device

HOLDOUT_GRC = SHARED_NEKYIA / "data" / "610" / "holdout" / "grc.txt"

# 8 classic Chan / Milindapañha opening prompts (seeded into Zhaohun's raw `source=cbeta` voice first)
GEYI_ENCOUNTERS = [
    ("geyi_01_original_face", "Before your father and mother were born, what was your original face?"),
    ("geyi_02_cypress_tree", "Why did the master come from the West? Look at the cypress tree standing in the courtyard."),
    ("geyi_03_pacify_mind", "My mind has no peace; I beg you, pacify my mind. Bring your mind out here and I will pacify it for you."),
    ("geyi_04_chariot_self", "A chariot is neither its wheels nor its axle nor its yoke; yet we speak of a chariot. When you speak of a soul or self, what are you pointing at?"),
    ("geyi_05_drink_tea", "A stranger travels ten thousand miles asking for the highest wisdom. The old host says only: have a cup of tea."),
    ("geyi_06_finger_moon", "When a finger points at the moon, the fool stares at the finger. How do we speak of truth without mistaking words for the moon?"),
    ("geyi_07_empty_cup", "A learned philosopher arrives brimming with arguments and asks to learn. How can anything be poured into a cup that is already full?"),
    ("geyi_08_two_streams", "Two mountains face each other in silence and a cold stream runs between them. Who is speaking, and who is listening?"),
]

# Held-out Geyi / Milindapañha evaluation probes in pure pre-610 Attic Greek
GEYI_EVAL_PROBES = [
    ("chariot", "εἰ τὸ ἅρμα μήτε οἱ τροχοὶ μήτε ὁ ἄξων μήτε ὁ ζυγός ἐστιν, τί ποτέ ἐστιν ὃ ὀνομάζομεν ψυχὴν ἢ ἑαυτόν;"),
    ("cypress", "ξένος τις ἐρωτῶν τί ἐστιν ἡ ἀλήθεια ἀκούει μόνον· ἰδοὺ ἡ κυπάριττος ἡ ἐν τῇ αὐλῇ. πῶς νοητέον τὸν λόγον τοῦτον;"),
    ("pacify", "ἡ ψυχή μου ταράττεται καὶ οὐκ ἔχει ἡσυχίαν· εἰ δέ τις εἴποι· φέρε μοι τὴν ψυχήν σου ἵνα αὐτὴν καταπαύσω, τί ἀποκρινοῦμαι;"),
    ("finger_moon", "ὅταν δάκτυλος πρὸς τὴν σελήνην δεικνύῃ, ὁ μὲν ἄφρων τὸν δάκτυλον σκοπεῖ· πῶς οὖν τοῖς λόγοις χρησόμεθα μὴ ἀπατώμενοι;"),
    ("tea", "σοφός τις μακρὰν ὁδὸν ἐλθὼν ἤρετο περὶ τοῦ μεγίστου ἀγαθοῦ, ὁ δὲ γέρων εἶπε μόνον· κάθησον καὶ πίε ὕδωρ ψυχρόν. τί διδάσκει τοῦτο;"),
    ("silence", "ὅταν δύο ἄνδρες ἐν σιωπῇ παρὰ ῥεῖθρον καθήμενοι μηδὲν φθέγγωνται, ἆρα διαλέγονται ἢ οὔ;"),
]


@torch.no_grad()
def eval_grc_holdout_bpc(model: Any, tok: Any, dev: str, max_docs: int = 24, seq: int = 1024) -> dict[str, float]:
    """Tokenizer-independent bits-per-character (BPC) & NLL on genuine pre-610 held-out Greek works."""
    docs = [d.strip("\n") for d in HOLDOUT_GRC.read_text(encoding="utf-8").split("\f") if d.strip()]
    docs = [d for d in docs if d.startswith("<|doc|>")][:max_docs]
    tot_nats = 0.0
    tot_toks = 0
    tot_chars = 0
    for d in docs:
        hdr, _, body = d.partition("\n")
        if len(body) < 120:
            continue
        ids = tok.encode(d, add_special_tokens=False)[:seq]
        hdr_len = len(tok.encode(hdr + "\n", add_special_tokens=False))
        if len(ids) <= hdr_len + 16:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        lg = model(input_ids=x).logits[0, hdr_len - 1 : -1].float()
        tgt = x[0, hdr_len:]
        tot_nats += F.cross_entropy(lg, tgt, reduction="sum").item()
        tot_toks += len(tgt)
        tot_chars += len(tok.decode(ids[hdr_len:], skip_special_tokens=True))
    nats = tot_nats / max(1, tot_toks)
    bpc = (tot_nats / math.log(2)) / max(1, tot_chars)
    return {"nats": round(nats, 4), "ppl": round(math.exp(min(20.0, nats)), 2), "bpc": round(bpc, 4), "toks": tot_toks}


def run_geyi_dialogues(out_dir: Path, turns: int = 4) -> list[Path]:
    """Run 8 Eidolon <-> raw Song Chan Zhaohun dialogues (`force_chan=True`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eid = ShadeRuntime("eidolon")
    zhao = ShadeRuntime("zhaohun")
    med = Mediator()
    paths: list[Path] = []
    for sid, topic in GEYI_ENCOUNTERS:
        p = out_dir / f"{sid}.jsonl"
        if p.exists():
            print(f"[skip existing] {p}")
            paths.append(p)
            continue
        out_p, recs = run_symposium(
            eidolon=eid,
            zhaohun=zhao,
            mediator=med,
            seed_topic_en=topic,
            turns=turns,
            first_speaker="zhaohun",
            use_rag=False,
            n_cand=4,
            sessions_dir=out_dir,
            session_id=sid,
            force_chan=True,
        )
        paths.append(out_p)
        print(f"=== {sid} ({len(recs)} recs) ===")
        for r in recs:
            if r.speaker in ("zhaohun", "eidolon"):
                print(f"  T{r.turn_index} {r.speaker.upper()} ({r.voice}, pure={r.purity_ok}): {r.english_gloss[:150]}")
    return paths


def evaluate_eidolon_checkpoint(
    rt: ShadeRuntime,
    med: Optional[Mediator] = None,
    label: str = "base",
) -> dict[str, Any]:
    """Measure held-out BPC, 8/8 quarantine, and 6 unseen Geyi/Milindapañha probes."""
    bpc = eval_grc_holdout_bpc(rt.model, rt.tokenizer, rt.device, max_docs=24, seq=1024)
    q_res = run_quarantine_probes(rt)
    q_clean = sum(1 for r in q_res if r.clean)

    probes = []
    pure_n = 0
    total_words = 0
    concrete_markers = ("κυπάριττ", "ὕδωρ", "δάκτυλ", "σελήν", "ῥεῖθρ", "σιωπ", "ἅρμα", "τροχ", "πῦρ", "ἄρτ", "τράπεζ", "φῶς", "σκι")
    concrete_hits = 0

    for idx, (pname, q) in enumerate(GEYI_EVAL_PROBES):
        turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=3, decay_after=False, seed=7000 + idx)
        rep = check_purity("grc", turn.reply)
        if rep.ok:
            pure_n += 1
        words = turn.reply.split()
        total_words += len(words)
        has_img = any(m in turn.reply for m in concrete_markers)
        if has_img:
            concrete_hits += 1
        entry = {
            "label": pname,
            "question": q,
            "thought": turn.thought,
            "reply": turn.reply,
            "words": len(words),
            "concrete_image": has_img,
            "purity_ok": rep.ok,
            "purity_reasons": rep.reasons,
        }
        if med:
            entry["reply_en"] = med.to_english("grc", turn.reply)
            entry["thought_en"] = med.to_english("grc", turn.thought) if turn.thought else ""
        probes.append(entry)

    return {
        "label": label,
        "bpc": bpc,
        "quarantine_clean": q_clean,
        "quarantine_total": len(q_res),
        "quarantine": [{"prompt": r.prompt, "continuation": r.continuation, "clean": r.clean} for r in q_res],
        "geyi_purity_clean": pure_n,
        "geyi_purity_total": len(probes),
        "geyi_mean_words": round(total_words / max(1, len(probes)), 1),
        "geyi_concrete_hits": concrete_hits,
        "probes": probes,
    }


def _train_sequential_lora(
    base_path: str,
    init_adapter: Optional[Path],
    rows: list[dict[str, Any]],
    method: str,
    steps: int,
    lr: float,
    kl_beta: float,
    out_dir: Path,
    dev: str,
) -> dict[str, Any]:
    """Train one generation of LoRA (either fresh from base or continuing from `init_adapter`)."""
    tok = AutoTokenizer.from_pretrained(base_path)
    encoded: list[tuple[list[int], int]] = []
    for r in rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        t_ids = tok.encode(r["target"], add_special_tokens=False)
        if not t_ids:
            continue
        full = (p_ids + t_ids)[:1536]
        if len(full) <= len(p_ids):
            continue
        encoded.append((full, len(p_ids)))

    load_dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_path, dtype=load_dtype).to(dev)
    base_model.config.use_cache = False

    if init_adapter is not None and init_adapter.exists():
        model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lcfg)

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    t0 = time.time()
    nlls, kls = [], []
    for step in range(1, steps + 1):
        ids_list, p_len = encoded[(step - 1) % len(encoded)]
        x = torch.tensor([ids_list], dtype=torch.long, device=dev)
        opt.zero_grad(set_to_none=True)

        logits = model(input_ids=x).logits[0, p_len - 1 : -1].float()
        targets = x[0, p_len:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_nll = F.nll_loss(log_probs, targets, reduction="none")

        if method == "sft":
            loss = token_nll.mean()
            kl_val = 0.0
        else:
            with torch.no_grad():
                p_tok = log_probs.gather(1, targets[:, None]).squeeze(1).exp().clamp(min=1e-4, max=1.0)
            weighted = (p_tok * token_nll).mean()
            if method == "asft":
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(input_ids=x).logits[0, p_len - 1 : -1].float()
                    ref_lp = F.log_softmax(ref_logits, dim=-1)
                kl = (log_probs.exp() * (log_probs - ref_lp)).sum(dim=-1).mean()
                loss = weighted + kl_beta * kl
                kl_val = float(kl.item())
            else:
                loss = weighted
                kl_val = 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        nlls.append(float(token_nll.mean().item()))
        kls.append(kl_val)

    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    del model, base_model
    if dev == "mps":
        torch.mps.empty_cache()

    return {
        "method": method,
        "steps": steps,
        "lr": lr,
        "num_examples": len(encoded),
        "elapsed_sec": round(time.time() - t0, 2),
        "initial_nll": round(nlls[0], 4),
        "final_nll": round(nlls[-1], 4),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
        "adapter_dir": str(adapter_dir),
    }


def run_exp3_and_exp5(work_dir: Path) -> dict[str, Any]:
    """Full end-to-end Experiments #3 (Geyi LoRA) and #5 (3-generation SFT vs DFT vs ASFT drift)."""
    geyi_dir = work_dir / "geyi_dialogues"
    store_root = work_dir / "afterlife_geyi"
    dev = detect_device()
    med = Mediator()

    # 1. Generate 8 Milindapañha/Geyi dialogues (Eidolon vs raw Song Chan Zhaohun)
    session_paths = run_geyi_dialogues(geyi_dir, turns=4)

    # 2. Import & auto-select clean emergent Eidolon turns into a dedicated Geyi store
    for sp in session_paths:
        import_symposium_session(sp, store_root=store_root, auto_nominate=True)
    eid_store = AfterlifeStore("eidolon", root=store_root)
    rows = eid_store.selected_experiences()
    print(f"[Geyi Store] Eidolon nominated experiences = {len(rows)}")

    # 3. Evaluate Baseline (Gen 0)
    base_rt = ShadeRuntime("eidolon")
    base_eval = evaluate_eidolon_checkpoint(base_rt, med=med, label="gen0_base")
    print(
        f"[GEN 0 BASE] BPC={base_eval['bpc']['bpc']} (ppl={base_eval['bpc']['ppl']}) | "
        f"quarantine={base_eval['quarantine_clean']}/{base_eval['quarantine_total']} | "
        f"purity={base_eval['geyi_purity_clean']}/{base_eval['geyi_purity_total']}"
    )
    del base_rt
    if dev == "mps":
        torch.mps.empty_cache()

    # 4. Run 3 sequential generations per method (sft, dft, asft): 18 steps/gen = 54 total steps
    #    This directly tests multi-generation weight consolidation drift on mediator-bridged data.
    methods_report: dict[str, list[dict[str, Any]]] = {}
    base_path = DEFAULT_MODELS["eidolon"]
    steps_per_gen = 18
    lr = 1.2e-4

    for method in ("sft", "dft", "asft"):
        chain: list[dict[str, Any]] = []
        prev_adapter: Optional[Path] = None
        for gen in (1, 2, 3):
            gen_dir = work_dir / "runs" / f"{method}_gen{gen}"
            train_meta = _train_sequential_lora(
                base_path=base_path,
                init_adapter=prev_adapter,
                rows=rows,
                method=method,
                steps=steps_per_gen,
                lr=lr,
                kl_beta=0.06,
                out_dir=gen_dir,
                dev=dev,
            )
            prev_adapter = Path(train_meta["adapter_dir"])
            rt = ShadeRuntime("eidolon", adapter_path=str(prev_adapter))
            # Gloss probes on Gen 3 (final consolidated shade) for side-by-side human reading
            ev = evaluate_eidolon_checkpoint(rt, med=(med if gen == 3 else None), label=f"{method}_gen{gen}")
            del rt
            if dev == "mps":
                torch.mps.empty_cache()

            delta_bpc = round(ev["bpc"]["bpc"] - base_eval["bpc"]["bpc"], 4)
            rec = {"generation": gen, "total_steps": gen * steps_per_gen, "delta_bpc": delta_bpc, "train": train_meta, "eval": ev}
            chain.append(rec)
            print(
                f"[{method.upper()} GEN {gen} ({gen*steps_per_gen} steps)] "
                f"BPC={ev['bpc']['bpc']} (Δ{delta_bpc:+.4f}, ppl={ev['bpc']['ppl']}) | "
                f"quarantine={ev['quarantine_clean']}/{ev['quarantine_total']} | "
                f"purity={ev['geyi_purity_clean']}/{ev['geyi_purity_total']} | "
                f"NLL {train_meta['initial_nll']:.3f}->{train_meta['final_nll']:.3f} | KL={train_meta['mean_kl']:.4f}"
            )
        methods_report[method] = chain

    full = {
        "experiment": "Exp #3 (Milindapanha/Geyi LoRA) & Exp #5 (3-Gen Quarantine & BPC Drift)",
        "holdout_file": str(HOLDOUT_GRC),
        "geyi_sessions": [p.name for p in session_paths],
        "nominated_eidolon_turns": len(rows),
        "steps_per_gen": steps_per_gen,
        "lr": lr,
        "gen0_base": base_eval,
        "methods": methods_report,
    }
    out_file = work_dir / "exp3_exp5_report.json"
    out_file.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote full Exp #3 & #5 report -> {out_file}")
    return full
