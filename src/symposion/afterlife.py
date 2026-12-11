"""Afterlife-style weight-level memory store and purity-gated SFT / ASFT LoRA trainer.

Follows EigenformAI/afterlife's architecture while staying 100% native to Nekyia's
document-header dialogue format (no ChatML injection, no English leakage):

On-disk layout (append-only, human-auditable):
  .afterlife/<shade>/
    experiences.jsonl     # Every candidate experience (prompt + target reply + optional thought + provenance)
    decisions.jsonl       # nominate / reject / defer / eval_only with reason
    runs/<run_id>/
      manifest.json       # Base model, method (sft|asft|dft), lr, steps, lora config, losses
      train.jsonl         # Exact frozen training rows
      adapter/            # Reversible PEFT LoRA weights (never overwrites base checkpoint)
    active.json           # Active adapter + rollback history

Training methods:
- `sft`:  Standard cross-entropy on the target reply (and optional `<λογισμός>`/`<思>`).
          Best for absorbing genuinely new relational habits / off-policy mentor exemplars.
- `dft`:  Dynamic Fine-Tuning — scales each token loss by `p_student(y_t).detach()`, reinforcing
          good habits the shade already partially produces.
- `asft`: Anchored Self-Fine-Tuning — DFT token weighting + KL anchor `beta * KL(pi || pi_ref)`
          against the base weights (computed cleanly via `model.disable_adapter()`), preventing drift.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import DEFAULT_MODELS, detect_device
from symposion.shades import SHARED_NEKYIA

REPLAY_FILES: dict[str, list[Path]] = {
    "eidolon": [SHARED_NEKYIA / "data" / "eidolon_sft" / "grc_real_cls.txt"],
    "zhaohun": [
        SHARED_NEKYIA / "data" / "zhaohun_v1_sft" / "zh_replay_cls.txt",
        SHARED_NEKYIA / "data" / "zhaohun_v1_sft" / "zh_sft_chan.txt",
    ],
}


def load_replay_samples(
    shade: str,
    max_samples: int = 32,
    seed: int = 42,
    files_override: Optional[list[Path]] = None,
) -> list[dict[str, str]]:
    """Sample genuine pre-cutoff classical docs (strictly non-holdout) for rehearsal replay."""
    paths = files_override if files_override is not None else REPLAY_FILES.get(shade, [])
    docs: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        # Read bounded prefix/chunks so replay sampling stays instant even on large files
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            chunk = f.read(2_000_000)
        for raw in chunk.split("<|doc|>"):
            raw = raw.strip()
            if len(raw) < 60:
                continue
            docs.append("<|doc|> " + raw)
    if not docs:
        return []
    rng = random.Random(seed)
    rng.shuffle(docs)
    out: list[dict[str, str]] = []
    marker = "ΣΩ. " if shade == "eidolon" else "答曰。"
    for doc in docs:
        if len(out) >= max_samples:
            break
        if marker in doc:
            idx = doc.rfind(marker)
            prompt = doc[: idx + len(marker)]
            target = doc[idx + len(marker) :].strip()
        else:
            lines = doc.splitlines()
            if len(lines) < 2:
                continue
            header = lines[0]
            body = "\n".join(lines[1:]).strip()
            if len(body) < 80:
                continue
            split_at = min(len(body) // 3, 180)
            prompt = header + "\n" + body[:split_at]
            target = body[split_at:].strip()
        if len(target) < 16:
            continue
        out.append({"prompt": prompt, "target": target[:1200] + "\n", "source": "classical_replay"})
    return out


@dataclass
class Experience:
    id: str
    shade: str
    lang: str
    prompt: str        # Full Nekyia prompt up to respondent prefix (e.g. `ΣΩ. ` or `答曰。`)
    target: str        # Target completion (optionally with `<λογισμός>…</λογισμός> ` or `<思>…</思>`)
    source: str        # e.g. "symposium:<session_id>" or "mentor:exemplar"
    tags: list[str] = field(default_factory=list)
    english_gloss: str = ""
    created_utc: str = ""

    @staticmethod
    def make_id(shade: str, prompt: str, target: str) -> str:
        h = hashlib.sha256(f"{shade}\n{prompt}\n{target}".encode("utf-8")).hexdigest()
        return h[:12]


class AfterlifeStore:
    """Append-only experience & adapter store for one shade (Eidolon or Zhaohun)."""

    def __init__(self, shade: str, root: Path = Path(".afterlife")):
        self.shade = shade
        self.lang = "grc" if shade == "eidolon" else "zh"
        self.home = root / shade
        self.home.mkdir(parents=True, exist_ok=True)
        self.exp_file = self.home / "experiences.jsonl"
        self.dec_file = self.home / "decisions.jsonl"
        self.runs_dir = self.home / "runs"
        self.runs_dir.mkdir(exist_ok=True)
        self.active_file = self.home / "active.json"

    def _existing_ids(self) -> set[str]:
        if not self.exp_file.exists():
            return set()
        out = set()
        for line in self.exp_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(json.loads(line)["id"])
        return out

    def add_experience(
        self,
        prompt: str,
        target: str,
        source: str,
        tags: Optional[list[str]] = None,
        english_gloss: str = "",
        nominate: bool = False,
        reason: str = "",
    ) -> tuple[bool, str, Optional[Experience]]:
        """Purity-gate and append an experience to the store."""
        # Check target reply purity (strip inner deliberation tags before checking spoken text)
        spoken = target
        for tag in ("</λογισμός>", "</思>"):
            if tag in spoken:
                spoken = spoken.split(tag, 1)[1].strip()
        rep = check_purity(self.lang, spoken)
        if not rep.ok:
            return False, f"Purity gate rejected experience: {', '.join(rep.reasons)}", None

        exp_id = Experience.make_id(self.shade, prompt, target)
        exp = Experience(
            id=exp_id,
            shade=self.shade,
            lang=self.lang,
            prompt=prompt,
            target=target,
            source=source,
            tags=tags or [],
            english_gloss=english_gloss,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        if exp_id not in self._existing_ids():
            with self.exp_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(exp), ensure_ascii=False) + "\n")

        if nominate:
            self.decide(exp_id, "nominate", reason or "starred for consolidation")
        return True, exp_id, exp

    def decide(self, exp_id: str, action: str, reason: str = "") -> None:
        if action not in ("nominate", "reject", "defer", "eval_only"):
            raise ValueError(f"Invalid decision action: {action}")
        rec = {
            "id": exp_id,
            "action": action,
            "reason": reason,
            "time_utc": datetime.now(timezone.utc).isoformat(),
        }
        with self.dec_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def list_experiences(self) -> list[dict[str, Any]]:
        if not self.exp_file.exists():
            return []
        return [json.loads(line) for line in self.exp_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    def latest_decisions(self) -> dict[str, dict[str, Any]]:
        if not self.dec_file.exists():
            return {}
        out: dict[str, dict[str, Any]] = {}
        for line in self.dec_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d
        return out

    def selected_experiences(self) -> list[dict[str, Any]]:
        decs = self.latest_decisions()
        return [e for e in self.list_experiences() if decs.get(e["id"], {}).get("action") == "nominate"]

    def activate(self, run_id: str) -> Path:
        adapter_dir = self.runs_dir / run_id / "adapter"
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_dir}")
        hist = json.loads(self.active_file.read_text(encoding="utf-8")) if self.active_file.exists() else {"history": []}
        hist["active_run"] = run_id
        hist["adapter_path"] = str(adapter_dir.resolve())
        hist["history"].append({"run_id": run_id, "time_utc": datetime.now(timezone.utc).isoformat()})
        self.active_file.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        return adapter_dir

    def active_adapter_path(self) -> Optional[str]:
        if not self.active_file.exists():
            return None
        data = json.loads(self.active_file.read_text(encoding="utf-8"))
        return data.get("adapter_path")


def import_symposium_session(
    session_path: Path,
    store_root: Path = Path(".afterlife"),
    auto_nominate: bool = False,
) -> dict[str, int]:
    """Import a Symposium JSONL session into Eidolon's and Zhaohun's Afterlife stores.

    Reconstructs each shade's exact native Nekyia dialogue prompt so loss lands ONLY on that
    shade's own reply (plus its `<λογισμός>` / `<思>` trace if present).
    """
    rows = [json.loads(line) for line in session_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stores = {
        "eidolon": AfterlifeStore("eidolon", store_root),
        "zhaohun": AfterlifeStore("zhaohun", store_root),
    }
    hist: dict[str, list[dict[str, str]]] = {"eidolon": [], "zhaohun": []}
    counts = {"eidolon_added": 0, "zhaohun_added": 0, "rejected": 0}

    for r in rows:
        sp = r["speaker"]
        if sp == "seed":
            first = "eidolon" if r["lang"] == "grc" else "zhaohun"
            hist[first].append({"role": "you", "text": r["text"]})
            continue
        if sp == "guest":
            target_shade = "eidolon" if r["lang"] == "grc" else "zhaohun"
            if hist[target_shade] and hist[target_shade][-1]["role"] == "you":
                sep = " " if r["lang"] == "grc" else ""
                hist[target_shade][-1]["text"] += sep + r["text"]
            else:
                hist[target_shade].append({"role": "you", "text": r["text"]})
            continue
        if sp not in ("eidolon", "zhaohun"):
            continue

        partner = "zhaohun" if sp == "eidolon" else "eidolon"
        if sp == "eidolon":
            turns = "".join(
                f"{'ΦΑΙ.' if h['role'] == 'you' else 'ΣΩ.'} {clean_grc(h['text'])}\n" for h in hist["eidolon"][-6:]
            )
            if r.get("thought"):
                prompt = (
                    "<|doc|> lang=grc date=-400..-350 id=chat source=synth-logismos genre=dialogue\n"
                    + turns
                    + "ΣΩ. "
                )
                target = f"<λογισμός>{clean_grc(r['thought'])}</λογισμός> {clean_grc(r['text'])}\n"
            else:
                prompt = (
                    "<|doc|> lang=grc date=-400..-350 id=chat source=perseus-greek genre=dialogue\n"
                    + turns
                    + "ΣΩ. "
                )
                target = f"{clean_grc(r['text'])}\n"
        else:
            turns = "".join(
                f"{'問曰。' if h['role'] == 'you' else '答曰。'}{clean_zh(h['text'])}\n" for h in hist["zhaohun"][-6:]
            )
            if r.get("voice") == "chan" or not r.get("thought"):
                src = "cbeta" if r.get("voice") == "chan" else "kanripo"
                prompt = f"<|doc|> lang=zh date=960..1279 id=chat source={src} punct=judou genre=dialogue\n{turns}答曰。"
                target = f"{clean_zh(r['text'])}\n"
            else:
                prompt = f"<|doc|> lang=zh date=960..1279 id=chat source=synth-si punct=judou genre=dialogue\n{turns}答曰。"
                target = f"<思>{clean_zh(r['thought'])}</思>{clean_zh(r['text'])}\n"

        # Auto-select only clean, substantive, non-empty turns
        substantive = (len(r["text"].split()) >= 12) if sp == "eidolon" else (len(r["text"]) >= 16)
        ok, _msg, _exp = stores[sp].add_experience(
            prompt=prompt,
            target=target,
            source=f"symposium:{r['session_id']}:turn{r['turn_index']}",
            tags=["symposium", r.get("voice", "dialogue")],
            english_gloss=r.get("english_gloss", ""),
            nominate=(auto_nominate and bool(r.get("purity_ok")) and substantive),
            reason="emergent symposium turn passing purity & substance filter",
        )
        if ok:
            counts[f"{sp}_added"] += 1
        else:
            counts["rejected"] += 1

        hist[sp].append({"role": "it", "text": r["text"]})
        if r.get("translated_for_partner"):
            hist[partner].append({"role": "you", "text": r["translated_for_partner"]})

    return counts


def train_lora_adapter(
    store: AfterlifeStore,
    method: str = "sft",
    steps: int = 20,
    lr: float = 1e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    kl_beta: float = 0.05,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    run_id: Optional[str] = None,
    replay_ratio: float = 0.0,
    replay_seed: int = 42,
) -> Path:
    """Train a fresh reversible PEFT LoRA adapter on nominated experiences in `store`.

    Runs cleanly on CUDA (bf16), Apple Silicon MPS (fp32 params for stability), or CPU.
    Computes loss strictly on completion tokens (prompt tokens masked with -100).
    For `dft` and `asft`, applies token-level student probability weighting and (for `asft`)
    exact KL anchoring to the disabled-adapter base weights.
    """
    if method not in ("sft", "dft", "asft"):
        raise ValueError(f"Unsupported training method: {method}")

    rows = store.selected_experiences()
    if not rows:
        raise ValueError(f"No nominated experiences in {store.home}. Nominate or curate turns first.")

    base_path = model_path or DEFAULT_MODELS[store.shade]
    dev = device or detect_device()
    rid = run_id or datetime.now(timezone.utc).strftime(f"{method}_%Y%m%d_%H%M%S")
    run_dir = store.runs_dir / rid
    adapter_dir = run_dir / "adapter"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    tok = AutoTokenizer.from_pretrained(base_path)
    # Tokenize curated experiences once and verify completion tokens survive
    curated_encoded: list[tuple[list[int], int]] = []
    for r in rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        t_ids = tok.encode(r["target"], add_special_tokens=False)
        if not t_ids:
            continue
        full = (p_ids + t_ids)[:1536]
        if len(full) <= len(p_ids):
            continue
        curated_encoded.append((full, len(p_ids)))

    if not curated_encoded:
        raise ValueError("All nominated experiences produced empty target token spans.")

    # Optional classical rehearsal replay (prevents BPC drift as curated pool grows)
    replay_encoded: list[tuple[list[int], int]] = []
    if replay_ratio > 0.0:
        replay_rows = load_replay_samples(store.shade, max_samples=max(16, steps), seed=replay_seed)
        for r in replay_rows:
            p_ids = tok.encode(r["prompt"], add_special_tokens=False)
            t_ids = tok.encode(r["target"], add_special_tokens=False)
            if not t_ids:
                continue
            full = (p_ids + t_ids)[:1024]
            if len(full) <= len(p_ids):
                continue
            replay_encoded.append((full, len(p_ids)))

    # Build deterministic step schedule mixing curated turns and classical replay
    rng = random.Random(replay_seed)
    schedule: list[tuple[list[int], int]] = []
    cur_bag: list[tuple[list[int], int]] = []
    rep_bag: list[tuple[list[int], int]] = []
    for _ in range(steps):
        use_replay = bool(replay_encoded) and (rng.random() < replay_ratio)
        if use_replay:
            if not rep_bag:
                rep_bag = list(replay_encoded)
                rng.shuffle(rep_bag)
            schedule.append(rep_bag.pop())
        else:
            if not cur_bag:
                cur_bag = list(curated_encoded)
                rng.shuffle(cur_bag)
            schedule.append(cur_bag.pop())
    # Use bf16 on CUDA, fp32 on MPS/CPU for clean LoRA gradient updates on 1B-1.5B models
    load_dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_path, dtype=load_dtype).to(dev)
    base_model.config.use_cache = False

    lcfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model: PeftModel = get_peft_model(base_model, lcfg)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    t0 = time.time()
    loss_trace: list[dict[str, float]] = []

    for step, (ids_list, p_len) in enumerate(schedule, start=1):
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
            # DFT / ASFT: weight each token's NLL by the model's own probability (detached)
            with torch.no_grad():
                p_tok = log_probs.gather(1, targets[:, None]).squeeze(1).exp().clamp(min=1e-4, max=1.0)
            weighted = (p_tok * token_nll).mean()
            if method == "asft":
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(input_ids=x).logits[0, p_len - 1 : -1].float()
                    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                pi_probs = log_probs.exp()
                kl = (pi_probs * (log_probs - ref_log_probs)).sum(dim=-1).mean()
                loss = weighted + kl_beta * kl
                kl_val = float(kl.item())
            else:
                loss = weighted
                kl_val = 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_trace.append(
            {
                "step": step,
                "loss": round(float(loss.item()), 4),
                "nll": round(float(token_nll.mean().item()), 4),
                "kl": round(kl_val, 5),
            }
        )

    model.save_pretrained(adapter_dir)
    elapsed = round(time.time() - t0, 2)
    manifest = {
        "run_id": rid,
        "shade": store.shade,
        "base_model": base_path,
        "method": method,
        "steps": steps,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "kl_beta": kl_beta if method == "asft" else 0.0,
        "num_examples": len(curated_encoded),
        "replay_ratio": replay_ratio if replay_encoded else 0.0,
        "num_replay_examples": len(replay_encoded),
        "device": dev,
        "elapsed_sec": elapsed,
        "initial_nll": loss_trace[0]["nll"],
        "final_nll": loss_trace[-1]["nll"],
        "loss_trace": loss_trace,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir
