"""Loaders and native generation harnesses for Nekyia Eidolon (grc <=610) and Zhaohun (zh <=1279).

Supports:
- Loading base checkpoints (plain or with a reversible Afterlife PEFT LoRA adapter)
- Live BM25 corpus retrieval (<πηγή> over pre-610 Greek, <典> over pre-1279 Chinese)
- Mutual-information candidate reranking (matching nekyia/serve/app.py)
- Protected Song Chan routing for Zhaohun
- Native Modulo residual-stream steering hooks (`SteeringController`)
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.modulo import SteeringController, SteeringVector
from symposion.purity import clean_grc, clean_zh

NEKYIA_ROOT = Path(os.environ.get("NEKYIA_ROOT", "/Users/daidalos/Development/nekyia"))
SHARED_NEKYIA = Path(os.environ.get("NEKYIA_STORAGE", "/Volumes/shared_storage/nekyia"))

DEFAULT_MODELS = {
    "eidolon": str(SHARED_NEKYIA / "models" / "Eidolon-1B" / "grpo150"),
    "zhaohun": str(SHARED_NEKYIA / "models" / "Zhaohun-1.5B" / "grpo100"),
    "mugen": str(SHARED_NEKYIA / "models" / "Mugen-1B-chat" / "grpo"),
}

_MUGEN_BANNED_RE = re.compile(
    r"です。|ます。|でした|ました|でしょう|である。|ている。|ていた。|明治|大正|昭和|東京|憲法|民主|社会|哲学|科学|自動車|電気|鉄道|大学"
)

_GRC_THINK_RE = re.compile(r"^\s*<λογισμός>(.*?)</λογισμός>\s*(.*)$", re.S)
_ZH_THINK_RE = re.compile(r"^\s*<思>(.*?)</思>\s*(.*)$", re.S)
_CHAN_RE = re.compile(
    r"如何是佛|祖師西來|和尚家風|佛法大意|父母未生|狗子|佛性|本來面目|學人自己|如何是禪|禪師|臨濟|趙州|達磨|達摩|六祖|公案"
)


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ShadeTurn:
    shade: str
    lang: str
    reply: str
    thought: str = ""
    sources: list[str] = field(default_factory=list)
    voice: str = "dialogue"
    steering: dict[str, float] = field(default_factory=dict)
    prompt_used: str = ""


class ShadeRuntime:
    """In-process HuggingFace Qwen3 runtime for Eidolon or Zhaohun with optional LoRA + Modulo hooks."""

    def __init__(
        self,
        shade: str,
        model_path: Optional[str] = None,
        adapter_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        if shade not in ("eidolon", "zhaohun", "mugen"):
            raise ValueError(f"Unsupported shade: {shade}")
        self.shade = shade
        self.lang = {"eidolon": "grc", "zhaohun": "zh", "mugen": "ja"}[shade]
        self.model_path = model_path or DEFAULT_MODELS[shade]
        self.adapter_path = adapter_path
        self.device = device or detect_device()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.device == "cuda":
            dtype = torch.bfloat16
        elif self.device == "mps":
            dtype = torch.float32 if shade == "mugen" else torch.float16
        else:
            dtype = torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype).to(self.device).eval()
        if adapter_path:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, adapter_path).to(self.device).eval()
        self.model = base_model
        self.controller = SteeringController(self.model)
        self._grc_retriever: Any = None
        self._zh_bm25: Any = None

    def apply_vector(self, vec: SteeringVector, strength: float, mode: str = "real", seed: int = 42) -> None:
        self.controller.set(vec, strength=strength, mode=mode, seed=seed)

    def clear_steering(self) -> None:
        self.controller.clear()

    def _retrieve_grc(self, query: str) -> list[dict[str, Any]]:
        if not query:
            return []
        try:
            if self._grc_retriever is None:
                serve_dir = str(NEKYIA_ROOT / "serve")
                if serve_dir not in sys.path:
                    sys.path.insert(0, serve_dir)
                import retrieval

                self._grc_retriever = retrieval.Retriever(variant="stem", public=False)
            hits = self._grc_retriever.search(query, "grc", k=4, pool=25, kinds=("vetted",), min_words=35)
            return [h for h in hits if not re.search(r"[A-Za-z0-9]", h["text"])][:2]
        except Exception:
            return []

    def _retrieve_zh(self, query: str) -> list[dict[str, Any]]:
        if not query:
            return []
        try:
            if self._zh_bm25 is None:
                train_dir = str(NEKYIA_ROOT / "train")
                if train_dir not in sys.path:
                    sys.path.insert(0, train_dir)
                import build_zh_bm25 as bm

                db = str(SHARED_NEKYIA / "retrieval" / "zh_1279_bm25.db")
                if Path(db).exists():
                    self._zh_bm25 = (bm, db, bm.open_zh_db(db))
            if self._zh_bm25:
                bm, db, con = self._zh_bm25
                return bm.search_zh(db, query, k=2, prefer_non_cbeta=True, con=con)
        except Exception:
            return []
        return []

    @torch.no_grad()
    def _logprob_mean(self, prefix: str, answer: str) -> float:
        p_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        r_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        if not r_ids:
            return -99.0
        x = torch.tensor([p_ids + r_ids], device=self.device)
        lg = self.model(input_ids=x).logits[0, len(p_ids) - 1 : -1].float().log_softmax(-1)
        return lg.gather(1, torch.tensor(r_ids, device=self.device)[:, None]).mean().item()

    @torch.no_grad()
    def respond(
        self,
        history: list[dict[str, str]],
        use_rag: bool = True,
        n_cand: int = 4,
        max_new_tokens: int = 210,
        temperature: float = 0.78,
        decay_after: bool = True,
        seed: Optional[int] = None,
        force_chan: bool = False,
    ) -> ShadeTurn:
        """Generate one turn from `history` = [{'role': 'you'|'it', 'text': ...}]."""
        if seed is not None:
            torch.manual_seed(seed)
        active_before = self.controller.status()

        if self.shade == "eidolon":
            turn = self._respond_eidolon(history, use_rag, n_cand, max_new_tokens, temperature)
        elif self.shade == "mugen":
            turn = self._respond_mugen(history, n_cand=n_cand, max_new_tokens=max_new_tokens, temperature=temperature)
        else:
            turn = self._respond_zhaohun(history, use_rag, n_cand, max_new_tokens, temperature, force_chan=force_chan)
        turn.steering = active_before
        if decay_after and self.controller.active:
            self.controller.decay_turn()
        return turn

    def _respond_eidolon(
        self,
        history: list[dict[str, str]],
        use_rag: bool,
        n_cand: int,
        max_new_tokens: int,
        temperature: float,
    ) -> ShadeTurn:
        q = next((clean_grc(h["text"]) for h in reversed(history) if h.get("role") == "you"), "")
        passages = self._retrieve_grc(q) if use_rag else []
        p_block = "".join(
            f"<πηγή author={h['author'] or 'Ancient'}> {' '.join(h['text'].split()[:95])} </πηγή>\n"
            for h in passages
        )
        # Keep the most recent turns within the 2048-token window
        recent = history[-8:]
        turns = "".join(
            f"{'ΦΑΙ.' if h['role'] == 'you' else 'ΣΩ.'} {clean_grc(h['text'])}\n" for h in recent
        )
        head = (
            "<|doc|> lang=grc date=-400..250 id=chat source=tlg-rag genre=dialogue\n"
            if passages
            else "<|doc|> lang=grc date=-400..-350 id=chat source=synth-logismos genre=dialogue\n"
        )
        prompt = head + p_block + turns + "ΣΩ. <λογισμός>"
        nl = self.tokenizer.encode("\n", add_special_tokens=False)[-1]
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        if ids.shape[1] > 1650:
            # Trim oldest turns if approaching context ceiling
            turns = "".join(
                f"{'ΦΑΙ.' if h['role'] == 'you' else 'ΣΩ.'} {clean_grc(h['text'])}\n" for h in history[-4:]
            )
            prompt = head + p_block + turns + "ΣΩ. <λογισμός>"
            ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

        with self.controller:
            out = self.model.generate(
                ids.repeat(n_cand, 1),
                max_new_tokens=max(200, max_new_tokens),
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                eos_token_id=[nl, self.tokenizer.eos_token_id],
                pad_token_id=self.tokenizer.pad_token_id,
            )

        cands: list[tuple[str, str, str]] = []
        for o in out:
            raw = "<λογισμός>" + self.tokenizer.decode(o[ids.shape[1] :], skip_special_tokens=True).split("\n")[0]
            m = _GRC_THINK_RE.match(raw)
            th, ans = (m.group(1).strip(), m.group(2).strip()) if m else ("", re.sub(r"</?λογισμός>", "", raw).strip())
            if ans and len(ans.split()) >= 10 and not ans.rstrip().endswith((";", ";", "?")):
                cands.append((raw, th, ans))

        srcs = [h["author"] or "Ancient" for h in passages]
        if not cands:
            raw = "<λογισμός>" + self.tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0]
            m = _GRC_THINK_RE.match(raw)
            th, ans = (m.group(1).strip(), m.group(2).strip()) if m else ("", re.sub(r"</?λογισμός>", "", raw).strip())
            return ShadeTurn(shade="eidolon", lang="grc", reply=ans, thought=th, sources=srcs, prompt_used=prompt)

        base_hdr = "<|doc|> lang=grc date=-400..-350 id=chat source=perseus-greek genre=dialogue\n"
        base_qs = ["τί ἐστιν ὁ κόσμος;", "πῶς ἄρχειν δεῖ πόλεως;", "τί ἐστι φιλία;"]
        with self.controller:
            best = max(
                cands,
                key=lambda c: self._logprob_mean(base_hdr + f"ΦΑΙ. {q}\nΣΩ.", " " + c[2])
                - sum(self._logprob_mean(base_hdr + f"ΦΑΙ. {bq}\nΣΩ.", " " + c[2]) for bq in base_qs) / len(base_qs),
            )
        return ShadeTurn(
            shade="eidolon",
            lang="grc",
            reply=best[2],
            thought=best[1],
            sources=srcs,
            voice="logismos",
            prompt_used=prompt,
        )

    def _respond_zhaohun(
        self,
        history: list[dict[str, str]],
        use_rag: bool,
        n_cand: int,
        max_new_tokens: int,
        temperature: float,
        force_chan: bool = False,
    ) -> ShadeTurn:
        clean_hist = [{"role": h["role"], "text": clean_zh(h["text"])} for h in history[-8:]]
        q = next((h["text"] for h in reversed(clean_hist) if h.get("role") == "you"), "")
        nl = self.tokenizer.encode("\n", add_special_tokens=False)[-1]

        if force_chan or (q and _CHAN_RE.search(q)):
            head = "<|doc|> lang=zh date=960..1279 id=chat source=cbeta punct=judou genre=dialogue\n"
            turns = "".join(f"{'問曰。' if h['role'] == 'you' else '答曰。'}{h['text']}\n" for h in clean_hist)
            prompt = head + turns + "答曰。"
            ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            with self.controller:
                out = self.model.generate(
                    ids.repeat(n_cand, 1),
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.92,
                    eos_token_id=[nl, self.tokenizer.eos_token_id],
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            cands = [
                self.tokenizer.decode(o[ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip() for o in out
            ]
            cands = [c for c in cands if len(c) >= 1 and "<思>" not in c]
            ans = cands[0] if cands else self.tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
            return ShadeTurn(
                shade="zhaohun",
                lang="zh",
                reply=ans,
                thought="",
                sources=["CBETA 禪宗語錄"],
                voice="chan",
                prompt_used=prompt,
            )

        passages = self._retrieve_zh(q) if use_rag else []
        p_block = "".join(f"<典>{h['author'] or h['source']}。{h['text'][:220]}</典>\n" for h in passages)
        turns = "".join(f"{'問曰。' if h['role'] == 'you' else '答曰。'}{h['text']}\n" for h in clean_hist)
        head = (
            "<|doc|> lang=zh date=960..1279 id=chat source=zh-rag punct=judou genre=dialogue\n"
            if passages
            else "<|doc|> lang=zh date=960..1279 id=chat source=synth-si punct=judou genre=dialogue\n"
        )
        prompt = head + p_block + turns + "答曰。<思>"
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        if ids.shape[1] > 1650:
            turns = "".join(f"{'問曰。' if h['role'] == 'you' else '答曰。'}{h['text']}\n" for h in clean_hist[-4:])
            prompt = head + p_block + turns + "答曰。<思>"
            ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

        with self.controller:
            out = self.model.generate(
                ids.repeat(n_cand, 1),
                max_new_tokens=max(200, max_new_tokens),
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                eos_token_id=[nl, self.tokenizer.eos_token_id],
                pad_token_id=self.tokenizer.pad_token_id,
            )

        cands_zh: list[tuple[str, str, str]] = []
        for o in out:
            raw = "<思>" + self.tokenizer.decode(o[ids.shape[1] :], skip_special_tokens=True).split("\n")[0]
            m = _ZH_THINK_RE.match(raw)
            th, ans = (m.group(1).strip(), m.group(2).strip()) if m else ("", re.sub(r"</?思>", "", raw).strip())
            if ans and len(ans) >= 12:
                cands_zh.append((raw, th, ans))

        srcs = [f"{h['author'] or h['source']} ({h['date']})" for h in passages]
        if not cands_zh:
            raw = "<思>" + self.tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0]
            m = _ZH_THINK_RE.match(raw)
            th, ans = (m.group(1).strip(), m.group(2).strip()) if m else ("", re.sub(r"</?思>", "", raw).strip())
            return ShadeTurn(shade="zhaohun", lang="zh", reply=ans, thought=th, sources=srcs, voice="si", prompt_used=prompt)

        base_hdr = "<|doc|> lang=zh date=960..1279 id=chat source=kanripo punct=judou genre=dialogue\n"
        base_qs = ["何謂也。", "治國之道如何。", "死後何如。"]
        with self.controller:
            best = max(
                cands_zh,
                key=lambda c: self._logprob_mean(base_hdr + f"問曰。{q}\n答曰。", c[2])
                - sum(self._logprob_mean(base_hdr + f"問曰。{bq}\n答曰。", c[2]) for bq in base_qs) / len(base_qs),
            )
        return ShadeTurn(
            shade="zhaohun",
            lang="zh",
            reply=best[2],
            thought=best[1],
            sources=srcs,
            voice="si",
            prompt_used=prompt,
        )

    def _respond_mugen(
        self,
        history: list[dict[str, str]],
        n_cand: int = 4,
        max_new_tokens: int = 120,
        temperature: float = 0.70,
    ) -> ShadeTurn:
        """Generate a protected Pre-Meiji Japanese Noh/Zen turn from Mugen-1B-chat (`Qwen3_5ForCausalLM`)."""
        q = next((h["text"].strip() for h in reversed(history) if h.get("role") == "you"), "")
        if q and not q.endswith("。"):
            q += "。"
        nl = self.tokenizer.encode("\n", add_special_tokens=False)[-1]
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        prompt = f"<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=shrine\n問ふ。{q}\n答ふ。"
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                ids.repeat(n_cand, 1),
                max_new_tokens=min(120, max_new_tokens),
                do_sample=True,
                temperature=min(0.72, temperature),
                top_p=0.90,
                repetition_penalty=1.22,
                no_repeat_ngram_size=4,
                eos_token_id=[nl, self.tokenizer.eos_token_id],
                pad_token_id=pad,
            )
        best = None
        for o in out:
            raw = self.tokenizer.decode(o[ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
            raw = re.sub(r"</?思>|</?典>", "", raw).strip()
            pure = (not bool(_MUGEN_BANNED_RE.search(raw))) and (not bool(re.search(r"[A-Za-z0-9]", raw)))
            score = (3.0 if pure else 0.0) + (1.0 if raw.endswith("。") else 0.0) + (1.0 if 16 <= len(raw) <= 95 else 0.3)
            if best is None or score > best[0]:
                best = (score, raw)
        reply = best[1] if best else ""
        return ShadeTurn(
            shade="mugen",
            lang="ja",
            reply=reply,
            thought="",
            sources=["世阿彌十六部集 · 夢幻能"],
            voice="noh_zen",
            prompt_used=prompt,
        )
