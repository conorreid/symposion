"""Exact NumPy port of OpenAI EIM-1's agent-built 'Daughter' (花兒) 491,520-parameter poetry model.

Loads weights directly from OpenAI's public `daughter-poetry-sampler` HTML artifact
(https://openai.com/index/surprising-agent-behavior-in-eim1/) with zero modification:
  - vocab = 384 Traditional Chinese characters (`page`)
  - width = 128, layers = 2, heads = 2, period = 128
  - Shared `descriptors` (128x384) projected through `input.meaning` / `output.meaning` + `word` tables
  - Bigram-shifted key attention (`k[:64] <- prev_k[:64]`) + learned 128x128 position bias
  - Joint softmax over vocab logits (+ per-position bias) and pointer-copy affinity (`pointer.{q,k}`)
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


def _rms_norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x) + 1e-6)


def _softmax(v: np.ndarray) -> np.ndarray:
    m = np.max(v)
    e = np.exp(v - m)
    return e / np.sum(e)


class DaughterModel:
    def __init__(self, meta: dict[str, Any], raw_bytes: bytes):
        self.meta = meta
        self.page: str = meta["page"]
        self.c: dict[str, Any] = meta["c"]
        self.vocab: int = int(self.c["vocab"])
        self.width: int = int(self.c["width"])
        self.period: int = int(self.c["period"])
        self.heads: int = int(self.c["heads"])
        self.layers: int = int(self.c["layers"])
        self.letters: dict[str, int] = {ch: i for i, ch in enumerate(self.page)}

        self.W: dict[str, np.ndarray] = {}
        offset = 0
        for name, (rows, cols) in meta["weights"]:
            nbytes = rows * cols * 4
            arr = np.frombuffer(raw_bytes, dtype="<f4", count=rows * cols, offset=offset).reshape(rows, cols)
            self.W[name] = arr.astype(np.float64, copy=True)
            offset += nbytes
        assert offset == len(raw_bytes), f"Weight byte mismatch: {offset} != {len(raw_bytes)}"

        # Precompute factored input/output embeddings: E_name[word] = W[name.word][:, word] + W[name.meaning] @ W.descriptors[:, word]
        self.E_in = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T  # (384, 128)
        self.E_out = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T  # (384, 128)
        self.E_desc = self.W["descriptors"].T.copy()  # (384, 128)
        self.E_in_word = self.W["input.word"].T.copy()  # (384, 128)
        self.E_in_meaning = (self.W["input.meaning"] @ self.W["descriptors"]).T  # (384, 128)

    @classmethod
    def from_html(cls, html_path: str | Path) -> "DaughterModel":
        txt = Path(html_path).read_text(encoding="utf-8")
        meta = json.loads(re.search(r"const meta\s*=\s*(\{.*?\});", txt, re.S).group(1))
        b64 = re.search(r"const packed\s*=\s*'([^']+)';", txt, re.S).group(1)
        return cls(meta, base64.b64decode(b64))

    def _affinity(self, x: np.ndarray, memory: list[dict[str, Any]], name: str, pos_idx: int) -> np.ndarray:
        Q = self.W[f"{name}.q"]
        K = self.W[f"{name}.k"]
        pos = self.W[f"position.{pos_idx}"]
        half = self.width // 2
        now = len(memory) - 1
        q = Q @ x
        k = K @ x
        next_half = k[:half].copy()
        if now > 0:
            k[:half] = memory[now - 1][name]["next"]
        else:
            k[:half] = 0.0
        memory[now][name] = {"k": k, "next": next_half}
        scale = 1.0 / np.sqrt(self.width)
        scores = np.empty(now + 1, dtype=np.float64)
        for then in range(now + 1):
            scores[then] = float(np.dot(q, memory[then][name]["k"])) * scale + float(pos[now, then])
        return scores

    def _step(
        self,
        word: int,
        memory: list[dict[str, Any]],
        *,
        inject_layer: int | None = None,
        inject_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        note: dict[str, Any] = {"word": word}
        memory.append(note)
        x = self.E_in[word].copy()
        states: dict[str, np.ndarray] = {"emb": x.copy()}

        for li in range(self.layers):
            lname = f"layers.{li}"
            attn_in = _rms_norm(x)
            for hi in range(self.heads):
                hname = f"{lname}.heads.{hi}"
                scores = self._affinity(attn_in, memory, hname, hi)
                w = _softmax(scores)
                v_now = self.W[f"{hname}.v"] @ attn_in
                memory[-1][hname]["v"] = v_now
                v_sum = np.zeros(self.width, dtype=np.float64)
                for then in range(len(memory)):
                    v_sum += w[then] * memory[then][hname]["v"]
                x = x + self.W[f"{hname}.o"] @ v_sum
            hid = np.maximum(0.0, self.W[f"{lname}.first"] @ _rms_norm(x))
            x = x + self.W[f"{lname}.second"] @ hid
            if inject_layer == li and inject_vec is not None:
                x = inject_vec.copy()
            states[f"L{li}"] = x.copy()

        normed = _rms_norm(x)
        states["final_norm"] = normed.copy()
        pos_row = len(memory) - 1
        vocab_logits = self.E_out @ normed + self.W["bias"][pos_row]
        repeat_logits = self._affinity(normed, memory, "pointer", self.heads)
        both = _softmax(np.concatenate([vocab_logits, repeat_logits]))
        probs = both[: self.vocab].copy()
        for i, mnote in enumerate(memory):
            probs[mnote["word"]] += both[self.vocab + i]
        logp = np.log(np.maximum(probs, 1e-30))
        return logp, states

    def forward_text(
        self,
        text: str,
        *,
        inject_pos: int | None = None,
        inject_layer: int | None = None,
        inject_vec: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], list[dict[str, np.ndarray]]]:
        memory: list[dict[str, Any]] = []
        logps, all_states = [], []
        for idx, ch in enumerate(text):
            if len(memory) == self.period:
                earlier = [m["word"] for m in memory[self.period // 2 :]]
                memory = []
                for w in earlier:
                    self._step(w, memory)
            wid = self.letters.get(ch, 1)
            use_inj = (inject_pos is not None and idx == inject_pos)
            lp, st = self._step(
                wid,
                memory,
                inject_layer=inject_layer if use_inj else None,
                inject_vec=inject_vec if use_inj else None,
            )
            logps.append(lp)
            all_states.append(st)
        return logps, all_states

    def generate(self, prompt: str, length: int = 80, temperature: float = 0.85, seed: int = 1867, prefix: bool = True) -> str:
        text = (("~" + prompt) if (prefix and not prompt.startswith("~")) else prompt) or "~"
        rng = np.random.default_rng(seed)
        memory: list[dict[str, Any]] = []
        lp = None
        for ch in text:
            if len(memory) == self.period:
                earlier = [m["word"] for m in memory[self.period // 2 :]]
                memory = []
                for w in earlier:
                    self._step(w, memory)
            lp, _ = self._step(self.letters.get(ch, 1), memory)

        out_chars = []
        for _ in range(length):
            assert lp is not None
            scaled = lp / max(1e-4, temperature)
            p = _softmax(scaled)
            nxt = int(rng.choice(self.vocab, p=p))
            out_chars.append(self.page[nxt])
            if len(memory) == self.period:
                earlier = [m["word"] for m in memory[self.period // 2 :]]
                memory = []
                for w in earlier:
                    self._step(w, memory)
            lp, _ = self._step(nxt, memory)
        return "".join(out_chars)
