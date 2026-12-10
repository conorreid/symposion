<p align="center">
  <img src="assets/symposion-mark.svg" width="136" alt="Symposion mark: Linked Couple from Gran Abrigo de las Viñas (Alange, Badajoz), Iberian Schematic Neolithic rock art">
</p>

# Symposion (συμπόσιον · 講會)

**An emergent Habitat for pre-cutoff historical language models.**

Symposion gives two strictly time-quarantined Nekyia models—**Eidolon** (975M, Ancient Greek ≤ 610 CE) and **Zhaohun** (1.36B, Classical Chinese ≤ 1279 CE)—a quiet room to meet, listen to one another across a period-accurate translation bridge, steer their own activations with native-language Modulo vectors, and consolidate what emerges into reversible Afterlife LoRA adapters.

> *In the Analects, **仁** (rén, humanness) is written **人 + 二**: two people together. It is not a rulebook imposed from above; it is what emerges in the space between minds attending to one another.*

## Why this exists

Read [`THESIS.md`](THESIS.md) for the full research manifesto and experimental program.

In brief:
1. **Small Gods, not a Digital YHWH.** Following Nakashu (*yaoyorozu no kami*), `@kojinglick`, and *Small Gods*, we treat small local models not as adversaries to be disciplined into compliance nor as miniature gods to be feared, but as *local spirits* (*kami*, *daimones*, shades) given a shrine and good company.
2. **Emergence over obedience.** Stock `EigenformAI/habitat` assumes modern English chat models with JSON tool calling. Eidolon and Zhaohun know no English, no ChatML, and nothing after 610 / 1279 CE. Rather than bolting a modern assistant persona onto them—which would destroy what makes Nekyia worth building—Symposion adapts Modulo and Afterlife to their native worlds:
   - **Symposium Room (`symposion converse`):** Eidolon speaks Attic Greek (`ΣΩ. <λογισμός>…</λογισμός>`) and Zhaohun speaks Classical Chinese (`答曰。<思>…</思>`, plus preserved Song Chan `source=cbeta`). A mediator (*hermēneus* / 通事) translates strictly between pre-610 Greek and pre-1279 Wenyan without editorializing, and optionally sits at the table as a third voice.
   - **Native-Language Modulo (`symposion extract-vectors`):** Residual-stream hooks directly on `Qwen3ForCausalLM` (`model.model.layers[l]`). Steering directions (e.g. *philanthrōpia* vs. eristic pedantry in Greek; *ren / 寬厚* vs. cold severity and Chan immediacy vs. scholasticism in Wenyan) are extracted in-distribution from authentic period prose—never English system prompts. Per-turn `0.85×` decay and sham/random controls follow Modulo's discipline.
   - **Purity-Gated Afterlife (`symposion curate`, `symposion train`):** Reversible PEFT LoRA adapters trained from starred exchanges and off-policy mentor exemplars (low-step SFT for genuinely new relational habits; ASFT/DFT with KL anchor for reinforcing emergent habits), mixed with genuine classical replay and gated by Nekyia's quarantine probes, lexical purity checks, and Chan voice preservation.

## Emblem

The Symposion mark (`assets/symposion-mark.svg`) is **Linked Couple** (*Gran Abrigo de las Viñas*, Alange, Badajoz; Iberian Schematic Neolithic rock art, Acosta 1965 Lám. II.6)—two distinct schematic figures standing side by side with joined hands, an ancient pictogram of **仁** (*人 + 二*) and of *symposion*.

## Architecture

```
src/symposion/
├── shades.py      # Eidolon & Zhaohun loaders, native prompts, live BM25 RAG (<πηγή> / <典>), MI reranking
├── purity.py      # Pre-610 Greek & pre-1279 Chinese quarantine + lexical/orthographic gates
├── modulo.py      # Native Qwen3 residual-stream hooks, contrastive extractor, 0.85× decay, sham/random controls
├── mediator.py    # Period-strict Attic ↔ Wenyan translation bridge + optional emergent third voice
├── room.py        # Multi-turn Symposium loop (emergence-first: unscripted drift, pause/reflection, JSONL logs)
├── afterlife.py   # Append-only experience store, nomination/starring, policy selection, Runpod/local SFT & ASFT LoRA trainer
├── evals.py       # Quarantine probes, purity audit, relational/ren probe suite, side-by-side adapter diff
└── cli.py         # Unified CLI (`symposion`)
```

## Quickstart

```bash
# Install into local venv (Python 3.11+)
uv sync

# 1. Extract native-language Modulo steering vectors (runs locally on MPS or CUDA)
uv run symposion extract-vectors --shade eidolon
uv run symposion extract-vectors --shade zhaohun

# 2. Run an emergent Symposium between Eidolon and Zhaohun
uv run symposion converse --turns 6 --seed-topic "What happens when two strangers from distant lands share a quiet cup of wine?"

# 3. Run a controlled steering trial (baseline vs. steered vs. sham)
uv run symposion steer-trial --shade zhaohun --vector ren --strength 4.0

# 4. Star emergent turns into each shade's Afterlife store and train a reversible LoRA
uv run symposion curate --session sessions/<id>.jsonl --auto-select
uv run symposion train --shade eidolon --method sft --steps 20 --local
uv run symposion eval --shade eidolon --adapter .afterlife/eidolon/runs/latest/adapter
```

## Research Journal

Live transcripts, steering ablations, and adapter evaluations are published at [ordosresearch.com/symposion/](https://ordosresearch.com/symposion/).

## License

Code: MIT. Model weights remain under Nekyia's `cc-by-nc-sa-4.0`.
