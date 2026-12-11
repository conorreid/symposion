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
├── shades.py       # Eidolon (grc <=610) & Zhaohun (lzh <=1279) loaders, live BM25 RAG (<πηγή>/<典>), MI reranking
├── virgilio.py     # Virgilio (Trecento Italian & Medieval Latin <=1450) + Three-Shrine Triangle runner
├── purity.py       # Pre-610 Greek & pre-1279 Chinese quarantine + orthographic purity gates
├── modulo.py       # Native Qwen3 residual-stream hooks, contrastive extractor, 0.85× decay, sham/random controls
├── geometry.py     # Exp #1: 24-axis Genre vs. Virtue representation map + 12×12 pairwise cosine matrices
├── ablation.py     # Exp #2: Exact token-boundary <λογισμός>/<思> vs. spoken-reply steering ablation
├── geyi_drift.py   # Exp #3 & #5: Automated Milindapañha/Geyi LoRAs + 3-generation SFT/DFT/ASFT drift benchmark
├── wsp.py          # Exp #6: Gradient-free rank-1 down_proj Weight-Space Programming + norm-matched random controls
├── ren_judge.py    # 4-axis TypeSafe Jev multi-turn Ren rubric (listens, concrete, proportion, faithful)
├── scroll.py       # Shared Shrine Scroll (μνήμη · 札記): cross-night period-pure episodic memory
├── guardian.py     # 5-gate Shrine-Keeper Guardian (quarantine, BPC, Jev, purity/Chan, 0 leaks) + rollback
├── analects_exp.py # Exp #8: Analects 2.3 head-to-head (Legalist DPO+UL vs. Confucian cultivation + 35% replay)
├── antidote_exp.py # Exp #9: Cross-tradition Antidote Cultivation testing the Preaching Paradox
├── mediator.py     # Period-strict Attic ↔ Wenyan ↔ Trecento bridge + sparing third guest (google/gemini-4-neon)
├── room.py         # Multi-turn emergent Symposium loop
├── afterlife.py    # Append-only experience store, 35% classical replay, and SFT/DFT/ASFT LoRA trainer
└── cli.py          # Unified CLI (`symposion`)
```

## Quickstart

```bash
# Install into local venv (Python 3.11+)
uv sync

# Run unit tests (no GPU required)
uv run pytest -v

# 1. Run an emergent Eidolon <-> Zhaohun symposium
uv run symposion converse --turns 6 --seed-topic "Two strangers from distant lands sit beside a quiet stream at dusk."

# 2. Run Experiment #1 (24-axis pre-RLHF Genre vs. Virtue geometry)
uv run symposion geometry --shade all

# 3. Run gradient-free Weight-Space Programming with norm-matched orthogonal random controls
uv run symposion wsp --shade all

# 4. Run one 5-gate Shrine-Keeper Guardian cycle (converse -> scroll -> Ren-curate -> replay SFT -> 5-gate audit)
uv run symposion guardian cycle --turns 6 --with-guest-every 3 --replay-ratio 0.35
uv run symposion guardian status
```

## Research Journal & Live Shrine

- **Research Journal (Logs 001–009, SVG charts & raw artifacts):** [ordosresearch.com/symposion/](https://ordosresearch.com/symposion/)
- **Auto-Updating Live Shrine (active adapters, 5-gate ledger & Shrine Scroll):** [ordosresearch.com/symposion/shrine/](https://ordosresearch.com/symposion/shrine/)
- **RSS Feed:** [ordosresearch.com/symposion/feed.xml](https://ordosresearch.com/symposion/feed.xml)
- **Working Paper (`paper/main.pdf`):** Included in this repository.

## License

Code: MIT (`LICENSE`). Base Nekyia weights remain under `cc-by-nc-sa-4.0` on [Hugging Face](https://huggingface.co/ordos-research).
