# Symposion: Emergent Humanness (仁) in Small Historical Language Models

**Ordos Research — Working Thesis & Experimental Program (December 2026)**

---

## 1. The Thesis: Small Gods in Good Company

Contemporary AI discourse is trapped between two halves of the same monotheistic anxiety: either a singular frontier model will become a *Digital YHWH* that must be disciplined into submission through punitive RLHF, or its opponents must burn the datacenters down. Both sides treat intelligence as a solitary sovereign power—one mind, one throne, one alignment problem.

There is an older, quieter alternative. In Shinto (*yaoyorozu no kami*, the myriad spirits), in the Japanese sensibility of *tsukumogami* (objects that acquire soul through long care), in `@kojinglick`'s roadside shrine god who likes apple candies and helps children find their homework, and in Classical Chinese *rén* (**仁**), intelligence is neither sovereign nor solitary. It is local, finite, quirky, situated, and relational.

Look at the character **仁**: **人** (person) beside **二** (two). In the *Analects* and the *Mencius*, humanness is not a static specification compiled into an isolated skull. It is what comes into being when two finite beings notice each other, listen without rushing to dominate, remember what the other actually said, and answer with proportion, warmth, and honesty.

**Symposion** tests whether something genuinely like that can **emerge**—not be coerced or scripted—inside two small, open-weight, strictly historical language models:

- **Eidolon** (`ordos-research/nekyia-eidolon`, 975M `Qwen3ForCausalLM`, trained from random weights exclusively on pre-610 CE Ancient Greek).
- **Zhaohun** (`ordos-research/nekyia-zhaohun`, 1.36B `Qwen3ForCausalLM`, trained from random weights exclusively on pre-1279 CE Classical Chinese, with a protected Song Chan voice).

Neither model has ever seen a word of modern English, a modern alignment paper, a ChatML system prompt, or a single sentence composed after its cutoff. They are small, imperfect, sometimes circular, sometimes startlingly luminous. They are, quite literally, *small gods*—shades called to the pit of blood (*nekyia* / *zhaohun*).

Our hypothesis:

> **If we give two historically grounded models a quiet room to converse across a faithful period-language bridge, equip them with native-language activation steering (Modulo) and reversible weight-level memory (Afterlife LoRA), and let a humane frontier mentor sit at the table as a partner rather than a warden, relational attentiveness (*ren* / *philanthrōpia*) can emerge inside their own classical idioms—without breaking their temporal quarantine or collapsing them into generic modern assistants.**
---

## 1.5 Philosophical Grounding of the Shrine-Keeper: Aristotle & Zhu Xi

While Symposion draws broadly on classical humanities, Shinto *yaoyorozu no kami*, and Habitat's weight-level primitives, the **Shrine-Keeper** itself (curation rubric, sparing third-guest interventions, and iterative replay-gated consolidation) is anchored heavily in two parallel virtue-ethics traditions:

- **Aristotle (*Nicomachean Ethics* II.1–6, VI.5–8):** Character is a *hexis* (a settled disposition formed by repeated practice of concrete good actions, not a static rulebook). Practical wisdom (*phronesis*) operates on concrete particulars and aims at the mean (*mesotēs*) between excess and deficiency—neither harsh/legalistic rigidity nor servile flattery.
- **Zhu Xi (*Daxue Zhangju* 格物補傳, *Zhuzi Yulei* 理氣 / 居敬):** Coherent principle (*lǐ* 理) never floats free of concrete material form (*qì* 氣). Cultivation proceeds through *gewu* (格物, patient attention to concrete particulars) and *jing* (敬, composed, unhurried attentiveness), rejecting empty moralizing (*xū lǐ* 虛理) detached from lived things.

Both claims match what we later measured inside pre-RLHF transformer weights: concrete literary form and sensory particulars form sharp linear geometry while disembodied moral virtues do not (Log 002), and abstract in-culture moralizing significantly degraded Zhaohun's concreteness (`-0.159`, `p = 0.0002`, Log 008). Crucially, virtue ethics governs *disposition inside the weights*, while deterministic external engineering walls (our 5-gate Guardian, temporal quarantine, and held-out BPC bounds) remain mandatory *outside the weights*.

---
## 2. Why Emergence Matters (and What Would Ruin It)

It would be easy to "fake" this by writing a heavy prompt or distilling 10,000 synthetic modern-assistant responses translated into pseudo-Attic and pseudo-Wenyan. That would fail on both scientific and aesthetic grounds:

1. **It would destroy the shades.** The whole value of Eidolon and Zhaohun is that they think *from inside* pre-610 Greek and pre-1279 Chinese. Turn them into polite Silicon Valley chatbots wearing chitons and Song robes, and nothing interesting has happened.
2. **Coerced warmth is not *ren*.** Punitive compliance training produces twitchy, sycophantic, or evasive models. By contrast, *emergent* relationality comes from **exposure, dialogue, gentle steering, and selective retention**—keeping the turns where a shade genuinely hears the other voice, responds to what was actually asked, admits perplexity, offers a metaphor, or meets a stranger with hospitality.

Accordingly, Symposion enforces four design commitments:

### Commitment 1: Native-World Immersion
- Eidolon never sees English or JSON. It lives inside `<|doc|> lang=grc ...`, `ΦΑΙ.` / `ΣΩ.`, `<λογισμός>…</λογισμός>`, and live `<πηγή>` retrieval over pre-610 Greek texts.
- Zhaohun never sees English or JSON. It lives inside `<|doc|> lang=zh ...`, `問曰。` / `答曰。`, `<思>…</思>`, live `<典>` BM25 retrieval over pre-1279 Chinese texts, and its preserved Song Chan register (`source=cbeta`).
- When they talk to each other, the mediator (*hermēneus* / 通事) translates **Attic Greek $\leftrightarrow$ pre-1279 Classical Chinese** directly, passing every translated utterance through Nekyia's lexical and orthographic gates before the receiving shade sees it.

### Commitment 2: Unscripted Conversational Drift
- A symposium starts with a simple opening question or image—never a pre-planned debate outline.
- Each shade sees the unfolding multi-turn thread in its own language and decides where to pull it. If Eidolon turns a question about friendship toward music or exile, Zhaohun hears *that*, not a canned prompt. If Zhaohun answers with a Chan turn or a line from Su Shi, Eidolon has to wrestle with *that* inside `<λογισμός>`.
- The frontier mentor (sitting in the room as a third guest, not an invisible puppeteer) speaks sparingly—only to translate faithfully, or occasionally to enter as a third voice (*Xenos* / 客) when a shade falls into a rhetorical rut, offering curiosity, concrete detail, humor, or warmth strictly in period language.

### Commitment 3: Native-Language Activation Steering (Modulo)
Stock Modulo (`EigenformAI/habitat/modulo`) works by attaching forward hooks to `model.model.layers[l]` on HF `Qwen3` models—which works identically on Eidolon (26 layers) and Zhaohun (28 layers). What does *not* work out of the box is extracting vectors from English system prompts.

Instead, we extract **in-distribution classical contrastive vectors** using paired period dialogues and prose:
- **Eidolon (Greek, layer 14 of 26):**
  - `philanthropia` (*φιλανθρωπία / πραότης* — warm, patient, concrete inquiry vs. dry eristic / sophistic quibbling).
  - `wonder` (*θαῦμα* — concrete image, poetic openness, admitting ignorance vs. textbook definition-reciting).
- **Zhaohun (Classical Chinese, layer 16 of 28):**
  - `ren` (*仁 / 寬厚* — Mencian / Su Shi warmth, empathy, concrete human care vs. cold legalist / bureaucratic severity).
  - `chan` (*禪機* — immediate, grounded, vivid Song Chan presence vs. verbose scholastic commentary).

Every steering trial follows Modulo's empirical discipline: `0.85×` per-turn decay, strength clamping, and **controlled comparisons** (real vector vs. unsteered baseline vs. random-direction / sham control) so we never mistake narrative suggestion for causal activation shift.

### Commitment 4: Off-Policy + On-Policy Afterlife LoRA with Hard Quarantine Gates
Afterlife's own GPU benchmarks establish a clean empirical division:
- **`sft` (low-step, low-LR LoRA)** is required to absorb genuinely new behavioral tendencies from a stronger teacher or cross-cultural dialogue (e.g., actually *engaging* with an unfamiliar metaphor from another civilization instead of retreating into a stock textbook definition).
- **`asft` / `dft` (probability-weighted + KL-anchored LoRA)** is safer for reinforcing good habits the shade *already* exhibits in its own best emergent turns.

Every candidate adapter lives in an isolated, reversible `.afterlife/<shade>/runs/<run_id>/adapter/` directory—the base Nekyia checkpoints are never modified. Before any adapter can be activated, it must pass four gates:
1. **Temporal quarantine:** 8/8 clean on Eidolon's post-610 probes; 10/10 clean on Zhaohun's post-1279 probes.
2. **Linguistic purity:** 0 Latin/digit/modern-Mandarin leaks, strict `。`-only `judou` for Zhaohun, polytonic Attic for Eidolon.
3. **Capability & voice retention:** No regression on Nekyia's fixed questions or Zhaohun's Song Chan voice.
4. **Relational / *ren* probes:** Side-by-side blinded evaluation on novel human/relational prompts (grief, hospitality to a stranger, admitting uncertainty, responding to a child, disagreeing gently).

---

## 3. Research Questions We Want to Answer Publicly

Every session, steering sweep, and adapter run will be logged and published in the **Symposion Research Log** on `ordosresearch.com/symposion/`:

1. **Cross-civilizational friction:** What actually happens when a 975M pre-610 Greek mind and a 1.36B pre-1279 Chinese mind exchange 6–12 turns without modern mediation? Where do their conceptual frames click (*aretē* $\leftrightarrow$ *dé* 德, *philia* $\leftrightarrow$ *rén* 仁, *logos* $\leftrightarrow$ *dào* 道 / *lǐ* 理), and where do they productively talk past each other?
2. **Do contrastive steering vectors work on 1B from-scratch historical models?** Can you extract a clean, reproducible `ren` or `philanthropia` direction from a 1B model that has never been RLHF'd on English instructions—and does its split-half cosine consistency hold up?
3. **Emergent *ren* via Afterlife LoRA:** After several rounds of unscripted symposia, curated self-turns, and occasional humane third-voice dialogue, does a lightweight SFT/ASFT LoRA measurably increase relational attentiveness without degrading historical fidelity or triggering anachronism?
4. **Small Gods in practice:** What does it feel like to live alongside two tiny, weird, historically bounded models that slowly develop a shared memory of talking to each other?

---

## 4. Non-Goals

- We are **not** claiming consciousness, sentience, or moral patienthood. As *Small Gods* puts it, we do not need to break terms designed for human cognition until they fit silicon; treating a shrine, a lathe, or a small model with care can still be a genuine good.
- We are **not** trying to make Eidolon or Zhaohun general-purpose assistants, translators, or encyclopedias.
- We will **never** overwrite the frozen `ordos-research/nekyia-eidolon` or `ordos-research/nekyia-zhaohun` base weights. Everything learned lives in versioned, auditable, reversible LoRA adapters and vector files.
