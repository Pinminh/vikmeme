# ViK-MemeBLIP2: method notes

These notes describe the method and the reasons behind each design choice. They are the source for the
method and experiment sections of the report.

## 1. Motivation

MemeBLIP2 (Liu et al., 2025) detects harmful memes with frozen BLIP-2 encoders and a small trainable
head. On Vietnamese memes it has two problems:

1. **It cannot read Vietnamese.** BLIP-2's text encoder uses the English `bert-base-uncased`
   tokenizer. That tokenizer lowercases text and **strips accents**, so "bà", "bá", "bả" and "bã"
   all become "ba". Vietnamese is tonal, so a large part of the meaning is lost.
2. **It lacks local social knowledge.** Many Vietnamese memes are only harmful if you know the
   local context:
   - teencode and slang ("ko", "dc", "bò đỏ", "3 que")
   - public figures and viral events
   - regional stereotypes (Thanh Hóa, "Bắc kỳ")
   - political references and meme templates

   None of this is in the pixels or the OCR text. The MemeBLIP2 paper itself lists cultural
   references as a weakness.

The ViHarMe paper also leaves the fine-grained `type` and `target` labels unused.

## 2. Overview

```
                ┌──────────── offline, label-blind knowledge pipeline ────────────┐
 meme image ──► │ (1) Qwen3-VL: entities + search queries                         │
 OCR text   ──► │ (2) retrieval: ViLexNorm slang · ViHOS/ViHSD toxic lexicon ·    │
                │                Vietnamese Wikipedia · Serper (Google) search     │
                │ (3) Qwen3-VL: short Vietnamese CONTEXT NOTE grounded on (2)      │
                └──────────────────────────────────┬───────────────────────────────┘
                                                   ▼
 image ─► BLIP-2 ViT-g (frozen) ─► Branch_I ─► v'
 OCR   ─► ViSoBERT     (frozen) ─► Branch_T ─► t'      f = v' ⊙ t'
 note  ─► ViSoBERT     (frozen) ─► Branch_K ─► k'      g = σ(W_g[f; k'] + b_g);  z = f + g ⊙ k'
                                                       h = PreOutput(z)
                                                       heads: harmful? · type (5) · target (5)
```

`Branch` is MemeBLIP2's projection followed by its adapter, unchanged.

## 3. Knowledge pipeline (offline, once per meme)

**Label-blind by construction.** No stage ever sees the label. The prompts (`vikmeme/prompts.py`) ask
for background knowledge only and explicitly forbid a verdict. As an extra safeguard, any sentence in
a note that still contains a verdict word ("độc hại", "vô hại", "gây hại", "không phù hợp", ...) is
removed (`vikmeme/notes.py`). The number of removed sentences is logged so it can be reported.

**Fairness.** The VLM is **Qwen3-VL-8B-Instruct**, the same checkpoint the team uses as its prompting
baseline. Our method therefore uses no stronger model than the baselines do. The VLM serves as a
*knowledge source*, not as the classifier. Decoding is greedy (temperature 0), so the notes are
reproducible.

Steps:
1. **Entity extraction.** The VLM sees the image and OCR text and returns JSON listing:
   - entities: people, places, organisations, events, meme templates, slang
   - up to 3 Google search queries in Vietnamese
2. **Retrieval.** This step is fully automatic, with no manual curation.
   - *Slang*: a slang → standard map mined from **ViLexNorm** (Nguyen et al., EACL 2024; 10k
     informal/normalised comment pairs). Each pair is aligned token by token with
     `difflib.SequenceMatcher`. A replacement is kept if all three hold:
     - it is seen at least twice;
     - it is the majority normalisation of that token;
     - the token is normalised at least as often as it is left unchanged (precision ≥ 0.5).

     The precision filter removes diacritic restorations of real words, such as "nay" → "này", which
     would otherwise flood the evidence.
   - *Toxic lexicon*: two sources are combined.
     - Human-annotated toxic spans from **ViHOS** (Hoang et al., EACL 2023), kept if they appear
       at least 3 times. A span must also be **mostly** used inside toxic spans (precision ≥ 0.5 over all
       ViHOS occurrences), otherwise words like "cho", "lại" or "con" would be flagged.
     - Uni/bi-grams over-represented in HATE/OFFENSIVE comments of **ViHSD** (Luu et al., 2021).
       A term needs ≥ 8 toxic occurrences and a toxic share of ≥ 60%, and terms are ranked by
       smoothed log-odds.
   - *Wikipedia*: for each person, place, organisation or event (max 3), the lead summary of the
     best-matching Vietnamese Wikipedia page.
   - *Web*: for each search query (max 3), the top 3 Google results via Serper, localised to
     Vietnam (`gl=vn, hl=vi`).
3. **Context note.** The VLM sees the image, the OCR text and the formatted evidence. It writes a note
   of at most 120 words covering:
   - the meaning of slang
   - the people and events referenced
   - the meme template
   - any regional, political or cultural background

   The prompt says the evidence may be irrelevant or wrong, so the VLM filters it rather than copying it.

## 4. Model

All encoders are frozen and their features cached. Only the head is trained, which is about 10M parameters.

- **Image.** BLIP-2 ViT-g pooled output, 1408-d. This is v_i in MemeBLIP2 §3.2.
- **Text and note.** **ViSoBERT** (`uitnlp/visobert`, Nguyen et al., 2023): an XLM-R model
  pretrained on Vietnamese social-media text, with masked mean pooling, 768-d.
- **Branch** (one per stream, exactly as in MemeBLIP2 §3.2–3.4):
  - Projection: `x0 = Dropout(ReLU(LN(W0 x + b0)))` → 1024-d.
  - Adapter: `y = LN(x + α·Dropout(W2 GELU(W1 LN(x))))`, with bottleneck `max(16, c/1.5)` and a
    learnable α initialised to 0.1.
  - Mix: `ρ·Adapter(x) + (1−ρ)·x` with ρ = 0.2, followed by L2 normalisation.
- **Fusion.**
  - MemeBLIP2 uses `f = v' ⊙ t'`.
  - **Ours** adds a *gated knowledge residual*: `g = σ(W_g[f; k'] + b_g)`, `z = f + g ⊙ k'`.
  - W_g starts at zero and b_g at −2, so at initialisation g ≈ 0.12 and the model behaves almost
    exactly like MemeBLIP2. Training then decides, per meme and per dimension, how much knowledge
    to let in.
  - The gate parameters train with a 30× larger learning rate (`gate_lr_mult`). With Adam each
    step moves a parameter by about `lr`, so at the head's lr (1e-4) over ~330 steps the gate bias
    could move only ~0.03 and the gate would stay frozen at its start value. A smoke run showed
    exactly that: every gate value was 0.119 = σ(−2).
  - This guards against noisy or irrelevant notes on a dataset of only 350 training memes. The mean
    gate value is logged for each test meme, for analysis.
- **Pre-output and heads.**
  - Pre-output: `Linear → LN → ReLU → Dropout(0.4)`.
  - Heads: three MLP classifiers (`LN → GELU → Dropout → Linear`, MemeBLIP2 §3.6) for binary
    harmfulness, harm type and target.
- **Loss.** `L = CE_bin(class-weighted) + 0.5·CE_type + 0.5·CE_target`.
  - The type and target losses use **gold-harmful memes only**; harmless memes have no type or target.
  - Class weights are inverse frequency, because harmless:harmful is about 2.5:1.

### Harm-type grouping (auxiliary head)

Several raw types have only 1–5 examples, so the 11 raw types (plus the data's `religous-offense`
typo and `others`) are merged into 5 groups:

| Group | Raw types |
|---|---|
| general-offense | general-offense, others |
| sexual | sexual |
| violence-selfharm | violence, self-harm |
| propaganda | propaganda |
| discrimination | racism, sexist, ableism, regionalism, body-shaming, religious offense |

Target keeps its 5 classes. `local` and `individual` are tiny, so their scores are noisy.

## 4b. The knowledge module as a plug-in: the MemeCLIP backbone

The knowledge part of the model (the knowledge `Branch` plus the gate, `KnowledgeInjector` in
`vikmeme/model.py`) only needs two inputs: the fused meme vector `f` and the cached note embedding
`k`. Any backbone that fuses image and text into one vector can take it. To show that it is a
**plug-in** and not something tuned to MemeBLIP2, we add the same module, with the same code and the
same settings, to a second backbone: **MemeCLIP** (Shah et al., EMNLP 2024).

```
 image ─► CLIP ViT-L/14 (frozen, with visual proj) ─► Linear+Dropout ─► Adapter mix ─► L2 ─► v'
 OCR   ─► CLIP text encoder (frozen, EOT token)    ─► Linear+Dropout ─► Adapter mix ─► L2 ─► t'
                                                       f = v' ⊙ t'
 note  ─► ViSoBERT ─► [ the SAME KnowledgeInjector ] ─► z = f + g ⊙ k'
                                                       Dropout(0.4) → Linear → ReLU → Dropout(0.2)
                                                       cosine classifier (scale 30), side heads
```

- **The MemeCLIP replica follows the official repo** (`MemeCLIP/code/MemeCLIP.py`, `models.py`, `configs.py`):
  - CLIP image features with the visual projection, and text features at the end-of-text token
    without the text projection. Both are 768-d.
  - Projection: one `Linear(768→1024)` followed by `Dropout(0.1)`.
  - Adapter: `Linear(c→c/4, no bias) → ReLU → Linear(c/4→c, no bias) → ReLU`, mixed as `0.2·A(x) + 0.8·x`, then L2-normalised.
  - Fusion: element-wise product.
  - Pre-output: `Dropout(0.4) → Linear → ReLU → Dropout(0.2)`.
  - Classifier: **cosine classifier** with scale 30. Its weights start from CLIP's embeddings of
    "a photo of a Benign Meme." / "a photo of a Harmful Meme.", mapped into image space through
    the visual projection (`init_head_text_feat`). They are cached as `clip_prompts.pt`.
  - Training uses the published recipe: AdamW with lr 1e-4 and wd 1e-4, batch 16, 10 epochs,
    a constant learning rate and no gradient clipping. The checkpoint with the best dev AUROC is kept.
- **CLIP's own English text encoder is kept for the OCR text.** This keeps the replica faithful.
  Only the knowledge note goes through ViSoBERT, inside the module.
- **The plug-in settings are identical on both backbones.** The knowledge Branch is MemeBLIP2-style
  with ρ = 0.2. W_g starts at 0 and b_g at −2, the gate's learning rate is 30× the head's, and both
  heads inject at d = 1024. Nothing is tuned for MemeCLIP.
- **Side tasks.** The `type` and `target` heads are the same MLP classifiers as in MemeBLIP2. They
  sit on the pre-output vector and use the same loss weights. The rows mirror the MemeBLIP2 ladder
  (see the README).
- **AUROC uses the logit margin.** Logits scaled by 30 can saturate P(harmful) to exactly 0 or 1
  in float32, and the tied scores would then push AUROC towards 0.5. AUROC is therefore computed on
  `logit_harmful − logit_harmless`. That margin ranks memes exactly like P(harmful), so the metric
  is unchanged wherever P(harmful) does not saturate.

## 5. Training and evaluation protocol

- The splits are the fixed ViHarMe splits: 350 / 85 / 100.
- Optimiser: AdamW with weight decay 1e-4 and grad-norm clipping at 1.0. The schedule is 3 warm-up
  epochs, then cosine decay, over 30 epochs with batch 32. MemeBLIP2 used 12 epochs with batch 64
  on 5k memes; we use more epochs and a smaller batch because ViHarMe is about 15× smaller.
- Model selection: after each epoch, keep the checkpoint with the best **dev AUROC** (MemeBLIP2's
  rule). The default learning rate is 1e-4. If several are trained (`--lr`), the one with the best
  mean dev AUROC is reported.
  **The test set is never used for any choice.**
- One seed (0) by default. The experimenter may add seeds (`--seeds 0,1,2,...`) and then report test
  mean ± std.
- Decision threshold: tables are reported at 0.5 (Table 1), and at the threshold that maximises dev
  weighted F1 (Table 2; chosen on dev, applied to test).
- Hyper-parameters of our method may be tuned **by hand on dev** (our method only; no automatic search).
  The procedure is in [TUNING.md](TUNING.md).
- Metrics:
  - Accuracy
  - weighted P/R/F1 (the same averaging as the ViHarMe paper and the team's baselines)
  - macro F1
  - AUROC on P(harmful) (computed on the logit margin, which ranks identically; see §4b)
  - type/target macro F1 on gold-harmful test memes

## 6. Deviations from the MemeBLIP2 paper (state these in the report)

- **Checkpoint.** We use `Salesforce/blip2-itm-vit-g` instead of `blip2-opt-2.7b`. The OPT checkpoint's
  Q-Former has no text embeddings, so it cannot encode text. The ITM checkpoint contains the same
  frozen ViT-g and BLIP-2's Q-Former text encoder (the paper's 768-d u_i).
- **Classifier.** The paper is inconsistent: §3.6 describes an MLP classifier, while §4.2 says
  cosine. We follow the §3 equations and use the MLP.
- **Epochs and batch size** are adapted to the dataset size (see §5). E1 shares the exact protocol of
  our method, so the comparison is fair.

**MemeCLIP replica deviations.**
- Features are extracted once and cached, instead of being re-encoded every batch. The encoders are
  frozen, so the numbers are the same, only faster.
- CLIP is loaded through `transformers` (`openai/clip-vit-large-patch14`, the same weights as
  `clip.load("ViT-L/14")`).
- Dev is used for checkpoint selection. The official `main.py` validates on the test set, a bug
  listed in CLAUDE.md.
- The MemeCLIP recipe (10 epochs, batch 16, constant lr) is kept as published, so MemeCLIP rows
  train for fewer steps than MemeBLIP2 rows. Each table compares rows of one backbone only.

## 7. Threats to validity (worth a paragraph in the report)

- **Small test set.** There are only 100 test memes (28 harmful), so a single meme moves accuracy by
  1 point. If you have several seeds, use their std when judging whether a difference is real.
- **Web results change over time.** They are cached on the Volume, so the reported run is
  reproducible from the cache, but a fresh run later could retrieve different pages.
- **VLM knowledge versus retrieved knowledge.** E4 (note without retrieval) and E5 (evidence without
  a note) separate the two.
- **Lexicon coverage.** On ViHarMe the toxic lexicon matches about 32% of memes (harmful memes are 28%).
  The most frequent hits are rude informal words ("mày", "thằng", "đéo") but also "nó" and "mẹ". ViHSD
  shows these are over-represented in toxic comments, so they survive the automatic filters. The VLM
  is told the evidence may be irrelevant, and E7b (without the lexicon) measures the effect.
- **Lexicon leakage.** Entries in the toxic lexicon are flagged words, not labels. Still, report
  E7b (without the lexicon) to show the method does not rely on keyword spotting alone.
