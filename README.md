# ViK-MemeBLIP2: run guide

**ViK-MemeBLIP2** is MemeBLIP2 extended with injected **Vi**etnamese social **K**nowledge, for harmful meme detection on ViHarMe.

This guide takes you from a fresh Modal account to the final results table. Everything heavy (VLM inference, feature extraction, training, even the unit tests) runs on **Modal**. Your own computer only needs Python and the Modal client, and does no computation.

The method itself, and why it is designed this way, is explained in [docs/METHOD.md](docs/METHOD.md). Read it before writing the report.

---

## 0. What you need

| Item | Notes |
|---|---|
| Python ≥ 3.11 | Only to run the `modal` command-line client. |
| A Modal account | <https://modal.com>. The GPU stages use H100 by default (set `VIKMEME_VLM_GPU` / `VIKMEME_FEAT_GPU` to change it). |
| A Serper API key | <https://serper.dev>. Free credits on sign-up are enough: the full run uses at most about 1,600 queries. |
| The ViHarMe sample data | The folder with `train.json`, `dev.json`, `test.json` and `images/` (535 memes). **Never commit it.** |

## 1. One-time setup (about 10 minutes)

```bash
# 1. Install the Modal client and log in. The login opens a browser.
pip install "modal>=1.2"
modal token new

# 2. Get the code.
git clone <repo-url> vikmeme
cd vikmeme

# 3. Create your .env with your own Serper key. Never commit .env; it is git-ignored.
cp .env.example .env
#    then edit .env so that it reads:  SERPER_API_KEY=<your key>
#    Optional but recommended: VIKMEME_CONTACT=<your e-mail or a project URL>. Wikimedia asks
#    automated clients to identify themselves, and this lowers the risk of rate limiting.
#    Keep ONLY these keys in .env: the whole file is uploaded to Modal as a secret.

# 4. Check that the code works on your account. This runs the unit tests in a Modal CPU container
#    and takes about 3 minutes the first time, while the image builds.
modal run modal_app.py --stage test
#    Expected last lines:  "32 passed"  and  "unit tests passed"

# 5. Upload the dataset to a Modal Volume named "vikmeme". The Volume is created automatically.
modal run modal_app.py --stage upload --data-dir /path/to/sample-data
#    Expected:  "Uploaded ... to volume 'vikmeme' at /data"
```

> If you use several Modal profiles, put `MODAL_PROFILE=<name>` in front of each command, or run
> `modal profile activate <name>` once.

## 2. Smoke test first (about 15–20 minutes the first time, mostly image builds and model downloads)

The smoke test runs every stage on **8 memes per split**, with a small VLM (Qwen3-VL-2B) and 1 epoch. Its numbers mean nothing. It only proves that the whole pipeline works on your account before you spend money on the full run.

```bash
modal run modal_app.py --stage all --run smoke
```

Most of the time goes to one-off image builds and model downloads (BLIP-2 4.7 GB, Qwen3-VL), which are cached on the Volume for the full run. It ends by printing a small table and saving it to `results/smoke/summary.md`. If any stage fails, see [Troubleshooting](#8-troubleshooting).

## 3. Full experiment

You can run everything in one go:

```bash
modal run modal_app.py --stage all --run full
```

**Recommended:** run the stages one at a time, so you can inspect the outputs in between. Every stage **skips work that is already on the Volume and up to date**, so re-running a command after a crash continues where it stopped. A stage also **redoes its work automatically when an upstream output is newer**. For example, after `kb --force`, the `retrieve`, `notes`, `features` and `train` stages all recompute. Changes to *code or prompts* are not detected, so use `--force` for those.

| # | Command | What it does | Hardware / time (approx.) |
|---|---|---|---|
| 1 | `modal run modal_app.py --stage kb --run full` | Downloads ViLexNorm, ViHOS and ViHSD, and builds `slang.json` and `toxic.json`. These are shared by all runs. | CPU, about 2 min |
| 2 | `modal run modal_app.py --stage entities --run full` | Qwen3-VL-8B lists the entities and search queries for each meme. | H100, about 3 min (the first run also downloads the model, about 17 GB) |
| 3 | `modal run modal_app.py --stage retrieve --run full` | Lexicon matching, Vietnamese Wikipedia and Serper search. Wikipedia is looked up by exact title in batches of 20; ≤3 Serper queries per meme. All responses are cached. | CPU, about 4–5 min (measured: 262 s) |
| 4 | `modal run modal_app.py --stage notes --run full` | Qwen3-VL-8B writes the context notes. There are **6 variants**: noret, full, and minus_{slang,toxic,wiki,web}. All 3,210 notes go to vLLM as one batch. | H100, about 6 min (measured: 3 min of generation + model load) |
| 5 | `modal run modal_app.py --stage features --run full` | Frozen BLIP-2, CLIP ViT-L/14 (for MemeCLIP) and ViSoBERT features, cached as `.pt` files. If the BLIP-2/ViSoBERT features already exist, only the missing CLIP ones are computed. | H100, about 1–2 min |
| 6 | `modal run modal_app.py --stage train --run full` | 24 experiments (13 MemeBLIP2 + 11 MemeCLIP), 1 seed, 1 lr (see `--seeds`/`--lr`). The experiments run in parallel containers. Rows already trained are skipped. | CPU, about 1–2 min |
| 7 | `modal run modal_app.py --stage report --run full` | Builds the results tables. | CPU, about 1 min |

Measured on 2026-11-28: stages 3–7 took **12.5 minutes** in total, with a warm model cache on the Volume.

Useful options:
- `--only E1_memeblip2,E6_full` trains only those experiments (stage `train`).
- `--force` redoes a stage even if its outputs exist. Do this after changing a prompt or the code that affects it.
- **Seeds and learning rate.** Training uses **one seed (0) and one lr (1e-4)** by default. Add more only if you want them:
  `--seeds 0,1,2` and/or `--lr 5e-5,1e-4,3e-4` (stage `train`). With several lrs, the report picks the lr by mean dev AUROC.
- `VIKMEME_VLM_GPU=<type>` / `VIKMEME_FEAT_GPU=<type>` change the GPU (default H100).
- `VIKMEME_VOLUME=<name>` uses a different Volume.

### 3b. Reuse the knowledge and features instead of regenerating them

Stages 1–5 (KB, entities, retrieval, notes, features) only need to run **once**. On the same Modal
account they are skipped automatically afterwards, so later work is just `train` + `report` (minutes, CPU).

To hand them to someone with **another Modal account** (so both use identical notes and features, and
the web results do not drift):

```bash
# on the account that ran the pipeline: downloads lexicons, entities, evidence, notes and features
modal run modal_app.py --stage export --run full            # -> artifacts/full/  (zip and share it)

# on the other account (after `--stage upload` of the dataset):
modal run modal_app.py --stage import --run full --data-dir artifacts/full
modal run modal_app.py --stage train,report --run full      # starts directly at training
```

`artifacts/` is git-ignored because it is derived from the dataset; share it the same way as the data.

## 4. Tuning our method by hand (after `train`)

You choose the settings and the seeds; nothing is searched automatically. Each settings set gets a name
and its own row in the report:

```bash
modal run modal_app.py --stage train,report --run full --only E6_full --params "d=512,p_pre=0.6" --name small_head --seeds 0,1,2
```

Each run takes about a minute on CPU. The report's first table shows **dev** results, which is what you
choose settings with. Read [docs/TUNING.md](docs/TUNING.md) first: it lists every setting with its
default and values to try, how many seeds to use, a step-by-step routine, and what *not* to do
(never choose by test).

## 5. Getting the results

`report` prints the table and saves it locally to `results/full/summary.md`. To download everything (per-run JSONs with test predictions, `summary.csv`, the generated notes, and the evidence):

```bash
modal volume get vikmeme /runs/full/results ./results/full
modal volume get vikmeme /runs/full/knowledge ./results/full/knowledge   # notes + evidence, for error analysis
```

Columns in `summary.md`:
- Test-set Acc
- **weighted** P/R/F1 (the same averaging as the ViHarMe paper)
- **macro** F1
- AUROC
- type/target macro F1, computed on gold-harmful memes only

With the default single seed each value is that run's number (std 0). If you train with `--seeds 0,1,2,...` the values become mean ± std over those seeds, at the learning rate selected on **dev** AUROC. A second table gives the mean **knowledge-gate** value on harmful and on harmless memes, which you can use in the analysis section.

## 6. The experiments (what goes in the report)

| ID | Setting | Question it answers |
|---|---|---|
| E1_memeblip2 | MemeBLIP2 reimplementation (BLIP-2 English text encoder, binary only) | Baseline to beat |
| E2_visobert | + Vietnamese text encoder (ViSoBERT) | How much is gained just by reading Vietnamese properly? |
| E3_visobert_mt | + class weights + type/target auxiliary heads | Does multi-task help? |
| E4_note_noret | + VLM note **without** retrieval | The VLM's own knowledge |
| E5_evidence_only | + retrieved evidence, **no** VLM note | Knowledge without the VLM |
| **E6_full** | **retrieval-grounded note + gated fusion + multi-task (our method)** | Main result |
| E7a–d | full minus slang / toxic lexicon / Wikipedia / web | Which knowledge source matters? |
| E8_concat | concat fusion instead of the gate | Is the gate useful? |
| E9_no_mt | full, binary only | Multi-task ablation on the full model |
| E10_qformer_img | Q-Former image features instead of ViT-g | Image-feature choice |

**MemeCLIP backbone: the same knowledge module as a plug-in.** These rows mirror the ladder above
on MemeCLIP, keeping CLIP's own text encoder and MemeCLIP's published training recipe (10 epochs,
batch 16, constant lr). The knowledge module and its settings are identical to the MemeBLIP2 rows.

| ID | Setting | Mirrors |
|---|---|---|
| memeclip | MemeCLIP reimplementation (binary only) | E1 |
| memeclip_mt | + class weights + type/target auxiliary heads | E3 |
| memeclip_note_noret | + VLM note without retrieval | E4 |
| memeclip_evidence_only | + retrieved evidence, no VLM note | E5 |
| **memeclip_full** | **MemeCLIP + full knowledge module** | E6 |
| memeclip_minus_{slang,toxic,wiki,web} | full minus one knowledge source | E7a–d |
| memeclip_concat | concat fusion instead of the gate | E8 |
| memeclip_no_mt | full, binary only | E9 |

To train only the MemeCLIP rows on a run whose MemeBLIP2 rows are done:
`modal run modal_app.py --stage features,train,report --run full` (finished rows are skipped), or
`--only memeclip,memeclip_full` for just the two main rows.

Report one table per backbone. The plug-in claim is "full beats the plain backbone" and "full beats
the side-task row" on **both** backbones. Compare rows within a backbone, never across backbones.

The main claims to check are E6 > E1 (the method beats MemeBLIP2) and E6 > E3 (the knowledge adds value beyond the Vietnamese encoder). E4 and E5 together show whether the gain comes from *knowledge* or simply from *using a VLM*.

## 7. Where things live on the Volume

```
/data/{train,dev,test}.json, /data/images/      uploaded dataset
/hf/                                            Hugging Face model cache
/kb/slang.json, toxic.json, meta.json           automatic lexicons
/cache/{wiki,serper}/                           cached web responses (shared by runs)
/runs/<run>/knowledge/entities.jsonl            VLM entity extraction (raw output kept)
/runs/<run>/knowledge/evidence.jsonl            retrieved evidence per meme
/runs/<run>/knowledge/notes_<variant>.jsonl     context notes (+ raw VLM output, removed verdict sentences)
/runs/<run>/features/*.pt                       cached frozen features
/runs/<run>/results/<experiment>/seed*_lr*.json per-run metrics + test predictions
/runs/<run>/results/summary.{md,csv}            final tables
```

Browse it with `modal volume ls vikmeme /runs/full`.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Token missing. Could not authenticate client` | Run `modal token new`, or check the profile name with `modal profile list`. |
| `SERPER_API_KEY is empty` | `.env` is missing or empty. It must be in this folder (or a parent folder) when you launch `modal run`. |
| `entities.jsonl` exists but notes look wrong | Fix the prompt in `vikmeme/prompts.py`, then `--stage notes --run full --force`, followed by `features --force` and `train --force`. |
| `feature '...' is missing N memes` | A stage was skipped. Run `features --force` for this run. |
| `... .pt missing - run the earlier stages first` | Run the stages in order (see section 3). |
| vLLM out-of-memory | Use a bigger GPU: `VIKMEME_VLM_GPU=H100`. |
| Few `parse_ok` in the entities stage output | The VLM did not return valid JSON. The pipeline still works, with fewer Wikipedia/web results. Check `entities.jsonl`. |
| Serper `HTTP 403`/`401` | The key is invalid or out of credits. Cached results are kept, so re-run `retrieve` once fixed. |
| Many `[wiki] lookup failed ... HTTP 429` | Wikipedia is rate limiting. Set `VIKMEME_CONTACT` in `.env` and re-run `retrieve --force`. Successful lookups are cached; failed ones are retried. The stage prints `wiki_failed` at the end. |
| `modal volume get/ls ... No such file or directory` in **Git Bash on Windows** | Git Bash rewrites `/runs/...` into a Windows path. Prefix the command with `MSYS_NO_PATHCONV=1`, or use PowerShell. |
| Local log file shows no progress | Output is buffered when redirected. Run with `PYTHONUNBUFFERED=1`. |

## 9. Code map

| File | Contents |
|---|---|
| `modal_app.py` | Modal images, Volume and stages, plus the CLI (`--stage`, `--run`, `--only`, `--force`, `--seeds`, `--lr`, `--params`, `--name`). |
| `vikmeme/config.py` | The `smoke` and `full` run profiles (VLM, seeds, learning rates, epochs, note variants). |
| `vikmeme/data.py` | ViHarMe loading, type grouping (11 → 5), target labels. |
| `vikmeme/lexicon.py` | Slang map (ViLexNorm alignment), toxic lexicon (ViHOS + ViHSD), n-gram matching. |
| `vikmeme/retrieval.py` | Wikipedia and Serper clients with caching; evidence assembly and formatting. |
| `vikmeme/prompts.py`, `notes.py` | Label-blind VLM prompts; JSON parsing; removal of verdict sentences. |
| `vikmeme/vlm.py` | vLLM wrapper for Qwen3-VL (greedy decoding, so outputs are reproducible). |
| `vikmeme/features.py` | Frozen BLIP-2 (ViT-g, Q-Former, text), CLIP ViT-L/14 (MemeCLIP) and ViSoBERT encoders. |
| `vikmeme/model.py` | The plug-in `KnowledgeInjector`, the MemeBLIP2 head and the MemeCLIP head, plus multi-task heads. |
| `vikmeme/train.py`, `metrics.py`, `report.py` | Training loop, metrics, result tables. |
| `vikmeme/experiments.py` | The experiment grid (E1–E10 on MemeBLIP2, memeclip_* on MemeCLIP). |
| `tests/test_core.py` | Offline unit tests: `modal run modal_app.py --stage test`. |
