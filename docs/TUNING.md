# Hand-tuning guide (ViK-MemeBLIP2)

This guide is for the teammate who runs the experiments. **You** choose every setting and every seed;
nothing is searched automatically. Each settings set you try becomes one row in the results tables, so
you can see step by step whether a change helps.

Only the **model head and training** are tuned. The knowledge pipeline (VLM notes, retrieval, the frozen
BLIP-2 and ViSoBERT encoders) stays fixed and is cached on the Volume, so one training run takes about
**a minute on CPU** and costs almost nothing.

---

## 1. Before you start

The pipeline must have run once up to the `features` stage (README section 3), or you imported a
shared export (README section 3b). Check that a plain training run works:

```bash
modal run modal_app.py --stage train,report --run full --only E6_full --seeds 0,1,2
```

This gives you the **reference row** `E6_full` (default settings). Everything you try later is compared
against it.

## 2. Trying a settings set

```bash
modal run modal_app.py --stage train,report --run full --only E6_full \
    --params "d=512,p_pre=0.6" --name small_head --seeds 0,1,2
```

| Option | Meaning |
|---|---|
| `--only E6_full` | Which model to train. See the name list in section 7. You can give several, comma-separated. |
| `--params "k=v,k=v"` | Your settings (section 4). Anything you leave out keeps its default. Text values need no quotes: `class_weight=sqrt`. |
| `--name small_head` | A short label for this settings set (letters, digits, `_`, `-`). Results go to the row `E6_full__small_head`. **Required with `--params`.** |
| `--seeds 0,1,2` | Seeds to train. Default: seed 0 only. See section 5 for how many you need. |
| `--lr 5e-5,1e-4` | Learning rate(s). You can also put `lr=...` inside `--params`. |
| `--force` | Retrain even if results exist. With an existing name, it also replaces that name's old settings. |

On **Windows PowerShell**, write the command on one line (no `\`); the double quotes around `--params`
work the same.

Rules the code enforces:
- **One name = one settings set.** If you reuse a name with different settings, the run stops and asks
  for a new name (or `--force`). Old results are never silently mixed with new ones.
- **Adding seeds later is free.** Re-running the same `--params --name` with `--seeds 3,4` only trains
  the missing seeds; the report then averages over all of them.
- Unknown setting names are rejected (for example a typo like `p_pree`).

The train log prints **dev** numbers only. The report (`results/full/summary.md`) shows all tables.

## 3. Reading the results

`summary.md` starts with **Table 0 - DEV results**. **Use only Table 0 to decide** whether a change helped.
The test tables (1 and 2) are for the final report.

| Column | What it tells you |
|---|---|
| dev AUROC | How well the model ranks harmful above harmless, independent of the threshold. The most stable signal. |
| dev F1 (w) @dev thr | Weighted F1 with the threshold tuned on dev. This is the number the paper's metric corresponds to. |
| dev F1 (w) @0.5 | Same at a fixed 0.5 threshold. If it is much lower than the column before, the classes are unbalanced in the output (see `class_weight`). |
| best epoch | The epoch kept (best dev AUROC). Tells you about the learning rate and epochs (section 6). |
| seeds | How many seeds are averaged. |

Below the test tables: **Table 3** (knowledge-gate values for harmful vs harmless memes) and the list of
settings of every named row.

## 4. The settings

Defaults are what `E6_full` uses. "Try" lists sensible values; you may use others.

### Optimisation

| Setting | Default | Try | What it does |
|---|---|---|---|
| `lr` | 1e-4 | 3e-5, 5e-5, 3e-4, 1e-3 | Step size. With 350 training memes there are only ~11 steps per epoch, so lr and `epochs` work together. |
| `epochs` | 30 | 15, 20, 50 | Training length. The best dev epoch is kept anyway, so more epochs mostly costs time. |
| `batch_size` | 32 | 16, 64 | Smaller = more (noisier) steps per epoch. |
| `weight_decay` | 1e-4 | 1e-3, 1e-2, 5e-2 | L2-style regularisation; larger fights overfitting. |
| `warmup_epochs` | 3 | 0, 1, 5 | Epochs of linear lr warm-up before cosine decay. |

### Model size and regularisation (350 training memes: small and well-regularised often wins)

| Setting | Default | Try | What it does |
|---|---|---|---|
| `d` | 1024 | 256, 512, 768 | Width of the projected features. Smaller = fewer parameters, less overfitting. |
| `n_proj_layers` | 1 | 2 | Depth of each projection. |
| `p_proj` | 0.1 | 0.0, 0.2, 0.3 | Dropout in the projections. |
| `p_pre` | 0.4 | 0.2, 0.6 | Dropout before the classifier. |
| `p_cls` | 0.2 | 0.1, 0.4 | Dropout inside the classifier. |
| `label_smoothing` | 0.0 | 0.05, 0.1 | Softer targets; can help with noisy labels. |
| `rho` | 0.2 | 0.1 – 0.6 | MemeBLIP2's mix between adapted and original features (higher = more adapter). |

### Knowledge stream (our contribution)

| Setting | Default | Try | What it does |
|---|---|---|---|
| `gate_lr_mult` | 30 | 1, 10, 100 | How much faster the knowledge gate learns than the rest. At 1 the gate barely moves from its start value. |
| `gate_bias_init` | -2.0 | -4, -1, 0 | Starting openness of the gate: sigmoid(-2) = 0.12, sigmoid(0) = 0.5. |
| `p_know_drop` | 0.0 | 0.1, 0.2, 0.3 | Randomly hides the knowledge for a whole meme during training, so the model cannot lean on it blindly. |

### Multi-task heads and class imbalance

| Setting | Default | Try | What it does |
|---|---|---|---|
| `lambda_type` | 0.5 | 0, 0.1, 0.25, 1.0 | Weight of the harm-type loss (harmful memes only). 0 switches the head off. |
| `lambda_target` | 0.5 | 0, 0.1, 0.25, 1.0 | Weight of the harm-target loss. |
| `class_weight` | inverse* | none, sqrt | Up-weights the rarer harmful class. `sqrt` is a milder version. |

\* The MemeBLIP2 replica and the "+ Vietnamese encoder" model default to `none`, as in the original paper.

Do not set `n_types`, `n_targets`, `d_img`, `d_txt`, `d_know`, `fusion` or `multitask`: they follow from
the data and the chosen model.

## 5. Seeds: how many?

You decide. Some numbers to decide with: dev has 85 memes and test 100, so **one meme moves accuracy by
about 1 point**, and in our first full run single-seed scores of similar models differed by up to ~5 points.

- **Exploring** (is this direction promising at all?): 1 seed is fine.
- **Deciding** between two settings that are close (under ~3 points apart on dev): use **3 or more
  seeds**, the same seeds for both, and compare the mean ± std. If the gap is smaller than the std,
  treat them as equal and keep the simpler one.
- **Final numbers for the report**: 5 seeds (`--seeds 0,1,2,3,4`) for every row you report, including
  the baseline, so all rows have the same number of seeds.

## 6. A practical routine

1. Train the reference row (section 1) with the seeds you will use for comparisons.
2. **Change one thing at a time** (or one small group that belongs together, like `lr` + `epochs`).
   Give each try a descriptive name: `lr3e-4`, `small_head`, `gate_fast`, `no_type_head`.
3. Compare its Table 0 row with the reference. Keep the change only if dev improves clearly (section 5).
4. Build on the best setting so far: the next try includes the kept changes plus one new one.
5. Write a short log as you go (date, name, settings, dev AUROC, dev F1, decision). The settings are also
   stored in every result file, but the reasons are not.
6. Stop when a few rounds bring no clear gain. Then report the final row on **test** once.

What to look at when choosing the next change:

| You see (in Table 0 or the train log) | Try |
|---|---|
| best epoch is very early (1–5) | lower `lr`, or more regularisation (`weight_decay`, `p_pre`, smaller `d`) |
| best epoch is the last one | higher `lr` or more `epochs` |
| dev F1 @0.5 much lower than @dev thr | change `class_weight` (none ↔ sqrt ↔ inverse) |
| large std across seeds | smaller `d`, more dropout, `label_smoothing`; and more seeds before deciding |
| gate values in Table 3 equal for harmful and harmless | `gate_lr_mult` 100, `gate_bias_init` -1 or 0, `p_know_drop` 0.1–0.2 |
| type/target F1 very low and binary scores drop with the heads on | lower `lambda_type` / `lambda_target` |

## 7. Which models to tune, and what to write in the report

Model names used by `--only`:

| `--only` name | Model |
|---|---|
| `E1_memeblip2` | MemeBLIP2 replica (our baseline) |
| `E2_visobert` | + Vietnamese text encoder (ViSoBERT) |
| `E3_visobert_mt` | + harm-type/target heads, no knowledge |
| `E4_note_noret` | + context notes written without retrieval |
| `E5_evidence_only` | + raw retrieved evidence, no notes |
| `E6_full` | **Full method** (retrieval-grounded notes, gated fusion) |
| `E7a_minus_slang` … `E7d_minus_web` | Full method without one knowledge source |
| `E8_concat` | Full method with concatenation instead of the gate |
| `E9_no_mt` | Full method without the type/target heads |
| `E10_qformer_img` | Full method with Q-Former image features |

- The team decided to tune **only our method** (`E6_full`). The baseline keeps its published defaults.
  Say so in the report ("hyper-parameters of our method were tuned by hand on the dev set; the baseline
  uses the settings of the original paper"). If you have time, also giving the baseline a few `lr`
  values makes the comparison stronger.
- If you tune the full method, the ablation rows (without one source, concatenation, …) should be
  re-run with **the same settings**, otherwise the ablations compare different training recipes:
  `--only E7a_minus_slang,E7b_minus_toxic,E7c_minus_wiki,E7d_minus_web,E8_concat,E9_no_mt --params "<same>" --name <same>`.
- **Never pick settings by looking at test numbers.** Choosing on test and then reporting test makes the
  result invalid. Decide on Table 0, then report Tables 1–2.
- Report how many settings sets you tried in total. It is honest and examiners ask.
