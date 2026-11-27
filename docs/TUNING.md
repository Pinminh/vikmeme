# Hyper-parameter tuning guide (ViK-MemeBLIP2)

This guide is for the teammates who tune our method (**E6_full**). Only the **head and training**
settings are tuned. The knowledge pipeline (VLM notes, retrieval, encoders) stays fixed, so every
trial reuses the cached features and takes seconds on a CPU.

## 1. How to run it

Run the full pipeline (README section 3) up to and including the `features` stage first. Then:

```bash
# 60-trial random search on DEV, then a 5-seed final run of the best config (saved as E6_full_tuned)
modal run modal_app.py --stage sweep --run full --only E6_full --trials 60

# Rebuild the tables. The tuned row appears right below E6_full.
modal run modal_app.py --stage report --run full
```

| Option | Meaning |
|---|---|
| `--trials N` | Number of configurations. Trial 0 is always the default config. 60 is a good budget; above about 150 the dev set starts to overfit (see section 4). |
| `--sweep-seed K` | Seed for drawing the configurations. Use a different K for a fresh batch of configs (but see section 4). |
| `--only E6_full,E8_concat` | Tune several experiments, one after the other. |
| `--force` | Re-run trials that already exist. |

Each trial trains on the **sweep seeds** (0, 1, 2) and is scored on **dev only**:

> **Objective** = mean over sweep seeds of **dev weighted F1**, at the decision threshold that maximises
> dev weighted F1. **Tie-breaker:** mean dev AUROC.

Outputs:
- **The ranking** is saved locally to `results/full/sweep_E6_full.json`, sorted best first, with all
  parameters and dev scores. The top 10 are also printed in the terminal.
- **Per-trial details** are on the Volume at `/runs/full/results/sweeps/E6_full/trial_XXX.json`
  (dev numbers only; the sweep never sees test).
- **The final run** of the best configuration on 5 seeds (0–4) goes to
  `/runs/full/results/E6_full_tuned/`. The report shows it in two tables: one at threshold 0.5,
  and one at the threshold tuned on dev.

## 2. The search space and why each knob matters

All ranges are defined in `vikmeme/tuning.py` (`SEARCH_SPACE`). Edit that file to change them.

| Hyper-parameter | Range | Default | Why it can matter on ViHarMe |
|---|---|---|---|
| `lr` | log-uniform 3e-5 … 1e-3 | 1e-4 | With 350 training memes there are only about 11 steps per epoch, so the right lr depends heavily on the batch size and the number of epochs. |
| `weight_decay` | {1e-4, 1e-3, 1e-2, 5e-2} | 1e-4 | The main regulariser of a ~10M-parameter head trained on 350 examples. |
| `batch_size` | {16, 32, 64} | 32 | Smaller batches mean more updates and more noise. Both help on tiny datasets. |
| `epochs` | {20, 30, 50} | 30 | Training length. The checkpoint is still chosen on dev AUROC every epoch, so longer runs cannot hurt much. |
| `d` (shared dim) | {256, 512, 768, 1024} | 1024 | MemeBLIP2's 1024 was set for 5k memes. A smaller `d` reduces over-fitting and is a strong candidate for a large gain on small data. |
| `n_proj_layers` | {1, 2} | 1 | One versus two residual projection layers. |
| `p_proj` | {0, 0.1, 0.2, 0.3} | 0.1 | Dropout in the projection and adapter. |
| `p_pre` | {0.2, 0.4, 0.6} | 0.4 | Dropout before the heads. |
| `p_cls` | {0.1, 0.2, 0.4} | 0.2 | Dropout inside the MLP classifiers. |
| `label_smoothing` | {0, 0.05, 0.1} | 0 | Annotator agreement on `label` is only κ ≈ 0.6–0.88, so softer targets can help. |
| `rho` | uniform 0.1 … 0.6 | 0.2 | MemeBLIP2's adapter-mix ratio (how much of the adapter output replaces the projection). |
| `gate_bias_init` | {−4, −2, −1, 0} | −2 | **Our method.** How "open" the knowledge gate starts: σ(−4)≈0.02, σ(0)=0.5. |
| `p_know_drop` | {0, 0.1, 0.2, 0.3} | 0 | **Our method.** Drops a meme's whole knowledge vector during training, so the head cannot over-rely on noisy notes. |
| `gate_lr_mult` | {1, 10, 30, 100} | 30 | **Our method.** The learning-rate multiplier for the gate. With Adam each step moves a parameter by about `lr`, so at lr=1e-4 with a ×1 multiplier the gate stays frozen at its start value. Watch Table 3: if the gate barely differs between harmful and harmless memes, it is not doing anything. |
| `lambda_type` | {0, 0.1, 0.25, 0.5, 1} | 0.5 | Weight of the auxiliary harm-type loss (0 = off). |
| `lambda_target` | {0, 0.1, 0.25, 0.5, 1} | 0.5 | Weight of the auxiliary target loss (0 = off). |
| `class_weight` | {none, sqrt, inverse} | inverse | How strongly to up-weight the harmful class (harmless:harmful ≈ 2.5:1). |
| *decision threshold* | 0.05 … 0.95 (step 0.01) | 0.5 | Picked on dev for every trial. On imbalanced data this is often worth several points of F1. |

The knobs expected to matter most (this is a hypothesis; verify it in the ranking file) are `d`, `lr`,
`weight_decay`, `p_pre`, `class_weight`, the decision threshold, and our two knowledge knobs. Check
this against the ranking file: if the top 10 configs all share a value, that knob matters.

## 3. Reading the result

The question for the report is whether **E6_full_tuned** beats **E6_full** (defaults) on **test**
weighted F1 in Table 2.
- If it does, report E6_full_tuned as our final number, together with its hyper-parameters (listed
  at the bottom of `summary.md`).
- If it does not, the gain on dev was overfitting. Report the default E6_full and say that tuning
  did not transfer. This is a legitimate finding on an 85-meme dev set.

**State this in the report:** only our method was tuned, and E1 (the MemeBLIP2 baseline) uses the
paper-style defaults. Readers should know that the E1-versus-E6_full_tuned gap includes the benefit
of tuning. The E1-versus-E6_full gap (both at defaults) is the like-for-like comparison.

## 4. Do's and don'ts

- **Never look at test to choose a configuration.** The sweep code only stores dev numbers.
  Selecting by test numbers from the final runs makes the result invalid.
- **Don't keep re-drawing batches** of 60 with new `--sweep-seed` values until the test number looks
  good. Every extra batch is another chance to overfit dev. Decide the budget (for example, 60 trials)
  before you start.
- **Narrow, then stop.** If the top configs agree on some values, you may run one more sweep with
  those values fixed: edit `SEARCH_SPACE` to single-element lists. Then stop.
- **Cost.** One trial is 3 seeds on 2 CPUs, so 60 trials cost a few dollars. The trials run in
  parallel and finish in a few minutes.
