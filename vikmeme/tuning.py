"""Hyper-parameter search space for the head and training (the knowledge pipeline stays fixed).

Everything here is cheap to tune, because the frozen features are cached: one trial with 3 seeds takes
under a minute on CPU. The search is a seeded random search. Trial 0 is always the default
configuration, so tuning can never select something worse on dev than the defaults.

Objective: the mean over seeds of dev weighted F1, at the dev-tuned decision threshold.
Tie-breaker: mean dev AUROC.

This module imports no torch, so the local CLI can sample trials without heavy dependencies.
See docs/TUNING.md for the reasoning behind each range.
"""
from __future__ import annotations

import math
import random

# name: (kind, *args)   kinds: choice(list) | uniform(lo, hi) | loguniform(lo, hi)
SEARCH_SPACE: dict[str, tuple] = {
    # --- optimisation ----------------------------------------------------------------------
    "lr":              ("loguniform", 3e-5, 1e-3),
    "weight_decay":    ("choice", [1e-4, 1e-3, 1e-2, 5e-2]),
    "batch_size":      ("choice", [16, 32, 64]),
    "epochs":          ("choice", [20, 30, 50]),
    # --- capacity / regularisation (350 training memes: smaller and more dropout often wins) ---
    "d":               ("choice", [256, 512, 768, 1024]),
    "n_proj_layers":   ("choice", [1, 2]),
    "p_proj":          ("choice", [0.0, 0.1, 0.2, 0.3]),
    "p_pre":           ("choice", [0.2, 0.4, 0.6]),
    "p_cls":           ("choice", [0.1, 0.2, 0.4]),
    "label_smoothing": ("choice", [0.0, 0.05, 0.1]),
    # --- MemeBLIP2 adapter mix -------------------------------------------------------------------
    "rho":             ("uniform", 0.1, 0.6),
    # --- knowledge stream (our contribution) ------------------------------------------------
    "gate_bias_init":  ("choice", [-4.0, -2.0, -1.0, 0.0]),
    "p_know_drop":     ("choice", [0.0, 0.1, 0.2, 0.3]),
    "gate_lr_mult":    ("choice", [1.0, 10.0, 30.0, 100.0]),
    # --- multi-task and imbalance -----------------------------------------------------------
    "lambda_type":     ("choice", [0.0, 0.1, 0.25, 0.5, 1.0]),
    "lambda_target":   ("choice", [0.0, 0.1, 0.25, 0.5, 1.0]),
    "class_weight":    ("choice", ["none", "sqrt", "inverse"]),
}

DEFAULTS: dict = {
    "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": 30,
    "d": 1024, "n_proj_layers": 1, "p_proj": 0.1, "p_pre": 0.4, "p_cls": 0.2, "label_smoothing": 0.0,
    "rho": 0.2, "gate_bias_init": -2.0, "p_know_drop": 0.0, "gate_lr_mult": 30.0,
    "lambda_type": 0.5, "lambda_target": 0.5, "class_weight": "inverse",
}
assert set(DEFAULTS) == set(SEARCH_SPACE)

# Knobs that only matter for some experiments. They are dropped when they would be inert, so they
# do not waste trials.
KNOWLEDGE_KEYS = ("gate_bias_init", "p_know_drop", "gate_lr_mult")
MULTITASK_KEYS = ("lambda_type", "lambda_target")


def _draw(rng: random.Random, spec: tuple):
    kind = spec[0]
    if kind == "choice":
        return rng.choice(spec[1])
    if kind == "uniform":
        return round(rng.uniform(spec[1], spec[2]), 3)
    if kind == "loguniform":
        return float(f"{math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))):.2e}")
    raise ValueError(kind)


def sample_trials(n_trials: int, seed: int = 0, has_knowledge: bool = True, multitask: bool = True,
                  fusion: str = "gate") -> list[dict]:
    """Trial 0 = DEFAULTS; trials 1..n-1 = random draws (deterministic given `seed`)."""
    rng = random.Random(seed)
    skip = set()
    if not has_knowledge:
        skip |= set(KNOWLEDGE_KEYS)
    elif fusion != "gate":
        skip |= {"gate_bias_init", "gate_lr_mult"}
    if not multitask:
        skip |= set(MULTITASK_KEYS)
    trials = [{k: v for k, v in DEFAULTS.items() if k not in skip}]
    seen = {tuple(sorted(trials[0].items()))}
    while len(trials) < n_trials:
        t = {k: _draw(rng, spec) for k, spec in SEARCH_SPACE.items() if k not in skip}
        key = tuple(sorted(t.items()))
        if key not in seen:
            seen.add(key)
            trials.append(t)
    return trials


def trial_score(seed_results: list[dict]) -> tuple[float, float]:
    """(mean dev weighted F1 at dev threshold, mean dev AUROC). Higher is better."""
    f1 = [r["dev_at_dev_threshold"]["f1_w"] for r in seed_results]
    au = [r["dev"]["auroc"] for r in seed_results if r["dev"]["auroc"] == r["dev"]["auroc"]]  # drop NaN
    return (sum(f1) / len(f1), sum(au) / len(au) if au else -1.0)
