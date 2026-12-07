"""Metrics aligned with the team's re-run baselines: Acc, weighted P/R/F1, macro F1, AUROC."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score


def best_threshold(y_true, prob_harmful, metric: str = "f1_w", grid=None) -> float:
    """Threshold on P(harmful) that maximises `metric` on the given (dev) data.

    Ties are broken towards 0.5. Thresholds are never chosen on test.
    """
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    scored = [(binary_metrics(y_true, prob_harmful, float(t))[metric], -abs(float(t) - 0.5), float(t))
              for t in grid]
    return max(scored)[2]


def binary_metrics(y_true, prob_harmful, threshold: float = 0.5, score=None) -> dict[str, float]:
    """`score` (optional) is any increasing function of P(harmful), e.g. the logit margin. AUROC uses it
    when given: it ranks exactly like P(harmful) but does not saturate to ties at 0/1 in float32."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob_harmful, dtype=float)
    rank = prob if score is None else np.asarray(score, dtype=float)
    pred = (prob >= threshold).astype(int)
    p, r, f1w, _ = precision_recall_fscore_support(y_true, pred, average="weighted", zero_division=0)
    try:
        auroc = roc_auc_score(y_true, rank) if len(set(y_true.tolist())) == 2 else math.nan
    except ValueError:
        auroc = math.nan
    return {
        "acc": accuracy_score(y_true, pred),
        "precision_w": p,
        "recall_w": r,
        "f1_w": f1w,
        "f1_macro": f1_score(y_true, pred, average="macro", zero_division=0),
        "auroc": auroc,
    }


def multiclass_metrics(y_true, y_pred, ignore_index: int = -100) -> dict[str, float]:
    """Type/target metrics. Only gold-harmful memes count (the label is ignore_index otherwise)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    keep = y_true != ignore_index
    if not keep.any():
        return {"acc": math.nan, "f1_macro": math.nan, "f1_w": math.nan, "n": 0}
    t, p = y_true[keep], y_pred[keep]
    return {
        "acc": accuracy_score(t, p),
        "f1_macro": f1_score(t, p, average="macro", zero_division=0),
        "f1_w": f1_score(t, p, average="weighted", zero_division=0),
        "n": int(keep.sum()),
    }
