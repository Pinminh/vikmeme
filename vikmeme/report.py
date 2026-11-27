"""Aggregate per-run JSON results into tables (Markdown + CSV) for the report.

For each experiment, the learning rate with the best MEAN DEV AUROC over seeds is selected (tuned
rows have a single, sweep-chosen lr). TEST metrics of that lr are then reported as mean ± std over seeds:
  * Table 1: decision threshold 0.5 (the MemeBLIP2 protocol)
  * Table 2: threshold tuned on dev for weighted F1 (`test_at_dev_threshold`)
Rows named "<experiment>_tuned" come from the `sweep` stage.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .experiments import EXPERIMENTS

BIN_COLS = ("acc", "precision_w", "recall_w", "f1_w", "f1_macro", "auroc")
TUNED_SUFFIX = "_tuned"


def _mean_std(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return math.nan, math.nan
    return float(np.mean(xs)), float(np.std(xs))


def _fmt(m, s):
    return "n/a" if math.isnan(m) else f"{100 * m:.2f} ± {100 * s:.2f}"


def _dev_score(runs: list[dict]) -> tuple[float, float]:
    """Mean dev AUROC, then mean dev macro F1 (used when AUROC is undefined, e.g. smoke splits)."""
    au = _mean_std([r["dev"]["auroc"] for r in runs])[0]
    f1 = _mean_std([r["dev"]["f1_macro"] for r in runs])[0]
    return (-1.0 if math.isnan(au) else au, f1)


def load_results(results_dir: str | Path) -> list[dict]:
    """Per-run JSONs live in <results>/<experiment>/seed*_lr*.json (sweep trials are excluded)."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*/seed*.json"))]


def _ordered_names(present) -> list[str]:
    names = []
    for n in EXPERIMENTS:
        for cand in (n, n + TUNED_SUFFIX):
            if cand in present:
                names.append(cand)
    return names


def _description(name: str) -> str:
    if name.endswith(TUNED_SUFFIX):
        return EXPERIMENTS[name[: -len(TUNED_SUFFIX)]].description + " [hyper-parameters tuned on dev]"
    return EXPERIMENTS[name].description


def summarize(results: list[dict]) -> list[dict]:
    by_exp = defaultdict(lambda: defaultdict(list))
    for r in results:
        by_exp[r["experiment"]][r["lr"]].append(r)

    rows = []
    for name in _ordered_names(by_exp):
        lrs = by_exp[name]
        best_lr = max(lrs, key=lambda lr: _dev_score(lrs[lr]))
        runs = lrs[best_lr]
        row = {"experiment": name, "description": _description(name),
               "lr": best_lr, "n_seeds": len(runs), "n_params": runs[0]["n_params"]}
        for c in BIN_COLS:
            row[c] = _mean_std([r["test"][c] for r in runs])
            row[f"thr_{c}"] = _mean_std([r["test_at_dev_threshold"][c] for r in runs])
        row["threshold"] = _mean_std([r["dev_threshold"] for r in runs])
        for task in ("type", "target"):
            if task in runs[0]["test"]:
                row[f"{task}_f1_macro"] = _mean_std([r["test"][task]["f1_macro"] for r in runs])
        gates = [(p["gate"], p["y"]) for r in runs for p in r["test_predictions"] if "gate" in p]
        if gates:
            g = np.array(gates)
            row["gate_harmful"] = float(g[g[:, 1] == 1, 0].mean()) if (g[:, 1] == 1).any() else math.nan
            row["gate_harmless"] = float(g[g[:, 1] == 0, 0].mean()) if (g[:, 1] == 0).any() else math.nan
        if runs[0].get("overrides"):
            row["overrides"] = runs[0]["overrides"]
        rows.append(row)
    return rows


def write_tables(rows: list[dict], out_dir: str | Path) -> str:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    head = ["Experiment", "Acc", "P (w)", "R (w)", "F1 (w)", "F1 (macro)", "AUROC", "Type F1 (m)", "Target F1 (m)", "lr", "seeds"]
    lines = ["### Table 1 - test, threshold 0.5", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["experiment"]] + [_fmt(*r[c]) for c in BIN_COLS]
        cells += [_fmt(*r[k]) if k in r else "-" for k in ("type_f1_macro", "target_f1_macro")]
        cells += [f"{r['lr']:g}", str(r["n_seeds"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Mean ± std over seeds (%). lr selected by mean dev AUROC. "
                  "Type/target F1 are computed on gold-harmful test memes only.", ""]

    head2 = ["Experiment", "dev threshold", "Acc", "P (w)", "R (w)", "F1 (w)", "F1 (macro)"]
    lines += ["### Table 2 - test, decision threshold tuned on dev (weighted F1)", "",
              "| " + " | ".join(head2) + " |", "|" + "---|" * len(head2)]
    for r in rows:
        m, s = r["threshold"]
        cells = [r["experiment"], f"{m:.2f} ± {s:.2f}"] + [_fmt(*r[f"thr_{c}"]) for c in BIN_COLS[:5]]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "AUROC is threshold-free, so it is identical to Table 1."]

    gate_rows = [r for r in rows if "gate_harmful" in r]
    if gate_rows:
        lines += ["", "### Table 3 - mean knowledge-gate value on test memes", "",
                  "| Experiment | harmful | harmless |", "|---|---|---|"]
        for r in gate_rows:
            lines.append(f"| {r['experiment']} | {r['gate_harmful']:.3f} | {r['gate_harmless']:.3f} |")
    tuned = [r for r in rows if "overrides" in r]
    if tuned:
        lines += ["", "### Tuned hyper-parameters", ""]
        for r in tuned:
            lines.append(f"- **{r['experiment']}**: `{json.dumps(r['overrides'])}`")
    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "description", "lr", "n_seeds", "n_params"]
                   + [f"{c}_{s}" for c in BIN_COLS for s in ("mean", "std")]
                   + [f"thr_{c}_{s}" for c in BIN_COLS for s in ("mean", "std")])
        for r in rows:
            w.writerow([r["experiment"], r["description"], r["lr"], r["n_seeds"], r["n_params"]]
                       + [v for c in BIN_COLS for v in r[c]]
                       + [v for c in BIN_COLS for v in r[f"thr_{c}"]])
    return md
