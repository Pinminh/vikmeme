"""Train and evaluate the head on cached features.

Protocol per (experiment, seed, hyper-parameters):
  * Train on `train`.
  * After every epoch, evaluate on `dev` and keep the epoch with the best dev AUROC
    (MemeBLIP2's selection rule). Ties, and the NaN AUROC of tiny smoke splits, fall back to dev macro F1.
  * At that epoch, also pick the decision threshold that maximises dev weighted F1
    (`dev_threshold`). Test metrics are reported both at 0.5 (`test`) and at the dev threshold
    (`test_at_dev_threshold`).
The test set is never used for any choice.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import torch

from .data import IGNORE, binary_label, target_label, type_label
from .experiments import Experiment
from .metrics import best_threshold, binary_metrics, multiclass_metrics
from .model import HeadConfig, build_head, multitask_loss


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-4
    epochs: int = 30
    batch_size: int = 32
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    lambda_type: float = 0.5
    lambda_target: float = 0.5
    class_weight: str | None = None     # none | sqrt | inverse ; None = use the experiment's default
    label_smoothing: float = 0.0
    # The knowledge gate starts nearly closed (bias -2). With Adam each step moves a parameter by about
    # lr, so at lr=1e-4 over ~330 steps the gate could never open. It gets its own, larger lr.
    gate_lr_mult: float = 30.0
    schedule: str = "warmup_cosine"     # warmup_cosine (MemeBLIP2) | constant (MemeCLIP)
    grad_clip: float | None = 1.0       # MemeBLIP2 clips at 1.0; MemeCLIP does not clip


# Published MemeCLIP training (official configs.py / main.py): AdamW lr 1e-4, wd 1e-4, batch 16,
# 10 epochs, constant lr, no grad clipping, checkpoint on best val AUROC.
MEMECLIP_EPOCHS = 10


def default_train_config(backbone: str, run_epochs: int) -> "TrainConfig":
    """The training recipe of each backbone. `run_epochs` is the run's MemeBLIP2 epoch count; runs with
    fewer epochs than MemeCLIP's 10 (the smoke run) cap MemeCLIP too."""
    if backbone == "memeblip2":
        return TrainConfig(epochs=run_epochs)
    if backbone == "memeclip":
        return TrainConfig(epochs=min(MEMECLIP_EPOCHS, run_epochs), batch_size=16, warmup_epochs=0,
                           schedule="constant", grad_clip=None)
    raise ValueError(f"unknown backbone {backbone!r}")


TRAIN_KEYS = {f.name for f in fields(TrainConfig)}
HEAD_KEYS = {f.name for f in fields(HeadConfig)} - {"d_img", "d_txt", "d_know", "fusion", "multitask"}


def split_overrides(overrides: dict) -> tuple[dict, dict]:
    """Split a flat hyper-parameter dict into (train-config fields, head-config fields)."""
    unknown = set(overrides) - TRAIN_KEYS - HEAD_KEYS
    if unknown:
        raise KeyError(f"unknown hyper-parameters: {sorted(unknown)}")
    return ({k: v for k, v in overrides.items() if k in TRAIN_KEYS},
            {k: v for k, v in overrides.items() if k in HEAD_KEYS})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_tensors(samples: list[dict], feats: dict[str, dict[str, torch.Tensor]], exp: Experiment) -> dict:
    ids = [s["image"] for s in samples]

    def stack(name):
        table = feats[name]
        missing = [i for i in ids if i not in table]
        if missing:
            raise KeyError(f"feature '{name}' is missing {len(missing)} memes, e.g. {missing[:3]}")
        return torch.stack([table[i] for i in ids])

    return {
        "ids": ids,
        "img": stack(exp.image_feat),
        "txt": stack(exp.text_feat),
        "know": stack(exp.know_feat) if exp.know_feat else None,
        "y_bin": torch.tensor([binary_label(s) for s in samples]),
        "y_type": torch.tensor([type_label(s) for s in samples]),
        "y_target": torch.tensor([target_label(s) for s in samples]),
    }


@torch.no_grad()
def predict(model, t: dict, device: str) -> dict:
    model.eval()
    know = t["know"].to(device) if t["know"] is not None else None
    out = model(t["img"].to(device), t["txt"].to(device), know)
    res = {"prob": torch.softmax(out["bin"], -1)[:, 1].cpu().numpy(),
           # logit margin: same ranking as prob, but no float32 saturation (MemeCLIP's scale-30 cosine logits)
           "score": (out["bin"][:, 1] - out["bin"][:, 0]).cpu().numpy()}
    if "type" in out:
        res["type_pred"] = out["type"].argmax(-1).cpu().numpy()
        res["target_pred"] = out["target"].argmax(-1).cpu().numpy()
    if "gate" in out:
        res["gate"] = out["gate"].cpu().numpy()
    return res


def evaluate(model, t: dict, device: str, threshold: float = 0.5) -> tuple[dict, dict]:
    pr = predict(model, t, device)
    m = binary_metrics(t["y_bin"].numpy(), pr["prob"], threshold, score=pr["score"])
    if "type_pred" in pr:
        m["type"] = multiclass_metrics(t["y_type"].numpy(), pr["type_pred"], IGNORE)
        m["target"] = multiclass_metrics(t["y_target"].numpy(), pr["target_pred"], IGNORE)
    return m, pr


def _selection_key(m: dict) -> tuple:
    au = m["auroc"]
    return (-1.0 if au is None or math.isnan(au) else au, m["f1_macro"])


def _class_weight(mode: str, y: torch.Tensor) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(y, minlength=2).float().clamp(min=1)
    w = counts.sum() / (2 * counts)                      # inverse frequency, mean ~1
    if mode == "sqrt":
        w = w.sqrt()
    elif mode != "inverse":
        raise ValueError(f"class_weight must be none|sqrt|inverse, got {mode!r}")
    return w


def train_one(exp: Experiment, data: dict[str, dict], seed: int, tc: TrainConfig = TrainConfig(),
              head_overrides: dict | None = None, device: str = "cpu") -> dict:
    set_seed(seed)
    tr, dv, te = data["train"], data["dev"], data["test"]
    cfg = replace(HeadConfig(
        d_img=tr["img"].shape[1], d_txt=tr["txt"].shape[1],
        d_know=tr["know"].shape[1] if tr["know"] is not None else None,
        fusion=exp.fusion, multitask=exp.multitask,
    ), **(head_overrides or {}))
    model = build_head(exp.backbone, cfg, data.get("prompt_weight")).to(device)
    gate = getattr(model.inject, "gate", None)
    gate_params = list(gate.parameters()) if gate is not None else []
    gate_ids = {id(p) for p in gate_params}
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in gate_ids]}]
    if gate_params:
        groups.append({"params": gate_params, "lr": tc.lr * tc.gate_lr_mult})
    opt = torch.optim.AdamW(groups, lr=tc.lr, weight_decay=tc.weight_decay)

    n = len(tr["ids"])
    steps_per_epoch = math.ceil(n / tc.batch_size)
    total = steps_per_epoch * tc.epochs
    warmup = min(tc.warmup_epochs, tc.epochs // 4) * steps_per_epoch   # fewer warm-up epochs for short runs

    if tc.schedule not in ("warmup_cosine", "constant"):
        raise ValueError(f"schedule must be warmup_cosine|constant, got {tc.schedule!r}")

    def lr_lambda(step):
        if tc.schedule == "constant":
            return 1.0
        if warmup and step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cw_mode = tc.class_weight or ("inverse" if exp.class_weight else "none")
    class_weight = _class_weight(cw_mode, tr["y_bin"])
    class_weight = class_weight.to(device) if class_weight is not None else None
    lam_type = tc.lambda_type if exp.multitask else 0.0
    lam_target = tc.lambda_target if exp.multitask else 0.0

    best = {"key": None}
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, tc.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, tc.batch_size):
            idx = perm[s : s + tc.batch_size]
            know = tr["know"][idx].to(device) if tr["know"] is not None else None
            out = model(tr["img"][idx].to(device), tr["txt"][idx].to(device), know)
            loss, _ = multitask_loss(out, tr["y_bin"][idx].to(device), tr["y_type"][idx].to(device),
                                     tr["y_target"][idx].to(device), lam_type, lam_target, class_weight,
                                     label_smoothing=tc.label_smoothing)
            opt.zero_grad()
            loss.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            sched.step()

        dev_m, dev_pred = evaluate(model, dv, device)
        key = _selection_key(dev_m)
        if best["key"] is None or key > best["key"]:
            thr = best_threshold(dv["y_bin"].numpy(), dev_pred["prob"], metric="f1_w")
            dev_tuned = binary_metrics(dv["y_bin"].numpy(), dev_pred["prob"], thr, score=dev_pred["score"])
            test_m, test_pred = evaluate(model, te, device)
            test_tuned = binary_metrics(te["y_bin"].numpy(), test_pred["prob"], thr, score=test_pred["score"])
            best = {"key": key, "epoch": epoch, "dev": dev_m, "dev_tuned": dev_tuned, "threshold": thr,
                    "test": test_m, "test_tuned": test_tuned, "test_pred": test_pred}

    tp = best["test_pred"]
    return {
        "experiment": exp.name, "backbone": exp.backbone, "seed": seed, "lr": tc.lr, "epochs": tc.epochs,
        "train_config": asdict(tc), "head_config": asdict(cfg), "class_weight_mode": cw_mode,
        "best_epoch": best["epoch"], "dev": best["dev"], "test": best["test"],
        "dev_threshold": best["threshold"], "dev_at_dev_threshold": best["dev_tuned"],
        "test_at_dev_threshold": best["test_tuned"],
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "test_predictions": [
            {"image": i, "y": int(y), "prob": float(p), "score": float(tp["score"][k]),
             **({"gate": float(tp["gate"][k])} if "gate" in tp else {}),
             **({"type_pred": int(tp["type_pred"][k]), "target_pred": int(tp["target_pred"][k])}
                if "type_pred" in tp else {})}
            for k, (i, y, p) in enumerate(zip(te["ids"], te["y_bin"].tolist(), tp["prob"]))
        ],
    }
