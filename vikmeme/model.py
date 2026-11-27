"""MemeBLIP2 head (Liu et al., 2025, Sec. 3) extended with a gated knowledge stream and multi-task heads.

    v (image feat) --Proj--Adapter--mix--L2--> v'
    t (text feat)  --Proj--Adapter--mix--L2--> t'          f = v' * t'      (MemeBLIP2 fusion)
    k (knowledge)  --Proj--Adapter--mix--L2--> k'

    fusion="none"   : z = f                                                 (MemeBLIP2)
    fusion="gate"   : g = sigmoid(W_g [f ; k'] + b_g),  z = f + g * k'      (ours)
    fusion="concat" : z = W_c [f ; k']                                      (ablation)

    h = PreOutput(z);  heads: binary (2), type (5 groups), target (5), each an MLP classifier.

The gate bias starts negative (sigmoid(-2) ~ 0.12), so training begins close to plain MemeBLIP2.
From there the model learns, per dimension and per meme, how much of the knowledge to let in.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projection(nn.Module):
    """x0 = Dropout(ReLU(LN(W0 x + b0))). The extra layers add a residual connection."""

    def __init__(self, d_in: int, d_out: int, n_layers: int = 1, p: float = 0.1):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.ReLU(), nn.Dropout(p))
        self.rest = nn.ModuleList(
            nn.Sequential(nn.Linear(d_out, d_out), nn.LayerNorm(d_out), nn.ReLU(), nn.Dropout(p))
            for _ in range(n_layers - 1)
        )

    def forward(self, x):
        x = self.first(x)
        for layer in self.rest:
            x = layer(x) + x
        return x


class Adapter(nn.Module):
    """LN -> bottleneck (c / 1.5, min 16) with GELU -> Dropout -> x + alpha*h -> LN. Alpha is learnable, init 0.1."""

    def __init__(self, c: int, reduction: float = 1.5, p: float = 0.1):
        super().__init__()
        hidden = max(16, int(c / reduction))
        self.ln_in = nn.LayerNorm(c)
        self.fc1, self.fc2 = nn.Linear(c, hidden), nn.Linear(hidden, c)
        self.drop = nn.Dropout(p)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.ln_out = nn.LayerNorm(c)

    def forward(self, x):
        h = self.drop(self.fc2(F.gelu(self.fc1(self.ln_in(x)))))
        return self.ln_out(x + self.alpha * h)


class Branch(nn.Module):
    """Projection, then the adapter mix rho*A(x) + (1-rho)*x, then L2 normalisation."""

    def __init__(self, d_in: int, d: int, rho: float, n_proj_layers: int, p: float):
        super().__init__()
        self.proj = Projection(d_in, d, n_proj_layers, p)
        self.adapter = Adapter(d, p=p)
        self.rho = rho

    def forward(self, x):
        x = self.proj(x)
        x = self.rho * self.adapter(x) + (1 - self.rho) * x
        return F.normalize(x, dim=-1)


class MLPClassifier(nn.Module):
    """LN -> GELU -> Dropout -> Linear  (MemeBLIP2 Sec. 3.6)."""

    def __init__(self, d: int, n_classes: int, p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


@dataclass
class HeadConfig:
    d_img: int
    d_txt: int
    d_know: int | None = None         # None means no knowledge stream
    fusion: str = "none"              # none | gate | concat
    multitask: bool = False
    n_types: int = 5
    n_targets: int = 5
    d: int = 1024
    rho: float = 0.2
    n_proj_layers: int = 1
    p_proj: float = 0.1
    p_pre: float = 0.4
    p_cls: float = 0.2
    gate_bias_init: float = -2.0
    p_know_drop: float = 0.0          # training only: drop a meme's whole knowledge vector with this prob.


class ViKMemeBLIP2(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        if (cfg.d_know is None) != (cfg.fusion == "none"):
            raise ValueError("fusion must be 'none' exactly when there is no knowledge stream")
        self.cfg = cfg
        d = cfg.d
        self.img = Branch(cfg.d_img, d, cfg.rho, cfg.n_proj_layers, cfg.p_proj)
        self.txt = Branch(cfg.d_txt, d, cfg.rho, cfg.n_proj_layers, cfg.p_proj)
        if cfg.d_know is not None:
            self.know = Branch(cfg.d_know, d, cfg.rho, cfg.n_proj_layers, cfg.p_proj)
            if cfg.fusion == "gate":
                self.gate = nn.Linear(2 * d, d)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, cfg.gate_bias_init)
            elif cfg.fusion == "concat":
                self.mix = nn.Linear(2 * d, d)
            else:
                raise ValueError(f"unknown fusion {cfg.fusion}")
        self.pre = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(cfg.p_pre))
        self.head_bin = MLPClassifier(d, 2, cfg.p_cls)
        if cfg.multitask:
            self.head_type = MLPClassifier(d, cfg.n_types, cfg.p_cls)
            self.head_target = MLPClassifier(d, cfg.n_targets, cfg.p_cls)

    def forward(self, img, txt, know=None) -> dict[str, torch.Tensor]:
        f = self.img(img) * self.txt(txt)
        out = {}
        if self.cfg.d_know is not None:
            k = self.know(know)
            if self.training and self.cfg.p_know_drop > 0:
                # Knowledge dropout: teaches the head not to over-rely on (possibly noisy) notes.
                keep = torch.rand(k.shape[0], 1, device=k.device) >= self.cfg.p_know_drop
                k = k * keep
            fk = torch.cat([f, k], dim=-1)
            if self.cfg.fusion == "gate":
                g = torch.sigmoid(self.gate(fk))
                f = f + g * k
                out["gate"] = g.mean(dim=-1)          # per-meme mean gate (for analysis)
            else:
                f = self.mix(fk)
        h = self.pre(f)
        out["bin"] = self.head_bin(h)
        if self.cfg.multitask:
            out["type"] = self.head_type(h)
            out["target"] = self.head_target(h)
        return out


def multitask_loss(out, y_bin, y_type, y_target, lambda_type=0.5, lambda_target=0.5,
                   class_weight: torch.Tensor | None = None, ignore_index: int = -100,
                   label_smoothing: float = 0.0):
    """CE on the binary label, plus masked CE on type/target (harmful memes only; others = ignore)."""
    loss = F.cross_entropy(out["bin"], y_bin, weight=class_weight, label_smoothing=label_smoothing)
    parts = {"bin": loss.detach()}
    for key, y, lam in (("type", y_type, lambda_type), ("target", y_target, lambda_target)):
        if key in out and lam > 0 and (y != ignore_index).any():
            l = F.cross_entropy(out[key], y, ignore_index=ignore_index)
            loss = loss + lam * l
            parts[key] = l.detach()
    return loss, parts
