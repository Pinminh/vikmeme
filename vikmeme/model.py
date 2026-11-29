"""Two backbone heads, MemeBLIP2 and MemeCLIP, sharing ONE plug-in knowledge module.

MemeBLIP2 head (Liu et al., 2025, Sec. 3) extended with a gated knowledge stream and multi-task heads:

    v (image feat) --Proj--Adapter--mix--L2--> v'
    t (text feat)  --Proj--Adapter--mix--L2--> t'          f = v' * t'      (MemeBLIP2 fusion)
    k (knowledge)  --Proj--Adapter--mix--L2--> k'

    fusion="none"   : z = f                                                 (MemeBLIP2)
    fusion="gate"   : g = sigmoid(W_g [f ; k'] + b_g),  z = f + g * k'      (ours)
    fusion="concat" : z = W_c [f ; k']                                      (ablation)
    fusion="xgate"  : g = sigmoid(W_g LN([f ; k' ; f*k']) + b_g),  z = f + g * k'
                      Content-aware variant (ablation): LayerNorm brings the gate input to unit scale,
                      and f*k' (meme-note agreement) is an extra input. With the default 30x gate lr
                      it saturates into a near-fixed per-dimension mask; use gate_lr_mult 1-3.
                      Measured on ViHarMe (2026-11-29): no gain over fusion="gate" on either backbone.
                      (The plain gate is NOT uniform per dimension; only its mean over dimensions is.)

    h = PreOutput(z);  heads: binary (2), type (5 groups), target (5), each an MLP classifier.

The gate bias starts negative (sigmoid(-2) ~ 0.12), so training begins close to plain MemeBLIP2.
From there the model learns, per dimension and per meme, how much of the knowledge to let in.

MemeCLIP head (Shah et al., EMNLP 2024; follows the official repo's MemeCLIP.py / models.py):
    v, t (frozen CLIP ViT-L/14, 768-d) --Linear+Dropout--> 1024 --Adapter(c/4, ReLU)--mix(0.2)--L2-->
    f = v' * t'  ->  [same KnowledgeInjector]  ->  Dropout, Linear, ReLU, Dropout  ->  cosine classifier
    (scale 30, weights initialised from CLIP's "a photo of a Benign/Harmful Meme." prompts).

KnowledgeInjector is the plug-in: identical code and settings on both backbones. It only needs the
fused meme vector f and the cached knowledge embedding k.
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


class KnowledgeInjector(nn.Module):
    """The plug-in knowledge module: k' = Branch(k), then gate (or concat) it into the fused vector f."""

    def __init__(self, d_know: int, d: int, fusion: str, rho: float, n_proj_layers: int, p_proj: float,
                 gate_bias_init: float, p_know_drop: float):
        super().__init__()
        self.fusion, self.p_know_drop = fusion, p_know_drop
        self.know = Branch(d_know, d, rho, n_proj_layers, p_proj)
        if fusion == "gate":
            self.gate = nn.Linear(2 * d, d)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, gate_bias_init)
        elif fusion == "xgate":
            self.gate_norm = nn.LayerNorm(3 * d)
            self.gate = nn.Linear(3 * d, d)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, gate_bias_init)
        elif fusion == "concat":
            self.mix = nn.Linear(2 * d, d)
        else:
            raise ValueError(f"unknown fusion {fusion}")

    def forward(self, f, know):
        k = self.know(know)
        if self.training and self.p_know_drop > 0:
            # Knowledge dropout: teaches the head not to over-rely on (possibly noisy) notes.
            keep = torch.rand(k.shape[0], 1, device=k.device) >= self.p_know_drop
            k = k * keep
        if self.fusion == "xgate":
            g = torch.sigmoid(self.gate(self.gate_norm(torch.cat([f, k, f * k], dim=-1))))
            return f + g * k, g.mean(dim=-1)
        fk = torch.cat([f, k], dim=-1)
        if self.fusion == "gate":
            g = torch.sigmoid(self.gate(fk))
            return f + g * k, g.mean(dim=-1)          # per-meme mean gate (for analysis)
        return self.mix(fk), None


@dataclass
class HeadConfig:
    d_img: int
    d_txt: int
    d_know: int | None = None         # None means no knowledge stream
    fusion: str = "none"              # none | gate | xgate | concat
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
    # MemeCLIP backbone only (official configs.py defaults). The knowledge-module settings above are shared.
    mc_map_dim: int = 1024
    mc_ratio: float = 0.2
    mc_reduction: int = 4
    mc_p_map: float = 0.1
    mc_p_pre_in: float = 0.4
    mc_p_pre_out: float = 0.2
    mc_scale: float = 30.0

    def injector(self, d: int):
        if (self.d_know is None) != (self.fusion == "none"):
            raise ValueError("fusion must be 'none' exactly when there is no knowledge stream")
        if self.d_know is None:
            return None
        return KnowledgeInjector(self.d_know, d, self.fusion, self.rho, self.n_proj_layers, self.p_proj,
                                 self.gate_bias_init, self.p_know_drop)


class ViKMemeBLIP2(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.img = Branch(cfg.d_img, d, cfg.rho, cfg.n_proj_layers, cfg.p_proj)
        self.txt = Branch(cfg.d_txt, d, cfg.rho, cfg.n_proj_layers, cfg.p_proj)
        self.inject = cfg.injector(d)      # same creation order as before, so seeds reproduce old runs
        self.pre = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(cfg.p_pre))
        self.head_bin = MLPClassifier(d, 2, cfg.p_cls)
        if cfg.multitask:
            self.head_type = MLPClassifier(d, cfg.n_types, cfg.p_cls)
            self.head_target = MLPClassifier(d, cfg.n_targets, cfg.p_cls)

    def forward(self, img, txt, know=None) -> dict[str, torch.Tensor]:
        f = self.img(img) * self.txt(txt)
        return _finish(self, f, know)


def _finish(model, f, know) -> dict[str, torch.Tensor]:
    """Shared tail: knowledge injection, pre-output block, binary head and optional side heads."""
    out = {}
    if model.inject is not None:
        f, g = model.inject(f, know)
        if g is not None:
            out["gate"] = g
    h = model.pre(f)
    out["bin"] = model.head_bin(h)
    if model.cfg.multitask:
        out["type"] = model.head_type(h)
        out["target"] = model.head_target(h)
    return out


class _ClipAdapter(nn.Module):
    """MemeCLIP's adapter: Linear(c, c/r, no bias) -> ReLU -> Linear(c/r, c, no bias) -> ReLU."""

    def __init__(self, c: int, reduction: int):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // reduction, bias=False), nn.ReLU(),
                                nn.Linear(c // reduction, c, bias=False), nn.ReLU())

    def forward(self, x):
        return self.fc(x)


class CosineClassifier(nn.Module):
    """scale * cos(x, w_c). The weights start from CLIP prompt embeddings when given (MemeCLIP)."""

    def __init__(self, d: int, n_classes: int, scale: float, init: torch.Tensor | None = None):
        super().__init__()
        w = torch.empty(n_classes, d).uniform_(-1, 1).renorm_(2, 0, 1e-5).mul_(1e5)
        if init is not None:
            if tuple(init.shape) != tuple(w.shape):
                raise ValueError(f"prompt weights have shape {tuple(init.shape)}, expected {tuple(w.shape)}")
            w = init.clone().float()
        self.weight = nn.Parameter(w)
        self.scale = scale

    def forward(self, x):
        return F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1)) * self.scale


class MemeCLIPHead(nn.Module):
    """MemeCLIP on cached CLIP features, plus the same plug-in knowledge module and side heads."""

    def __init__(self, cfg: HeadConfig, prompt_weight: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        d = cfg.mc_map_dim
        self.image_map = nn.Sequential(nn.Linear(cfg.d_img, d), nn.Dropout(cfg.mc_p_map))
        self.text_map = nn.Sequential(nn.Linear(cfg.d_txt, d), nn.Dropout(cfg.mc_p_map))
        self.img_adapter = _ClipAdapter(d, cfg.mc_reduction)
        self.text_adapter = _ClipAdapter(d, cfg.mc_reduction)
        self.inject = cfg.injector(d)
        self.pre = nn.Sequential(nn.Dropout(cfg.mc_p_pre_in), nn.Linear(d, d), nn.ReLU(),
                                 nn.Dropout(cfg.mc_p_pre_out))
        self.head_bin = CosineClassifier(d, 2, cfg.mc_scale, prompt_weight)
        if cfg.multitask:
            self.head_type = MLPClassifier(d, cfg.n_types, cfg.p_cls)
            self.head_target = MLPClassifier(d, cfg.n_targets, cfg.p_cls)

    def forward(self, img, txt, know=None) -> dict[str, torch.Tensor]:
        r = self.cfg.mc_ratio
        vi, ti = self.image_map(img), self.text_map(txt)
        v = F.normalize(r * self.img_adapter(vi) + (1 - r) * vi, dim=-1)
        t = F.normalize(r * self.text_adapter(ti) + (1 - r) * ti, dim=-1)
        return _finish(self, v * t, know)


def build_head(backbone: str, cfg: HeadConfig, prompt_weight: torch.Tensor | None = None) -> nn.Module:
    if backbone == "memeblip2":
        return ViKMemeBLIP2(cfg)
    if backbone == "memeclip":
        return MemeCLIPHead(cfg, prompt_weight)
    raise ValueError(f"unknown backbone {backbone!r}")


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
