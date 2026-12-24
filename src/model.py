"""Transformer decoder-only estilo Llama (plan, sección 3), común a Dami, Mifu y Tiki.

BPE byte-level, RoPE (base 10,000), RMSNorm (eps 1e-5), sin sesgos, SwiGLU, GQA, head_dim 64 y
embeddings compartidos con la capa de salida (weight tying).
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden: int
    context: int
    head_dim: int = 64
    rope_base: float = 10000.0
    norm_eps: float = 1e-5

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(cfg: ModelConfig, device=None):
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
    t = torch.arange(cfg.context, device=device).float()
    f = torch.outer(t, inv)  # (T, head_dim/2)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D). Rotación por pares (mitades), como en Llama.
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q = nn.Linear(cfg.d_model, self.h * self.hd, bias=False)
        self.k = nn.Linear(cfg.d_model, self.kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d_model, self.kv * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        if self.kv != self.h:
            # En PyTorch para Windows no hay kernel flash, y enable_gqa=True cae al backend "math",
            # que materializa la matriz de atención. Repetir K/V permite usar memory-efficient o cuDNN.
            k = k.repeat_interleave(self.h // self.kv, dim=1)
            v = v.repeat_interleave(self.h // self.kv, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.hd))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.hidden, bias=False)  # compuerta
        self.w3 = nn.Linear(cfg.d_model, cfg.hidden, bias=False)  # valor
        self.w2 = nn.Linear(cfg.hidden, cfg.d_model, bias=False)  # salida

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class LM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_cache(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.grad_checkpoint = False
        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        for n, p in self.named_parameters():
            if p.dim() == 2:
                # proyecciones que suman al residual: escala 1/sqrt(2L) (GPT-2)
                s = std / math.sqrt(2 * self.cfg.n_layers) if n.endswith(("o.weight", "w2.weight")) else std
                nn.init.normal_(p, 0.0, s)

    def hidden_states(self, idx):
        x = self.embed(idx)
        cos, sin = self.rope_cos, self.rope_sin
        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        return self.norm(x)

    def logits(self, h):
        return F.linear(h, self.embed.weight)  # weight tying

    def forward(self, idx, targets=None, loss_chunk: int = 0, reduction: str = "mean"):
        h = self.hidden_states(idx)
        if targets is None:
            return self.logits(h)
        h, t = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
        if not loss_chunk or loss_chunk >= t.numel():
            return F.cross_entropy(self.logits(h).float(), t, reduction=reduction)
        # Pérdida por bloques: no materializa todos los logits a la vez (recalcula en el backward).
        total = h.new_zeros((), dtype=torch.float32)
        for s in range(0, t.numel(), loss_chunk):
            total = total + checkpoint(_chunk_ce, h[s : s + loss_chunk], self.embed.weight,
                                       t[s : s + loss_chunk], use_reentrant=False)
        return total / t.numel() if reduction == "mean" else total


def _chunk_ce(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, reduction="sum")


def count_parameters(model: LM) -> dict:
    """Conteo por componente, como la tabla de la sección 3 del plan."""
    c = model.cfg
    layer = model.layers[0]
    attn = sum(p.numel() for p in layer.attn.parameters())
    mlp = sum(p.numel() for p in layer.mlp.parameters())
    norms = layer.attn_norm.weight.numel() + layer.mlp_norm.weight.numel()
    return {"embeddings": model.embed.weight.numel(), "attention_per_layer": attn, "mlp_per_layer": mlp,
            "norms_per_layer": norms, "per_layer": attn + mlp + norms, "final_norm": c.d_model,
            "total": sum(p.numel() for p in model.parameters())}
