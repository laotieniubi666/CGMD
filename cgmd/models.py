from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compiler import DifferentiableGrammarCompiler
from .grammar import GrammarCodec


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    if t.ndim != 1:
        t = t.reshape(-1)
    half = dim // 2
    freq = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=t.dtype)
        / max(half - 1, 1)
    )
    angles = t[:, None] * freq[None] * 1000.0
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ConditionedBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.cond = nn.Linear(cond_dim, 2 * channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.cond(cond).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return x + h


class CGMDDenoiser(nn.Module):
    """Small relation-conditioned denoiser for the public synthetic setup."""

    def __init__(
        self,
        codec: GrammarCodec,
        compiler: DifferentiableGrammarCompiler,
        channels: int = 48,
        time_dim: int = 64,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.compiler = compiler
        self.time_dim = int(time_dim)
        cond_dim = 128
        self.condition = nn.Sequential(
            nn.Linear(time_dim + codec.dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_conv = nn.Conv2d(1 + 5, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ConditionedBlock(channels, cond_dim) for _ in range(4)])
        self.out_norm = nn.GroupNorm(8, channels)
        self.out_conv = nn.Conv2d(channels, 1, 3, padding=1)
        self.grammar_head = nn.Sequential(
            nn.Linear(channels + cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, codec.discrete_dim + len(codec.continuous_names)),
        )

    def forward(
        self,
        z_t: torch.Tensor,
        g_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        if z_t.ndim != 4 or z_t.shape[1] != 1:
            raise ValueError("z_t must have shape [B,1,H,W]")
        if g_t.ndim != 2 or g_t.shape[-1] != self.codec.dim:
            raise ValueError(f"g_t must have shape [B,{self.codec.dim}]")
        t_emb = sinusoidal_time_embedding(t.to(z_t.dtype), self.time_dim)
        cond = self.condition(torch.cat([t_emb, g_t], dim=-1))
        fields = self.compiler(g_t).conditioning()
        h = self.in_conv(torch.cat([z_t, fields], dim=1))
        for block in self.blocks:
            h = block(h, cond)
        v_z = self.out_conv(F.silu(self.out_norm(h)))
        pooled = h.mean(dim=(2, 3))
        grammar_out = self.grammar_head(torch.cat([pooled, cond], dim=-1))
        packed_logits = grammar_out[:, : self.codec.discrete_dim]
        v_attrs = grammar_out[:, self.codec.discrete_dim :]
        logits = self.codec.group_logits_from_model(packed_logits)
        return v_z, logits, v_attrs


class ReversibleGrammarParser(nn.Module):
    """Image-to-derivation parser used for the reversible grammar cycle."""

    def __init__(self, codec: GrammarCodec, channels: int = 32) -> None:
        super().__init__()
        self.codec = codec
        self.features = nn.Sequential(
            nn.Conv2d(1, channels, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels * 2, channels * 3, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 3, 128),
            nn.SiLU(),
            nn.Linear(128, codec.discrete_dim + len(codec.continuous_names)),
        )

    def forward(self, image: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        h = self.features(image).flatten(1)
        out = self.head(h)
        packed = out[:, : self.codec.discrete_dim]
        attrs = out[:, self.codec.discrete_dim :]
        return self.codec.group_logits_from_model(packed), attrs
