from __future__ import annotations

import math
import random
from dataclasses import asdict
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .compiler import DifferentiableGrammarCompiler
from .grammar import GrammarCodec, GrammarSpec


class SyntheticCraftDataset(Dataset):
    """Deterministic procedural benchmark with exact grammar supervision.

    It is intentionally small and license-free. The goal is to test the CGMD
    mechanics before connecting the implementation to restricted or very large
    heritage datasets.
    """

    def __init__(
        self,
        codec: GrammarCodec,
        compiler: DifferentiableGrammarCompiler,
        length: int = 1024,
        seed: int = 1234,
        texture_strength: float = 0.08,
    ) -> None:
        self.codec = codec
        self.compiler = compiler
        self.length = int(length)
        self.seed = int(seed)
        self.texture_strength = float(texture_strength)
        if self.length <= 0:
            raise ValueError("length must be positive")

    def __len__(self) -> int:
        return self.length

    def spec_for_index(self, index: int) -> GrammarSpec:
        rng = random.Random(self.seed + int(index) * 104729)
        return GrammarSpec(
            symmetry=rng.choice(list(self.codec.groups["symmetry"])),
            repeat=rng.choice(list(self.codec.groups["repeat"])),
            motif=rng.choice(list(self.codec.groups["motif"])),
            adjacency=rng.choice(list(self.codec.groups["adjacency"])),
            border=rng.choice(list(self.codec.groups["border"])),
            mirror=rng.choice(list(self.codec.groups["mirror"])),
            phase=rng.uniform(-math.pi, math.pi),
            scale=rng.uniform(*self.codec.scale_range),
        )

    @torch.no_grad()
    def render(self, spec: GrammarSpec, index: int = 0) -> torch.Tensor:
        g = self.codec.encode(spec).unsqueeze(0)
        fields = self.compiler(g)
        image = (0.84 * fields.occupancy + 0.16 * fields.incidence).clamp(0.0, 1.0)

        # Boundary attachment becomes visible as a thin woven frame.
        if spec.border == "anchored":
            edge = (fields.boundary > 0.55).to(image.dtype)
            image = torch.maximum(image, 0.28 * edge)

        # Add weak, deterministic material-like variation without changing rules.
        generator = torch.Generator().manual_seed(self.seed * 31 + int(index))
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * self.texture_strength
        axis = torch.linspace(-1.0, 1.0, self.compiler.image_size)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        weave = 0.025 * torch.sin(18.0 * xx + 0.7 * spec.phase) * torch.cos(15.0 * yy)
        image = (image + noise + weave[None, None]).clamp(0.0, 1.0)
        image = F.avg_pool2d(image, kernel_size=3, stride=1, padding=1)
        return image.squeeze(0) * 2.0 - 1.0

    def __getitem__(self, index: int) -> Dict[str, object]:
        if not 0 <= index < self.length:
            raise IndexError(index)
        spec = self.spec_for_index(index)
        return {
            "image": self.render(spec, index=index),
            "grammar": self.codec.encode(spec),
            "metadata": asdict(spec),
            "index": int(index),
        }
