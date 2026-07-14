from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch


@dataclass(frozen=True)
class GrammarSpec:
    """Human-readable discrete/continuous craft-grammar state.

    The synthetic public benchmark uses a compact grammar that still exposes
    the interventions studied in the paper: symmetry, repetition, motif role,
    adjacency, boundary attachment, mirror state, phase and motif scale.
    """

    symmetry: int = 4
    repeat: int = 3
    motif: str = "diamond"
    adjacency: str = "alternating"
    border: str = "anchored"
    mirror: str = "off"
    phase: float = 0.0
    scale: float = 0.08


class GrammarCodec:
    """Encode typed grammar variables into one relaxed tensor.

    Discrete groups occupy independent logit slices. Continuous attributes are
    stored as bounded raw values: phase/pi in [-1, 1] and normalized scale in
    [0, 1]. The compiler applies softmax to each discrete group, allowing the
    state to remain differentiable during reverse generation.
    """

    groups: Mapping[str, Sequence[object]] = {
        "symmetry": (1, 2, 3, 4, 6, 8),
        "repeat": (1, 2, 3, 4, 5),
        "motif": ("circle", "diamond", "leaf"),
        "adjacency": ("same", "alternating"),
        "border": ("free", "anchored"),
        "mirror": ("off", "on"),
    }
    continuous_names: Tuple[str, ...] = ("phase", "scale")
    scale_range: Tuple[float, float] = (0.04, 0.13)

    def __init__(self, hard_logit: float = 5.0) -> None:
        self.hard_logit = float(hard_logit)
        self.slices: Dict[str, slice] = {}
        cursor = 0
        for name, values in self.groups.items():
            self.slices[name] = slice(cursor, cursor + len(values))
            cursor += len(values)
        self.discrete_dim = cursor
        self.continuous_slice = slice(cursor, cursor + len(self.continuous_names))
        self.dim = cursor + len(self.continuous_names)

    def _index(self, group: str, value: object) -> int:
        values = list(self.groups[group])
        try:
            return values.index(value)
        except ValueError as exc:
            raise ValueError(f"Unknown {group} value {value!r}; expected one of {values}") from exc

    def encode(
        self,
        spec: GrammarSpec,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        g = torch.full((self.dim,), -self.hard_logit, device=device, dtype=dtype)
        for name in self.groups:
            value = getattr(spec, name)
            sl = self.slices[name]
            g[sl.start + self._index(name, value)] = self.hard_logit

        phase_raw = max(-1.0, min(1.0, float(spec.phase) / math.pi))
        lo, hi = self.scale_range
        scale_raw = (float(spec.scale) - lo) / (hi - lo)
        scale_raw = max(0.0, min(1.0, scale_raw))
        g[self.continuous_slice] = torch.tensor([phase_raw, scale_raw], device=device, dtype=dtype)
        return g

    def batch_encode(
        self,
        specs: Iterable[GrammarSpec],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        encoded = [self.encode(s, device=device, dtype=dtype) for s in specs]
        if not encoded:
            raise ValueError("At least one grammar specification is required")
        return torch.stack(encoded, dim=0)

    def probabilities(self, g: torch.Tensor, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        if g.shape[-1] != self.dim:
            raise ValueError(f"Expected grammar dimension {self.dim}, got {g.shape[-1]}")
        temperature = max(float(temperature), 1e-4)
        return {
            name: torch.softmax(g[..., sl] / temperature, dim=-1)
            for name, sl in self.slices.items()
        }

    def continuous(self, g: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw = g[..., self.continuous_slice]
        phase = raw[..., 0].clamp(-1.0, 1.0) * torch.pi
        lo, hi = self.scale_range
        scale = lo + raw[..., 1].clamp(0.0, 1.0) * (hi - lo)
        return {"phase": phase, "scale": scale}

    def indices(self, g: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {name: g[..., sl].argmax(dim=-1) for name, sl in self.slices.items()}

    def decode(self, g: torch.Tensor) -> GrammarSpec | List[GrammarSpec]:
        single = g.ndim == 1
        if single:
            g = g.unsqueeze(0)
        idx = self.indices(g)
        cont = self.continuous(g)
        specs: List[GrammarSpec] = []
        for b in range(g.shape[0]):
            kwargs = {
                name: self.groups[name][int(idx[name][b].item())]
                for name in self.groups
            }
            kwargs["phase"] = float(cont["phase"][b].item())
            kwargs["scale"] = float(cont["scale"][b].item())
            specs.append(GrammarSpec(**kwargs))
        return specs[0] if single else specs

    def discrete_targets(self, g: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return class-index targets for cross-entropy losses."""
        return self.indices(g)

    def corrupt_categories(
        self,
        g0: torch.Tensor,
        rho: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Categorical forward corruption corresponding to Eq. (17).

        Each group is replaced by a uniformly sampled category with probability
        rho. Continuous attributes are copied unchanged and can be noised with a
        Gaussian process by the caller.
        """
        if g0.ndim != 2:
            raise ValueError("g0 must have shape [batch, grammar_dim]")
        batch = g0.shape[0]
        if rho.ndim == 0:
            rho = rho.expand(batch)
        rho = rho.to(device=g0.device, dtype=g0.dtype).clamp(0.0, 1.0)
        out = g0.clone()
        clean_idx = self.indices(g0)
        for name, values in self.groups.items():
            n = len(values)
            replace = torch.rand(batch, device=g0.device, generator=generator) < rho
            random_idx = torch.randint(n, (batch,), device=g0.device, generator=generator)
            selected = torch.where(replace, random_idx, clean_idx[name])
            sl = self.slices[name]
            logits = torch.full((batch, n), -self.hard_logit, device=g0.device, dtype=g0.dtype)
            logits.scatter_(1, selected[:, None], self.hard_logit)
            out[:, sl] = logits
        return out

    def group_logits_from_model(self, packed: torch.Tensor) -> Dict[str, torch.Tensor]:
        if packed.shape[-1] != self.discrete_dim:
            raise ValueError(f"Expected packed discrete dimension {self.discrete_dim}")
        return {name: packed[..., sl] for name, sl in self.slices.items()}

    def pack_group_logits(self, logits: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([logits[name] for name in self.groups], dim=-1)

    def harden(self, g: torch.Tensor) -> torch.Tensor:
        """Convert relaxed discrete logits to high-margin one-hot logits."""
        out = g.clone()
        idx = self.indices(g)
        for name, values in self.groups.items():
            sl = self.slices[name]
            logits = torch.full_like(out[..., sl], -self.hard_logit)
            logits.scatter_(-1, idx[name][..., None], self.hard_logit)
            out[..., sl] = logits
        return out
