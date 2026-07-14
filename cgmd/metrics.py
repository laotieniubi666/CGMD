from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import torch

from .energy import GrammarEnergy
from .grammar import GrammarCodec, GrammarSpec


def grammar_validity_rate(
    energy: GrammarEnergy,
    images: torch.Tensor,
    grammars: torch.Tensor,
    threshold: float = 0.18,
) -> float:
    values = energy.energy(images, grammars, reduce=False)
    return float((values < threshold).float().mean().item())


def symmetry_error(energy: GrammarEnergy, images: torch.Tensor, grammars: torch.Tensor) -> float:
    return float(energy.diagnostics(images, grammars)["orbit"].mean().item())


def rule_edit_accuracy(requested: Sequence[GrammarSpec], recovered: Sequence[GrammarSpec]) -> Dict[str, float]:
    if len(requested) != len(recovered):
        raise ValueError("requested and recovered must have equal length")
    fields = ("repeat", "symmetry", "adjacency", "border", "motif", "mirror")
    result: Dict[str, float] = {}
    for field in fields:
        matches = [getattr(a, field) == getattr(b, field) for a, b in zip(requested, recovered)]
        result[f"rea_{field}"] = sum(matches) / max(len(matches), 1)
    return result


def cycle_parse_distance(codec: GrammarCodec, requested: GrammarSpec, recovered: GrammarSpec) -> float:
    """Small normalized proxy for the paper's ancestor-aware grammar transport."""
    discrete_fields = list(codec.groups.keys())
    discrete_cost = sum(
        float(getattr(requested, name) != getattr(recovered, name)) for name in discrete_fields
    ) / len(discrete_fields)
    phase_cost = min(abs(requested.phase - recovered.phase), 2.0 * torch.pi - abs(requested.phase - recovered.phase)) / torch.pi
    lo, hi = codec.scale_range
    scale_cost = abs(requested.scale - recovered.scale) / (hi - lo)
    return float(0.75 * discrete_cost + 0.125 * phase_cost + 0.125 * scale_cost)


def residual_summary(
    energy: GrammarEnergy,
    images: torch.Tensor,
    grammars: torch.Tensor,
) -> Dict[str, float]:
    diagnostics = energy.diagnostics(images, grammars)
    return {name: float(value.mean().item()) for name, value in diagnostics.items()}
