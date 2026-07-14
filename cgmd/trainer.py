from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .diffusion import add_noise, velocity_target, x0_eps_from_velocity
from .energy import GrammarEnergy
from .geometry import jacobian_rows, pack_state, unpack_state
from .grammar import GrammarCodec
from .models import CGMDDenoiser, ReversibleGrammarParser


@dataclass
class LossWeights:
    flow: float = 1.0
    discrete: float = 1.0
    attributes: float = 0.5
    cycle: float = 0.8
    energy: float = 0.15
    tangent: float = 0.0


def _classification_loss(
    logits: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> torch.Tensor:
    losses = [F.cross_entropy(logits[name], targets[name]) for name in logits]
    return torch.stack(losses).mean()


def _pack_predicted_grammar(
    codec: GrammarCodec,
    logits: Dict[str, torch.Tensor],
    attrs: torch.Tensor,
) -> torch.Tensor:
    return torch.cat([codec.pack_group_logits(logits), attrs], dim=-1)


def _optional_tangent_penalty(
    energy: GrammarEnergy,
    z: torch.Tensor,
    g: torch.Tensor,
    v_z: torch.Tensor,
    v_g: torch.Tensor,
) -> torch.Tensor:
    """Compute ||J_h v||^2 for one sample (Eq. 38).

    This is deliberately optional because it requires second-order derivatives.
    """
    z1, g1 = z[:1], g[:1]
    v_z1, v_g1 = v_z[:1], v_g[:1]
    u, shapes = pack_state(z1, g1)
    v, _ = pack_state(v_z1, v_g1)
    u = u.requires_grad_(True)

    def residual_fn(flat: torch.Tensor) -> torch.Tensor:
        z_u, g_u = unpack_state(flat, shapes)
        return energy.violation_vector(z_u, g_u).reshape(-1)

    h = residual_fn(u)
    j = jacobian_rows(h, u, create_graph=True)
    return (j @ v).square().mean()


def train_epoch(
    model: CGMDDenoiser,
    parser: ReversibleGrammarParser,
    energy: GrammarEnergy,
    codec: GrammarCodec,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    weights: LossWeights,
    *,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    model.train()
    parser.train()
    totals: Dict[str, float] = {
        "loss": 0.0,
        "flow": 0.0,
        "discrete": 0.0,
        "attributes": 0.0,
        "cycle": 0.0,
        "energy": 0.0,
        "tangent": 0.0,
    }
    count = 0

    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        x0 = batch["image"].to(device)
        g0 = batch["grammar"].to(device)
        batch_size = x0.shape[0]
        t = torch.rand(batch_size, device=device) * 0.98 + 0.01

        eps_z = torch.randn_like(x0)
        z_t = add_noise(x0, eps_z, t)
        v_z_target = velocity_target(x0, eps_z, t)

        g_t = codec.corrupt_categories(g0, rho=t)
        attrs0 = g0[:, codec.continuous_slice]
        eps_a = torch.randn_like(attrs0)
        attrs_t = add_noise(attrs0, eps_a, t)
        attrs_v_target = velocity_target(attrs0, eps_a, t)
        g_t[:, codec.continuous_slice] = attrs_t

        v_z, logits, v_attrs = model(z_t, g_t, t)
        targets = codec.discrete_targets(g0)
        loss_flow = F.mse_loss(v_z, v_z_target)
        loss_disc = _classification_loss(logits, targets)
        loss_attr = F.mse_loss(v_attrs, attrs_v_target)

        parser_logits, parser_attrs = parser(x0)
        loss_cycle = _classification_loss(parser_logits, targets) + 0.5 * F.mse_loss(parser_attrs, attrs0)

        x0_pred, _ = x0_eps_from_velocity(z_t, v_z, t)
        attrs0_pred, _ = x0_eps_from_velocity(attrs_t, v_attrs, t)
        g0_pred = _pack_predicted_grammar(codec, logits, attrs0_pred)
        loss_energy = energy.energy(x0_pred, g0)

        if weights.tangent > 0.0:
            v_g = torch.cat([codec.pack_group_logits(logits) - g_t[:, : codec.discrete_dim], v_attrs], dim=-1)
            loss_tangent = _optional_tangent_penalty(energy, x0_pred, g0_pred, v_z, v_g)
        else:
            loss_tangent = torch.zeros((), device=device)

        loss = (
            weights.flow * loss_flow
            + weights.discrete * loss_disc
            + weights.attributes * loss_attr
            + weights.cycle * loss_cycle
            + weights.energy * loss_energy
            + weights.tangent * loss_tangent
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(parser.parameters()), grad_clip)
        optimizer.step()

        values = {
            "loss": loss,
            "flow": loss_flow,
            "discrete": loss_disc,
            "attributes": loss_attr,
            "cycle": loss_cycle,
            "energy": loss_energy,
            "tangent": loss_tangent,
        }
        for key, value in values.items():
            totals[key] += float(value.detach().item()) * batch_size
        count += batch_size
        progress.set_postfix(loss=f"{float(loss.detach()):.3f}")

    return {key: value / max(count, 1) for key, value in totals.items()}


@torch.no_grad()
def validate_parser(
    parser: ReversibleGrammarParser,
    codec: GrammarCodec,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    parser.eval()
    correct = {name: 0 for name in codec.groups}
    total = 0
    attr_error = 0.0
    for batch in loader:
        image = batch["image"].to(device)
        g0 = batch["grammar"].to(device)
        logits, attrs = parser(image)
        targets = codec.discrete_targets(g0)
        for name in codec.groups:
            correct[name] += int((logits[name].argmax(-1) == targets[name]).sum().item())
        attr_error += float((attrs - g0[:, codec.continuous_slice]).abs().mean().item()) * image.shape[0]
        total += image.shape[0]
    metrics = {f"parser_{name}_acc": correct[name] / max(total, 1) for name in codec.groups}
    metrics["parser_attr_mae"] = attr_error / max(total, 1)
    return metrics


def save_checkpoint(
    path: str | Path,
    model: CGMDDenoiser,
    parser: ReversibleGrammarParser,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Dict[str, object],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "parser": parser.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: CGMDDenoiser,
    parser: ReversibleGrammarParser | None = None,
    *,
    map_location: str | torch.device = "cpu",
) -> Dict[str, object]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if parser is not None and "parser" in checkpoint:
        parser.load_state_dict(checkpoint["parser"])
    return checkpoint
