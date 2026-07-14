from __future__ import annotations

from typing import Tuple

import torch


def alpha_sigma(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine variance-preserving path with t=0 clean and t=1 noise."""
    t = t.clamp(0.0, 1.0)
    alpha = torch.cos(0.5 * torch.pi * t)
    sigma = torch.sin(0.5 * torch.pi * t)
    return alpha, sigma


def expand_like(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while value.ndim < target.ndim:
        value = value.unsqueeze(-1)
    return value


def add_noise(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    alpha, sigma = alpha_sigma(t)
    return expand_like(alpha, x0) * x0 + expand_like(sigma, x0) * noise


def velocity_target(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    alpha, sigma = alpha_sigma(t)
    return expand_like(alpha, x0) * noise - expand_like(sigma, x0) * x0


def x0_eps_from_velocity(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    alpha, sigma = alpha_sigma(t)
    a = expand_like(alpha, x_t)
    s = expand_like(sigma, x_t)
    x0 = a * x_t - s * velocity
    eps = s * x_t + a * velocity
    return x0, eps


def ddim_step(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
    t_next: torch.Tensor,
) -> torch.Tensor:
    x0, eps = x0_eps_from_velocity(x_t, velocity, t)
    alpha_next, sigma_next = alpha_sigma(t_next)
    return expand_like(alpha_next, x_t) * x0 + expand_like(sigma_next, x_t) * eps
