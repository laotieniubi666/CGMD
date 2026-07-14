from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Tuple

import torch


@dataclass
class ProjectionDiagnostics:
    residuals: torch.Tensor
    tangent_norm: float
    normal_norm: float
    correction_norm: float
    jacobian_rank: int


def pack_state(z: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Size, torch.Size]]:
    """Pack a single-sample image and grammar state into one flat vector."""
    if z.shape[0] != 1 or g.shape[0] != 1:
        raise ValueError("Geometry helpers operate on one sample at a time")
    return torch.cat([z.reshape(-1), g.reshape(-1)], dim=0), (z.shape, g.shape)


def unpack_state(u: torch.Tensor, shapes: Tuple[torch.Size, torch.Size]) -> Tuple[torch.Tensor, torch.Tensor]:
    z_shape, g_shape = shapes
    z_count = int(torch.tensor(z_shape).prod().item())
    z = u[:z_count].reshape(z_shape)
    g = u[z_count:].reshape(g_shape)
    return z, g


def jacobian_rows(
    residuals: torch.Tensor,
    u: torch.Tensor,
    *,
    create_graph: bool = False,
) -> torch.Tensor:
    """Build a small residual Jacobian J_h without materializing image-size Hessians."""
    flat_h = residuals.reshape(-1)
    rows = []
    for i in range(flat_h.numel()):
        grad = torch.autograd.grad(
            flat_h[i],
            u,
            retain_graph=True,
            create_graph=create_graph,
            allow_unused=False,
        )[0]
        rows.append(grad.reshape(-1))
    return torch.stack(rows, dim=0)


def manifold_projected_vector(
    u: torch.Tensor,
    base_vector: torch.Tensor,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    weights: Iterable[float] | torch.Tensor | None = None,
    damping: float = 1e-3,
    kappa: float = 0.35,
    zeta: float = 0.0,
    create_graph: bool = False,
) -> Tuple[torch.Tensor, ProjectionDiagnostics]:
    """Apply the tangent/normal decomposition from Eqs. (23)-(25).

    The implementation exploits the fact that the number of grammar residuals
    is small. All linear solves happen in residual space rather than the much
    larger image-latent space.
    """
    if u.shape != base_vector.shape:
        raise ValueError("u and base_vector must have the same shape")
    u_req = u.detach().clone().requires_grad_(True)
    h = residual_fn(u_req).reshape(-1)
    j = jacobian_rows(h, u_req, create_graph=create_graph)
    v = base_vector.reshape(-1).to(device=u.device, dtype=u.dtype)

    m = h.numel()
    eye = torch.eye(m, device=u.device, dtype=u.dtype)
    jj_t = j @ j.t()
    rhs = j @ v
    tangent = v - j.t() @ torch.linalg.solve(jj_t + float(damping) * eye, rhs)
    normal = v - tangent

    if weights is None:
        w = torch.ones(m, device=u.device, dtype=u.dtype)
    else:
        w = torch.as_tensor(weights, device=u.device, dtype=u.dtype).reshape(-1)
        if w.numel() != m:
            raise ValueError(f"Expected {m} weights, got {w.numel()}")
        w = w.clamp_min(1e-6)

    grad_energy = j.t() @ (w * h)
    # Woodbury form of (I + J^T W J)^(-1) grad(E), Eq. (24).
    metric_system = torch.diag(1.0 / w) + jj_t
    metric_grad = grad_energy - j.t() @ torch.linalg.solve(metric_system, j @ grad_energy)

    corrected = tangent - float(kappa) * metric_grad + float(zeta) * normal
    rank = int(torch.linalg.matrix_rank(j.detach()).item())
    diagnostics = ProjectionDiagnostics(
        residuals=h.detach(),
        tangent_norm=float(tangent.detach().norm().item()),
        normal_norm=float(normal.detach().norm().item()),
        correction_norm=float((float(kappa) * metric_grad).detach().norm().item()),
        jacobian_rank=rank,
    )
    return corrected.reshape_as(u).detach(), diagnostics


def gauss_newton_prox(
    u_tilde: torch.Tensor,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    weights: Iterable[float] | torch.Tensor | None = None,
    eta: float = 0.15,
    iterations: int = 1,
    damping: float = 1e-4,
) -> torch.Tensor:
    """Approximate the implicit proximal step in Eq. (27).

    A small Gauss-Newton solve is performed in residual space. This is suitable
    for the public reference implementation and keeps memory use independent of
    the number of image pixels.
    """
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    current = u_tilde.detach().clone()
    for _ in range(iterations):
        u_req = current.detach().clone().requires_grad_(True)
        h = residual_fn(u_req).reshape(-1)
        j = jacobian_rows(h, u_req, create_graph=False)
        m = h.numel()
        if weights is None:
            w = torch.ones(m, device=current.device, dtype=current.dtype)
        else:
            w = torch.as_tensor(weights, device=current.device, dtype=current.dtype).reshape(-1)
            if w.numel() != m:
                raise ValueError(f"Expected {m} weights, got {w.numel()}")
            w = w.clamp_min(1e-6)
        system = torch.diag(1.0 / w) + float(eta) * (j @ j.t())
        system = system + float(damping) * torch.eye(m, device=current.device, dtype=current.dtype)
        delta = -float(eta) * j.t() @ torch.linalg.solve(system, h)
        current = current + delta.reshape_as(current)
    return current.detach()
