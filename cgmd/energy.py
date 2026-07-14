from __future__ import annotations

from typing import Dict, Iterable, Sequence

import torch
import torch.nn.functional as F

from .compiler import DifferentiableGrammarCompiler
from .grammar import GrammarCodec


class GrammarEnergy(torch.nn.Module):
    """Differentiable grammar-violation vector and energy (Eqs. 20-24).

    The residual vector follows the paper's five rule families:
    production discreteness, symmetry/orbit consistency, incidence agreement,
    junction-orientation continuity and boundary attachment.
    """

    residual_names: Sequence[str] = (
        "production",
        "orbit",
        "incidence",
        "junction",
        "boundary",
    )

    def __init__(
        self,
        codec: GrammarCodec,
        compiler: DifferentiableGrammarCompiler,
        weights: Iterable[float] = (0.35, 1.0, 1.0, 0.55, 0.75),
    ) -> None:
        super().__init__()
        self.codec = codec
        self.compiler = compiler
        w = torch.tensor(list(weights), dtype=torch.float32)
        if w.numel() != len(self.residual_names):
            raise ValueError(f"Expected {len(self.residual_names)} energy weights")
        self.register_buffer("weights", w)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x[None, None], persistent=False)
        self.register_buffer("sobel_y", sobel_y[None, None], persistent=False)

    @staticmethod
    def _rotate(x: torch.Tensor, angle: float) -> torch.Tensor:
        batch = x.shape[0]
        c = torch.cos(torch.tensor(angle, device=x.device, dtype=x.dtype))
        s = torch.sin(torch.tensor(angle, device=x.device, dtype=x.dtype))
        theta = torch.zeros(batch, 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = c
        theta[:, 0, 1] = -s
        theta[:, 1, 0] = s
        theta[:, 1, 1] = c
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def violation_vector(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1] != 1:
            raise ValueError("z must have shape [B, 1, H, W]")
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if z.shape[0] != g.shape[0]:
            raise ValueError("z and g batch sizes must match")

        probs = self.codec.probabilities(g)
        fields = self.compiler(g)
        # Smoothly map noisy image latents to an occupancy-like signal.
        image = torch.sigmoid(2.25 * z)

        # Production residual: zero for one-hot categorical states.
        group_impurities = []
        for p in probs.values():
            group_impurities.append(1.0 - p.square().sum(dim=-1))
        h_prod = torch.stack(group_impurities, dim=-1).mean(dim=-1)

        # Orbit residual: expected equivariance under the selected cyclic group.
        orbit_terms = []
        for index, n in enumerate(self.codec.groups["symmetry"]):
            if int(n) == 1:
                err = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
            else:
                rotated = self._rotate(image, 2.0 * torch.pi / float(n))
                err = torch.sqrt((image - rotated).square().mean(dim=(1, 2, 3)) + 1e-8)
            orbit_terms.append(probs["symmetry"][:, index] * err)
        h_orbit = torch.stack(orbit_terms, dim=-1).sum(dim=-1)

        # Incidence compares image evidence with compiled motif + relation fields.
        target = (0.83 * fields.occupancy + 0.17 * fields.incidence).clamp(0.0, 1.0)
        h_inc = torch.sqrt((image - target).square().mean(dim=(1, 2, 3)) + 1e-8)

        # Junction continuity uses a normalized local structure-tensor cross term.
        kx = self.sobel_x.to(device=z.device, dtype=z.dtype)
        ky = self.sobel_y.to(device=z.device, dtype=z.dtype)
        gx = F.conv2d(image, kx, padding=1)
        gy = F.conv2d(image, ky, padding=1)
        image_cross = 2.0 * gx * gy / (gx.square() + gy.square() + 1e-5)
        jxx, jxy, jyy = fields.junction.chunk(3, dim=1)
        target_cross = 2.0 * jxy / (jxx.abs() + jyy.abs() + 1e-5)
        junction_weight = (fields.occupancy + fields.incidence).detach().clamp(0.05, 1.0)
        h_junc = torch.sqrt(
            ((image_cross - target_cross).square() * junction_weight).mean(dim=(1, 2, 3)) + 1e-8
        )

        # Boundary attachment is measured by response in a narrow frame band.
        edge_band = (fields.boundary > 0.45).to(z.dtype)
        # Keep gradients through image and grammar even though the spatial band is fixed per forward pass.
        edge_response = (image * edge_band).sum(dim=(1, 2, 3)) / edge_band.sum(
            dim=(1, 2, 3)
        ).clamp_min(1.0)
        p_anchor = probs["border"][:, 1]
        boundary_target = 0.30 * p_anchor + 0.04 * (1.0 - p_anchor)
        h_bnd = (edge_response - boundary_target).abs()

        return torch.stack([h_prod, h_orbit, h_inc, h_junc, h_bnd], dim=-1)

    def energy(self, z: torch.Tensor, g: torch.Tensor, reduce: bool = True) -> torch.Tensor:
        h = self.violation_vector(z, g)
        w = self.weights.to(device=h.device, dtype=h.dtype)
        value = 0.5 * (h.square() * w).sum(dim=-1)
        return value.mean() if reduce else value

    def diagnostics(self, z: torch.Tensor, g: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.violation_vector(z, g)
        return {name: h[..., i] for i, name in enumerate(self.residual_names)}
