from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F

from .grammar import GrammarCodec


@dataclass
class CompiledFields:
    occupancy: torch.Tensor
    orbit: torch.Tensor
    incidence: torch.Tensor
    junction: torch.Tensor
    boundary: torch.Tensor
    scales: List[Dict[str, torch.Tensor]]

    def conditioning(self) -> torch.Tensor:
        """Compact full-resolution conditioning tensor for the tiny backbone."""
        return torch.cat(
            [
                self.occupancy,
                self.incidence,
                self.boundary,
                self.orbit[:, :1],
                self.orbit[:, 1:2],
            ],
            dim=1,
        )


class DifferentiableGrammarCompiler(torch.nn.Module):
    """Compile relaxed grammar states into differentiable structural fields.

    This public implementation follows Eqs. (12)-(15) at a compact synthetic
    scale. The compiler emits motif occupancy, phase-aware orbit channels,
    incidence corridors, junction tensors and boundary-attachment fields.
    """

    def __init__(
        self,
        codec: GrammarCodec,
        image_size: int = 32,
        num_scales: int = 3,
        corridor_width: float = 0.035,
    ) -> None:
        super().__init__()
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        self.codec = codec
        self.image_size = int(image_size)
        self.num_scales = int(num_scales)
        self.corridor_width = float(corridor_width)

        axis = torch.linspace(-1.0, 1.0, self.image_size)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid_x", xx[None, None], persistent=False)
        self.register_buffer("grid_y", yy[None, None], persistent=False)

    @staticmethod
    def _distance_to_segment(
        x: torch.Tensor,
        y: torch.Tensor,
        x0: torch.Tensor,
        y0: torch.Tensor,
        x1: torch.Tensor,
        y1: torch.Tensor,
    ) -> torch.Tensor:
        vx = x1 - x0
        vy = y1 - y0
        wx = x - x0
        wy = y - y0
        denom = (vx * vx + vy * vy).clamp_min(1e-6)
        t = ((wx * vx + wy * vy) / denom).clamp(0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        return torch.sqrt((x - px).square() + (y - py).square() + 1e-8)

    def _motif_shape(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        theta: torch.Tensor,
        scale: torch.Tensor,
        motif_probs: torch.Tensor,
        mirror_prob: torch.Tensor,
    ) -> torch.Tensor:
        # Rotate local coordinates so leaf orientation follows the spoke.
        ct = torch.cos(theta)
        st = torch.sin(theta)
        xr = ct * dx + st * dy
        yr = -st * dx + ct * dy
        # Soft mirror changes the orientation of the asymmetric leaf component.
        yr_mirrored = (1.0 - 2.0 * mirror_prob) * yr

        circle = torch.exp(-0.5 * (dx.square() + dy.square()) / scale.square().clamp_min(1e-6))
        diamond = torch.exp(-0.5 * ((dx.abs() + dy.abs()) / scale.clamp_min(1e-4)).square())
        leaf_scale_x = (1.35 * scale).clamp_min(1e-4)
        leaf_scale_y = (0.58 * scale).clamp_min(1e-4)
        leaf = torch.exp(
            -0.5 * ((xr / leaf_scale_x).square() + (yr_mirrored / leaf_scale_y).square())
        )
        # Add a soft tip so mirror state remains observable.
        tip = torch.sigmoid(18.0 * xr) * torch.exp(-0.5 * (yr_mirrored / leaf_scale_y).square())
        leaf = (0.75 * leaf + 0.25 * leaf * tip).clamp(0.0, 1.0)

        return (
            motif_probs[:, 0, None, None, None] * circle
            + motif_probs[:, 1, None, None, None] * diamond
            + motif_probs[:, 2, None, None, None] * leaf
        )


    def _finalize_fields(
        self,
        occupancy: torch.Tensor,
        incidence: torch.Tensor,
        orbit_cos: torch.Tensor,
        orbit_sin: torch.Tensor,
        j_xx: torch.Tensor,
        j_xy: torch.Tensor,
        j_yy: torch.Tensor,
        p_anchor: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> CompiledFields:
        occupancy = 1.0 - torch.exp(-occupancy.clamp_min(0.0))
        incidence = 1.0 - torch.exp(-0.65 * incidence.clamp_min(0.0))
        orbit_norm = torch.sqrt(orbit_cos.square() + orbit_sin.square() + 1e-6)
        orbit = torch.cat([orbit_cos / (1.0 + orbit_norm), orbit_sin / (1.0 + orbit_norm)], dim=1)
        junction = torch.cat(
            [j_xx / (1.0 + occupancy), j_xy / (1.0 + occupancy), j_yy / (1.0 + occupancy)],
            dim=1,
        )
        distance_to_edge = torch.minimum(1.0 - x.abs(), 1.0 - y.abs()).clamp_min(0.0)
        edge_band = torch.exp(-0.5 * (distance_to_edge / 0.075).square())
        signed_distance = 2.0 * distance_to_edge - 1.0
        boundary = p_anchor[:, None, None, None] * edge_band + (1.0 - p_anchor[:, None, None, None]) * signed_distance
        full = {
            "occupancy": occupancy,
            "orbit": orbit,
            "incidence": incidence,
            "junction": junction,
            "boundary": boundary,
        }
        scales: List[Dict[str, torch.Tensor]] = []
        for scale_index in range(self.num_scales):
            factor = 2**scale_index
            if factor == 1:
                scales.append(full)
            else:
                scales.append(
                    {
                        name: F.avg_pool2d(value, kernel_size=factor, stride=factor)
                        for name, value in full.items()
                    }
                )
        return CompiledFields(
            occupancy=occupancy,
            orbit=orbit,
            incidence=incidence,
            junction=junction,
            boundary=boundary,
            scales=scales,
        )

    def _forward_hard(self, g: torch.Tensor) -> CompiledFields:
        """Fast exact path for high-margin categorical states with no g-gradient."""
        batch = g.shape[0]
        device, dtype = g.device, g.dtype
        x_full = self.grid_x.to(device=device, dtype=dtype).expand(batch, -1, -1, -1)
        y_full = self.grid_y.to(device=device, dtype=dtype).expand(batch, -1, -1, -1)
        all_occ, all_inc, all_oc, all_os, all_xx, all_xy, all_yy = [], [], [], [], [], [], []
        indices = self.codec.indices(g)
        cont = self.codec.continuous(g)
        p_anchor = (indices["border"] == 1).to(dtype)
        symmetry_values = list(self.codec.groups["symmetry"])
        repeat_values = list(self.codec.groups["repeat"])

        for b in range(batch):
            x = x_full[b, 0]
            y = y_full[b, 0]
            n = int(symmetry_values[int(indices["symmetry"][b].item())])
            repeats = int(repeat_values[int(indices["repeat"][b].item())])
            phase = cont["phase"][b]
            scale = cont["scale"][b].clamp_min(1e-4)
            anchored = bool(indices["border"][b].item())
            adjacency_alt = bool(indices["adjacency"][b].item())
            mirror_on = bool(indices["mirror"][b].item())
            base_motif = int(indices["motif"][b].item())
            max_radius = 0.88 if anchored else 0.68
            min_radius = min(0.22, max_radius)
            if repeats == 1:
                radii = torch.tensor([(min_radius + max_radius) * 0.5], device=device, dtype=dtype)
            else:
                radii = torch.linspace(min_radius, max_radius, repeats, device=device, dtype=dtype)
            angles = phase + 2.0 * torch.pi * torch.arange(n, device=device, dtype=dtype) / float(n)
            theta = angles[:, None].expand(n, repeats).reshape(-1)
            radius = radii[None, :].expand(n, repeats).reshape(-1)
            radial_index = torch.arange(repeats, device=device).repeat(n)
            motif_idx = torch.full((n * repeats,), base_motif, device=device, dtype=torch.long)
            if adjacency_alt:
                motif_idx = torch.where(radial_index % 2 == 1, (motif_idx + 1) % 3, motif_idx)

            cx = radius * torch.cos(theta)
            cy = radius * torch.sin(theta)
            dx = x[None] - cx[:, None, None]
            dy = y[None] - cy[:, None, None]
            ct = torch.cos(theta)[:, None, None]
            st = torch.sin(theta)[:, None, None]
            xr = ct * dx + st * dy
            yr = -st * dx + ct * dy
            if mirror_on:
                yr = -yr
            circle = torch.exp(-0.5 * (dx.square() + dy.square()) / scale.square())
            diamond = torch.exp(-0.5 * ((dx.abs() + dy.abs()) / scale).square())
            leaf = torch.exp(-0.5 * ((xr / (1.35 * scale)).square() + (yr / (0.58 * scale)).square()))
            tip = torch.sigmoid(18.0 * xr) * torch.exp(-0.5 * (yr / (0.58 * scale)).square())
            leaf = (0.75 * leaf + 0.25 * leaf * tip).clamp(0.0, 1.0)
            shape = torch.where(
                (motif_idx == 0)[:, None, None],
                circle,
                torch.where((motif_idx == 1)[:, None, None], diamond, leaf),
            )
            occ = shape.sum(dim=0, keepdim=True)
            oc = (shape * torch.cos(theta)[:, None, None]).sum(dim=0, keepdim=True)
            os = (shape * torch.sin(theta)[:, None, None]).sum(dim=0, keepdim=True)

            vx = cx[:, None, None]
            vy = cy[:, None, None]
            denom = (vx.square() + vy.square()).clamp_min(1e-6)
            tseg = ((x[None] * vx + y[None] * vy) / denom).clamp(0.0, 1.0)
            px = tseg * vx
            py = tseg * vy
            dist = torch.sqrt((x[None] - px).square() + (y[None] - py).square() + 1e-8)
            corridor = torch.exp(-0.5 * (dist / self.corridor_width).square())
            inc = (corridor * torch.sqrt(shape.clamp_min(1e-6))).sum(dim=0, keepdim=True)
            jxx = (shape * ct.square()).sum(dim=0, keepdim=True)
            jxy = (shape * ct * st).sum(dim=0, keepdim=True)
            jyy = (shape * st.square()).sum(dim=0, keepdim=True)
            all_occ.append(occ)
            all_inc.append(inc)
            all_oc.append(oc)
            all_os.append(os)
            all_xx.append(jxx)
            all_xy.append(jxy)
            all_yy.append(jyy)

        return self._finalize_fields(
            torch.stack(all_occ, dim=0),
            torch.stack(all_inc, dim=0),
            torch.stack(all_oc, dim=0),
            torch.stack(all_os, dim=0),
            torch.stack(all_xx, dim=0),
            torch.stack(all_xy, dim=0),
            torch.stack(all_yy, dim=0),
            p_anchor,
            x_full,
            y_full,
        )

    def forward(self, g: torch.Tensor, temperature: float = 1.0) -> CompiledFields:
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if g.ndim != 2 or g.shape[-1] != self.codec.dim:
            raise ValueError(f"Expected g with shape [B, {self.codec.dim}]")

        if not g.requires_grad:
            group_confident = all(
                bool((torch.softmax(g[..., sl], dim=-1).amax(dim=-1) > 0.98).all())
                for sl in self.codec.slices.values()
            )
            if group_confident:
                return self._forward_hard(g)

        probs = self.codec.probabilities(g, temperature=temperature)
        cont = self.codec.continuous(g)
        batch = g.shape[0]
        device, dtype = g.device, g.dtype
        x = self.grid_x.to(device=device, dtype=dtype).expand(batch, -1, -1, -1)
        y = self.grid_y.to(device=device, dtype=dtype).expand(batch, -1, -1, -1)

        occupancy = torch.zeros_like(x)
        incidence = torch.zeros_like(x)
        orbit_cos = torch.zeros_like(x)
        orbit_sin = torch.zeros_like(x)
        j_xx = torch.zeros_like(x)
        j_xy = torch.zeros_like(x)
        j_yy = torch.zeros_like(x)

        phase = cont["phase"][:, None, None, None]
        scale = cont["scale"][:, None, None, None]
        p_border = probs["border"][:, 1]
        p_adj = probs["adjacency"][:, 1]
        p_mirror = probs["mirror"][:, 1, None, None, None]
        motif_probs = probs["motif"]
        motif_shifted = torch.roll(motif_probs, shifts=1, dims=-1)

        symmetry_values = list(self.codec.groups["symmetry"])
        repeat_values = list(self.codec.groups["repeat"])

        for si, n in enumerate(symmetry_values):
            p_sym = probs["symmetry"][:, si]
            for ri, repeats in enumerate(repeat_values):
                p_rep = probs["repeat"][:, ri]
                pair_weight = (p_sym * p_rep)[:, None, None, None]
                if float(pair_weight.detach().abs().max()) < 1e-4:
                    continue

                # Anchored rules extend the outer motif layer toward the frame.
                max_radius = 0.68 * (1.0 - p_border) + 0.88 * p_border
                min_radius = torch.minimum(torch.full_like(max_radius, 0.22), max_radius)
                if repeats == 1:
                    radii = [0.5 * (min_radius + max_radius)]
                else:
                    radii = [
                        min_radius + (max_radius - min_radius) * k / (repeats - 1)
                        for k in range(repeats)
                    ]

                for j in range(int(n)):
                    theta = phase + (2.0 * torch.pi * j / float(n))
                    ct = torch.cos(theta)
                    st = torch.sin(theta)
                    for k, radius in enumerate(radii):
                        cx = radius[:, None, None, None] * ct
                        cy = radius[:, None, None, None] * st
                        dx = x - cx
                        dy = y - cy

                        odd = float(k % 2)
                        local_motif = (
                            (1.0 - odd * p_adj)[:, None] * motif_probs
                            + (odd * p_adj)[:, None] * motif_shifted
                        )
                        shape = self._motif_shape(dx, dy, theta, scale, local_motif, p_mirror)
                        weighted = pair_weight * shape
                        occupancy = occupancy + weighted
                        orbit_cos = orbit_cos + weighted * torch.cos(theta)
                        orbit_sin = orbit_sin + weighted * torch.sin(theta)

                        # Incidence corridor from the center to each motif instance.
                        dist = self._distance_to_segment(
                            x,
                            y,
                            torch.zeros_like(cx),
                            torch.zeros_like(cy),
                            cx,
                            cy,
                        )
                        corridor = torch.exp(-0.5 * (dist / self.corridor_width).square())
                        incidence = incidence + pair_weight * corridor * torch.sqrt(shape.clamp_min(1e-6)).clamp(0.0, 1.0)

                        # A compact orientation tensor analogous to Eq. (15).
                        j_xx = j_xx + weighted * ct.square()
                        j_xy = j_xy + weighted * ct * st
                        j_yy = j_yy + weighted * st.square()

        return self._finalize_fields(
            occupancy,
            incidence,
            orbit_cos,
            orbit_sin,
            j_xx,
            j_xy,
            j_yy,
            p_border,
            x,
            y,
        )
