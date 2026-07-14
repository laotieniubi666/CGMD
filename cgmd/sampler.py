from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .diffusion import ddim_step
from .energy import GrammarEnergy
from .geometry import gauss_newton_prox, manifold_projected_vector, pack_state, unpack_state
from .grammar import GrammarCodec, GrammarSpec
from .models import CGMDDenoiser, ReversibleGrammarParser


@dataclass
class SamplingResult:
    image: torch.Tensor
    grammar: torch.Tensor
    requested: Optional[GrammarSpec]
    recovered: Optional[GrammarSpec]
    energy_history: List[float]
    projection_history: List[Dict[str, float]]


class CGMDSampler:
    """Coupled continuous-discrete reverse sampler with manifold correction."""

    def __init__(
        self,
        model: CGMDDenoiser,
        codec: GrammarCodec,
        energy: GrammarEnergy,
        parser: ReversibleGrammarParser | None = None,
    ) -> None:
        self.model = model
        self.codec = codec
        self.energy = energy
        self.parser = parser

    def _random_grammar(self, device: torch.device, generator: torch.Generator) -> torch.Tensor:
        g = torch.zeros(1, self.codec.dim, device=device)
        for name, values in self.codec.groups.items():
            idx = torch.randint(len(values), (1,), device=device, generator=generator)
            sl = self.codec.slices[name]
            group = torch.full((1, len(values)), -self.codec.hard_logit, device=device)
            group.scatter_(1, idx[:, None], self.codec.hard_logit)
            g[:, sl] = group
        g[:, self.codec.continuous_slice] = torch.rand(
            1,
            len(self.codec.continuous_names),
            device=device,
            generator=generator,
        )
        g[:, self.codec.continuous_slice.start] = 2.0 * g[:, self.codec.continuous_slice.start] - 1.0
        return g

    @torch.no_grad()
    def _recover(self, image: torch.Tensor) -> GrammarSpec | None:
        if self.parser is None:
            return None
        self.parser.eval()
        logits, attrs = self.parser(image)
        g = torch.cat([self.codec.pack_group_logits(logits), attrs], dim=-1)
        decoded = self.codec.decode(g)
        return decoded[0] if isinstance(decoded, list) else decoded

    def sample(
        self,
        spec: GrammarSpec | None = None,
        *,
        steps: int = 30,
        seed: int = 0,
        grammar_guidance: float = 0.6,
        normal_retention_power: float = 2.0,
        projection_every: int = 1,
        proximal_iterations: int = 1,
        proximal_eta: float = 0.10,
        lock_rules: bool = True,
        device: str | torch.device = "cpu",
    ) -> SamplingResult:
        if steps < 2:
            raise ValueError("steps must be at least 2")
        device = torch.device(device)
        self.model.to(device).eval()
        if self.parser is not None:
            self.parser.to(device).eval()
        generator = torch.Generator(device=device).manual_seed(int(seed))
        image_size = self.energy.compiler.image_size
        z = torch.randn(1, 1, image_size, image_size, device=device, generator=generator)

        target = self.codec.encode(spec, device=device).unsqueeze(0) if spec is not None else None
        if target is not None and lock_rules:
            g = target.clone()
        else:
            g = self._random_grammar(device, generator)
            if target is not None:
                # Re-corrupt a requested derivation to the edit/generation start time.
                g[:, self.codec.continuous_slice] = torch.randn(
                    1,
                    len(self.codec.continuous_names),
                    device=device,
                    generator=generator,
                )

        energy_history: List[float] = []
        projection_history: List[Dict[str, float]] = []
        times = torch.linspace(1.0, 0.0, steps + 1, device=device)

        for step_index in range(steps):
            t_scalar = times[step_index]
            t_next_scalar = times[step_index + 1]
            t = t_scalar[None]
            t_next = t_next_scalar[None]
            dt = float((t_scalar - t_next_scalar).item())

            with torch.no_grad():
                v_z, logits, v_attrs = self.model(z, g, t)
                z_base = ddim_step(z, v_z, t, t_next)
                attrs = g[:, self.codec.continuous_slice]
                attrs_base = ddim_step(attrs, v_attrs, t, t_next)
                predicted_logits = self.codec.pack_group_logits(logits)

                if target is not None and lock_rules:
                    g_base = target.clone()
                else:
                    progress = 1.0 - float(t_next_scalar.item())
                    blend = 0.20 + 0.65 * progress
                    current_logits = g[:, : self.codec.discrete_dim]
                    next_logits = (1.0 - blend) * current_logits + blend * predicted_logits
                    if target is not None:
                        # Late-time causal intervention pressure, analogous to Eq. (39).
                        target_logits = target[:, : self.codec.discrete_dim]
                        edit_blend = 0.15 + 0.75 * progress
                        next_logits = (1.0 - edit_blend) * next_logits + edit_blend * target_logits
                    g_base = torch.cat([next_logits, attrs_base], dim=-1)

            base_z_delta = z_base - z
            base_g_delta = g_base - g
            u, shapes = pack_state(z, g)
            base_delta, _ = pack_state(base_z_delta, base_g_delta)

            def residual_fn(flat: torch.Tensor) -> torch.Tensor:
                z_u, g_u = unpack_state(flat, shapes)
                return self.energy.violation_vector(z_u, g_u).reshape(-1)

            if projection_every > 0 and step_index % projection_every == 0:
                zeta = float(t_scalar.item()) ** float(normal_retention_power)
                corrected_delta, diag = manifold_projected_vector(
                    u,
                    base_delta,
                    residual_fn,
                    weights=self.energy.weights,
                    damping=1e-3,
                    kappa=float(grammar_guidance) * max(dt, 1e-3),
                    zeta=zeta,
                )
                u_tilde = u + corrected_delta
                u_next = gauss_newton_prox(
                    u_tilde,
                    residual_fn,
                    weights=self.energy.weights,
                    eta=proximal_eta,
                    iterations=proximal_iterations,
                )
                projection_history.append(
                    {
                        "step": float(step_index),
                        "tangent_norm": diag.tangent_norm,
                        "normal_norm": diag.normal_norm,
                        "correction_norm": diag.correction_norm,
                        "jacobian_rank": float(diag.jacobian_rank),
                    }
                )
            else:
                u_next = u + base_delta

            z, g = unpack_state(u_next, shapes)
            z = z.clamp(-4.0, 4.0)
            g[:, : self.codec.discrete_dim] = g[:, : self.codec.discrete_dim].clamp(-10.0, 10.0)
            g[:, self.codec.continuous_slice.start] = g[:, self.codec.continuous_slice.start].clamp(-1.0, 1.0)
            g[:, self.codec.continuous_slice.start + 1] = g[:, self.codec.continuous_slice.start + 1].clamp(0.0, 1.0)
            if target is not None and lock_rules:
                g = target.clone()

            with torch.no_grad():
                energy_history.append(float(self.energy.energy(z, g).item()))

        image = z.clamp(-1.0, 1.0).detach()
        recovered = self._recover(image)
        return SamplingResult(
            image=image,
            grammar=g.detach(),
            requested=spec,
            recovered=recovered,
            energy_history=energy_history,
            projection_history=projection_history,
        )
