#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.dataset import SyntheticCraftDataset
from cgmd.energy import GrammarEnergy
from cgmd.geometry import gauss_newton_prox, manifold_projected_vector, pack_state, unpack_state
from cgmd.grammar import GrammarCodec, GrammarSpec
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser
from cgmd.utils import save_json, set_seed
from cgmd.visualization import save_energy_curve, save_image_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a no-download CGMD geometry smoke test")
    parser.add_argument("--output", default="demo_outputs")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(2026)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=args.size)
    energy = GrammarEnergy(codec, compiler)
    spec = GrammarSpec(symmetry=6, repeat=4, motif="leaf", adjacency="alternating", border="anchored")
    g = codec.encode(spec).unsqueeze(0)
    target = SyntheticCraftDataset(codec, compiler, length=1, seed=91).render(spec, index=0).unsqueeze(0)
    z = torch.randn_like(target)

    before = z.clone()
    u, shapes = pack_state(z, g)

    def residual_fn(flat: torch.Tensor) -> torch.Tensor:
        z_u, g_u = unpack_state(flat, shapes)
        return energy.violation_vector(z_u, g_u).reshape(-1)

    history = [float(energy.energy(z, g).item())]
    diagnostics = []
    for _ in range(args.steps):
        corrected, diag = manifold_projected_vector(
            u,
            torch.zeros_like(u),
            residual_fn,
            weights=energy.weights,
            kappa=0.15,
            damping=1e-3,
        )
        u = gauss_newton_prox(
            u + corrected,
            residual_fn,
            weights=energy.weights,
            eta=0.05,
            iterations=1,
        )
        z, g = unpack_state(u, shapes)
        history.append(float(energy.energy(z, g).item()))
        diagnostics.append(
            {
                "tangent_norm": diag.tangent_norm,
                "normal_norm": diag.normal_norm,
                "correction_norm": diag.correction_norm,
                "jacobian_rank": diag.jacobian_rank,
            }
        )

    # Verify the network and parser can execute a complete forward pass.
    model = CGMDDenoiser(codec, compiler, channels=32)
    parser = ReversibleGrammarParser(codec)
    t = torch.tensor([0.5])
    v_z, logits, v_attrs = model(before, codec.encode(spec).unsqueeze(0), t)
    parser_logits, parser_attrs = parser(target)
    assert v_z.shape == before.shape
    assert v_attrs.shape == (1, 2)
    assert set(logits) == set(codec.groups)
    assert set(parser_logits) == set(codec.groups)
    assert parser_attrs.shape == (1, 2)
    assert history[-1] < history[0], "Grammar correction did not decrease energy"

    save_image_grid(
        [before, z, target],
        ["random initial state", "after manifold correction", "procedural target"],
        output / "projection_demo.png",
        columns=3,
    )
    save_energy_curve(history, output / "projection_energy.png", title="Projected grammar-energy descent")
    save_json(
        {
            "spec": vars(spec),
            "initial_energy": history[0],
            "final_energy": history[-1],
            "energy_history": history,
            "projection_diagnostics": diagnostics,
        },
        output / "smoke_test.json",
    )
    print(f"Smoke test passed: energy {history[0]:.6f} -> {history[-1]:.6f}")
    print(f"Artifacts written to {output}")


if __name__ == "__main__":
    main()
