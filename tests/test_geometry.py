import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.energy import GrammarEnergy
from cgmd.geometry import gauss_newton_prox, manifold_projected_vector, pack_state, unpack_state
from cgmd.grammar import GrammarCodec, GrammarSpec


def test_normal_correction_decreases_energy() -> None:
    torch.manual_seed(4)
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=16)
    energy = GrammarEnergy(codec, compiler)
    z = torch.randn(1, 1, 16, 16)
    g = codec.encode(GrammarSpec(symmetry=4, repeat=3)).unsqueeze(0)
    u, shapes = pack_state(z, g)

    def residual_fn(flat: torch.Tensor) -> torch.Tensor:
        z_u, g_u = unpack_state(flat, shapes)
        return energy.violation_vector(z_u, g_u).reshape(-1)

    before = float(energy.energy(z, g).item())
    correction, _ = manifold_projected_vector(
        u,
        torch.zeros_like(u),
        residual_fn,
        weights=energy.weights,
        kappa=0.12,
    )
    u_next = gauss_newton_prox(
        u + correction,
        residual_fn,
        weights=energy.weights,
        eta=0.05,
        iterations=1,
    )
    z_next, g_next = unpack_state(u_next, shapes)
    after = float(energy.energy(z_next, g_next).item())
    assert after < before
