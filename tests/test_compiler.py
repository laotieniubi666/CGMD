import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.energy import GrammarEnergy
from cgmd.grammar import GrammarCodec, GrammarSpec


def test_compiler_shapes_and_gradients() -> None:
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=16, num_scales=3)
    g = codec.encode(GrammarSpec(symmetry=4, repeat=3)).unsqueeze(0).requires_grad_(True)
    fields = compiler(g)
    assert fields.occupancy.shape == (1, 1, 16, 16)
    assert fields.orbit.shape == (1, 2, 16, 16)
    assert fields.junction.shape == (1, 3, 16, 16)
    assert len(fields.scales) == 3
    loss = fields.occupancy.mean() + fields.incidence.mean() + fields.boundary.mean()
    grad = torch.autograd.grad(loss, g)[0]
    assert torch.isfinite(grad).all()


def test_energy_is_finite() -> None:
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=16)
    energy = GrammarEnergy(codec, compiler)
    z = torch.randn(1, 1, 16, 16)
    g = codec.encode(GrammarSpec()).unsqueeze(0)
    h = energy.violation_vector(z, g)
    assert h.shape == (1, 5)
    assert torch.isfinite(h).all()
    assert torch.isfinite(energy.energy(z, g))
