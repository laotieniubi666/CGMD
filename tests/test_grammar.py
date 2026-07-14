import math

import torch

from cgmd.grammar import GrammarCodec, GrammarSpec


def test_round_trip() -> None:
    codec = GrammarCodec()
    spec = GrammarSpec(
        symmetry=6,
        repeat=5,
        motif="leaf",
        adjacency="alternating",
        border="anchored",
        mirror="on",
        phase=0.75,
        scale=0.10,
    )
    decoded = codec.decode(codec.encode(spec))
    assert decoded.symmetry == spec.symmetry
    assert decoded.repeat == spec.repeat
    assert decoded.motif == spec.motif
    assert decoded.adjacency == spec.adjacency
    assert decoded.border == spec.border
    assert decoded.mirror == spec.mirror
    assert math.isclose(decoded.phase, spec.phase, abs_tol=1e-5)
    assert math.isclose(decoded.scale, spec.scale, abs_tol=1e-5)


def test_categorical_corruption_shapes() -> None:
    codec = GrammarCodec()
    g = codec.batch_encode([GrammarSpec(), GrammarSpec(symmetry=8)])
    corrupted = codec.corrupt_categories(g, torch.tensor([0.0, 1.0]))
    assert corrupted.shape == g.shape
    assert torch.equal(codec.indices(corrupted)["symmetry"][0], codec.indices(g)["symmetry"][0])
