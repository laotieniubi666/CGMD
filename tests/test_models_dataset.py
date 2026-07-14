import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.dataset import SyntheticCraftDataset
from cgmd.grammar import GrammarCodec, GrammarSpec
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser


def test_dataset_is_deterministic() -> None:
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=16)
    dataset = SyntheticCraftDataset(codec, compiler, length=4, seed=12)
    a = dataset[2]
    b = dataset[2]
    assert torch.equal(a["image"], b["image"])
    assert torch.equal(a["grammar"], b["grammar"])


def test_model_and_parser_shapes() -> None:
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, image_size=16)
    model = CGMDDenoiser(codec, compiler, channels=32)
    parser = ReversibleGrammarParser(codec)
    z = torch.randn(2, 1, 16, 16)
    g = codec.batch_encode([GrammarSpec(), GrammarSpec(symmetry=6)])
    t = torch.tensor([0.3, 0.8])
    v_z, logits, attrs = model(z, g, t)
    assert v_z.shape == z.shape
    assert attrs.shape == (2, 2)
    assert all(logits[name].shape[0] == 2 for name in codec.groups)
    p_logits, p_attrs = parser(z)
    assert p_attrs.shape == (2, 2)
    assert set(p_logits) == set(codec.groups)
