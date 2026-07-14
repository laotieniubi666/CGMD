"""CGMD public algorithmic reference implementation."""

from .grammar import GrammarCodec, GrammarSpec
from .compiler import DifferentiableGrammarCompiler
from .energy import GrammarEnergy
from .geometry import manifold_projected_vector, gauss_newton_prox

__all__ = [
    "GrammarCodec",
    "GrammarSpec",
    "DifferentiableGrammarCompiler",
    "GrammarEnergy",
    "manifold_projected_vector",
    "gauss_newton_prox",
]

__version__ = "0.1.0"
