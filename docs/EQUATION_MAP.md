# Equation-to-code map

| Paper component | Equation(s) | Public implementation |
|---|---:|---|
| Joint image/grammar state | (1)-(2) | `GrammarCodec`, `CGMDDenoiser`, `CGMDSampler` |
| Typed attributed grammar | (3)-(7) | `cgmd/grammar.py` |
| Weak grammar induction objective | (8)-(11) | Documented extension point; exact induction is not claimed |
| Differentiable compiler | (12)-(15) | `DifferentiableGrammarCompiler` |
| Coupled forward corruption | (16)-(18) | `cgmd/diffusion.py`, `GrammarCodec.corrupt_categories` |
| Relation-conditioned denoising | (19) | Compact field-conditioned denoiser in `cgmd/models.py` |
| Violation vector and energy | (20)-(22) | `GrammarEnergy.violation_vector`, `GrammarEnergy.energy` |
| Tangent projector and metric | (23)-(24) | `manifold_projected_vector` |
| Projected reverse vector | (25)-(26) | `CGMDSampler.sample` |
| Implicit proximal correction | (27) | `gauss_newton_prox` |
| First-order energy descent | (28)-(29) | Numerically checked by `scripts/smoke_test.py` and `tests/test_geometry.py` |
| Coupled rule update | (30) | Relaxed categorical update in `CGMDSampler` |
| Reversible parser / MDL cycle | (31)-(34) | `ReversibleGrammarParser`, cycle loss, CPD proxy |
| Unified objective | (35)-(38) | `cgmd/trainer.py` |
| Causal rule intervention | (39) | `scripts/edit_rules.py` |

## Geometry implementation detail

The latent dimension is much larger than the number of grammar residuals. The code therefore never builds a dense latent-space projector. For residual Jacobian `J` and vector `v`, it evaluates

`v_T = v - J^T (J J^T + lambda I)^(-1) J v`

and uses the Woodbury identity for the metric inverse

`(I + J^T W J)^(-1)`.

All solves are performed in the five-dimensional residual space. This is mathematically equivalent to the stated local projector up to damping and is practical on CPU.
