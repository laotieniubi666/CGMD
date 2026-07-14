# Verification record

The release archive was checked in the provided CPU environment on 2026-07-14.

## Automated tests

```text
7 passed
```

Covered modules:

- grammar encoding and corruption;
- compiler output and gradients;
- energy diagnostics;
- projected energy descent;
- synthetic dataset determinism;
- denoiser and parser shapes.

## Geometry smoke test

Configuration:

```text
image size: 16 x 16
projection steps: 2
requested grammar: C6, repeat=4, leaf, alternating, anchored
```

Observed energy:

```text
0.270275 -> 0.265867
```

The exact floating-point values can vary slightly across PyTorch versions and hardware, but the final energy should be lower than the initial energy.
