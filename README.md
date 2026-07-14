# CGMD

CGMD is a PyTorch toolkit for controllable image generation with craft-grammar constraints.

## Installation

```bash
python -m pip install -e .
```

## Quick start

```bash
python scripts/smoke_test.py
python scripts/train_synthetic.py --config configs/tiny.yaml --output runs/tiny
```

The package includes grammar-state encoding, differentiable structural fields, manifold-energy optimization, a compact denoiser, a parser, sampling, rule edits, evaluation, and tests.

## License

Released under the [Apache-2.0 License](LICENSE).
