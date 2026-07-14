#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.dataset import SyntheticCraftDataset
from cgmd.energy import GrammarEnergy
from cgmd.grammar import GrammarCodec
from cgmd.metrics import grammar_validity_rate, residual_summary, symmetry_error
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser
from cgmd.trainer import load_checkpoint, validate_parser
from cgmd.utils import load_yaml, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the public synthetic CGMD setup")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--output", default="runs/eval.json")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, int(cfg["image_size"]), int(cfg.get("num_scales", 3)))
    model = CGMDDenoiser(codec, compiler, int(cfg["model"]["channels"]), int(cfg["model"].get("time_dim", 64)))
    parser = ReversibleGrammarParser(codec)
    load_checkpoint(args.checkpoint, model, parser, map_location=device)
    parser.to(device)
    energy = GrammarEnergy(codec, compiler).to(device)
    data = SyntheticCraftDataset(codec, compiler, length=args.samples, seed=7777)
    loader = DataLoader(data, batch_size=32, shuffle=False)
    parser_metrics = validate_parser(parser, codec, loader, device)

    images = []
    grammars = []
    for batch in loader:
        images.append(batch["image"].to(device))
        grammars.append(batch["grammar"].to(device))
    image_tensor = torch.cat(images)
    grammar_tensor = torch.cat(grammars)
    metrics = {
        **parser_metrics,
        "gvr": grammar_validity_rate(energy, image_tensor, grammar_tensor),
        "symmetry_error": symmetry_error(energy, image_tensor, grammar_tensor),
        **{f"residual_{k}": v for k, v in residual_summary(energy, image_tensor, grammar_tensor).items()},
    }
    save_json(metrics, Path(args.output))
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
