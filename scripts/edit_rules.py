#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.energy import GrammarEnergy
from cgmd.grammar import GrammarCodec, GrammarSpec
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser
from cgmd.sampler import CGMDSampler
from cgmd.trainer import load_checkpoint
from cgmd.utils import load_yaml, save_json
from cgmd.visualization import save_image_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demonstrate a causal grammar intervention")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--output", default="runs/edit")
    parser.add_argument("--field", choices=["symmetry", "repeat", "motif", "adjacency", "border", "mirror"], default="repeat")
    parser.add_argument("--value", default="5")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def coerce_value(field: str, value: str):
    if field in {"symmetry", "repeat"}:
        return int(value)
    return value


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, int(cfg["image_size"]), int(cfg.get("num_scales", 3)))
    model = CGMDDenoiser(codec, compiler, int(cfg["model"]["channels"]), int(cfg["model"].get("time_dim", 64)))
    parser_model = ReversibleGrammarParser(codec)
    load_checkpoint(args.checkpoint, model, parser_model, map_location=device)
    sampler = CGMDSampler(model, codec, GrammarEnergy(codec, compiler).to(device), parser_model)

    original = GrammarSpec(symmetry=4, repeat=3, motif="diamond", adjacency="alternating", border="anchored")
    edited = replace(original, **{args.field: coerce_value(args.field, args.value)})
    sampling = cfg.get("sampling", {})
    common = dict(
        steps=int(sampling.get("steps", 20)),
        seed=args.seed,
        grammar_guidance=float(sampling.get("grammar_guidance", 0.6)),
        projection_every=int(sampling.get("projection_every", 1)),
        proximal_iterations=int(sampling.get("proximal_iterations", 1)),
        proximal_eta=float(sampling.get("proximal_eta", 0.10)),
        lock_rules=True,
        device=device,
    )
    result_a = sampler.sample(original, **common)
    result_b = sampler.sample(edited, **common)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_image_grid(
        [result_a.image, result_b.image],
        [f"original: {args.field}={getattr(original, args.field)}", f"edited: {args.field}={getattr(edited, args.field)}"],
        output / "edit_pair.png",
        columns=2,
    )
    save_json(
        {
            "original": vars(original),
            "edited": vars(edited),
            "recovered_original": vars(result_a.recovered) if result_a.recovered else None,
            "recovered_edited": vars(result_b.recovered) if result_b.recovered else None,
        },
        output / "edit_pair.json",
    )
    print(f"Saved rule-edit comparison to {output / 'edit_pair.png'}")


if __name__ == "__main__":
    main()
