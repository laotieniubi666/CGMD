#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cgmd.compiler import DifferentiableGrammarCompiler
from cgmd.energy import GrammarEnergy
from cgmd.grammar import GrammarCodec, GrammarSpec
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser
from cgmd.sampler import CGMDSampler
from cgmd.trainer import load_checkpoint
from cgmd.utils import load_yaml, save_json, save_tensor_image
from cgmd.visualization import save_energy_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a pattern from an explicit craft grammar")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--output", default="runs/sample")
    parser.add_argument("--symmetry", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--motif", choices=["circle", "diamond", "leaf"], default="diamond")
    parser.add_argument("--adjacency", choices=["same", "alternating"], default="alternating")
    parser.add_argument("--border", choices=["free", "anchored"], default="anchored")
    parser.add_argument("--mirror", choices=["off", "on"], default="off")
    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--unlock-rules", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(codec, int(config["image_size"]), int(config.get("num_scales", 3)))
    model = CGMDDenoiser(
        codec,
        compiler,
        channels=int(config["model"]["channels"]),
        time_dim=int(config["model"].get("time_dim", 64)),
    )
    parser_model = ReversibleGrammarParser(codec)
    load_checkpoint(args.checkpoint, model, parser_model, map_location=device)
    energy = GrammarEnergy(codec, compiler).to(device)
    sampler = CGMDSampler(model, codec, energy, parser_model)
    spec = GrammarSpec(
        symmetry=args.symmetry,
        repeat=args.repeat,
        motif=args.motif,
        adjacency=args.adjacency,
        border=args.border,
        mirror=args.mirror,
        phase=args.phase,
        scale=args.scale,
    )
    sampling = config.get("sampling", {})
    result = sampler.sample(
        spec,
        steps=int(sampling.get("steps", 20)),
        seed=args.seed,
        grammar_guidance=float(sampling.get("grammar_guidance", 0.6)),
        projection_every=int(sampling.get("projection_every", 1)),
        proximal_iterations=int(sampling.get("proximal_iterations", 1)),
        proximal_eta=float(sampling.get("proximal_eta", 0.10)),
        lock_rules=not args.unlock_rules,
        device=device,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_tensor_image(result.image, output / "sample.png")
    save_energy_curve(result.energy_history, output / "energy.png")
    save_json(
        {
            "requested": vars(result.requested) if result.requested else None,
            "recovered": vars(result.recovered) if result.recovered else None,
            "energy_history": result.energy_history,
            "projection_history": result.projection_history,
        },
        output / "sample.json",
    )
    print(f"Saved sample to {output / 'sample.png'}")


if __name__ == "__main__":
    main()
