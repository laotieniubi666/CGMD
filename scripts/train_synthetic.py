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
from cgmd.models import CGMDDenoiser, ReversibleGrammarParser
from cgmd.trainer import LossWeights, save_checkpoint, train_epoch, validate_parser
from cgmd.utils import load_yaml, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the compact CGMD model")
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--output", default="runs/tiny")
    parser.add_argument("--device", default=None, help="Override config device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    seed = int(config.get("seed", 2026))
    set_seed(seed)
    requested_device = args.device or config.get("device", "cpu")
    if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        requested_device = "cpu"
    device = torch.device(requested_device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    codec = GrammarCodec()
    compiler = DifferentiableGrammarCompiler(
        codec,
        image_size=int(config["image_size"]),
        num_scales=int(config.get("num_scales", 3)),
    )
    energy = GrammarEnergy(codec, compiler).to(device)
    model = CGMDDenoiser(
        codec,
        compiler,
        channels=int(config["model"]["channels"]),
        time_dim=int(config["model"].get("time_dim", 64)),
    ).to(device)
    parser = ReversibleGrammarParser(codec).to(device)

    train_cfg = config["training"]
    train_data = SyntheticCraftDataset(
        codec,
        compiler,
        length=int(train_cfg["train_samples"]),
        seed=seed,
        texture_strength=float(train_cfg.get("texture_strength", 0.08)),
    )
    val_data = SyntheticCraftDataset(
        codec,
        compiler,
        length=int(train_cfg["val_samples"]),
        seed=seed + 100000,
        texture_strength=float(train_cfg.get("texture_strength", 0.08)),
    )
    loader_args = {
        "batch_size": int(train_cfg["batch_size"]),
        "num_workers": int(train_cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(parser.parameters()),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    weights = LossWeights(**train_cfg.get("loss_weights", {}))
    history = []
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        losses = train_epoch(
            model,
            parser,
            energy,
            codec,
            train_loader,
            optimizer,
            device,
            weights,
            grad_clip=float(train_cfg.get("grad_clip", 1.0)),
        )
        metrics = validate_parser(parser, codec, val_loader, device)
        record = {"epoch": epoch, **losses, **metrics}
        history.append(record)
        print(
            f"epoch={epoch:03d} loss={losses['loss']:.4f} "
            f"energy={losses['energy']:.4f} parser_sym={metrics['parser_symmetry_acc']:.3f}"
        )
        save_checkpoint(output / "checkpoint_last.pt", model, parser, optimizer, epoch, config)
        save_json({"history": history}, output / "history.json")

    print(f"Saved checkpoint and logs to {output}")


if __name__ == "__main__":
    main()
