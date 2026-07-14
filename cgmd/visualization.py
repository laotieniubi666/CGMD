from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import torch

from .utils import tensor_to_pil


def save_image_grid(
    images: Sequence[torch.Tensor],
    titles: Sequence[str],
    path: str | Path,
    columns: int = 4,
) -> None:
    if len(images) != len(titles):
        raise ValueError("images and titles must have equal length")
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.0 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(tensor_to_pil(image), cmap="gray", vmin=0, vmax=255)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_energy_curve(values: Iterable[float], path: str | Path, title: str = "Grammar energy") -> None:
    values = list(values)
    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    ax.plot(range(len(values)), values, marker="o", markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("energy")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
