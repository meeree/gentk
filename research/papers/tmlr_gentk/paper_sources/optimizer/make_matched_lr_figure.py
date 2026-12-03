#!/usr/bin/env python3
"""Combine completed Memory-Pro runs using optimizer-appropriate drop-in LRs."""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1]
sys.path.insert(0, str(EXAMPLES))
from common import set_mpl_defaults  # noqa: E402


SELECTION = {"sgd": 1e-2, "shampoo": 1e-2, "adam": 1e-3, "muon": 1e-3}


def read_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main():
    histories = {
        1e-2: read_rows(HERE / "memory_pro_optimizer_outputs" / "memory_pro_optimizer_history.csv"),
        1e-3: read_rows(HERE / "memory_pro_optimizer_lr1e-3_outputs" / "memory_pro_optimizer_history.csv"),
    }
    rows = []
    for optimizer, lr in SELECTION.items():
        rows.extend({**row, "learning_rate": lr} for row in histories[lr]
                    if row["optimizer"] == optimizer)

    output_dir = HERE / "memory_pro_optimizer_matched_lr_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "memory_pro_optimizer_matched_lr_history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "settings.json").write_text(json.dumps({
        "selection": SELECTION,
        "steps": 10000,
        "seed": 0,
        "note": "SGD/Shampoo use the original working LR; Adam/Muon use the smaller tested LR.",
    }, indent=2))

    set_mpl_defaults(14)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), constrained_layout=True)
    labels = {"sgd": "SGD", "shampoo": "Shampoo", "adam": "Adam", "muon": "Muon"}
    for optimizer, label in labels.items():
        selected = [row for row in rows if row["optimizer"] == optimizer]
        steps = [int(row["step"]) for row in selected]
        curve_label = f"{label} ($10^{{{int(round(__import__('math').log10(SELECTION[optimizer])))}}}$)"
        axes[0].plot(steps, [float(row["loss"]) for row in selected], linewidth=2, label=curve_label)
        axes[1].plot(steps, [float(row["target_mode_3"]) for row in selected], linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_title("Training loss", fontweight="normal")
    axes[0].set_ylabel("Loss (MSE)")
    axes[1].set_title("Target mode 3", fontweight="normal")
    axes[1].set_ylabel("Target-mode alignment")
    for axis in axes:
        axis.set_xlabel("Training step")
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=10)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"memory_pro_optimizer_matched_lr.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
