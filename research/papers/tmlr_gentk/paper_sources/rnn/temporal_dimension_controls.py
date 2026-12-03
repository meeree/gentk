#!/usr/bin/env python3
"""TMLR revision controls for the RNN temporal-rank plateau.

Varies sequence length, evaluation batch size, and input rank independently,
using the exact student-teacher model and kpflow reduced-NTK estimators used by
rnn_width_rank_sweep.py. Writes only to --output-dir.
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

from rnn_width_rank_sweep import (  # noqa: E402
    Config, GetHidden, TeacherStudentTask, VanillaRNN, set_mpl_defaults, set_seed,
)
from kpflow.grad_op import HiddenNTKOperator  # noqa: E402


def measure(cfg, batch_size, nsamp):
    set_seed(cfg.seed)
    task = TeacherStudentTask(cfg)
    model = VanillaRNN(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, g=1.0).to(cfg.device)
    task.initialize_student(model)
    model.eval()
    x, _, _ = task.sample_batch(batch_size)
    _, hidden = model(x)

    ntk = HiddenNTKOperator(GetHidden(model), x, hidden, dev=x.device)
    temporal = float(ntk.partial_avg(-1).effrank(nsamp=nsamp))
    spatial = float(ntk.partial_avg((0, 1)).effrank(nsamp=nsamp))

    h_flat = hidden.reshape(-1, hidden.shape[-1])
    x_flat = x.reshape(-1, x.shape[-1])
    activity = torch.cat((h_flat, x_flat), dim=-1)
    gram = activity.T @ activity
    v_effrank = float((torch.trace(gram) ** 2 / torch.trace(gram @ gram.T)).item())

    weight = model.W_h.weight.detach()
    resolvent = torch.linalg.inv(torch.eye(weight.shape[0], device=weight.device) - weight)
    r_gram = resolvent @ resolvent.T
    r_effrank = float((torch.trace(r_gram) ** 2 / torch.trace(r_gram @ r_gram.T)).item())
    return temporal, spatial, v_effrank, r_effrank


def plot(rows, output_dir):
    set_mpl_defaults(14)
    panels = [
        ("sequence_length", "Sequence length", [20, 40, 80]),
        ("batch_size", "Evaluation batch size", [8, 16, 32, 64]),
        ("input_rank", "Input rank", [1, 2, 4, 8, 16]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    for ax, (case, xlabel, order) in zip(axes, panels):
        subset = [row for row in rows if row["control"] == case]
        for key, label, marker in (
            ("temporal_effrank", "Temporal NTK", "o"),
            ("activity_effrank", "Joint activity", "s"),
            ("resolvent_effrank", "Resolvent", "^"),
        ):
            means, stds = [], []
            for value in order:
                vals = np.asarray([row[key] for row in subset if row["value"] == value])
                means.append(vals.mean())
                stds.append(vals.std(ddof=1))
            means, stds = np.asarray(means), np.asarray(stds)
            ax.plot(order, means, marker=marker, linewidth=2, markersize=5, label=label)
            ax.fill_between(order, means - stds, means + stds, alpha=0.13, linewidth=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Effective rank")
        ax.set_xticks(order)
        ax.set_title(xlabel, fontweight="normal")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=10)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"rnn_temporal_dimension_controls.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--nsamp", type=int, default=21)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "rnn_temporal_dimension_control_outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline = Config(hidden_dim=args.width, seq_len=40, input_rank=4, device=args.device)
    controls = {
        "sequence_length": [20, 40, 80],
        "batch_size": [8, 16, 32, 64],
        "input_rank": [1, 2, 4, 8, 16],
    }
    rows = []
    for control, values in controls.items():
        for value in values:
            for seed in args.seeds:
                cfg = replace(baseline, seed=seed)
                batch_size = 32
                if control == "sequence_length":
                    cfg = replace(cfg, seq_len=value)
                elif control == "batch_size":
                    batch_size = value
                else:
                    cfg = replace(cfg, input_rank=value)
                print(f"{control}={value} seed={seed}", flush=True)
                temporal, spatial, activity, resolvent = measure(cfg, batch_size, args.nsamp)
                row = {"control": control, "value": value, "seed": seed,
                       "width": args.width, "sequence_length": cfg.seq_len,
                       "batch_size": batch_size, "input_rank": cfg.input_rank,
                       "temporal_effrank": temporal, "spatial_effrank": spatial,
                       "activity_effrank": activity, "resolvent_effrank": resolvent}
                rows.append(row)
                print(row, flush=True)

    with (args.output_dir / "rnn_temporal_dimension_controls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    settings = {"source": "examples/rnn_student_teacher/main.py", "width": args.width,
                "seeds": args.seeds, "hutchinson_samples": args.nsamp,
                "baseline": {"sequence_length": 40, "batch_size": 32, "input_rank": 4},
                "controls": controls, "g": 1.0, "teacher_g": 1.2, "device": args.device}
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    plot(rows, args.output_dir)


if __name__ == "__main__":
    main()
