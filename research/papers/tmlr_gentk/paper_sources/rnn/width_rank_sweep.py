#!/usr/bin/env python3
"""TMLR revision: finite-width sweep of the student-teacher RNN NTK ranks.

This is intentionally standalone and imports the exact task/model machinery from
examples/rnn_student_teacher/main.py.  It only writes inside --output-dir.
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


HERE = Path(__file__).resolve()
EXAMPLES = HERE.parents[2]
ROOT = EXAMPLES.parent
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(ROOT / "src"))

from common import set_mpl_defaults  # noqa: E402
from kpflow.grad_op import HiddenNTKOperator  # noqa: E402


@dataclass
class Config:
    seq_len: int = 40
    input_dim: int = 16
    input_rank: int = 4
    output_dim: int = 1
    input_scale: float = 1.0
    target_noise_std: float = 0.0
    hidden_dim: int = 64
    g: float = 1.0
    teacher_g: float = 1.2
    train_recurrent_only: bool = True
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class VanillaRNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, g=1.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_in = torch.nn.Linear(input_dim, hidden_dim, bias=True)
        self.W_h = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = torch.nn.Linear(hidden_dim, output_dim, bias=True)
        torch.nn.init.xavier_normal_(self.W_in.weight, gain=1.0)
        torch.nn.init.zeros_(self.W_in.bias)
        torch.nn.init.orthogonal_(self.W_h.weight, gain=1.0)
        with torch.no_grad():
            self.W_h.weight.mul_(g)
        torch.nn.init.xavier_normal_(self.W_out.weight, gain=1.0)
        torch.nn.init.zeros_(self.W_out.bias)

    def forward(self, x, h0=None):
        batch, time, _ = x.shape
        h = torch.zeros(batch, self.hidden_dim, device=x.device, dtype=x.dtype) if h0 is None else h0
        outputs, states = [], []
        for t in range(time):
            h = torch.tanh(self.W_in(x[:, t]) + self.W_h(h))
            outputs.append(self.W_out(h))
            states.append(h)
        return torch.stack(outputs, dim=1), torch.stack(states, dim=1)


class TeacherStudentTask:
    def __init__(self, cfg):
        self.cfg, self.device = cfg, cfg.device
        reference = VanillaRNN(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, g=1.0).to(cfg.device)
        with torch.no_grad():
            self.base_W_h = reference.W_h.weight.detach().clone()
            self.shared_W_in_weight = reference.W_in.weight.detach().clone()
            self.shared_W_in_bias = reference.W_in.bias.detach().clone()
            self.shared_W_out_weight = reference.W_out.weight.detach().clone()
            self.shared_W_out_bias = reference.W_out.bias.detach().clone()
        self.teacher = VanillaRNN(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, g=1.0).to(cfg.device)
        with torch.no_grad():
            self.teacher.W_in.weight.copy_(self.shared_W_in_weight)
            self.teacher.W_in.bias.copy_(self.shared_W_in_bias)
            self.teacher.W_out.weight.copy_(self.shared_W_out_weight)
            self.teacher.W_out.bias.copy_(self.shared_W_out_bias)
            self.teacher.W_h.weight.copy_(cfg.teacher_g * self.base_W_h)
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.teacher.eval()
        rank = min(cfg.input_rank, cfg.input_dim)
        self.input_basis, _ = torch.linalg.qr(torch.randn(cfg.input_dim, rank, device=cfg.device))
        self.effective_input_rank = rank

    def initialize_student(self, model):
        with torch.no_grad():
            model.W_in.weight.copy_(self.shared_W_in_weight)
            model.W_in.bias.copy_(self.shared_W_in_bias)
            model.W_out.weight.copy_(self.shared_W_out_weight)
            model.W_out.bias.copy_(self.shared_W_out_bias)
            model.W_h.weight.copy_(self.cfg.g * self.base_W_h)
        if self.cfg.train_recurrent_only:
            for parameter in (model.W_in.weight, model.W_in.bias, model.W_out.weight, model.W_out.bias):
                parameter.requires_grad_(False)
            model.W_h.weight.requires_grad_(True)

    @torch.no_grad()
    def sample_batch(self, batch_size):
        z = torch.randn(batch_size, self.cfg.seq_len, self.effective_input_rank, device=self.cfg.device)
        z = z / math.sqrt(max(self.effective_input_rank, 1))
        x = self.cfg.input_scale * torch.einsum("btr,dr->btd", z, self.input_basis)
        y, hidden = self.teacher(x)
        return x, y, hidden


class GetHidden(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[1]


def measure_width(cfg, eval_batch_size, nsamp, reduced_only=False):
    set_seed(cfg.seed)
    task = TeacherStudentTask(cfg)
    model = VanillaRNN(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, g=1.0).to(cfg.device)
    task.initialize_student(model)
    model.eval()
    x, _, _ = task.sample_batch(eval_batch_size)
    _, hidden = model(x)
    ntk = HiddenNTKOperator(GetHidden(model), x, hidden, dev=x.device)
    temporal = ntk.partial_avg(-1).effrank(nsamp=nsamp)
    spatial = ntk.partial_avg((0, 1)).effrank(nsamp=nsamp)
    full_ratio = float("nan") if reduced_only else ntk.effrank(nsamp=nsamp, ratio=True)
    return {
        "full_ntk_effrank_ratio": float(full_ratio),
        "temporal_effrank": float(temporal),
        "spatial_effrank": float(spatial),
    }


@torch.no_grad()
def sequential_effrank(op, nsamp):
    """Exact kpflow effrank estimator with probe matvecs evaluated one at a time."""
    gram = op.gram().flatten()
    dimension = gram.shape_in[0]
    probes, _ = torch.linalg.qr(torch.randn(dimension, nsamp, device=op.dev))
    probes.mul_((dimension / nsamp) ** 0.5)
    cross = norm_a = norm_identity = torch.zeros((), device=op.dev)
    for index in range(nsamp):
        probe = probes[:, index]
        applied = gram(probe)
        cross = cross + torch.sum(applied * probe)
        norm_a = norm_a + torch.sum(applied * applied)
        norm_identity = norm_identity + torch.sum(probe * probe)
        del applied
    cosine_squared = cross.square() / (norm_a * norm_identity)
    return float((dimension * cosine_squared).item())


def measure_width_sequential(cfg, eval_batch_size, nsamp):
    set_seed(cfg.seed)
    task = TeacherStudentTask(cfg)
    model = VanillaRNN(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, g=1.0).to(cfg.device)
    task.initialize_student(model)
    model.eval()
    x, _, _ = task.sample_batch(eval_batch_size)
    _, hidden = model(x)
    ntk = HiddenNTKOperator(GetHidden(model), x, hidden, dev=x.device)
    temporal = sequential_effrank(ntk.partial_avg(-1), nsamp)
    spatial = sequential_effrank(ntk.partial_avg((0, 1)), nsamp)
    return {"full_ntk_effrank_ratio": float("nan"),
            "temporal_effrank": temporal, "spatial_effrank": spatial}


def plot(rows, output_dir, log_y=False):
    set_mpl_defaults(14)
    metrics = [
        ("full_ntk_effrank_ratio", "Full NTK", "Effective-rank ratio"),
        ("temporal_effrank", "Temporal partial trace", "Effective rank"),
        ("spatial_effrank", "Spatial partial trace", "Effective rank"),
    ]
    if all(np.isnan(r["full_ntk_effrank_ratio"]) for r in rows):
        metrics = metrics[1:]
    widths = sorted({r["hidden_dim"] for r in rows})
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.7 * len(metrics), 3.15), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title, ylabel) in zip(axes, metrics):
        means, stds = [], []
        counts = []
        for width in widths:
            vals = np.asarray([r[key] for r in rows if r["hidden_dim"] == width])
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
            counts.append(len(vals))
        means, stds = np.asarray(means), np.asarray(stds)
        ax.plot(widths, means, marker="o", linewidth=2, markersize=5)
        single_widths = [width for width, count in zip(widths, counts) if count == 1]
        if single_widths:
            single_means = [mean for mean, count in zip(means, counts) if count == 1]
            ax.scatter(single_widths, single_means, marker="D", s=34, facecolors="white",
                       edgecolors="C0", linewidths=1.5, zorder=4)
        if np.any(stds):
            ax.fill_between(widths, means - stds, means + stds, alpha=0.18, linewidth=0)
        ax.set_xscale("log", base=2)
        if log_y:
            ax.set_yscale("log")
        tick_widths = widths
        if len(widths) > 10:
            preferred = {2, 8, 32, 128, 512, 2048, 8192, widths[-1]}
            tick_widths = [width for width in widths if width in preferred]
        ax.set_xticks(tick_widths)
        ax.set_xticklabels([str(x) for x in tick_widths], rotation=45, ha="right")
        ax.set_xlabel("Hidden width")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="normal")
        ax.grid(alpha=0.25)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"rnn_width_effective_rank.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024, 2048])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--nsamp", type=int, default=21)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reduced-only", action="store_true", help="Skip the expensive full-NTK ratio")
    parser.add_argument("--log-y", action="store_true", help="Use a logarithmic effective-rank axis")
    parser.add_argument("--sequential-probes", action="store_true", help="Evaluate probes serially to reduce peak memory")
    parser.add_argument("--allow-incomplete-reuse", action="store_true", help="Plot available reused seeds without computing missing ones")
    parser.add_argument("--reuse-csv", type=Path, nargs="+", help="Reuse matching width/seed rows from prior sweeps")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "rnn_width_rank_outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base = Config(g=1.0, device=args.device)
    rows = []
    reused = {}
    if args.reuse_csv is not None:
        for reuse_path in args.reuse_csv:
            with reuse_path.open(newline="") as f:
                for row in csv.DictReader(f):
                    parsed = {
                        "hidden_dim": int(row["hidden_dim"]),
                        "seed": int(row["seed"]),
                        "full_ntk_effrank_ratio": float(row["full_ntk_effrank_ratio"]),
                        "temporal_effrank": float(row["temporal_effrank"]),
                        "spatial_effrank": float(row["spatial_effrank"]),
                    }
                    reused[(parsed["hidden_dim"], parsed["seed"])] = parsed
    for width in args.widths:
        available = [reused[(width, seed)] for seed in args.seeds if (width, seed) in reused]
        if args.allow_incomplete_reuse and available:
            print(f"width={width} ({len(available)} reused seed(s))", flush=True)
            rows.extend(available)
            continue
        for seed in args.seeds:
            if (width, seed) in reused:
                print(f"width={width} seed={seed} (reused)", flush=True)
                rows.append(reused[(width, seed)])
                continue
            cfg = replace(base, hidden_dim=width, seed=seed)
            print(f"width={width} seed={seed}", flush=True)
            estimator = measure_width_sequential if args.sequential_probes else measure_width
            measured = estimator(cfg, args.eval_batch_size, args.nsamp) if args.sequential_probes else estimator(
                cfg, args.eval_batch_size, args.nsamp, args.reduced_only)
            row = {"hidden_dim": width, "seed": seed, **measured}
            rows.append(row)
            print(row, flush=True)

    with (args.output_dir / "rnn_width_effective_rank.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source": "examples/rnn_student_teacher/main.py",
        "base_config": vars(base),
        "widths": args.widths,
        "seeds": args.seeds,
        "eval_batch_size": args.eval_batch_size,
        "hutchinson_samples": args.nsamp,
        "reduced_only": args.reduced_only,
        "reused_results_csv": [str(path.resolve()) for path in args.reuse_csv] if args.reuse_csv else None,
        "log_y": args.log_y,
        "sequential_probes": args.sequential_probes,
        "allow_incomplete_reuse": args.allow_incomplete_reuse,
        "full_rank_quantity": "native effrank ratio=True (effective rank / operator input dimension)",
    }
    (args.output_dir / "settings.json").write_text(json.dumps(metadata, indent=2))
    plot(rows, args.output_dir, log_y=args.log_y)


if __name__ == "__main__":
    main()
