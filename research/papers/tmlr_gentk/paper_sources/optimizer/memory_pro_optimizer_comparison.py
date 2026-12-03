#!/usr/bin/env python3
"""TMLR revision: Memory-Pro SGD/Shampoo/Adam/Muon drop-in comparison.

The task, 256-unit BasicRNN, dt, initialization, loss, stopping rule, and target
mode projection follow mem_pro_init_example/{train_cases,record_stats}.py.  This
script is standalone and writes only to its new output directory.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_optimizer import Shampoo


HERE = Path(__file__).resolve()
EXAMPLES = HERE.parents[2]
ROOT = EXAMPLES.parent
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(EXAMPLES / "mem_pro_init_example"))
sys.path.insert(0, str(ROOT / "src"))

from common import set_mpl_defaults  # noqa: E402
from kpflow.tasks import CustomTaskWrapper  # noqa: E402
from at_init_fig import construct_model  # noqa: E402


def zeropower_via_newton_schulz5(matrix, steps=5, eps=1e-7):
    """Muon polar-factor approximation used for 2-D parameter gradients."""
    assert matrix.ndim == 2
    x = matrix.float()
    if x.shape[0] > x.shape[1]:
        x = x.T
    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        aa = x @ x.T
        x = a * x + (b * aa + c * aa @ aa) @ x
    if matrix.shape[0] > matrix.shape[1]:
        x = x.T
    return x.to(matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Minimal single-process Muon: orthogonalized momentum for matrices, SGD for vectors."""

    def __init__(self, params, lr=1e-2, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                state = self.state[param]
                buf = state.setdefault("momentum_buffer", torch.zeros_like(grad))
                buf.lerp_(grad, 1.0 - group["momentum"])
                update = grad.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                if update.ndim == 2:
                    update = zeropower_via_newton_schulz5(update, group["ns_steps"])
                    update *= max(1.0, update.shape[0] / update.shape[1]) ** 0.5
                param.add_(update, alpha=-group["lr"])
        return loss


def make_optimizer(name, parameters, lr):
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr)
    if name == "shampoo":
        return Shampoo(parameters, lr=lr)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr)
    if name == "muon":
        return Muon(parameters, lr=lr)
    raise ValueError(name)


@torch.no_grad()
def target_mode_alignment(model, inputs, modes, singular_values):
    out = model(inputs)[0].detach().cpu().numpy().reshape(-1, 3)
    return [float(np.linalg.norm((out * mode[:, None]).sum(0)) / sigma)
            for mode, sigma in zip(modes[:3], singular_values[:3])]


def run_one(name, args, eval_inputs, modes, singular_values):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    task = CustomTaskWrapper("memory_pro", 500, use_noise=True, n_samples=5000, T=90)
    model = construct_model(g=1.0, fps=[], dt=0.7).to(args.device)
    optimizer = make_optimizer(name, model.parameters(), args.lr)
    loss_fn = torch.nn.MSELoss()
    history, recent_losses, start_loss = [], [], None

    for step in range(args.num_steps):
        inputs, targets = task()
        inputs, targets = inputs.to(args.device), targets.to(args.device)
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)[0]
        loss = loss_fn(output, targets)
        loss.backward()
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        value = float(loss.item())
        start_loss = value if start_loss is None else start_loss
        done = step == args.num_steps - 1
        if len(recent_losses) > 2 and (recent_losses[-1] + value) / 2.0 < args.tol:
            done = True
        if step % args.eval_every == 0 or done:
            align = target_mode_alignment(model, eval_inputs, modes, singular_values)
            history.append({"optimizer": name, "step": step, "loss": value,
                            "target_mode_1": align[0] ** 2,
                            "target_mode_2": align[1] ** 2,
                            "target_mode_3": align[2] ** 2})
            recent_losses.append(value)
            print(f"{name:7s} step={step:5d} loss={value:.4e}", flush=True)
        optimizer.step()
        if done:
            break
    return history


def make_plot(rows, output_dir):
    set_mpl_defaults(14)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), constrained_layout=True)
    labels = {"sgd": "SGD", "shampoo": "Shampoo", "adam": "Adam", "muon": "Muon"}
    for name in labels:
        selected = [r for r in rows if r["optimizer"] == name]
        steps = [r["step"] for r in selected]
        axes[0].plot(steps, [r["loss"] for r in selected], linewidth=2, label=labels[name])
        axes[1].plot(steps, [r["target_mode_3"] for r in selected], linewidth=2, label=labels[name])
    axes[0].set_yscale("log")
    axes[0].set_title("Training loss", fontweight="normal")
    axes[0].set_ylabel("Loss (MSE)")
    axes[1].set_title("Target mode 3", fontweight="normal")
    axes[1].set_ylabel("Target-mode alignment")
    for ax in axes:
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"memory_pro_optimizer_comparison.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizers", nargs="+", default=["sgd", "shampoo", "adam", "muon"])
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--num-steps", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "memory_pro_optimizer_outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    eval_task = CustomTaskWrapper("memory_pro", 30, use_noise=False, n_samples=30, T=90)
    eval_inputs, eval_targets = eval_task()
    flat_targets = eval_targets.numpy().reshape(-1, 3)
    modes, singular_values, _ = np.linalg.svd(flat_targets, full_matrices=False)
    modes = modes.T
    eval_inputs = eval_inputs.to(args.device)

    rows = []
    for optimizer in args.optimizers:
        rows.extend(run_one(optimizer.lower(), args, eval_inputs, modes, singular_values))
    with (args.output_dir / "memory_pro_optimizer_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    settings = vars(args).copy()
    settings["output_dir"] = str(settings["output_dir"])
    settings.update({"source": ["examples/mem_pro_init_example/train_cases.py",
                                "examples/mem_pro_init_example/record_stats.py"],
                     "architecture": "BasicRNN, hidden_size=256, dt=0.7, g=1, no fixed-point augmentation",
                     "task": "CustomTaskWrapper(memory_pro, batch=500, noise=True, n_samples=5000, T=90)"})
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    make_plot(rows, args.output_dir)


if __name__ == "__main__":
    main()
