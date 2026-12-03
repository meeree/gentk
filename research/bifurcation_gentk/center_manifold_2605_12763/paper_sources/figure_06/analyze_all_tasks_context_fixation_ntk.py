import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
from plot_utils import add_show_arg, close_or_show, configure_matplotlib

configure_matplotlib(matplotlib)
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import task
from analyze_memorypro_trajectory_theta_gain import DEFAULT_CHECKPOINT, implicit_ntk_trace, infer_run_dir, rollout_hidden
from continue_all_tasks_context_interp import RULE_PRETTY, make_context_input
from continue_memorypro_inputs import load_checkpoint


def make_context_sequence(hp, rule, fixation_off, time_steps, batch_size):
    u = make_context_input(hp, rule)
    u[0] *= 1.0 - float(fixation_off)
    x = np.repeat(u[None, None, :], time_steps, axis=0)
    x = np.repeat(x, batch_size, axis=1)
    return x.astype("float32")


def plot_outputs(out_dir, rules, fixation_off, ntk_trace, checkpoint):
    out_dir.mkdir(parents=True, exist_ok=True)
    ntk_norm = np.sqrt(np.maximum(ntk_trace, 0.0))
    pretty = [RULE_PRETTY.get(r, r) for r in rules]
    peak_idx = np.nanargmax(ntk_norm, axis=1)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        }
    )

    gentk_label = r"$\|\mathrm{GeNTK}\|_F$"

    fig, ax = plt.subplots(figsize=(10.6, 7.4), constrained_layout=True)
    im = ax.imshow(
        ntk_norm,
        origin="upper",
        aspect="auto",
        extent=[fixation_off[0], fixation_off[-1], len(rules) - 0.5, -0.5],
        cmap="magma",
    )
    ax.set_yticks(np.arange(len(rules)))
    ax.set_yticklabels(pretty)
    ax.set_xlim(float(fixation_off[0]) - 0.015, float(fixation_off[-1]) + 0.015)
    ax.set_xlabel("Fixation off interpolation")
    ax.set_title(r"Context-input trajectory sensitivity")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(gentk_label)
    for i, j in enumerate(peak_idx):
        ax.scatter([fixation_off[j]], [i], s=26, facecolor="none", edgecolor="white", linewidth=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"all_tasks_context_fixation_ntk_imshow.{ext}", dpi=230, bbox_inches="tight")
    close_or_show(plt, fig)

    ncols = 3
    nrows = int(np.ceil(len(rules) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 15.0), sharex=True, constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, rule, name, vals, peak in zip(axes, rules, pretty, ntk_norm, peak_idx):
        ax.plot(fixation_off, vals, color="#c53030", lw=2.4)
        ax.axvline(fixation_off[peak], color="0.15", ls="--", lw=1.1, alpha=0.75)
        ax.set_title(name)
        ax.grid(alpha=0.22)
    for ax in axes[len(rules) :]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("fixation off")
    for ax in axes[::ncols]:
        ax.set_ylabel(gentk_label)
    fig.suptitle(f"All task context-input GeNTK norms\n{Path(checkpoint).name}", y=1.01, fontsize=18)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"all_tasks_context_fixation_ntk_curves.{ext}", dpi=230, bbox_inches="tight")
    close_or_show(plt, fig)

    per_task = out_dir / "per_task"
    per_task.mkdir(exist_ok=True)
    for rule, name, vals, raw, peak in zip(rules, pretty, ntk_norm, ntk_trace, peak_idx):
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
        axes[0].plot(fixation_off, vals, color="#c53030", lw=2.8)
        axes[0].axvline(fixation_off[peak], color="0.15", ls="--", lw=1.2, alpha=0.75)
        axes[0].set_title(name)
        axes[0].set_xlabel("fixation off")
        axes[0].set_ylabel(gentk_label)
        axes[0].grid(alpha=0.22)
        axes[1].semilogy(fixation_off, np.maximum(raw, 1e-12), color="#2f855a", lw=2.8)
        axes[1].axvline(fixation_off[peak], color="0.15", ls="--", lw=1.2, alpha=0.75)
        axes[1].set_title("raw GeNTK trace")
        axes[1].set_xlabel("fixation off")
        axes[1].set_ylabel(r"$\mathrm{Tr}(\mathrm{GeNTK})$")
        axes[1].grid(alpha=0.22)
        safe = rule.replace("/", "_")
        for ext in ("png", "pdf"):
            fig.savefig(per_task / f"{safe}_context_fixation_ntk.{ext}", dpi=230, bbox_inches="tight")
        close_or_show(plt, fig)


def main():
    parser = argparse.ArgumentParser(description="All-task context-input NTK norm while turning fixation off.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rules", default="all", help="'all' or comma-separated rule names.")
    parser.add_argument("--n-fix", type=int, default=61)
    parser.add_argument("--time-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--ntk-nsamp", type=int, default=24)
    add_show_arg(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    _, hp, model = load_checkpoint(args.checkpoint, device)
    if args.rules == "all":
        rules = list(task.rules_dict[hp.get("ruleset", "all")])
    else:
        rules = [r.strip() for r in args.rules.split(",") if r.strip()]
    fixation_off = np.linspace(0.0, 1.0, args.n_fix, dtype=np.float32)
    ntk_trace = np.full((len(rules), args.n_fix), np.nan, dtype="float32")
    hidden_norm = np.full((len(rules), args.n_fix), np.nan, dtype="float32")

    if args.out_dir is None:
        args.out_dir = infer_run_dir(args.checkpoint) / "figures_fps_bifs" / "all_tasks_context_fixation_ntk"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"checkpoint: {args.checkpoint}", flush=True)
    print(f"device: {device}", flush=True)
    print(f"rules: {', '.join(rules)}", flush=True)
    print(f"context sequence: T={args.time_steps}, B={args.batch_size}, nsamp={args.ntk_nsamp}", flush=True)
    for r_i, rule in enumerate(rules):
        print(f"[{r_i + 1:02d}/{len(rules):02d}] {RULE_PRETTY.get(rule, rule)}", flush=True)
        for f_i, off in enumerate(fixation_off):
            x_np = make_context_sequence(hp, rule, float(off), args.time_steps, args.batch_size)
            h_np, x_torch = rollout_hidden(model, x_np, device)
            hidden_norm[r_i, f_i] = float(np.linalg.norm(h_np, axis=2).max())
            hidden_torch = torch.as_tensor(h_np, dtype=torch.float32, device=device)
            tr = implicit_ntk_trace(model, x_torch, hidden_torch, args.ntk_nsamp)
            ntk_trace[r_i, f_i] = float(tr.detach().cpu())
        peak = int(np.nanargmax(ntk_trace[r_i]))
        print(
            f"  peak sqrt(trace)={np.sqrt(max(float(ntk_trace[r_i, peak]), 0.0)):.4g} "
            f"at fixation_off={fixation_off[peak]:.3f}",
            flush=True,
        )

    np.savez_compressed(
        args.out_dir / "all_tasks_context_fixation_ntk.npz",
        checkpoint=str(args.checkpoint),
        rules=np.array(rules, dtype=object),
        rule_names=np.array([RULE_PRETTY.get(r, r) for r in rules], dtype=object),
        fixation_off=fixation_off,
        ntk_trace=ntk_trace,
        ntk_norm=np.sqrt(np.maximum(ntk_trace, 0.0)),
        hidden_norm=hidden_norm,
        time_steps=args.time_steps,
        batch_size=args.batch_size,
        ntk_nsamp=args.ntk_nsamp,
    )
    plot_outputs(args.out_dir, rules, fixation_off, ntk_trace, args.checkpoint)
    print(f"saved: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
