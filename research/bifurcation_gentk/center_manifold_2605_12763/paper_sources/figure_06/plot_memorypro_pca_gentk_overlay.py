import argparse
import ast
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
from plot_utils import add_show_arg, close_or_show, configure_matplotlib

configure_matplotlib(matplotlib)
import matplotlib.pyplot as plt
import numpy as np
import torch


RUN_DIR = Path("examples/flexible_multitask_pytorch/runs/all_tasks_softplus_randortho_tfstyle_bs128_seed1")


def pca_fit(x, n_components=2):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = (xc.T @ xc) / max(xc.shape[0] - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    frac = vals[:n_components] / max(float(vals.sum()), 1e-12)
    return mu.astype(np.float32), vecs[:, :n_components].astype(np.float32), frac.astype(np.float32)


def project(x, mu, comp):
    return (x - mu) @ comp


def equal_limits(arrays, pad=0.08):
    z = np.concatenate([a.reshape(-1, a.shape[-1]) for a in arrays], axis=0)
    lo = np.percentile(z, 1, axis=0)
    hi = np.percentile(z, 99, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return tuple((float(lo[i] - pad * span[i]), float(hi[i] + pad * span[i])) for i in range(z.shape[1]))


def nearest_indices(alpha, targets):
    idx = []
    for target in targets:
        j = int(np.argmin(np.abs(alpha - target)))
        if j not in idx:
            idx.append(j)
    return np.array(idx, dtype=int)


def load_theta_gain(path, epoch):
    data = np.load(path, allow_pickle=True)
    alpha = data["fixation_off"].astype(float)
    gentk = data["ntk_norm"].astype(float)
    h_all = data["h"].astype(np.float32)
    theta = data["theta"].astype(float)
    epochs = data["epochs"].item() if "epochs" in data.files else {}
    if isinstance(epochs, str):
        epochs = ast.literal_eval(epochs)
    if epoch != "all":
        start, stop = epochs.get(epoch, (None, None))
        start = 0 if start is None else int(start)
        stop = h_all.shape[1] if stop is None else int(stop)
        h = h_all[:, start:stop]
    else:
        h = h_all
    checkpoint = Path(str(data["checkpoint"].item() if hasattr(data["checkpoint"], "item") else data["checkpoint"]))
    return alpha, gentk, h, theta, checkpoint


def load_readout(checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    model_state = state["model"]
    return model_state["w_out"].cpu().numpy().astype(np.float32), model_state["b_out"].cpu().numpy().astype(np.float32)


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 13,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 11,
        }
    )


def add_gentk_panel(fig, gs, alpha, gentk, snap_idx):
    peak_idx = int(np.nanargmax(gentk))
    ax = fig.add_subplot(gs[1, :])
    ax.plot(alpha, gentk, color="#c53030", lw=3.0)
    ax.fill_between(alpha, 0.0, gentk, color="#c53030", alpha=0.10)
    for j in snap_idx:
        is_peak = j == peak_idx
        ax.axvline(alpha[j], color="#c53030" if is_peak else "0.35", lw=1.7 if is_peak else 1.0, ls="--" if is_peak else ":", alpha=0.86)
        ax.scatter(
            [alpha[j]],
            [gentk[j]],
            s=68 if is_peak else 38,
            facecolor="white",
            edgecolor="#c53030" if is_peak else "0.35",
            linewidth=2.0 if is_peak else 1.1,
            zorder=4,
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("fixation off interpolation")
    ax.set_ylabel(r"$\|\mathrm{GeNTK}\|_F$")
    ax.set_title("MemoryPro trajectory amplification")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def make_figure(ncols, title):
    fig = plt.figure(figsize=(2.45 * ncols, 7.0))
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.05, 0.88], hspace=0.26, wspace=0.18)
    fig.suptitle(title, fontsize=18, y=0.98)
    return fig, gs


def plot_all_states(alpha, gentk, h, theta, snap_idx, out_dir, max_trials):
    selected = h[snap_idx]
    mu, comp, frac = pca_fit(selected.reshape(-1, selected.shape[-1]), 2)
    z_panels = [
        project(selected[i].reshape(-1, selected.shape[-1]), mu, comp).reshape(selected.shape[1], selected.shape[2], 2)
        for i in range(selected.shape[0])
    ]
    (xlim, ylim) = equal_limits(z_panels)
    trial_idx = np.linspace(0, h.shape[2] - 1, min(max_trials, h.shape[2])).astype(int)
    colors = plt.cm.hsv((theta[trial_idx] % (2 * np.pi)) / (2 * np.pi))

    fig, gs = make_figure(len(snap_idx), "MemoryPro memory-period PCA trajectories")
    peak_idx = int(np.nanargmax(gentk))
    for col, (j, z) in enumerate(zip(snap_idx, z_panels)):
        ax = fig.add_subplot(gs[0, col])
        for c, k in zip(colors, trial_idx):
            ax.plot(z[:, k, 0], z[:, k, 1], color=c, lw=1.45, alpha=0.50)
            ax.scatter(z[-1, k, 0], z[-1, k, 1], s=8, color=c, alpha=0.72, linewidth=0)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"off={alpha[j]:.2f}" + ("\nGeNTK peak" if j == peak_idx else ""))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.72")
    fig.axes[0].set_xlabel(f"PC1 ({100*frac[0]:.0f}%)")
    fig.axes[0].set_ylabel(f"PC2 ({100*frac[1]:.0f}%)")
    add_gentk_panel(fig, gs, alpha, gentk, snap_idx)
    save(fig, out_dir, "memorypro_pca_gentk_overlay_all_states")


def plot_final_states(alpha, gentk, h, theta, snap_idx, out_dir):
    final = h[snap_idx, -1]
    mu, comp, frac = pca_fit(final.reshape(-1, final.shape[-1]), 2)
    z_panels = [project(final[i], mu, comp) for i in range(final.shape[0])]
    (xlim, ylim) = equal_limits(z_panels, pad=0.12)
    colors = plt.cm.hsv((theta % (2 * np.pi)) / (2 * np.pi))

    fig, gs = make_figure(len(snap_idx), "MemoryPro final memory states in PCA")
    peak_idx = int(np.nanargmax(gentk))
    for col, (j, z) in enumerate(zip(snap_idx, z_panels)):
        ax = fig.add_subplot(gs[0, col])
        ax.scatter(z[:, 0], z[:, 1], s=18, color=colors, alpha=0.82, linewidth=0)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"off={alpha[j]:.2f}" + ("\nGeNTK peak" if j == peak_idx else ""))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.72")
    fig.axes[0].set_xlabel(f"PC1 ({100*frac[0]:.0f}%)")
    fig.axes[0].set_ylabel(f"PC2 ({100*frac[1]:.0f}%)")
    add_gentk_panel(fig, gs, alpha, gentk, snap_idx)
    save(fig, out_dir, "memorypro_pca_gentk_overlay_final_states")


def plot_readout(alpha, gentk, h, theta, snap_idx, checkpoint, out_dir):
    w_out, b_out = load_readout(checkpoint)
    y = h[snap_idx] @ w_out + b_out
    z_panels = [y[i, :, :, 1:3] for i in range(y.shape[0])]
    (xlim, ylim) = equal_limits(z_panels, pad=0.10)
    trial_idx = np.arange(h.shape[2])
    colors = plt.cm.hsv((theta[trial_idx] % (2 * np.pi)) / (2 * np.pi))

    fig, gs = make_figure(len(snap_idx), "MemoryPro readout-space trajectories")
    peak_idx = int(np.nanargmax(gentk))
    for col, (j, z) in enumerate(zip(snap_idx, z_panels)):
        ax = fig.add_subplot(gs[0, col])
        for c, k in zip(colors, trial_idx):
            ax.plot(z[:, k, 0], z[:, k, 1], color=c, lw=1.15, alpha=0.42)
        ax.scatter(z[-1, :, 0], z[-1, :, 1], s=16, color=colors, alpha=0.78, linewidth=0)
        circle = plt.Circle((0, 0), 1.0, color="0.2", fill=False, lw=0.9, alpha=0.25)
        ax.add_patch(circle)
        ax.axhline(0, color="0.88", lw=0.7)
        ax.axvline(0, color="0.88", lw=0.7)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"off={alpha[j]:.2f}" + ("\nGeNTK peak" if j == peak_idx else ""))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.72")
    fig.axes[0].set_xlabel(r"readout cos$\theta$")
    fig.axes[0].set_ylabel(r"readout sin$\theta$")
    add_gentk_panel(fig, gs, alpha, gentk, snap_idx)
    save(fig, out_dir, "memorypro_pca_gentk_overlay_readout")


def save(fig, out_dir, stem):
    fig.subplots_adjust(left=0.055, right=0.99, top=0.86, bottom=0.10)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=260, bbox_inches="tight")
    close_or_show(plt, fig)


def main():
    parser = argparse.ArgumentParser(description="MemoryPro PCA/readout snapshots over GeNTK amplification.")
    parser.add_argument(
        "--theta-gain-npz",
        type=Path,
        default=RUN_DIR / "figures_fps_bifs" / "memorypro_trajectory_theta_gain" / "memorypro_trajectory_theta_gain.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RUN_DIR / "figures_fps_bifs" / "memorypro_bifurcation_gentk_overlay",
    )
    parser.add_argument("--epoch", default="delay1", help="'all' or an epoch key saved in the theta-gain NPZ.")
    parser.add_argument(
        "--alpha-targets",
        default="0,0.50,0.78,0.8833333,0.93,0.98,1",
        help="comma-separated fixation-off levels; nearest saved grid points are used.",
    )
    parser.add_argument("--max-trials", type=int, default=48)
    add_show_arg(parser)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    alpha, gentk, h, theta, checkpoint = load_theta_gain(args.theta_gain_npz, args.epoch)
    targets = [float(x) for x in args.alpha_targets.split(",") if x.strip()]
    snap_idx = nearest_indices(alpha, targets)

    style()
    plot_all_states(alpha, gentk, h, theta, snap_idx, args.out_dir, args.max_trials)
    plot_final_states(alpha, gentk, h, theta, snap_idx, args.out_dir)
    plot_readout(alpha, gentk, h, theta, snap_idx, checkpoint, args.out_dir)
    print(f"saved variants: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
