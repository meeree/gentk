import argparse
import csv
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
from continue_memorypro_training_inputs import get_epoch_slice, load_state, make_trial
from continue_zero_input_fps import ContinuationSystem, classify_eigs, continue_branches
from find_fixed_points import make_model, optimize_fixed_points
from model import activation_derivative, activation_fn


COLORS = {"sink": "#2f855a", "saddle": "#2b6cb0", "marginal": "#d69e2e", "source": "#c53030"}


class FastRNNTrainingInputSystem(ContinuationSystem):
    def __init__(self, init_state, final_state, hp, u, device):
        super().__init__(int(hp["n_rnn"]))
        self.device = torch.device(device)
        self.alpha = float(hp["alpha"])
        self.activation_name = hp["activation"]
        self.act = activation_fn(self.activation_name)
        self.u = torch.as_tensor(u, dtype=torch.float32, device=self.device)
        self.init = {k: v.detach().to(self.device) for k, v in init_state["model"].items()}
        self.final = {k: v.detach().to(self.device) for k, v in final_state["model"].items()}
        self._eye = np.eye(self.dim)

    def param(self, key, lam):
        return (1.0 - float(lam)) * self.init[key] + float(lam) * self.final[key]

    def F(self, h, lam):
        h_t = torch.as_tensor(h, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            pre = self.u @ self.param("w_in", lam) + h_t @ self.param("w_rec", lam) + self.param("b_rec", lam)
            h_next = (1.0 - self.alpha) * h_t + self.alpha * self.act(pre)
        return (h_next - h_t).detach().cpu().numpy().astype(float)

    def jac_h(self, h, lam):
        h_t = torch.as_tensor(h, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            w_in = self.param("w_in", lam)
            w_rec = self.param("w_rec", lam)
            b_rec = self.param("b_rec", lam)
            pre = self.u @ w_in + h_t @ w_rec + b_rec
            active = activation_derivative(self.activation_name, pre).detach().cpu().numpy()
            w_rec_np = w_rec.detach().cpu().numpy()
        return self.alpha * (w_rec_np.T * active[:, None] - self._eye)

    def jac_lam(self, h, lam):
        eps = 1e-4
        lo = max(0.0, lam - eps)
        hi = min(1.0, lam + eps)
        if hi == lo:
            hi = lam + eps
            lo = lam - eps
        return (self.F(h, hi) - self.F(h, lo)) / (hi - lo)

    def map_eigs(self, h, lam):
        return np.linalg.eigvals(self._eye + self.jac_h(h, lam))

    def output(self, h, lam):
        h_t = torch.as_tensor(h, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y = h_t @ self.param("w_out", lam) + self.param("b_out", lam)
        return y.detach().cpu().numpy().astype(float)


def memory_context_input(trial):
    start, _ = get_epoch_slice(trial, "delay1")
    return trial.x[start, 0].copy()


@torch.no_grad()
def collect_hidden(model, hp, device, batch_size, seed):
    hp = dict(hp)
    hp["rng"] = np.random.RandomState(seed)
    trial = task.generate_trials("delaygo", hp, "test", noise_on=False, batch_size=batch_size)
    x = torch.as_tensor(trial.x, dtype=torch.float32, device=device)
    _, h = model(x, noise=False, return_hidden=True)
    return trial, h.detach().cpu().numpy()


def choose_seed_states(h, trial, args):
    rng = np.random.RandomState(args.seed + 17)
    d0, d1 = get_epoch_slice(trial, "delay1")
    g0, g1 = get_epoch_slice(trial, "go1")
    chunks = [
        h.reshape(-1, h.shape[-1]),
        h[d0:d1].reshape(-1, h.shape[-1]),
        h[max(d0, d1 - 3) : d1].reshape(-1, h.shape[-1]),
        h[g0:g1].reshape(-1, h.shape[-1]),
        np.zeros((1, h.shape[-1]), dtype=np.float32),
    ]
    seeds = np.concatenate(chunks, axis=0).astype("float32")
    if len(seeds) > args.n_trajectory_seeds:
        idx = rng.choice(len(seeds), args.n_trajectory_seeds, replace=False)
        seeds = seeds[idx]
    if args.init_noise > 0:
        noisy = seeds + rng.randn(*seeds.shape).astype("float32") * args.init_noise
        seeds = np.concatenate([seeds, np.maximum(noisy, 0.0)], axis=0)
    if args.n_random_seeds > 0:
        lo = np.maximum(0.0, np.percentile(seeds, 0.5, axis=0))
        hi = np.maximum(lo + 1e-4, np.percentile(seeds, 99.5, axis=0))
        random = rng.uniform(lo[None, :], hi[None, :], size=(args.n_random_seeds, seeds.shape[1])).astype("float32")
        seeds = np.concatenate([seeds, random], axis=0)
    return np.maximum(seeds, 0.0).astype("float32")


def deduplicate(hs, qs, q_tol, dist_tol):
    order = np.argsort(qs)
    keep = []
    for idx in order:
        if qs[idx] > q_tol:
            continue
        h = hs[idx]
        if keep:
            d = np.linalg.norm(hs[keep] - h[None, :], axis=1) / np.sqrt(hs.shape[1])
            if np.min(d) <= dist_tol:
                continue
        keep.append(idx)
    return keep


def classify_system_fp(system, h, lam, eig_eps):
    eigs = system.map_eigs(h, lam)
    kind, n_unstable, max_abs = classify_eigs(eigs, eig_eps)
    return kind, n_unstable, max_abs


def find_final_memory_fps(final_state, hp, u, device, args):
    model = make_model(hp, final_state, device)
    model.eval()
    trial, h = collect_hidden(model, hp, device, args.batch_size, args.seed + 101)
    seeds = choose_seed_states(h, trial, args)
    print(f"optimizing final Memory/Context FPs from {len(seeds)} seeds", flush=True)
    hs, qs = optimize_fixed_points(model, u, seeds, device, lr=args.fp_lr, steps=args.fp_steps, tol=args.fp_tol)
    keep = deduplicate(hs, qs, args.q_tol, args.fp_dist_tol)
    system = FastRNNTrainingInputSystem(final_state, final_state, hp, u, device)
    fps = []
    for idx in keep:
        kind, n_unstable, max_abs = classify_system_fp(system, hs[idx], 1.0, args.eig_eps)
        fps.append(
            {
                "h": hs[idx].astype("float32"),
                "q": float(qs[idx]),
                "kind": kind,
                "n_unstable": int(n_unstable),
                "max_abs_eig": float(max_abs),
            }
        )
    fps.sort(key=lambda x: (x["n_unstable"], x["q"]))
    return fps


def select_final_fps(fps, max_fps, mode):
    if max_fps <= 0 or len(fps) <= max_fps:
        return fps
    if mode == "best":
        return fps[:max_fps]
    h = np.stack([fp["h"] for fp in fps])
    mu, comp, _ = pca_fit(h, 2)
    z = (h - mu) @ comp
    theta = np.mod(np.arctan2(z[:, 1], z[:, 0]), 2 * np.pi)
    chosen = []
    for target in np.linspace(0, 2 * np.pi, max_fps, endpoint=False):
        d = np.minimum(np.abs(theta - target), 2 * np.pi - np.abs(theta - target))
        order = np.argsort(d)
        for idx in order:
            if idx not in chosen:
                chosen.append(int(idx))
                break
    return [fps[i] for i in chosen]


def pca_fit(x, n_components=2):
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = (xc.T @ xc) / max(1, len(xc) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    frac = vals[:n_components] / max(float(vals.sum()), 1e-12)
    return mu, vecs[:, :n_components], frac


def write_fp_table(path, fps):
    with path.open("w", newline="") as f:
        fields = ["fp_index", "q", "kind", "n_unstable", "max_abs_eig"]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for i, fp in enumerate(fps):
            writer.writerow(
                {
                    "fp_index": i,
                    "q": fp["q"],
                    "kind": fp["kind"],
                    "n_unstable": fp["n_unstable"],
                    "max_abs_eig": fp["max_abs_eig"],
                }
            )


def write_fp_npz(path, fps):
    if not fps:
        return
    np.savez_compressed(
        path,
        h=np.stack([fp["h"] for fp in fps]).astype("float32"),
        q=np.array([fp["q"] for fp in fps], dtype="float32"),
        kind=np.array([fp["kind"] for fp in fps], dtype=object),
        n_unstable=np.array([fp["n_unstable"] for fp in fps], dtype=np.int32),
        max_abs_eig=np.array([fp["max_abs_eig"] for fp in fps], dtype="float32"),
    )


def write_outputs(fps, branch_records, out_dir):
    write_fp_table(out_dir / "final_memory_context_fps.csv", fps)
    write_fp_npz(out_dir / "final_memory_context_fps.npz", fps)
    with (out_dir / "backward_branches.csv").open("w", newline="") as f:
        fields = ["fp_index", "branch", "parent", "lam", "kind", "n_unstable", "max_abs_eig", "residual"]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for rec in branch_records:
            for branch_id, pts in rec["branches"].items():
                for p in pts:
                    writer.writerow(
                        {
                            "fp_index": rec["fp_index"],
                            "branch": branch_id,
                            "parent": p.parent,
                            "lam": p.lam,
                            "kind": p.kind,
                            "n_unstable": p.n_unstable,
                            "max_abs_eig": p.max_abs_eig,
                            "residual": p.residual,
                        }
                    )
    all_points = []
    all_fp_index = []
    for rec in branch_records:
        for pts in rec["branches"].values():
            all_points.extend(pts)
            all_fp_index.extend([rec["fp_index"]] * len(pts))
    if all_points:
        np.savez_compressed(
            out_dir / "backward_branches.npz",
            h=np.stack([p.h for p in all_points]).astype("float32"),
            lam=np.array([p.lam for p in all_points], dtype="float32"),
            branch=np.array([p.branch for p in all_points], dtype=np.int32),
            fp_index=np.array(all_fp_index, dtype=np.int32),
            n_unstable=np.array([p.n_unstable for p in all_points], dtype=np.int32),
            max_abs_eig=np.array([p.max_abs_eig for p in all_points], dtype="float32"),
            kind=np.array([p.kind for p in all_points], dtype=object),
        )
    with (out_dir / "backward_events.csv").open("w", newline="") as f:
        fields = ["fp_index", "branch", "parent", "lam", "name", "detail", "from_unstable", "to_unstable"]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for rec in branch_records:
            for ev in filtered_events(rec["events"]):
                writer.writerow(
                    {
                        "fp_index": rec["fp_index"],
                        "branch": ev.branch,
                        "parent": ev.parent,
                        "lam": ev.lam,
                        "name": ev.name,
                        "detail": ev.detail,
                        "from_unstable": ev.from_unstable,
                        "to_unstable": ev.to_unstable,
                    }
                )
    with (out_dir / "backward_stops.csv").open("w", newline="") as f:
        fields = ["fp_index", "branch", "parent", "lam", "reason", "detail", "n_points"]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for rec in branch_records:
            for stop in rec.get("stops", {}).values():
                writer.writerow(
                    {
                        "fp_index": rec["fp_index"],
                        "branch": stop.branch,
                        "parent": stop.parent,
                        "lam": stop.lam,
                        "reason": stop.reason,
                        "detail": stop.detail,
                        "n_points": stop.n_points,
                    }
                )


def plot_outputs(fps, branch_records, out_dir):
    all_points = []
    for rec in branch_records:
        for pts in rec["branches"].values():
            all_points.extend(pts)
    if len(all_points) < 2:
        return
    h_all = np.stack([p.h for p in all_points])
    mu, comp, frac = pca_fit(h_all, 2)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1))
    ax_lam, ax_eig, ax_pca = axes
    cmap = plt.cm.tab10
    stop_markers = {
        "target_alpha": "o",
        "closed_loop": "D",
        "max_steps": "s",
        "correction_failed": "X",
        "alpha_bounds": "^",
    }
    for rec in branch_records:
        color = cmap(rec["fp_index"] % 10)
        for pts in rec["branches"].values():
            if len(pts) < 2:
                continue
            branch_id = pts[0].branch
            s = np.arange(len(pts), dtype=float)
            s /= max(1.0, s[-1])
            lam = np.array([p.lam for p in pts])
            eig = np.array([p.max_abs_eig for p in pts])
            label = f"FP {rec['fp_index']} ({fps[rec['fp_index']]['kind']})"
            ax_lam.plot(s, lam, color=color, lw=2.4, alpha=0.9, label=label)
            ax_eig.plot(lam, eig, color=color, lw=2.4, alpha=0.9)
            z = (np.stack([p.h for p in pts]) - mu) @ comp
            ax_pca.plot(z[:, 0], z[:, 1], color=color, lw=2.3, alpha=0.9)
            ax_pca.scatter(z[0, 0], z[0, 1], color=color, s=48, edgecolor="white", linewidth=0.6)
            stop = rec.get("stops", {}).get(branch_id)
            if stop is not None:
                marker = stop_markers.get(stop.reason, "P")
                ax_lam.scatter(s[-1], lam[-1], marker=marker, s=70, color=color, edgecolor="black", linewidth=0.6, zorder=5)
                ax_eig.scatter(lam[-1], eig[-1], marker=marker, s=70, color=color, edgecolor="black", linewidth=0.6, zorder=5)
                ax_pca.scatter(z[-1, 0], z[-1, 1], marker=marker, s=70, color=color, edgecolor="black", linewidth=0.6, zorder=5)
    stop_handles = []
    for reason, marker in stop_markers.items():
        stop_handles.append(
            plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor="0.65", markeredgecolor="black", markersize=7, label=reason)
        )
    ax_lam.axhline(1.0, color="0.2", lw=1.0, ls="--")
    ax_lam.axhline(0.0, color="0.2", lw=1.0, ls=":")
    ax_lam.set_xlabel("branch index / arclength")
    ax_lam.set_ylabel("training interpolation alpha")
    ax_lam.set_title("Backward branches")
    ax_lam.grid(alpha=0.14)
    ax_lam.spines[["top", "right"]].set_visible(False)
    leg1 = ax_lam.legend(frameon=False, fontsize=8, loc="center right")
    ax_lam.add_artist(leg1)
    ax_lam.legend(handles=stop_handles, frameon=False, fontsize=8, loc="lower right", title="stop")

    ax_eig.axhline(1.0, color="0.2", lw=1.1, ls="--")
    ax_eig.axvline(1.0, color="0.2", lw=1.0, ls="--", alpha=0.5)
    for rec in branch_records:
        for ev in filtered_events(rec["events"]):
            if ev.name in {"fold", "branch_point"}:
                ax_eig.axvline(ev.lam, color="0.15", lw=1.0, ls=":", alpha=0.35)
    ax_eig.set_xlabel("training interpolation alpha")
    ax_eig.set_ylabel("max |eigenvalue|")
    ax_eig.set_title("Stability")
    ax_eig.grid(alpha=0.14)
    ax_eig.spines[["top", "right"]].set_visible(False)

    ax_pca.set_xlabel(f"PC1 {100*frac[0]:.0f}%")
    ax_pca.set_ylabel(f"PC2 {100*frac[1]:.0f}%")
    ax_pca.set_title("Hidden-state PCA")
    ax_pca.grid(alpha=0.14)
    ax_pca.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Backward continuation from all final Memory/Context FPs", fontsize=18, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, top=0.82, wspace=0.30)
    fig.savefig(out_dir / "all_final_memory_context_backward_summary.png", dpi=320)
    fig.savefig(out_dir / "all_final_memory_context_backward_summary.pdf")
    close_or_show(plt, fig)


def filtered_events(events):
    kept_events = []
    for ev in sorted(events, key=lambda e: e.lam):
        if kept_events and abs(ev.lam - kept_events[-1].lam) < 0.015 and ev.name == kept_events[-1].name:
            continue
        if ev.detail == "branch nearly vertical in lambda" and ev.from_unstable == ev.to_unstable:
            continue
        kept_events.append(ev)
    return kept_events


def plot_final_fp_cloud(fps_all, fps_selected, final_state, out_dir):
    if len(fps_all) < 2:
        return
    h_all = np.stack([fp["h"] for fp in fps_all])
    h_sel = np.stack([fp["h"] for fp in fps_selected]) if fps_selected else np.zeros((0, h_all.shape[1]))
    mu, comp, frac = pca_fit(h_all, 2)
    z_all = (h_all - mu) @ comp
    z_sel = (h_sel - mu) @ comp if len(h_sel) else h_sel

    state = final_state["model"]
    w_out = state["w_out"].detach().cpu().numpy()
    b_out = state["b_out"].detach().cpu().numpy()
    y_all = h_all @ w_out + b_out
    y_sel = h_sel @ w_out + b_out if len(h_sel) else np.zeros((0, w_out.shape[1]))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.1))
    labels = [("sink", "Sink"), ("marginal", "Marginal"), ("saddle", "Saddle"), ("source", "Source")]
    for kind, label in labels:
        idx = np.array([fp["kind"] == kind for fp in fps_all], dtype=bool)
        if not np.any(idx):
            continue
        color = COLORS.get(kind, "0.4")
        axes[0].scatter(z_all[idx, 0], z_all[idx, 1], s=54, color=color, alpha=0.78, label=label)
        axes[1].scatter(y_all[idx, 1], y_all[idx, 2], s=54, color=color, alpha=0.78, label=label)

    if len(h_sel):
        axes[0].scatter(z_sel[:, 0], z_sel[:, 1], s=150, facecolors="none", edgecolors="black", linewidth=1.8)
        axes[1].scatter(y_sel[:, 1], y_sel[:, 2], s=150, facecolors="none", edgecolors="black", linewidth=1.8)

    axes[0].set_xlabel(f"PC1 {100*frac[0]:.0f}%")
    axes[0].set_ylabel(f"PC2 {100*frac[1]:.0f}%")
    axes[0].set_title("Final FP cloud")
    axes[1].set_xlabel(r"Output cos$\theta$")
    axes[1].set_ylabel(r"Output sin$\theta$")
    axes[1].set_title("MemoryPro output space")
    axes[1].axhline(0, color="0.3", lw=1.0, alpha=0.35)
    axes[1].axvline(0, color="0.3", lw=1.0, alpha=0.35)
    for ax in axes:
        ax.grid(alpha=0.14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_aspect("equal", adjustable="datalim")
    axes[0].legend(frameon=False, fontsize=10, loc="best")
    fig.suptitle("Final Memory/Context Fixed Points", fontsize=18, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.84, wspace=0.28)
    fig.savefig(out_dir / "final_memory_context_fp_cloud.png", dpi=320)
    fig.savefig(out_dir / "final_memory_context_fp_cloud.pdf")
    close_or_show(plt, fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--final-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--n-trajectory-seeds", type=int, default=4096)
    parser.add_argument("--n-random-seeds", type=int, default=4096)
    parser.add_argument("--init-noise", type=float, default=0.04)
    parser.add_argument("--fp-lr", type=float, default=0.035)
    parser.add_argument("--fp-steps", type=int, default=3000)
    parser.add_argument("--fp-tol", type=float, default=1e-10)
    parser.add_argument("--q-tol", type=float, default=1e-7)
    parser.add_argument("--fp-dist-tol", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=9217)
    parser.add_argument("--max-final-fps", type=int, default=8)
    parser.add_argument("--selection", choices=["pc_angle", "best"], default="pc_angle")
    parser.add_argument("--lam0", type=float, default=1.0)
    parser.add_argument("--lam1", type=float, default=0.0)
    parser.add_argument("--direction", type=float, default=-1.0)
    parser.add_argument("--lam-min", type=float, default=-0.02)
    parser.add_argument("--lam-max", type=float, default=1.04)
    parser.add_argument("--ds", type=float, default=0.012)
    parser.add_argument("--ds-min", type=float, default=1e-5)
    parser.add_argument("--ds-max", type=float, default=0.025)
    parser.add_argument("--natural-dlam", type=float, default=0.012)
    parser.add_argument("--natural-dlam-min", type=float, default=1e-5)
    parser.add_argument("--natural-dlam-max", type=float, default=0.025)
    parser.add_argument("--natural-cond-thresh", type=float, default=80.0)
    parser.add_argument("--max-steps", type=int, default=260)
    parser.add_argument("--max-branches", type=int, default=8)
    parser.add_argument("--progress-interval", type=int, default=60)
    parser.add_argument("--newton-tol", type=float, default=1e-7)
    parser.add_argument("--newton-iters", type=int, default=80)
    parser.add_argument("--relax-iters", type=int, default=6000)
    parser.add_argument("--eig-eps", type=float, default=1e-3)
    parser.add_argument("--spawn-branches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--branch-eps", type=float, default=0.08)
    parser.add_argument("--branch-lam-delta", type=float, default=0.015)
    parser.add_argument("--branch-seed-dist", type=float, default=0.02)
    add_show_arg(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    init_state, hp = load_state(args.init_checkpoint, device)
    final_state, final_hp = load_state(args.final_checkpoint, device)
    hp.update({k: final_hp[k] for k in final_hp if k not in hp or hp[k] == final_hp[k]})
    trial = make_trial(hp, args.batch_size)
    u = memory_context_input(trial)
    fps_all = find_final_memory_fps(final_state, hp, u, device, args)
    fps = select_final_fps(fps_all, args.max_final_fps, args.selection)
    print(f"found {len(fps_all)} final Memory/Context FPs; continuing {len(fps)} representative FPs", flush=True)
    for i, fp in enumerate(fps):
        print(f"  final FP {i}: {fp['kind']}, n_unstable={fp['n_unstable']}, max|eig|={fp['max_abs_eig']:.6f}, q={fp['q']:.2e}", flush=True)
    branch_records = []
    args.return_stops = True
    for i, fp in enumerate(fps):
        print(f"backward continuation from final FP {i}", flush=True)
        system = FastRNNTrainingInputSystem(init_state, final_state, hp, u, device)
        try:
            branches, events, stops = continue_branches(system, fp["h"].astype(float), args)
        except Exception as exc:
            print(f"  failed: {exc}", flush=True)
            branches, events, stops = {}, [], {}
        stop_text = ", ".join(f"b{k}:{v.reason}@{v.lam:.3f}" for k, v in sorted(stops.items()))
        print(f"  points={sum(len(v) for v in branches.values())}, events={len(events)}, stops={stop_text}", flush=True)
        branch_records.append({"fp_index": i, "branches": branches, "events": events, "stops": stops})
    write_fp_table(out_dir / "all_final_memory_context_fps.csv", fps_all)
    write_fp_npz(out_dir / "all_final_memory_context_fps.npz", fps_all)
    write_outputs(fps, branch_records, out_dir)
    plot_final_fp_cloud(fps_all, fps, final_state, out_dir)
    plot_outputs(fps, branch_records, out_dir)
    print(f"wrote all-final-FP backward continuation to {out_dir}")


if __name__ == "__main__":
    main()
