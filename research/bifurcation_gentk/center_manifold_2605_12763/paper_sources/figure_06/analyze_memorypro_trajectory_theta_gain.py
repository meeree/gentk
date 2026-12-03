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
ROOT = HERE.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from continue_memorypro_inputs import get_epoch_slice, load_checkpoint
from model import activation_derivative
import task


DEFAULT_CHECKPOINT = (
    HERE
    / "runs"
    / "all_tasks_softplus_randortho_tfstyle_bs128_seed1"
    / "checkpoints"
    / "snapshot_0680000.pt"
)


def infer_run_dir(checkpoint):
    path = Path(checkpoint).resolve()
    if path.parent.name == "checkpoints":
        return path.parent.parent
    return path.parent


def make_template_trial(hp, batch_size, seed):
    hp = dict(hp)
    hp["rng"] = np.random.RandomState(seed)
    return task.generate_trials("delaygo", hp, "test", noise_on=False, batch_size=batch_size)


def set_theta_inputs(x, hp, theta, epoch, mod):
    x = x[:, : len(theta)].copy()
    start, stop = epoch
    n_each = int(hp["n_eachring"])
    sl = slice(1 + (mod - 1) * n_each, 1 + mod * n_each)
    base = x[start, :, sl].copy()
    amp = np.linalg.norm(base, axis=1)
    amp[amp == 0.0] = float(np.max(amp)) if float(np.max(amp)) > 0.0 else 1.0
    x[start:stop, :, sl] = amp[None, :, None] * np.stack([np.sin(theta), np.cos(theta)], axis=1)[None, :, :]
    return x


def make_inputs_for_fixation(hp, theta, fixation_off, batch_size, seed, mod):
    trial = make_template_trial(hp, batch_size, seed)
    x = set_theta_inputs(trial.x, hp, theta, trial.epochs["stim1"], mod)
    x[:, :, 0] *= 1.0 - float(fixation_off)
    return trial, x.astype("float32")


@torch.no_grad()
def rollout_hidden(model, x_np, device):
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    _, h = model(x, noise=False, return_hidden=True)
    return h.detach().cpu().numpy(), x


def finite_difference_theta_gain(h_grid, theta):
    dtheta = float(theta[1] - theta[0])
    dh = (np.roll(h_grid, -1, axis=2) - np.roll(h_grid, 1, axis=2)) / (2.0 * dtheta)
    gain = np.linalg.norm(dh, axis=3)
    return dh.astype("float32"), gain.astype("float32")


def rollout_from_params(model, params, x):
    h = x.new_zeros(x.shape[1], model.n_hidden)
    hs = []
    alpha = float(model.alpha)
    for xt in x:
        pre = xt @ params["w_in"] + h @ params["w_rec"] + params["b_rec"]
        h = (1.0 - alpha) * h + alpha * model.act(pre)
        hs.append(h)
    return torch.stack(hs, dim=0)


def shift_up(x):
    return torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)


class LeakyRNNStateJacobian:
    def __init__(self, h, theta, x, alpha, activation_name):
        from kpflow.op_common import LinearOperator

        class _Op(LinearOperator):
            def __init__(self, outer):
                self.outer = outer
                super().__init__(outer.h.shape, outer.h.shape, dev=outer.h.device)

            def _matvec(self, dh):
                o = self.outer
                dh_prev = step_down_batch_first(dh)
                return dh - (1.0 - o.alpha) * dh_prev - o.alpha * ((dh_prev @ o.w_rec) * o.slope)

            def _rmatvec(self, w):
                o = self.outer
                future = shift_up(w)
                future_slope = shift_up(o.slope)
                return w - (1.0 - o.alpha) * future - o.alpha * ((future * future_slope) @ o.w_rec.T)

            def inverse(self, solver="neumann", solver_kwargs=None, **kwargs):
                return LeakyRNNGreen(self.outer).op

            def __str__(self):
                return "D_hF[LeakyRNN analytic]"

        self.h = h
        self.x = x
        self.alpha = float(alpha)
        self.w_rec = theta["w_rec"]
        h_prev = step_down_batch_first(h)
        pre = x @ theta["w_in"] + h_prev @ theta["w_rec"] + theta["b_rec"]
        self.slope = activation_derivative(activation_name, pre)
        self.op = _Op(self)

    def __call__(self):
        return self.op


class LeakyRNNGreen:
    def __init__(self, state_jac):
        from kpflow.op_common import LinearOperator

        class _Op(LinearOperator):
            def __init__(self, outer):
                self.outer = outer
                super().__init__(outer.h.shape, outer.h.shape, dev=outer.h.device)

            def _matvec(self, b):
                o = self.outer
                B, T, H = b.shape
                ys = []
                prev = torch.zeros((B, H), dtype=b.dtype, device=b.device)
                for t in range(T):
                    prev = b[:, t] + (1.0 - o.alpha) * prev + o.alpha * ((prev @ o.w_rec) * o.slope[:, t])
                    ys.append(prev)
                return torch.stack(ys, dim=1)

            def _rmatvec(self, b):
                o = self.outer
                B, T, H = b.shape
                ys = [None] * T
                nxt = torch.zeros((B, H), dtype=b.dtype, device=b.device)
                for t in range(T - 1, -1, -1):
                    if t == T - 1:
                        nxt = b[:, t]
                    else:
                        nxt = b[:, t] + (1.0 - o.alpha) * nxt + o.alpha * ((nxt * o.slope[:, t + 1]) @ o.w_rec.T)
                    ys[t] = nxt
                return torch.stack(ys, dim=1)

            def __str__(self):
                return "Green[D_hF LeakyRNN exact]"

        self.op = _Op(state_jac)

    def __call__(self, *args, **kwargs):
        return self.op


class LeakyRNNParamJacobian:
    def __init__(self, h, theta, x, alpha, activation_name):
        from kpflow.op_common import LinearOperator
        from kpflow.pytree_shape import ShapeSpec

        class _Op(LinearOperator):
            def __init__(self, outer):
                self.outer = outer
                super().__init__(ShapeSpec.from_tree(outer.theta), outer.h.shape, dev=outer.h.device)

            def _matvec(self, dtheta):
                o = self.outer
                dpre = o.x @ dtheta["w_in"] + o.h_prev @ dtheta["w_rec"] + dtheta["b_rec"]
                return -o.alpha * o.slope * dpre

            def _rmatvec(self, w):
                o = self.outer
                q = -o.alpha * o.slope * w
                return {
                    "w_in": torch.einsum("bti,bth->ih", o.x, q),
                    "w_rec": torch.einsum("bti,bth->ih", o.h_prev, q),
                    "b_rec": q.sum(dim=(0, 1)),
                }

            def __str__(self):
                return "D_thetaF[LeakyRNN analytic]"

        self.h = h
        self.theta = theta
        self.x = x
        self.alpha = float(alpha)
        self.h_prev = step_down_batch_first(h)
        pre = x @ theta["w_in"] + self.h_prev @ theta["w_rec"] + theta["b_rec"]
        self.slope = activation_derivative(activation_name, pre)
        self.op = _Op(self)

    def __call__(self):
        return self.op


def step_down_batch_first(h):
    return torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)


def hidden_trajectory_constraint(model, h_time_batch, x_time_batch):
    from kpflow.implicit import GlobalConstraint

    h = h_time_batch.transpose(0, 1).contiguous()
    x = x_time_batch.transpose(0, 1).contiguous()
    theta = {
        "w_in": model.w_in.detach().to(h.device).requires_grad_(True),
        "w_rec": model.w_rec.detach().to(h.device).requires_grad_(True),
        "b_rec": model.b_rec.detach().to(h.device).requires_grad_(True),
    }
    alpha = float(model.alpha)
    act = model.act

    def residual(primals):
        h_state, th, x_in = primals
        h_prev = step_down_batch_first(h_state)
        pre = x_in @ th["w_in"] + h_prev @ th["w_rec"] + th["b_rec"]
        h_next = (1.0 - alpha) * h_prev + alpha * act(pre)
        return h_state - h_next

    primals = (h, theta, x)
    jacobians = {
        "state": lambda p: LeakyRNNStateJacobian(p[0], p[1], p[2], alpha, model.activation_name)(),
        "param": lambda p: LeakyRNNParamJacobian(p[0], p[1], p[2], alpha, model.activation_name)(),
    }
    return GlobalConstraint(residual, primals, state_idx=0, param_idx=1, jacobians=jacobians, dev=h.device), primals


def implicit_ntk_trace(model, x_torch, hidden_torch, nsamp):
    constraint, primals = hidden_trajectory_constraint(model, hidden_torch, x_torch)
    ntk = constraint.ntk(primals, solver="neumann")
    tr = ntk.trace(nsamp=nsamp)
    return tr.detach() if torch.is_tensor(tr) else torch.as_tensor(tr, device=x_torch.device)


def maybe_ntk_trace(model, x_torch, hidden_torch, nsamp):
    def compute(x_arg, h_arg):
        constraint, primals = hidden_trajectory_constraint(model, h_arg, x_arg)
        theta_jac = constraint.param_jac(primals)
        prop = constraint.state_jac(primals).inverse(
            solver="neumann",
            solver_kwargs={"max_iter": primals[0].shape[1] + 2},
        )
        ntk = prop @ theta_jac @ theta_jac.T @ prop.T
        tr = ntk.trace(nsamp=nsamp)
        return float(tr.detach().cpu() if torch.is_tensor(tr) else tr), ""

    try:
        return compute(x_torch, hidden_torch)
    except Exception as exc:
        first_error = f"{type(exc).__name__}: {exc}"
    try:
        return compute(x_torch.detach().cpu(), hidden_torch.detach().cpu())
    except Exception as exc:
        return np.nan, f"{first_error}; CPU fallback: {type(exc).__name__}: {exc}"


def plot_results(out_dir, fixation_off, ntk_trace, checkpoint, ntk_error):
    out_dir.mkdir(parents=True, exist_ok=True)
    ntk_norm = np.sqrt(np.maximum(ntk_trace, 0.0))
    peak_i = int(np.nanargmax(ntk_norm))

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

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), constrained_layout=True)
    ax = axes[0]
    ax.plot(fixation_off, ntk_norm, color="#c53030", lw=3.0, label=gentk_label)
    ax.axvline(fixation_off[peak_i], color="0.2", ls="--", lw=1.5, alpha=0.8)
    ax.set_xlabel("Fixation off interpolation")
    ax.set_ylabel(gentk_label)
    ax.set_title("Trajectory GeNTK sensitivity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)

    ax = axes[1]
    ax.semilogy(fixation_off, np.maximum(ntk_trace, 1e-12), color="#2f855a", lw=3.0)
    ax.axvline(fixation_off[peak_i], color="0.2", ls="--", lw=1.5, alpha=0.8)
    ax.set_xlabel("Fixation off interpolation")
    ax.set_ylabel(r"$\mathrm{Tr}(\mathrm{GeNTK})$")
    ax.set_title("Raw implicit GeNTK trace")
    ax.grid(alpha=0.22)

    fig.suptitle(f"MemoryPro actual trajectory GeNTK sensitivity\n{Path(checkpoint).name}", y=1.07, fontsize=16)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"memorypro_trajectory_theta_gain.{ext}", dpi=220, bbox_inches="tight")
    close_or_show(plt, fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    if np.all(np.isnan(ntk_trace)):
        ax.text(0.5, 0.5, f"NTK trace unavailable\n{ntk_error}", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.plot(fixation_off, ntk_trace, color="#2f855a", lw=3.0)
        ax.set_xlabel("Fixation off interpolation")
        ax.set_ylabel(r"$\mathrm{Tr}(\mathrm{GeNTK})$")
        ax.set_title("Trajectory GeNTK trace")
        ax.grid(alpha=0.22)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"memorypro_trajectory_ntk_trace.{ext}", dpi=220, bbox_inches="tight")
    close_or_show(plt, fig)


def main():
    parser = argparse.ArgumentParser(description="MemoryPro actual trajectory theta sensitivity under fixation interpolation.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-theta", type=int, default=96)
    parser.add_argument("--n-fix", type=int, default=61)
    parser.add_argument(
        "--fixation-grid",
        default="",
        help="comma-separated fixation-off values; overrides --n-fix when provided",
    )
    parser.add_argument("--mod", type=int, default=1)
    parser.add_argument("--seed", type=int, default=124457)
    parser.add_argument("--ntk-nsamp", type=int, default=50)
    parser.add_argument("--trace-method", default="hutchpp", choices=["hutchpp", "operator"])
    add_show_arg(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    _, hp, model = load_checkpoint(args.checkpoint, device)
    theta = np.linspace(0.0, 2.0 * np.pi, args.n_theta, endpoint=False, dtype=np.float32)
    if args.fixation_grid.strip():
        fixation_off = np.array([float(x) for x in args.fixation_grid.split(",") if x.strip()], dtype=np.float32)
    else:
        fixation_off = np.linspace(0.0, 1.0, args.n_fix, dtype=np.float32)

    h_grid = []
    ntk_trace = np.full(len(fixation_off), np.nan, dtype="float32")
    ntk_error = ""
    trial0 = None
    print(f"checkpoint: {args.checkpoint}", flush=True)
    print(f"device: {device}", flush=True)
    print(f"rolling out {args.n_theta} theta values over {args.n_fix} fixation levels", flush=True)
    for i, off in enumerate(fixation_off):
        trial, x_np = make_inputs_for_fixation(hp, theta, float(off), args.n_theta, args.seed, args.mod)
        if trial0 is None:
            trial0 = trial
        h_np, x_torch = rollout_hidden(model, x_np, device)
        h_grid.append(h_np)
        if args.trace_method == "operator":
            with torch.no_grad():
                hidden_torch = torch.as_tensor(h_np, dtype=torch.float32, device=device)
            ntk_trace[i], ntk_error = maybe_ntk_trace(model, x_torch, hidden_torch, args.ntk_nsamp)
        else:
            hidden_torch = torch.as_tensor(h_np, dtype=torch.float32, device=device)
            tr = implicit_ntk_trace(model, x_torch, hidden_torch, args.ntk_nsamp)
            ntk_trace[i] = float(tr.detach().cpu())
        print(
            f"fix off {off:5.3f}: max ||h||={np.linalg.norm(h_np, axis=2).max():.3f}, "
            f"sqrt(trace)={np.sqrt(max(float(ntk_trace[i]), 0.0)):.4g}",
            flush=True,
        )

    h_grid = np.stack(h_grid).astype("float32")
    if args.out_dir is None:
        args.out_dir = infer_run_dir(args.checkpoint) / "figures_fps_bifs" / "memorypro_trajectory_theta_gain"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "memorypro_trajectory_theta_gain.npz",
        checkpoint=str(args.checkpoint),
        theta=theta,
        fixation_off=fixation_off,
        h=h_grid,
        ntk_trace=ntk_trace,
        ntk_norm=np.sqrt(np.maximum(ntk_trace, 0.0)),
        trace_method=args.trace_method,
        ntk_error=ntk_error,
        epochs=np.array(str(trial0.epochs), dtype=object),
    )
    plot_results(args.out_dir, fixation_off, ntk_trace, args.checkpoint, ntk_error)
    peak_i = int(np.nanargmax(ntk_trace))
    print(f"saved: {args.out_dir}", flush=True)
    print(f"peak trajectory ||dh/dtheta||_F at fixation_off={fixation_off[peak_i]:.4f}", flush=True)
    if ntk_error:
        print(f"ntk.trace unavailable: {ntk_error}", flush=True)


if __name__ == "__main__":
    main()
