import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

try:
    from common import set_mpl_defaults
except Exception:
    def set_mpl_defaults(fontsize=14):
        import matplotlib as mpl
        plt.rc("font", size=fontsize)
        plt.rc("axes", titlesize=fontsize + 1)
        plt.rc("axes", labelsize=fontsize)
        plt.rc("xtick", labelsize=fontsize - 1)
        plt.rc("ytick", labelsize=fontsize - 1)
        plt.rc("legend", fontsize=fontsize - 1)
        plt.rc("figure", titlesize=fontsize + 2)
        mpl.rcParams["mathtext.fontset"] = "cm"
        mpl.rcParams["font.family"] = "serif"
        mpl.rcParams["font.serif"] = "DejaVu Serif"
        mpl.rcParams["pdf.fonttype"] = 42
        mpl.rcParams["ps.fonttype"] = 42


# ============================================================
# basic utils
# ============================================================

def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_fig(fig, out_dir, name, show=False, dpi=260):
    fig_dir = ensure_dir(os.path.join(out_dir, "analysis_figures"))
    png_path = os.path.join(fig_dir, name + ".png")
    pdf_path = os.path.join(fig_dir, name + ".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print("saved", png_path)
    print("saved", pdf_path)
    if show:
        plt.show()
    else:
        plt.close(fig)


def panel_letter(ax, s):
    ax.text(
        -0.10, 1.05, s,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


# ============================================================
# loading
# ============================================================

def load_snapshot_index(out_dir):
    snapshot_dir = os.path.join(out_dir, "model_snapshots")
    index_path = os.path.join(snapshot_dir, "snapshot_index.jsonl")
    rows = []
    with open(index_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            row["step"] = int(row["step"])
            path = row.get("path", None)
            if path is None:
                path = os.path.join(snapshot_dir, "snapshot_step_%06d.pt" % row["step"])
            elif not os.path.isabs(path):
                path = os.path.join(snapshot_dir, path)
            row["path"] = path
            rows.append(row)
    return sorted(rows, key=lambda r: r["step"])


def load_all_snapshots(out_dir):
    rows = load_snapshot_index(out_dir)
    snaps = []
    for row in rows:
        snap = safe_torch_load(row["path"])
        snap["step"] = int(snap["step"])
        snap["_path"] = row["path"]
        snaps.append(snap)
    return sorted(snaps, key=lambda s: s["step"])


def load_context(out_dir):
    path = os.path.join(out_dir, "model_snapshots", "run_context.pt")
    if os.path.exists(path):
        return safe_torch_load(path)
    return {}


def nearest_snapshot(snaps, step):
    steps = np.array([int(s["step"]) for s in snaps])
    idx = int(np.argmin(np.abs(steps - step)))
    return idx, snaps[idx]


def snapshot_at_or_near(snaps, step):
    return nearest_snapshot(snaps, step)[1]


# ============================================================
# dynamics helpers
# ============================================================

def map_np(W, h, b):
    return W @ np.tanh(h) + b


def jacobian_at_fp(W, h):
    d = 1.0 - np.tanh(h) ** 2
    return W @ np.diag(d)


def vector_field_readout_plane(W, b, xs, ys):
    n = W.shape[0]
    X, Y = np.meshgrid(xs, ys)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            h = np.zeros(n)
            h[0] = X[i, j]
            h[1] = Y[i, j]
            dh = map_np(W, h, b) - h
            U[i, j] = dh[0]
            V[i, j] = dh[1]
    return X, Y, U, V


def plot_fps(ax, fps):
    for fp in fps:
        p = np.asarray(fp["point"])
        kind = fp.get("kind", "")
        if kind == "stable":
            marker, size = "o", 42
        elif kind == "unstable":
            marker, size = "x", 54
        else:
            marker, size = "s", 34
        ax.scatter(p[0], p[1], marker=marker, s=size, c="k")


def plot_phase_snapshot(ax, snap, title, lim=2.5):
    W = np.asarray(snap["W"], dtype=float)
    b = np.asarray(snap["b"], dtype=float)
    xs = np.linspace(-lim, lim, 31)
    ys = np.linspace(-lim, lim, 31)
    X, Y, U, V = vector_field_readout_plane(W, b, xs, ys)
    speed = np.sqrt(U ** 2 + V ** 2)
    lw = 0.45 + 0.95 * speed / (np.percentile(speed, 90) + 1e-12)
    ax.streamplot(X, Y, U, V, density=1.0, linewidth=lw, arrowsize=0.85)
    plot_fps(ax, snap.get("fps", []))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(r"$h_1$")
    ax.set_ylabel(r"$h_2$")


# ============================================================
# diagnostics
# ============================================================

def extract_snapshot_timeseries(snaps):
    steps = []
    loss = []
    theta_erank = []
    for s in snaps:
        steps.append(int(s["step"]))
        m = s.get("metrics", {})
        loss.append(m.get("loss", np.nan))
        theta_erank.append(m.get("Theta_erank", np.nan))
    return {
        "step": np.array(steps),
        "loss": np.array(loss, dtype=float),
        "Theta_erank": np.array(theta_erank, dtype=float),
    }


def plot_teacher_panel(ax, out_dir):
    root_img = os.path.join(out_dir, "teacher.png")
    if os.path.exists(root_img):
        img = Image.open(root_img).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        ax.set_title("Teacher phase space")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "teacher.png not found", ha="center", va="center")


def plot_spectral_radii_panel(ax, snaps):
    for s in snaps:
        step = int(s["step"])
        W = np.asarray(s["W"], dtype=float)
        for fp in s.get("fps", []):
            h = np.asarray(fp["point"], dtype=float)
            J = jacobian_at_fp(W, h)
            vals = np.linalg.eigvals(J)
            rho = float(np.max(np.abs(vals)))
            ax.scatter(step, rho, s=36)
    ax.axhline(1.0, linestyle="--", linewidth=1.5)
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\rho(Df(h_\star))$")
    ax.set_title("Jacobian spectral radii")
    ax.grid(alpha=0.20)


def plot_loss_panel(ax, ts, bif_step):
    steps = ts["step"]
    loss = ts["loss"]
    if np.isfinite(loss).any():
        ax.plot(steps, loss, linewidth=2.5)
        ax.set_yscale("log")
    ax.axvline(bif_step, linestyle="--", linewidth=1.4)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_title("Training loss")
    ax.grid(alpha=0.25)


def plot_erank_panel(ax, ts, bif_step):
    steps = ts["step"]
    er = ts["Theta_erank"]
    if np.isfinite(er).any():
        ax.plot(steps, er, linewidth=2.5)
    ax.axvline(bif_step, linestyle="--", linewidth=1.4)
    ax.set_xlabel("training step")
    ax.set_ylabel("NTK eff. rank")
    ax.set_title("NTK effective rank")
    ax.grid(alpha=0.25)


# ============================================================
# restricted NTK along learned bifurcation coordinate g
# ============================================================

def rollout_np(W, b, h0, T):
    h = h0.copy()
    hs = []
    for _ in range(T):
        h = np.tanh(h) @ W.T + b
        hs.append(h.copy())
    return np.stack(hs, axis=1)


def flatten_params(W, b):
    return np.concatenate([W.reshape(-1), b.reshape(-1)])


def unflatten_params(theta, n):
    W_size = n * n
    W = theta[:W_size].reshape(n, n)
    b = theta[W_size:W_size + n]
    return W, b


def normalize_direction(Wdir, bdir, eps=1e-12):
    norm = np.sqrt(np.sum(Wdir ** 2) + np.sum(bdir ** 2))
    if norm < eps:
        raise ValueError("Direction has near-zero norm.")
    return Wdir / norm, bdir / norm, norm


def build_sgd_direction(prev_snap, next_snap):
    Wprev = np.asarray(prev_snap["W"], dtype=float)
    bprev = np.asarray(prev_snap["b"], dtype=float)
    Wnext = np.asarray(next_snap["W"], dtype=float)
    bnext = np.asarray(next_snap["b"], dtype=float)
    Wdir = Wnext - Wprev
    bdir = bnext - bprev
    Wdir, bdir, _ = normalize_direction(Wdir, bdir)
    return Wdir, bdir


def get_h0_and_target_from_context(ctx):
    h0 = None
    H_teacher = None
    for k in ["h0", "H0", "initial_conditions", "x0"]:
        if k in ctx:
            h0 = ctx[k]
            break
    for k in ["H_teacher", "teacher_H", "target_H", "Y_teacher"]:
        if k in ctx:
            H_teacher = ctx[k]
            break
    if h0 is None:
        raise KeyError("Could not find h0 in run_context.pt. Available keys: %s" % sorted(list(ctx.keys())))
    if torch.is_tensor(h0):
        h0 = h0.detach().cpu().numpy()
    else:
        h0 = np.asarray(h0)
    if H_teacher is not None:
        if torch.is_tensor(H_teacher):
            H_teacher = H_teacher.detach().cpu().numpy()
        else:
            H_teacher = np.asarray(H_teacher)
    return h0, H_teacher


def continue_branch_one_direction(theta0, dir_theta, n, g_values_ordered, h_start, lambda_start):
    hs = []
    lambdas_tracked = []
    h_prev = h_start.copy()
    lam_prev = lambda_start
    for g in g_values_ordered:
        theta = theta0 + g * dir_theta
        W, b = unflatten_params(theta, n)
        h = h_prev.copy()
        for _ in range(50):
            r = map_np(W, h, b) - h
            A = jacobian_at_fp(W, h) - np.eye(n)
            try:
                delta = np.linalg.solve(A, -r)
            except np.linalg.LinAlgError:
                break
            h = h + delta
            if np.linalg.norm(delta) < 1e-12:
                break
        J = jacobian_at_fp(W, h)
        vals = np.linalg.eigvals(J)
        if lam_prev is None:
            lam_tracked = vals[int(np.argmin(np.abs(vals - 1.0)))]
        else:
            lam_tracked = vals[int(np.argmin(np.abs(vals - lam_prev)))]
        hs.append(h.copy())
        lambdas_tracked.append(lam_tracked)
        h_prev = h.copy()
        lam_prev = lam_tracked
    return {"h": np.array(hs), "lambda_tracked": np.array(lambdas_tracked)}


def continue_critical_branch_bidirectional(theta0, dir_theta, n, g_values, h_start, lambda_start):
    g_values = np.asarray(g_values)
    i0 = int(np.argmin(np.abs(g_values)))
    branch_pos = continue_branch_one_direction(theta0, dir_theta, n, g_values[i0:], h_start, lambda_start)
    branch_neg = continue_branch_one_direction(theta0, dir_theta, n, g_values[i0::-1], h_start, lambda_start)
    out = {}
    for key in branch_pos.keys():
        neg = branch_neg[key][::-1][:-1]
        pos = branch_pos[key]
        out[key] = np.concatenate([neg, pos], axis=0)
    return out


def estimate_g_star(g_values, branch):
    vals = np.real(branch["lambda_tracked"]) - 1.0
    for i in range(len(g_values) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            g0, g1 = g_values[i], g_values[i + 1]
            y0, y1 = vals[i], vals[i + 1]
            return g0 - y0 * (g1 - g0) / (y1 - y0)
    return None


def finite_difference_dH(theta0, dir_theta, n, h0, T, g_values, eps):
    dHs = []
    for g in g_values:
        theta_p = theta0 + (g + eps) * dir_theta
        theta_m = theta0 + (g - eps) * dir_theta
        Wp, bp = unflatten_params(theta_p, n)
        Wm, bm = unflatten_params(theta_m, n)
        Hp = rollout_np(Wp, bp, h0, T)
        Hm = rollout_np(Wm, bm, h0, T)
        dH = (Hp - Hm) / (2.0 * eps)
        dHs.append(dH)
    return np.array(dHs)


def restricted_ntk_norm(dHs):
    vals_readout = []
    for dH in dHs:
        v = dH[:, :, :2].reshape(-1)
        vals_readout.append(float(np.dot(v, v)))
    return np.array(vals_readout)


def choose_critical_fp(snap):
    W = np.asarray(snap["W"], dtype=float)
    best = None
    for k, fp in enumerate(snap.get("fps", [])):
        h = np.asarray(fp["point"], dtype=float)
        J = jacobian_at_fp(W, h)
        vals = np.linalg.eigvals(J)
        idx = int(np.argmin(np.abs(vals - 1.0)))
        lam = vals[idx]
        item = {"fp_index": k, "h": h, "lambda_g": lam, "gap": abs(lam - 1.0)}
        if best is None or item["gap"] < best["gap"]:
            best = item
    return best


def plot_restricted_ntk_panel(ax, g_values, ntk_norm, g_star=None):
    ax.plot(g_values, ntk_norm, linewidth=2.6, label=r"$\Theta_g=(\partial_g H)(\partial_g H)^\top$")
    ax.set_yscale("log")
    ax.set_xlabel(r"bifurcation coordinate $g$")
    ax.set_ylabel("restricted NTK norm")
    ax.set_title(r"Restricted NTK norm $\|\partial_g H\|^2$")
    ax.grid(alpha=0.25)
    ax.axvline(0.0, linestyle="--", linewidth=1.4)
    if g_star is not None:
        ax.axvline(g_star, linestyle=":", linewidth=1.7)
        ymax = np.nanmax(ntk_norm)
        if np.isfinite(ymax):
            ax.text(g_star, ymax * 0.98, r"$g_\ast$", ha="left", va="top")
    ax.legend(loc="upper left", frameon=True)


def compute_restricted_ntk_curve(snaps, ctx, bif_step, g_min, g_max, num_g, fd_eps):
    idx, cur_snap = nearest_snapshot(snaps, bif_step)
    prev_snap = snaps[max(0, idx - 1)]
    next_snap = snaps[min(len(snaps) - 1, idx + 1)]

    W0 = np.asarray(cur_snap["W"], dtype=float)
    b0 = np.asarray(cur_snap["b"], dtype=float)
    n = W0.shape[0]
    theta0 = flatten_params(W0, b0)
    Wdir, bdir = build_sgd_direction(prev_snap, next_snap)
    dir_theta = flatten_params(Wdir, bdir)

    h0, H_teacher = get_h0_and_target_from_context(ctx)
    if H_teacher is not None:
        T = H_teacher.shape[1]
    elif "T" in ctx:
        T = int(ctx["T"])
    else:
        T = 25

    g_values = np.linspace(g_min, g_max, num_g)
    dHs = finite_difference_dH(theta0, dir_theta, n, h0, T, g_values, fd_eps)
    ntk_norm = restricted_ntk_norm(dHs)

    crit = choose_critical_fp(cur_snap)
    branch = continue_critical_branch_bidirectional(theta0, dir_theta, n, g_values, crit["h"], crit["lambda_g"])
    g_star = estimate_g_star(g_values, branch)
    return g_values, ntk_norm, g_star


# ============================================================
# final figure
# ============================================================

def build_merged_figure(out_dir, snaps, ctx, bif_step, g_min, g_max, num_g, fd_eps, show=False, phase_lim=2.5):
    ts = extract_snapshot_timeseries(snaps)
    g_values, ntk_norm, g_star = compute_restricted_ntk_curve(
        snaps=snaps,
        ctx=ctx,
        bif_step=bif_step,
        g_min=g_min,
        g_max=g_max,
        num_g=num_g,
        fd_eps=fd_eps,
    )

    fig = plt.figure(figsize=(15.4, 11.2), constrained_layout=True)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.92, 1.02, 1.18], hspace=0.08)

    # Row 1: current E split into A and B
    row1 = outer[0].subgridspec(1, 2, wspace=0.12)
    axA = fig.add_subplot(row1[0, 0])
    plot_loss_panel(axA, ts, bif_step)
    panel_letter(axA, "A")

    axB = fig.add_subplot(row1[0, 1])
    plot_erank_panel(axB, ts, bif_step)
    panel_letter(axB, "B")

    # Row 2: current A-C become C-E
    row2 = outer[1].subgridspec(1, 3, wspace=0.12)
    axC = fig.add_subplot(row2[0, 0])
    plot_spectral_radii_panel(axC, snaps)
    panel_letter(axC, "C")

    axD = fig.add_subplot(row2[0, 1])
    plot_teacher_panel(axD, out_dir)
    panel_letter(axD, "D")

    axE = fig.add_subplot(row2[0, 2])
    plot_restricted_ntk_panel(axE, g_values, ntk_norm, g_star=g_star)
    panel_letter(axE, "E")

    # Row 3: F becomes G
    row3 = outer[2].subgridspec(1, 5, wspace=0.12)
    phase_steps = [bif_step - 60, bif_step - 20, bif_step, bif_step + 20, bif_step + 80]
    phase_axes = []
    for i, step in enumerate(phase_steps):
        ax = fig.add_subplot(row3[0, i])
        snap = snapshot_at_or_near(snaps, step)
        plot_phase_snapshot(ax, snap, title="step %d" % int(snap["step"]), lim=phase_lim)
        if i > 0:
            ax.set_ylabel("")
        phase_axes.append(ax)
    panel_letter(phase_axes[0], "G")
    phase_axes[2].set_title("Phase-space snapshots around the first bifurcation", pad=22)

    fig.suptitle("Task, training diagnostics, bifurcation formation, and restricted NTK mechanism", y=1.01)
    save_fig(fig, out_dir, "paper_summary_merged_v7", show=show)


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--bif_step", type=int, default=2920)
    parser.add_argument("--g_min", type=float, default=-0.12)
    parser.add_argument("--g_max", type=float, default=0.12)
    parser.add_argument("--num_g", type=int, default=121)
    parser.add_argument("--fd_eps", type=float, default=1e-4)
    parser.add_argument("--phase_lim", type=float, default=2.5)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    set_mpl_defaults(14)
    snaps = load_all_snapshots(args.out_dir)
    ctx = load_context(args.out_dir)

    print("Loaded %d snapshots." % len(snaps))
    print("Building merged paper figure (v7)...")

    build_merged_figure(
        out_dir=args.out_dir,
        snaps=snaps,
        ctx=ctx,
        bif_step=args.bif_step,
        g_min=args.g_min,
        g_max=args.g_max,
        num_g=args.num_g,
        fd_eps=args.fd_eps,
        show=args.show,
        phase_lim=args.phase_lim,
    )


if __name__ == "__main__":
    main()
