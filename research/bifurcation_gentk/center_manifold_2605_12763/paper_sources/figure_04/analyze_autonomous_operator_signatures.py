"""Matrix-free operator tests for the autonomous fixed-point/orbit experiment.

This analysis acts on the full hidden-state trajectory, not only the fixed 2D
readout.  It reuses the saved equal-joint checkpoint chain and estimates the
singular spectrum of D_theta h with JVP/VJP products.  The outputs directly
implement the measurable criteria in the manuscript:

* operator norm, trace-based effective rank, and dominant-field Schmidt rank;
* projected task errors and their predicted instantaneous loss changes;
* exact task compatibility, spectral separation, and latent distortion.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import PAIR_COLORS, setup  # noqa: E402
from analyze_autonomous_adjoint_curriculum import (  # noqa: E402
    diagnostic_indices,
    latent_pr,
)
from analyze_autonomous_bifurcation_continuation import (  # noqa: E402
    load_checkpoint_chain,
)
from continue_autonomous_joint_to_500k import load_history  # noqa: E402
from make_autonomous_bifurcation_240k_highres import model_at_step  # noqa: E402
from train_original import rollout  # noqa: E402


FP_COLOR, ORBIT_COLOR = PAIR_COLORS
DEFAULT_EXPERIMENT = Path(
    "data/paired_motifs_autonomous_ic_2d_n64_T32_seed0")
DEFAULT_STEPS = (
    "0,5000,5400,5500,6000,8800,50000,52000,53000,55000,75000,"
    "99999,141328,150000,200000,228000,250000,350000,398000,"
    "400000,500000,1000000,1999999")


def parameter_vector(W, b):
    return torch.cat([W.reshape(-1), b.reshape(-1)])


def split_parameter_vector(vector, n):
    return vector[: n * n].reshape(n, n), vector[n * n:]


def task_errors(H, target, fp_mask):
    """Return full-state gradients of each task MSE."""
    errors = []
    for mask in (fp_mask, ~fp_mask):
        error = torch.zeros_like(H)
        count = int(mask.sum()) * H.shape[1] * 2
        error[mask, :, :2] = (
            2.0 * (H[mask, :, :2] - target[mask, :, :2]) / count)
        errors.append(error)
    return errors


def latent_participation_ratio(H):
    return latent_pr(H.detach())


def randomized_operator_diagnostic(
        record, context, indices, rank, power_iters, trace_probes, device,
        random_seed, learning_rate):
    W = torch.as_tensor(
        record["W"], dtype=torch.float32, device=device).requires_grad_(True)
    b = torch.as_tensor(
        record["b"], dtype=torch.float32, device=device).requires_grad_(True)
    h0 = context["h0"][indices].float().to(device)
    target = context["target"][indices].float().to(device)
    all_fp = context["fp_mask"].numpy().astype(bool)
    fp_mask = torch.as_tensor(all_fp[indices], dtype=torch.bool, device=device)
    T, n = target.shape[1], W.shape[0]
    p = n * n + n

    def state_trajectory(W_, b_):
        return rollout(W_, h0, T, b=b_)

    H, pullback = torch.func.vjp(state_trajectory, W, b)

    def apply_j(vector):
        dW, db = split_parameter_vector(vector, n)
        _, tangent = torch.func.jvp(
            state_trajectory, (W, b), (dW, db))
        return tangent.reshape(-1)

    def apply_jt(vector):
        gW, gb = pullback(vector.reshape_as(H))
        return parameter_vector(gW, gb)

    def apply_j_block(V):
        return torch.stack([apply_j(V[:, k]) for k in range(V.shape[1])], 1)

    def apply_jt_block(U):
        return torch.stack([
            apply_jt(U[:, k]) for k in range(U.shape[1])], 1)

    generator = torch.Generator(device=device)
    generator.manual_seed(int(random_seed))
    V = torch.randn(p, rank, generator=generator, device=device)
    V = torch.linalg.qr(V, mode="reduced").Q
    for _ in range(power_iters):
        U = torch.linalg.qr(apply_j_block(V), mode="reduced").Q
        V = torch.linalg.qr(apply_jt_block(U), mode="reduced").Q
    Y = apply_j_block(V)
    U0, R = torch.linalg.qr(Y, mode="reduced")
    Ur, singular, Vhr = torch.linalg.svd(R, full_matrices=False)
    U = U0 @ Ur
    V = V @ Vhr.T
    eigenvalues = singular.square()

    # Deflate the explicitly computed right-singular subspace before
    # Hutchinson estimation.  Adding the known leading eigenvalues back makes
    # the trace estimate substantially lower variance and prevents a noisy
    # estimate from falling below the resolved leading spectrum.
    trace_samples, trace2_samples = [], []
    for _ in range(trace_probes):
        z = torch.randint(
            0, 2, (p,), generator=generator, device=device,
            dtype=torch.int8).float().mul_(2).sub_(1)
        z = z - V @ (V.T @ z)
        jz = apply_j(z)
        trace_samples.append(float(jz.square().sum().detach().cpu()))
        kpz = apply_jt(jz)
        trace2_samples.append(float(kpz.square().sum().detach().cpu()))
    resolved_trace = float(eigenvalues.sum().detach().cpu())
    resolved_trace2 = float(eigenvalues.square().sum().detach().cpu())
    trace_K = resolved_trace + float(np.mean(trace_samples))
    trace_K2 = resolved_trace2 + float(np.mean(trace2_samples))
    effective_rank = max(trace_K * trace_K / max(trace_K2, 1e-30), 1.0)

    e_fp, e_orbit = task_errors(H, target, fp_mask)
    e = [e_fp.reshape(-1), e_orbit.reshape(-1)]
    a = torch.stack([U.T @ item for item in e], 1)
    q = eigenvalues[:, None].square() * a.square()
    task_gradients = [apply_jt(item) for item in e]
    compatibility = torch.stack([
        torch.stack([torch.dot(left, right) for right in task_gradients])
        for left in task_gradients])
    total_gradient = 0.5 * (task_gradients[0] + task_gradients[1])
    exact_rates = torch.stack([
        -torch.dot(item, total_gradient) for item in task_gradients])
    rank1_rates = -0.5 * eigenvalues[0] * a[0] * a[0].sum()
    total_dW, total_db = split_parameter_vector(total_gradient, n)
    with torch.no_grad():
        H_after = rollout(
            W - learning_rate * total_dW, h0, T,
            b=b - learning_rate * total_db)
        one_step_losses = torch.stack([
            (
                H_after[mask, :, :2] - target[mask, :, :2]
            ).square().mean()
            for mask in (fp_mask, ~fp_mask)])
        current_subset_losses = torch.stack([
            (H[mask, :, :2] - target[mask, :, :2]).square().mean()
            for mask in (fp_mask, ~fp_mask)])
        one_step_delta = one_step_losses - current_subset_losses

    dominant = U[:, 0].reshape(H.shape)
    one_step_state_change = H_after - H
    one_step_state_change_alignment = (
        torch.abs(torch.sum(one_step_state_change * dominant))
        / (
            torch.linalg.vector_norm(one_step_state_change)
            * torch.linalg.vector_norm(dominant)
        ).clamp_min(1e-30))
    field_singular = torch.linalg.svdvals(dominant.reshape(-1, n))
    field_energy = field_singular.square()
    field_pr = (
        field_energy.sum().square()
        / field_energy.square().sum().clamp_min(1e-30))
    full_h0 = context["h0"].float().to(device)
    with torch.no_grad():
        full_H = rollout(W, full_h0, T, b=b)
        full_target = context["target"].float().to(device)
        full_fp = context["fp_mask"].to(device)
        losses = torch.stack([
            (full_H[mask, :, :2] - full_target[mask, :, :2]).square().mean()
            for mask in (full_fp, ~full_fp)])
        centered = full_H.reshape(-1, n)
        centered = centered - centered.mean(0, keepdim=True)
        hidden_singular = torch.linalg.svdvals(centered)
        hidden_energy = hidden_singular.square()

    row = {
        "step": int(record["step"]),
        "interpolated": int(bool(record.get("interpolated", False))),
        "loss_fp": float(losses[0].cpu()),
        "loss_orbit": float(losses[1].cpu()),
        "operator_norm": float(singular[0].detach().cpu()),
        "kernel_lambda_1": float(eigenvalues[0].detach().cpu()),
        "kernel_trace": trace_K,
        "kernel_trace2": trace_K2,
        "operator_effective_rank": effective_rank,
        "lambda1_trace_fraction": float(
            eigenvalues[0].detach().cpu()) / max(trace_K, 1e-30),
        "kernel_spectral_gap": float(
            eigenvalues[0].detach().cpu()
            / eigenvalues[1].clamp_min(1e-30).detach().cpu()),
        "field_schmidt_rank_pr": float(field_pr.detach().cpu()),
        "field_top1_energy_fraction": float(
            field_energy[0] / field_energy.sum().clamp_min(1e-30)),
        "field_top2_energy_fraction": float(
            field_energy[:2].sum() / field_energy.sum().clamp_min(1e-30)),
        "latent_participation_ratio": latent_participation_ratio(full_H),
        "latent_top1_variance_fraction": float(
            hidden_energy[0] / hidden_energy.sum().clamp_min(1e-30)),
        "latent_top2_variance_fraction": float(
            hidden_energy[:2].sum() / hidden_energy.sum().clamp_min(1e-30)),
        "spectral_radius_W": float(
            torch.linalg.eigvals(W).abs().max().detach().cpu()),
        "a_1_fp": float(a[0, 0].detach().cpu()),
        "a_1_orbit": float(a[0, 1].detach().cpu()),
        "q_1_fp": float(q[0, 0].detach().cpu()),
        "q_1_orbit": float(q[0, 1].detach().cpu()),
        "exact_rate_fp": float(exact_rates[0].detach().cpu()),
        "exact_rate_orbit": float(exact_rates[1].detach().cpu()),
        "rank1_rate_fp": float(rank1_rates[0].detach().cpu()),
        "rank1_rate_orbit": float(rank1_rates[1].detach().cpu()),
        "one_step_delta_fp": float(one_step_delta[0].detach().cpu()),
        "one_step_delta_orbit": float(one_step_delta[1].detach().cpu()),
        "one_step_state_change_alignment": float(
            one_step_state_change_alignment.detach().cpu()),
        "compatibility_fp_fp": float(compatibility[0, 0].detach().cpu()),
        "compatibility_fp_orbit": float(compatibility[0, 1].detach().cpu()),
        "compatibility_orbit_orbit": float(
            compatibility[1, 1].detach().cpu()),
        "gradient_norm_fp": float(task_gradients[0].norm().detach().cpu()),
        "gradient_norm_orbit": float(
            task_gradients[1].norm().detach().cpu()),
    }
    for k in range(rank):
        row[f"lambda_{k + 1}"] = float(eigenvalues[k].detach().cpu())
        row[f"a_{k + 1}_fp"] = float(a[k, 0].detach().cpu())
        row[f"a_{k + 1}_orbit"] = float(a[k, 1].detach().cpu())
        row[f"q_{k + 1}_fp"] = float(q[k, 0].detach().cpu())
        row[f"q_{k + 1}_orbit"] = float(q[k, 1].detach().cpu())
    arrays = {
        "singular_values": singular.detach().cpu().numpy(),
        "kernel_eigenvalues": eigenvalues.detach().cpu().numpy(),
        "dominant_field": dominant.detach().cpu().numpy(),
        "dominant_field_singular_values": (
            field_singular.detach().cpu().numpy()),
        "task_projections": a.detach().cpu().numpy(),
        "task_mode_usage": q.detach().cpu().numpy(),
        "right_singular_vectors": V.detach().cpu().numpy(),
        "hidden_trajectory_singular_values": (
            hidden_singular.detach().cpu().numpy()),
    }
    return row, arrays


def observed_loss_rates(row, history):
    steps = history["step"].astype(int)
    index = int(np.searchsorted(steps, row["step"], side="right") - 1)
    if index < 0 or index >= len(steps) - 1:
        return np.nan, np.nan, np.nan
    dt = float(steps[index + 1] - steps[index])
    if dt <= 0:
        return np.nan, np.nan, np.nan
    return (
        float((history["loss_task_fp"][index + 1]
               - history["loss_task_fp"][index]) / dt),
        float((history["loss_task_orbit"][index + 1]
               - history["loss_task_orbit"][index]) / dt),
        dt,
    )


def checkpoint_records(directory):
    records = []
    for path in sorted(directory.glob("step_*.pt")):
        match = re.search(r"step_(\d+)\.pt$", path.name)
        if match is None:
            continue
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False)
        records.append({
            "step": int(match.group(1)),
            "path": path,
            "W": checkpoint["W"].double().numpy(),
            "b": checkpoint["b"].double().numpy(),
        })
    return records


def automatic_large_loss_events(history, log_change_threshold=.5, gap=2000):
    """Cluster large logged loss changes and select each episode maximum."""
    fp = np.diff(np.log(np.maximum(history["loss_task_fp"], 1e-30)))
    orbit = np.diff(np.log(np.maximum(history["loss_task_orbit"], 1e-30)))
    magnitude = np.maximum(np.abs(fp), np.abs(orbit))
    candidates = np.flatnonzero(magnitude >= log_change_threshold)
    episodes = []
    for index in candidates:
        event_step = int(history["step"][index + 1])
        if not episodes or event_step - episodes[-1][-1]["event_step"] > gap:
            episodes.append([])
        episodes[-1].append({
            "analysis_step": int(history["step"][index]),
            "event_step": event_step,
            "fp_log_change": float(fp[index]),
            "orbit_log_change": float(orbit[index]),
            "maximum_absolute_log_change": float(magnitude[index]),
        })
    selected = [
        max(episode, key=lambda item: item["maximum_absolute_log_change"])
        for episode in episodes]
    return selected


def add_state_change_alignment(row, arrays, record, next_record, context, indices):
    if next_record is None:
        row["state_change_alignment"] = np.nan
        row["state_change_step_span"] = np.nan
        return
    h0 = context["h0"][indices].float()
    T = context["target"].shape[1]
    W0 = torch.as_tensor(record["W"], dtype=torch.float32)
    b0 = torch.as_tensor(record["b"], dtype=torch.float32)
    W1 = torch.as_tensor(next_record["W"], dtype=torch.float32)
    b1 = torch.as_tensor(next_record["b"], dtype=torch.float32)
    with torch.no_grad():
        delta = (
            rollout(W1, h0, T, b=b1) - rollout(W0, h0, T, b=b0)
        ).numpy()
    field = arrays["dominant_field"]
    row["state_change_alignment"] = float(
        abs(np.vdot(delta, field))
        / max(np.linalg.norm(delta) * np.linalg.norm(field), 1e-30))
    row["state_change_step_span"] = int(next_record["step"] - record["step"])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signed_agreement(predicted, observed):
    if not np.isfinite(predicted) or not np.isfinite(observed):
        return np.nan
    return float(np.sign(predicted) == np.sign(observed))


def event_lines(ax):
    events = [
        (5444, "FP fold"), (8800, "FP acquired"), (52649, "NS"),
        (141328, "second fold"), (398000, "orbit acquired")]
    for step, _ in events:
        ax.axvline(step, color=".76", lw=.65, zorder=0)


def save_time_figure(fig, axes, output, stem):
    maximum = max(
        np.max(line.get_xdata())
        for ax in np.ravel(axes) for line in ax.lines
        if len(line.get_xdata()))
    for suffix, scale in (("linear_x", "linear"), ("log_x", "symlog")):
        for ax in np.ravel(axes):
            ax.set_xscale(scale, linthresh=5000) if scale == "symlog" else (
                ax.set_xscale("linear"))
            ax.set_xlim(0, maximum)
        fig.tight_layout(rect=(0, 0, 1, .96))
        fig.savefig(
            output / f"{stem}_{suffix}.png", dpi=350, bbox_inches="tight")
        fig.savefig(output / f"{stem}_{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures(rows, output):
    setup()
    step = np.array([r["step"] for r in rows])
    fp = np.array([r["loss_fp"] for r in rows])
    orbit = np.array([r["loss_orbit"] for r in rows])
    norm = np.array([r["operator_norm"] for r in rows])
    rank = np.array([r["operator_effective_rank"] for r in rows])
    top1 = np.array([r["field_top1_energy_fraction"] for r in rows])
    top2 = np.array([r["field_top2_energy_fraction"] for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), sharex=True)
    ax = axes[0, 0]
    ax.semilogy(step, fp, "o-", ms=3, color=FP_COLOR, label="fixed point")
    ax.semilogy(step, orbit, "o-", ms=3, color=ORBIT_COLOR, label="orbit")
    ax.set(ylabel="task MSE", title="a  Learning events")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    ax.plot(step, norm, "o-", ms=3, color="#3b5166")
    ax.set(ylabel=r"$\|D_\theta h\|_2$", title="b  Operator norm")
    ax = axes[1, 0]
    ax.plot(step, rank, "o-", ms=3, color="#76558b")
    ax.axhline(1, color=".6", ls=":", lw=.8)
    ax.set(
        xlabel="SGD step", ylabel="effective rank",
        title="c  Trace-based effective rank")
    ax = axes[1, 1]
    ax.plot(step, top1, "o-", ms=3, label="first state direction")
    ax.plot(step, top2, "o-", ms=3, label="first two state directions")
    ax.set(
        xlabel="SGD step", ylabel="fraction of field energy", ylim=(0, 1.04),
        title="d  Dominant-field state rank")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        event_lines(ax)
        ax.grid(alpha=.13)
    fig.suptitle("Hidden-state learning operator across training", y=.995)
    fig.tight_layout()
    save_time_figure(fig, axes, output, "01_operator_signatures")

    exact_fp = np.array([r["exact_rate_fp"] for r in rows])
    exact_orbit = np.array([r["exact_rate_orbit"] for r in rows])
    approx_fp = np.array([r["rank1_rate_fp"] for r in rows])
    approx_orbit = np.array([r["rank1_rate_orbit"] for r in rows])
    observed_fp = np.array([r["one_step_delta_fp"] for r in rows])
    observed_orbit = np.array([r["one_step_delta_orbit"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4))
    ax = axes[0, 0]
    ax.plot(step, np.abs([r["a_1_fp"] for r in rows]), "o-", ms=3,
            color=FP_COLOR, label="fixed point")
    ax.plot(step, np.abs([r["a_1_orbit"] for r in rows]), "o-", ms=3,
            color=ORBIT_COLOR, label="orbit")
    ax.set(
        yscale="log", ylabel=r"$|\langle e_m,u_1\rangle|$",
        title="a  Error projection on the leading field")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    ax.plot(step, [r["q_1_fp"] for r in rows], "o-", ms=3,
            color=FP_COLOR, label="fixed point")
    ax.plot(step, [r["q_1_orbit"] for r in rows], "o-", ms=3,
            color=ORBIT_COLOR, label="orbit")
    ax.plot(step, [r["q_1_joint"] for r in rows], "o--", ms=2.5,
            lw=1, color=".25", label="equal-joint error")
    ax.set(
        yscale="log", xlabel="SGD step", ylabel=r"$q_{1,m}$",
        title="b  Leading-mode usage")
    ax.legend(frameon=False, fontsize=8)
    finite = np.isfinite(observed_fp)
    ax = axes[0, 1]
    predicted_fp = -.002 * exact_fp
    predicted_orbit = -.002 * exact_orbit
    ax.scatter(predicted_fp[finite], -observed_fp[finite], s=25,
               color=FP_COLOR, label="fixed point")
    ax.scatter(predicted_orbit[finite], -observed_orbit[finite], s=25,
               color=ORBIT_COLOR, marker="s", label="orbit")
    ax.axhline(0, color=".6", lw=.7); ax.axvline(0, color=".6", lw=.7)
    comparison_extent = np.nanmax(np.abs(np.concatenate([
        predicted_fp, predicted_orbit, observed_fp, observed_orbit])))
    ax.plot(
        [-comparison_extent, comparison_extent],
        [-comparison_extent, comparison_extent],
        color=".6", ls="--", lw=.8)
    ax.set(
        xscale="symlog", yscale="symlog",
        xlabel="first-order predicted loss decrease",
        ylabel="actual loss decrease after one SGD update",
        title="c  Local prediction and one-step change")
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_yscale("symlog", linthresh=1e-6)
    comparison_ticks = [-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1]
    ax.set_xticks(comparison_ticks)
    ax.set_yticks(comparison_ticks)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    values = np.concatenate([exact_fp, exact_orbit])
    approximations = np.concatenate([approx_fp, approx_orbit])
    ax.scatter(values, approximations, s=22, color="#495968")
    extent = np.nanmax(np.abs(np.concatenate([values, approximations])))
    ax.plot([-extent, extent], [-extent, extent], color=".55", ls="--", lw=.8)
    ax.set(
        xscale="symlog", yscale="symlog",
        xlabel="exact kernel loss rate", ylabel="rank-one estimate",
        title="d  Accuracy of the leading-field approximation")
    for ax in axes[:, 0]:
        event_lines(ax)
        ax.grid(alpha=.13)
    for ax in axes[:, 1]:
        ax.grid(alpha=.13)
    fig.suptitle("Projected errors and task-wise loss changes", y=.995)
    fig.tight_layout()
    # Only the left column uses training time; save once without rescaling.
    fig.savefig(
        output / "02_projected_errors_and_loss_changes.png",
        dpi=350, bbox_inches="tight")
    fig.savefig(
        output / "02_projected_errors_and_loss_changes.pdf",
        bbox_inches="tight")
    for ax in axes[:, 0]:
        ax.set_xscale("symlog", linthresh=5000)
        ax.set_xlim(0, step.max())
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(
        output / "02_projected_errors_and_loss_changes_log_x.png",
        dpi=350, bbox_inches="tight")
    fig.savefig(
        output / "02_projected_errors_and_loss_changes_log_x.pdf",
        bbox_inches="tight")
    plt.close(fig)

    gap = np.array([r["kernel_spectral_gap"] for r in rows])
    pr = np.array([r["latent_participation_ratio"] for r in rows])
    align = np.array([
        r["one_step_state_change_alignment"] for r in rows])
    cross = np.array([r["compatibility_fp_orbit"] for r in rows])
    self_scale = np.sqrt(
        np.array([r["compatibility_fp_fp"] for r in rows])
        * np.array([r["compatibility_orbit_orbit"] for r in rows]))
    normalized_cross = cross / np.maximum(self_scale, 1e-30)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), sharex=True)
    axes[0, 0].semilogy(step, gap, "o-", ms=3, color="#5d4b78")
    axes[0, 0].set(
        ylabel=r"$\lambda_1/\lambda_2$",
        title="a  Separation of the leading kernel mode")
    axes[0, 1].plot(step, normalized_cross, "o-", ms=3, color="#aa6c39")
    axes[0, 1].axhline(0, color=".6", lw=.7)
    axes[0, 1].set(
        ylabel="normalized cross-task gradient product",
        title="b  Task compatibility")
    axes[1, 0].plot(
        step, pr, "o-", ms=3, color="#287b72",
        label="participation ratio")
    geometry_axis = axes[1, 0].twinx()
    geometry_axis.plot(
        step, [r["latent_top1_variance_fraction"] for r in rows],
        "s--", ms=2.5, lw=1, color="#9b6f3c",
        label="leading variance fraction")
    axes[1, 0].set(
        xlabel="SGD step", ylabel="participation ratio",
        title="c  Hidden-state dimensionality")
    geometry_axis.set_ylabel("leading variance fraction", color="#9b6f3c")
    geometry_axis.tick_params(axis="y", colors="#9b6f3c")
    axes[1, 1].plot(step, align, "o-", ms=3, color="#4b6f9d")
    axes[1, 1].set(
        xlabel="SGD step", ylabel=r"$|\cos(\Delta h,u_1)|$", ylim=(-.02, 1.02),
        title="d  State change along the leading field")
    for ax in axes.flat:
        event_lines(ax)
        ax.grid(alpha=.13)
    fig.suptitle("Spectral separation and hidden-state geometry", y=.995)
    fig.tight_layout()
    save_time_figure(fig, axes, output, "03_slowdown_and_geometry")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--steps", default=DEFAULT_STEPS)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--auto-large-events", action="store_true",
        help=(
            "Analyze the checkpoint before every automatically clustered "
            "large logged loss event instead of --steps."))
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--power-iters", type=int, default=4)
    parser.add_argument("--trace-probes", type=int, default=32)
    parser.add_argument(
        "--balanced-subset", action="store_true",
        help="Use the legacy balanced 16-IC subset instead of all 32 ICs.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    experiment = args.experiment
    output = args.output_dir or experiment / "paper_testable_criteria"
    figures = output / "figures"
    cache = output / "operator_cache"
    figures.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu")

    context = torch.load(
        experiment / "run_context.pt", map_location="cpu",
        weights_only=False)
    indices = (
        diagnostic_indices(context) if args.balanced_subset
        else np.arange(len(context["h0"]), dtype=int))
    records = load_checkpoint_chain(experiment)
    if args.checkpoint_dir:
        by_step = {record["step"]: record for record in records}
        by_step.update({
            record["step"]: record
            for record in checkpoint_records(args.checkpoint_dir)})
        records = [by_step[step] for step in sorted(by_step)]
    history = load_history(
        experiment / "long_2m/equal_joint_continued_from_500k")
    large_events = (
        automatic_large_loss_events(history) if args.auto_large_events else [])
    requested = (
        sorted({item["analysis_step"] for item in large_events})
        if args.auto_large_events
        else sorted(set(map(int, args.steps.split(",")))))
    if large_events:
        write_csv(output / "large_loss_event_definitions.csv", large_events)
    selected = [model_at_step(records, step) for step in requested]

    rows = []
    for position, record in enumerate(selected):
        step = int(record["step"])
        stem = f"step_{step:07d}"
        json_path, npz_path = cache / f"{stem}.json", cache / f"{stem}.npz"
        if json_path.exists() and npz_path.exists() and not args.force:
            row = json.loads(json_path.read_text())
            arrays = dict(np.load(npz_path))
            print(f"loaded cached operator diagnostic at {step:,}", flush=True)
        else:
            print(f"analyzing full-state operator at {step:,}", flush=True)
            row, arrays = randomized_operator_diagnostic(
                record, context, indices, args.rank, args.power_iters,
                args.trace_probes, device, 1701 + step, learning_rate=.002)
            json_path.write_text(json.dumps(row, indent=2))
            np.savez_compressed(npz_path, **arrays)
        next_record = selected[position + 1] if position + 1 < len(selected) else None
        add_state_change_alignment(
            row, arrays, record, next_record, context, indices)
        observed_fp, observed_orbit, observed_span = observed_loss_rates(
            row, history)
        row.update({
            "observed_rate_fp": observed_fp,
            "observed_rate_orbit": observed_orbit,
            "observed_rate_step_span": observed_span,
            "sign_agreement_exact_fp": signed_agreement(
                row["exact_rate_fp"], observed_fp),
            "sign_agreement_exact_orbit": signed_agreement(
                row["exact_rate_orbit"], observed_orbit),
            "sign_agreement_rank1_fp": signed_agreement(
                row["rank1_rate_fp"], observed_fp),
            "sign_agreement_rank1_orbit": signed_agreement(
                row["rank1_rate_orbit"], observed_orbit),
            "sign_agreement_exact_one_step_fp": signed_agreement(
                row["exact_rate_fp"], row["one_step_delta_fp"]),
            "sign_agreement_exact_one_step_orbit": signed_agreement(
                row["exact_rate_orbit"], row["one_step_delta_orbit"]),
            "sign_agreement_rank1_one_step_fp": signed_agreement(
                row["rank1_rate_fp"], row["one_step_delta_fp"]),
            "sign_agreement_rank1_one_step_orbit": signed_agreement(
                row["rank1_rate_orbit"], row["one_step_delta_orbit"]),
        })
        for k in range(1, args.rank + 1):
            joint_projection = .5 * (
                row[f"a_{k}_fp"] + row[f"a_{k}_orbit"])
            joint_usage = row[f"lambda_{k}"] ** 2 * joint_projection ** 2
            task_usage = row[f"q_{k}_fp"] + row[f"q_{k}_orbit"]
            row[f"a_{k}_joint"] = joint_projection
            row[f"q_{k}_joint"] = joint_usage
            row[f"joint_alignment_fraction_{k}"] = (
                joint_usage / max(.5 * task_usage, 1e-30))
        rows.append(row)

    rows.sort(key=lambda item: item["step"])
    write_csv(output / "operator_checkpoint_metrics.csv", rows)
    make_figures(rows, figures)
    finite = lambda key: [
        r[key] for r in rows if np.isfinite(r.get(key, np.nan))]
    summary = {
        "experiment": str(experiment),
        "evaluation_set": {
            "n_initial_conditions": int(len(indices)),
            "composition": (
                "all training initial conditions" if not args.balanced_subset
                else "four ICs near each fixed point and one radius at each "
                "of eight orbit phases"),
            "trajectory_length": int(context["target"].shape[1]),
            "state_dimension": int(context["target"].shape[2]),
        },
        "operator": {
            "definition": "D_theta h for the complete hidden trajectory",
            "parameters": "recurrent matrix W and bias b",
            "method": (
                f"matrix-free rank-{args.rank} subspace iteration with "
                f"{args.power_iters} power iterations; {args.trace_probes} "
                "Rademacher probes after deflating the resolved leading "
                "right-singular subspace"),
            "effective_rank": "(tr K)^2 / tr(K^2), K=J J^T",
            "field_partition": "(initial condition, time) by hidden state",
        },
        "task_projection": {
            "a_k_m": "<u_k, gradient_h L_m>",
            "q_k_m": "lambda_k^2 |a_k_m|^2",
            "q_k_joint": (
                "lambda_k^2 |0.5 a_k_fp + 0.5 a_k_orbit|^2"),
            "exact_rate": (
                "-<gradient_theta L_m, "
                "0.5 gradient_theta L_fp + 0.5 gradient_theta L_orbit>"),
            "rank1_rate": "-0.5 lambda_1 a_1m (a_1fp+a_1orbit)",
            "one_step_delta": (
                "actual change after one vanilla-SGD update at learning rate "
                "0.002, evaluated without mutating the checkpoint"),
            "logged_rate": (
                "forward finite difference of the saved loss log; retained "
                "as a coarser trajectory-scale comparison"),
        },
        "event_steps": {
            "fixed_point_fold": 5444,
            "fixed_point_acquisition": 8800,
            "neimark_sacker": 52649,
            "second_fold": 141328,
            "task_wide_orbit_onset": 228000,
            "orbit_acquisition": 398000,
        },
        "sign_agreement": {
            key: float(np.mean(finite(key))) if finite(key) else None
            for key in (
                "sign_agreement_exact_fp", "sign_agreement_exact_orbit",
                "sign_agreement_rank1_fp", "sign_agreement_rank1_orbit",
                "sign_agreement_exact_one_step_fp",
                "sign_agreement_exact_one_step_orbit",
                "sign_agreement_rank1_one_step_fp",
                "sign_agreement_rank1_one_step_orbit")
        },
        "checkpoint_steps": [r["step"] for r in rows],
        "large_loss_event_rule": (
            {
                "threshold": (
                    "absolute one-interval change in log task loss >= 0.5"),
                "episode_clustering": (
                    "candidate intervals separated by no more than 2,000 "
                    "updates form one episode"),
                "selection": (
                    "the largest absolute log-loss change in each episode"),
                "events": large_events,
            } if args.auto_large_events else None),
        "caveat": (
            "Large-loss analyses use actual dense-replay checkpoints; "
            "trajectory-scale finite differences span one logged interval."
            if args.auto_large_events else
            "Event steps without native snapshots linearly interpolate saved "
            "parameters; one-step changes are evaluated directly at that "
            "parameter state."),
    }
    (output / "operator_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"wrote operator analysis to {output}", flush=True)


if __name__ == "__main__":
    main()
