"""Materialize the seven-panel autonomous paired-motif Figure 1.

This script deliberately uses only the existing task context, training history,
continuation output, operator measurements, and saved model checkpoints.  It is
the source-driven version of ``behemoth_sketch``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_autonomous_bifurcation_continuation import load_checkpoint_chain
from continue_autonomous_joint_to_500k import load_history


ROOT = Path("data/paired_motifs_autonomous_ic_2d_n64_T32_seed0")
OUTPUT = ROOT / "paper_figure1"

FP_COLOR = "#7B2CBF"
ORBIT_COLOR = "#159D72"
STATE_ONE_COLOR = "#2878B5"
STATE_TWO_COLOR = "#D89000"
GREEN = ORBIT_COLOR
PURPLE = FP_COLOR
GRAY = "#5B5B5B"
LIGHT_GRAY = "#B8B8B8"

FP_ACQUISITION = 8_800
ORBIT_ACQUISITION = 398_000
FIRST_FOLD = 5_443.817
CENTRAL_NS = 52_649.029
SECOND_FOLD = 110_624.115
SNAPSHOT_STEPS = (0, 8_800, 75_000, 150_000, 1_999_999)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 11.2,
        "axes.titlesize": 12.4,
        "axes.labelsize": 11.3,
        "xtick.labelsize": 10.4,
        "ytick.labelsize": 10.4,
        "legend.fontsize": 10.2,
        "axes.linewidth": 0.75,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "legend.frameon": False,
        "legend.handlelength": 2.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def panel_label(ax, label: str, x: float = -0.12, y: float = 1.08) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes, ha="left", va="top",
        fontsize=15, fontweight="bold", clip_on=False)


def clean_axis(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(color="#D3D3D3", alpha=0.30, linewidth=0.55)


def set_training_ticks(ax) -> None:
    ticks = (0, 1_000, 10_000, 100_000, 1_000_000)
    labels = ("0", r"$10^3$", r"$10^4$", r"$10^5$", r"$10^6$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def rollout(W: np.ndarray, b: np.ndarray, h0: np.ndarray,
            steps: int = 120) -> np.ndarray:
    h = np.asarray(h0, dtype=np.float64).copy()
    states = []
    for _ in range(steps):
        h = np.tanh(h) @ W.T + b
        states.append(h.copy())
    return np.stack(states, axis=1)


def plot_task(ax, context: dict) -> None:
    h0 = context["h0"].double().numpy()
    target = context["target"].double().numpy()
    fp_mask = context["fp_mask"].numpy().astype(bool)
    orbit_mask = context["orbit_mask"].numpy().astype(bool)
    fp_indices = np.flatnonzero(fp_mask)
    orbit_indices = np.flatnonzero(orbit_mask)

    for index in (fp_indices[0], fp_indices[len(fp_indices) // 2]):
        path = np.vstack((h0[index, :2], target[index, :, :2]))
        ax.plot(path[:, 0], path[:, 1], color=FP_COLOR, alpha=0.48, lw=1.1)
    for index in orbit_indices[:8:2]:
        path = np.vstack((h0[index, :2], target[index, :, :2]))
        ax.plot(path[:, 0], path[:, 1], color=ORBIT_COLOR, alpha=0.48, lw=1.1)

    points = context["fp_target_points"].double().numpy()
    ax.scatter(
        points[:, 0], points[:, 1], marker="*", s=66, color=FP_COLOR,
        edgecolor="white", linewidth=0.35, zorder=5, label="fixed points")
    radius = float(context["orbit_target_radius"])
    angle = np.linspace(0, 2 * np.pi, 240)
    ax.plot(
        radius * np.cos(angle), radius * np.sin(angle), color=ORBIT_COLOR,
        ls="--", lw=2.0, label="stable orbit")
    ax.set(
        title="Initial condition selects the motif", xlabel="readout 1",
        ylabel="readout 2", xlim=(-1.8, 1.8), ylim=(-1.35, 1.35))
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("N")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)
    panel_label(ax, "A")


def plot_loss(ax) -> None:
    history = load_history(ROOT / "long_2m/equal_joint_continued_from_500k")
    step = np.asarray(history["step"])
    keep = step >= 100
    step = step[keep]
    total = np.asarray(history["loss"])[keep]
    fp = np.asarray(history["loss_task_fp"])[keep]
    orbit = np.asarray(history["loss_task_orbit"])[keep]

    ax.plot(step, total, color="black", lw=2.0, label="total")
    ax.plot(step, fp, color=FP_COLOR, lw=2.15, label="fixed points")
    ax.plot(step, orbit, color=ORBIT_COLOR, lw=2.15, label="orbit")
    ax.axvline(
        FP_ACQUISITION, color=FP_COLOR, ls="--", lw=1.15, alpha=0.58)
    ax.axvline(
        ORBIT_ACQUISITION, color=ORBIT_COLOR, ls="--", lw=1.15, alpha=0.58)

    plateau = Rectangle(
        (5_500, 0.12), 49_500, 0.48, fill=False, edgecolor=GREEN,
        linestyle=(0, (5, 3)), linewidth=1.15, zorder=6)
    ax.add_patch(plateau)
    ax.text(
        np.sqrt(5_500 * 55_000), 0.105, "Slow learning of\nthe second motif",
        ha="center", va="top", color=GREEN, fontsize=10.8,
        fontweight="bold")

    ax.set(
        xscale="log", yscale="log", xlim=(100, 2_100_000),
        ylim=(1e-3, 1.4), title="Joint training", xlabel="SGD step",
        ylabel="MSE")
    ax.legend(frameon=False, loc="lower left")
    clean_axis(ax)
    panel_label(ax, "B", x=-0.07)


def contiguous_sections(frame: pd.DataFrame):
    frame = frame.sort_values("step")
    steps = frame.step.to_numpy()
    stable = frame.stable.to_numpy().astype(bool)
    cuts = np.flatnonzero((np.diff(steps) > 1_000) | (np.diff(stable) != 0)) + 1
    for section in np.split(np.arange(len(frame)), cuts):
        if len(section) > 1:
            yield frame.iloc[section]


def plot_bifurcation(ax) -> None:
    branches = pd.read_csv(
        ROOT / "bifurcation_continuation_full_2m"
        / "fixed_point_branches_first_240k_resolved.csv")
    for _, branch in branches.groupby("branch_id", sort=False):
        for section in contiguous_sections(branch):
            stable = bool(section.stable.iloc[0])
            ax.plot(
                section.step, section.readout_1, color="black",
                ls="-" if stable else "--",
                lw=1.65 if stable else 1.35,
                alpha=0.90 if stable else 0.60, rasterized=True)
    for event in (FIRST_FOLD, CENTRAL_NS, SECOND_FOLD):
        ax.axvline(event, color=GRAY, ls=":", lw=1.0, alpha=0.55)
    handles = [
        Line2D([], [], color="black", lw=1.7, label="stable"),
        Line2D([], [], color="black", lw=1.4, ls="--", label="unstable")]
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=2)
    ax.set(
        title="Fixed-point branches", xlabel="SGD step",
        ylabel="readout 1", xlim=(0, 240_000),
        ylim=(-1.8, 1.8))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: "0" if value == 0 else f"{value / 1_000:.0f}k"))
    clean_axis(ax)
    panel_label(ax, "C")


def light_event_lines(ax) -> None:
    for event in (FIRST_FOLD, FP_ACQUISITION, CENTRAL_NS,
                  SECOND_FOLD, ORBIT_ACQUISITION):
        ax.axvline(event, color=LIGHT_GRAY, lw=0.55, alpha=0.55, zorder=0)


def plot_effective_rank(ax, metrics: pd.DataFrame) -> None:
    ax.plot(
        metrics.step, metrics.operator_effective_rank, "o-", ms=3.0,
        color=PURPLE, lw=1.9)
    ax.axhline(1, color=LIGHT_GRAY, ls=":", lw=0.8)
    light_event_lines(ax)
    ax.set(
        xscale="symlog", xlim=(0, 2_050_000),
        title="Effective rank", xlabel="SGD step", ylabel="effective rank")
    ax.set_xscale("symlog", linthresh=1_000)
    set_training_ticks(ax)
    clean_axis(ax)
    panel_label(ax, "D")


def plot_state_rank(ax, metrics: pd.DataFrame) -> None:
    ax.plot(
        metrics.step, metrics.field_top1_energy_fraction, "o-", ms=2.9,
        color=STATE_ONE_COLOR, lw=1.75, label="first direction")
    ax.plot(
        metrics.step, metrics.field_top2_energy_fraction, "o-", ms=2.9,
        color=STATE_TWO_COLOR, lw=1.75, label="first two directions")
    light_event_lines(ax)
    ax.set_xscale("symlog", linthresh=1_000)
    ax.set(
        xlim=(0, 2_050_000), ylim=(0, 1.04), title="Dominant state directions",
        xlabel="SGD step", ylabel="fraction of field energy")
    set_training_ticks(ax)
    ax.legend(frameon=False, loc="lower left")
    clean_axis(ax)
    panel_label(ax, "E")


def plot_local_prediction(ax, metrics: pd.DataFrame) -> None:
    predicted_fp = -0.002 * metrics.exact_rate_fp.to_numpy()
    predicted_orbit = -0.002 * metrics.exact_rate_orbit.to_numpy()
    actual_fp = -metrics.one_step_delta_fp.to_numpy()
    actual_orbit = -metrics.one_step_delta_orbit.to_numpy()
    finite_fp = np.isfinite(predicted_fp) & np.isfinite(actual_fp)
    finite_orbit = np.isfinite(predicted_orbit) & np.isfinite(actual_orbit)
    values = np.concatenate((
        predicted_fp[finite_fp], predicted_orbit[finite_orbit],
        actual_fp[finite_fp], actual_orbit[finite_orbit]))
    extent = float(np.nanmax(np.abs(values)))
    extent = 10 ** np.ceil(np.log10(extent))

    ax.scatter(
        predicted_fp[finite_fp], actual_fp[finite_fp], s=32, color=FP_COLOR,
        edgecolor="white", linewidth=0.3, label="fixed point", zorder=3)
    ax.scatter(
        predicted_orbit[finite_orbit], actual_orbit[finite_orbit], s=24,
        marker="s", color=ORBIT_COLOR, edgecolor="white", linewidth=0.3,
        label="orbit", zorder=3)
    ax.plot([-extent, extent], [-extent, extent], color=LIGHT_GRAY,
            ls="--", lw=0.9)
    ax.axhline(0, color=LIGHT_GRAY, lw=0.65)
    ax.axvline(0, color=LIGHT_GRAY, lw=0.65)
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set(
        title="Local loss prediction", xlabel="predicted decrease",
        ylabel="observed decrease", xlim=(-extent, extent),
        ylim=(-extent, extent))
    comparison_ticks = (-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1)
    ax.set_xticks(comparison_ticks)
    ax.set_yticks(comparison_ticks)
    ax.legend(frameon=False, loc="upper left")
    clean_axis(ax)
    panel_label(ax, "F")


def nearest_checkpoint(records: list[dict], step: int) -> dict:
    return min(records, key=lambda record: abs(record["step"] - step))


def compact_step(step: int) -> str:
    if step >= 1_000_000:
        return f"step {step / 1_000_000:.0f}M"
    if step >= 10_000:
        return f"step {step / 1_000:.0f}k"
    if step >= 1_000:
        return f"step {step / 1_000:.1f}k"
    return f"step {step}"


def plot_dynamics_row(axes, context: dict) -> list[int]:
    records = load_checkpoint_chain(ROOT)
    h0 = context["h0"].double().numpy()
    fp_mask = context["fp_mask"].numpy().astype(bool)
    orbit_mask = context["orbit_mask"].numpy().astype(bool)
    fp_indices = np.flatnonzero(fp_mask)
    orbit_indices = np.flatnonzero(orbit_mask)
    coarse = pd.read_csv(
        ROOT / "bifurcation_continuation_full_2m/fixed_point_branches.csv")
    used_steps = []

    for index, (ax, requested) in enumerate(zip(axes, SNAPSHOT_STEPS)):
        checkpoint = nearest_checkpoint(records, requested)
        step = int(checkpoint["step"])
        used_steps.append(step)
        paths = rollout(checkpoint["W"], checkpoint["b"], h0, steps=120)
        for sample in fp_indices:
            path = np.vstack((h0[sample, :2], paths[sample, :, :2]))
            ax.plot(
                path[:, 0], path[:, 1], color=FP_COLOR, alpha=0.28, lw=0.82)
        for sample in orbit_indices:
            path = np.vstack((h0[sample, :2], paths[sample, :, :2]))
            ax.plot(
                path[:, 0], path[:, 1], color=ORBIT_COLOR, alpha=0.25, lw=0.82)

        available = coarse.iloc[(coarse.step - step).abs().argsort()[:1]].step.iloc[0]
        fixed = coarse[coarse.step == available]
        stable = fixed[fixed.stable.astype(bool)]
        unstable = fixed[~fixed.stable.astype(bool)]
        ax.scatter(
            stable.readout_1, stable.readout_2, s=32, color=FP_COLOR,
            edgecolor="white", linewidth=0.35, zorder=5)
        ax.scatter(
            unstable.readout_1, unstable.readout_2, s=28, marker="x",
            color="#303030", linewidth=1.1, zorder=5)
        ax.set(
            title=compact_step(step), xlim=(-1.75, 1.75), ylim=(-1.25, 1.25))
        if index == 0:
            ax.set_ylabel("readout 2")
        else:
            ax.tick_params(labelleft=False)
        if index == 2:
            ax.set_xlabel("readout 1")
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("N")
        clean_axis(ax)
    panel_label(axes[0], "G", x=-0.25, y=1.10)
    return used_steps


def main() -> None:
    configure_style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    context = torch.load(ROOT / "run_context.pt", map_location="cpu",
                         weights_only=False)
    metrics = pd.read_csv(
        ROOT / "paper_testable_criteria/operator_checkpoint_metrics.csv")
    metrics = metrics.sort_values("step")
    extremal_metrics = pd.read_csv(
        ROOT / "paper_testable_criteria/large_loss_events"
        / "operator_checkpoint_metrics.csv").sort_values("step")

    fig = plt.figure(figsize=(17.2, 8.95), constrained_layout=True)
    fig.set_constrained_layout_pads(
        w_pad=0.018, h_pad=0.012, wspace=0.018, hspace=0.012)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.00, 0.87, 0.72), hspace=0.02)
    top = outer[0].subgridspec(1, 3, width_ratios=(0.86, 1.58, 1.13),
                               wspace=0.11)
    middle = outer[1].subgridspec(1, 3, width_ratios=(1.0, 1.08, 1.12),
                                  wspace=0.12)
    bottom = outer[2].subgridspec(1, 5, wspace=0.10)

    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(top[0, 2])
    ax_d = fig.add_subplot(middle[0, 0])
    ax_e = fig.add_subplot(middle[0, 1])
    ax_f = fig.add_subplot(middle[0, 2])
    dynamics_axes = [fig.add_subplot(bottom[0, i]) for i in range(5)]

    plot_task(ax_a, context)
    plot_loss(ax_b)
    plot_bifurcation(ax_c)
    plot_effective_rank(ax_d, metrics)
    plot_state_rank(ax_e, metrics)
    plot_local_prediction(ax_f, extremal_metrics)
    used_steps = plot_dynamics_row(dynamics_axes, context)

    png = OUTPUT / "figure1.png"
    pdf = OUTPUT / "figure1.pdf"
    metadata = {
        "Title": "A learned bifurcation reshapes subsequent learning",
        "Subject": "Autonomous fixed-point and orbit learning in a recurrent neural network",
        "Creator": "make_behemoth_figure1.py",
    }
    fig.savefig(png, dpi=400, bbox_inches="tight", metadata={
        "Title": metadata["Title"], "Author": metadata["Creator"]})
    fig.savefig(pdf, bbox_inches="tight", metadata=metadata)
    plt.close(fig)

    manifest = {
        "figure": "Seven-panel source-driven version of behemoth_sketch",
        "font": "DejaVu Serif",
        "palette": {
            "fixed_point": FP_COLOR,
            "orbit": ORBIT_COLOR,
            "state_direction_1": STATE_ONE_COLOR,
            "state_directions_1_2": STATE_TWO_COLOR,
            "fixed_point_branches": "#000000",
        },
        "snapshot_steps_requested": list(SNAPSHOT_STEPS),
        "snapshot_steps_used": used_steps,
        "annotations": {
            "fixed_point_acquisition_step": FP_ACQUISITION,
            "orbit_acquisition_step": ORBIT_ACQUISITION,
            "first_fold_step": FIRST_FOLD,
            "central_neimark_sacker_step": CENTRAL_NS,
            "second_fold_step": SECOND_FOLD,
        },
        "sources": [
            "run_context.pt",
            "long_2m/equal_joint_continued_from_500k/training_log.csv (plus resume chain)",
            "paper_testable_criteria/operator_checkpoint_metrics.csv",
            "paper_testable_criteria/large_loss_events/operator_checkpoint_metrics.csv (panel F extremal-event checkpoints)",
            "bifurcation_continuation_full_2m/fixed_point_branches_first_240k_resolved.csv",
            "bifurcation_continuation_full_2m/fixed_point_branches.csv",
            "saved checkpoint chain through 1,999,999 updates",
        ],
    }
    (OUTPUT / "figure1_sources.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
