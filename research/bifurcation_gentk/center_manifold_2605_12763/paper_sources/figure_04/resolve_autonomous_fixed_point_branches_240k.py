"""Resolve fixed-point branches during the first 240k SGD updates.

This complements ``make_autonomous_bifurcation_240k_highres.py``.  The earlier
figure independently discovered roots at each checkpoint and sorted them by the
first readout coordinate.  That is adequate for locating codimension-one
events, but it can make a rapidly emerging branch look discontinuous.

Here we:

* continue roots both forward and backward in training time;
* use full-state secant predictors and critical-eigenvector seeds;
* add deterministic multistart searches at checkpoint anchors;
* resolve the two previously detected +1 events on locally dense grids; and
* assign persistent branch IDs in the full 64-dimensional state.

All model interpolation is piecewise linear between saved checkpoints, exactly
as in the existing continuation analysis.  No training is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import PAIR_COLORS, setup  # noqa: E402
from analyze_autonomous_bifurcation_continuation import (  # noqa: E402
    asymptotic_seeds,
    deduplicate,
    interpolate_records,
    jacobian,
    load_checkpoint_chain,
    residual,
    solve_fixed_point,
    write_csv,
)
from continue_autonomous_joint_to_500k import load_history  # noqa: E402


FP_COLOR, ORBIT_COLOR = PAIR_COLORS
LIMIT = 240_000.0
ROOT_TOLERANCE = 2e-4
SOLVER_TOLERANCE = 1e-7
FOLD_EVENTS = (
    {
        "event": "steady_state_fold",
        "step": 5443.817067022038,
        "bracket": [5400, 5500],
        "root_count_change": 2,
        "fixed_point_readout": [-0.03132514562540282, -0.002003151448377231],
        "augmented_system_residual": 1.83e-15,
    },
    {
        "event": "steady_state_fold",
        "step": 110624.11530696557,
        "bracket": [110000, 111000],
        "root_count_change": 2,
        "fixed_point_readout": [0.15409246, 0.06252017],
        "augmented_system_residual": 3.94e-16,
    },
    {
        "event": "steady_state_fold",
        "step": 223932.85854495905,
        "bracket": [223000, 224000],
        "root_count_change": -2,
        "fixed_point_readout": [1.04705143, 0.00621916],
        "augmented_system_residual": 2.46e-15,
    },
    {
        "event": "steady_state_fold",
        "step": 224039.95718267682,
        "bracket": [224000, 225000],
        "root_count_change": 2,
        "fixed_point_readout": [1.04661676, 0.00692435],
        "augmented_system_residual": 5.01e-16,
    },
)
FOLD_STEPS = tuple(event["step"] for event in FOLD_EVENTS)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        default="data/paired_motifs_autonomous_ic_2d_n64_T32_seed0")
    parser.add_argument(
        "--output-dir",
        default=(
            "data/paired_motifs_autonomous_ic_2d_n64_T32_seed0/"
            "bifurcation_continuation_full_2m"))
    parser.add_argument(
        "--post-100k-stride", type=float, default=250.0,
        help="Base continuation spacing after 100k updates.")
    return parser.parse_args()


def model_at_parameter(records, step):
    """Piecewise-linear W,b interpolation without rounding the parameter."""
    values = np.asarray([record["step"] for record in records], dtype=float)
    right = int(np.searchsorted(values, step, side="left"))
    if right < len(records) and abs(values[right] - step) < 1e-10:
        return {
            "step": float(step),
            "W": records[right]["W"],
            "b": records[right]["b"],
            "interpolated": False,
            "bracket_start": int(step),
            "bracket_end": int(step),
        }
    left = right - 1
    if left < 0 or right >= len(records):
        raise ValueError(f"step {step:g} is outside the checkpoint range")
    before, after = records[left], records[right]
    alpha = (
        (step - before["step"]) / (after["step"] - before["step"]))
    W, b = interpolate_records(before, after, float(alpha))
    return {
        "step": float(step),
        "W": W,
        "b": b,
        "interpolated": True,
        "bracket_start": int(before["step"]),
        "bracket_end": int(after["step"]),
    }


def make_parameter_grid(records, post_stride):
    """Native early checkpoints plus dense base and event-local grids."""
    steps = {
        float(record["step"])
        for record in records if record["step"] <= 100_000}
    steps.update(np.arange(100_000, LIMIT + .1, post_stride).tolist())

    # The first fold is exceptionally sharp: roots travel O(1) in fewer than
    # 100 updates.  Resolve it at one-update spacing and at the fitted event.
    steps.update(np.arange(5350, 5551, 1.0).tolist())
    # The actual 1k-step replay checkpoints reveal a second branch birth near
    # 110.6k, replacing the spurious 141.3k event obtained from a 50k chord.
    steps.update(np.arange(110_250, 111_001, 2.0).tolist())
    # A brief branch annihilation/rebirth occurs while the actual parameter
    # trajectory passes through the 224k checkpoint.
    steps.update(np.arange(223_750, 224_251, 1.0).tolist())
    steps.update(FOLD_STEPS)

    # Resolve visible kinks at sparse checkpoint boundaries.  These are places
    # where the piecewise-linear parameter path changes slope, not inferred
    # dynamical bifurcations.
    for boundary in (50_000, 100_000, 150_000, 200_000):
        steps.update(np.arange(boundary - 500, boundary + 501, 10).tolist())
    return np.asarray(sorted(s for s in steps if 0 <= s <= LIMIT))


def point_metrics(record, point):
    multipliers = np.linalg.eigvals(jacobian(record["W"], point))
    moduli = np.abs(multipliers)
    real = multipliers[np.abs(multipliers.imag) < 1e-7].real
    complex_values = multipliers[np.abs(multipliers.imag) >= 1e-7]
    closest_plus = multipliers[np.argmin(np.abs(multipliers - 1))]
    closest_minus = multipliers[np.argmin(np.abs(multipliers + 1))]
    leading_complex = (
        complex_values[np.argmax(np.abs(complex_values))]
        if len(complex_values) else complex(np.nan, np.nan))
    n_unstable = int(np.sum(moduli > 1 + 1e-6))
    return {
        "point": point,
        "residual": residual(record["W"], record["b"], point),
        "multipliers": multipliers,
        "spectral_radius": float(moduli.max()),
        "n_unstable": n_unstable,
        "stable": n_unstable == 0,
        "closest_plus_real": float(closest_plus.real),
        "closest_plus_imag": float(closest_plus.imag),
        "closest_plus_distance": float(abs(closest_plus - 1)),
        "closest_minus_distance": float(abs(closest_minus + 1)),
        "leading_complex_modulus": (
            float(abs(leading_complex))
            if np.isfinite(leading_complex.real) else np.nan),
        "max_real_multiplier": (
            float(real.max()) if len(real) else np.nan),
    }


def solve_seed_set(record, seeds):
    points = []
    for seed in seeds:
        point, error, ok = solve_fixed_point(
            record["W"], record["b"], np.asarray(seed, dtype=np.float64))
        if (
                ok and error < SOLVER_TOLERANCE
                and np.all(np.isfinite(point)) and np.linalg.norm(point) < 50):
            points.append(point)
    return deduplicate(points, tolerance=ROOT_TOLERANCE)


def deterministic_anchor_seeds(record, h0, rng):
    """Broad but reproducible seeds used only at selected anchor parameters."""
    n = record["b"].size
    seeds = [np.zeros(n)]
    seeds.extend(h0)
    seeds.extend(asymptotic_seeds(record["W"], record["b"], h0, 420))
    for x in np.linspace(-2.0, 2.0, 25):
        for y in (-.6, 0, .6):
            seed = np.zeros(n)
            seed[:2] = (x, y)
            seeds.append(seed)
    # Several full-state scales guard against roots whose hidden coordinates
    # are not represented by the fixed two-dimensional readout.
    for scale in (.1, .35, 1.0, 2.5):
        seeds.extend(rng.normal(scale=scale, size=(12, n)))
    return seeds


def critical_seeds(record, points, step):
    """Perturb roots along modes close to a +1 multiplier."""
    seeds = []
    scales = np.asarray(
        [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .3, .7, 1.5])
    near_fold = any(abs(step - event) <= (
        220 if event < 10_000 else 550) for event in FOLD_STEPS)
    for point in points:
        values, vectors = np.linalg.eig(jacobian(record["W"], point))
        order = np.argsort(np.abs(values - 1))[:(2 if near_fold else 1)]
        for index in order:
            vector = vectors[:, index].real
            norm = np.linalg.norm(vector)
            if norm < 1e-12:
                continue
            vector /= norm
            # Only expand the expensive seed fan near a possible steady-state
            # bifurcation.  The closest seed remains useful slightly farther.
            if near_fold:
                local_scales = (
                    scales if abs(values[index] - 1) < .35 else scales[:4])
            elif abs(values[index] - 1) < .06:
                local_scales = scales[4:7]
            else:
                continue
            for scale in local_scales:
                seeds.extend(
                    [point - scale * vector, point + scale * vector])
    return seeds


def secant_seeds(points, previous_points, dt_ratio=1.0):
    if not previous_points:
        return []
    seeds = []
    for point in points:
        nearest = min(previous_points, key=lambda q: np.linalg.norm(point - q))
        seeds.append(point + dt_ratio * (point - nearest))
    return seeds


def is_anchor(step, checkpoint_steps):
    if any(abs(step - value) < 1e-7 for value in FOLD_STEPS):
        return True
    if any(abs(step - value) <= 25 for value in FOLD_STEPS):
        return True
    if step in (0, LIMIT):
        return True
    if any(abs(step - value) < 1e-7 for value in (50_000, 100_000, 150_000, 200_000)):
        return True
    return abs(step % 10_000) < 1e-7


def sweep(records, grid, h0, forward=True):
    ordered = grid if forward else grid[::-1]
    direction = "forward" if forward else "backward"
    checkpoint_steps = {
        float(record["step"]) for record in records if record["step"] <= LIMIT}
    rng = np.random.default_rng(1847 if forward else 91847)
    roots_by_step = {}
    previous = []
    previous_previous = []
    previous_step = None
    previous_previous_step = None
    for index, step in enumerate(ordered):
        record = model_at_parameter(records, float(step))
        seeds = list(previous)
        if previous and previous_previous:
            last_dt = abs(previous_step - previous_previous_step)
            new_dt = abs(float(step) - previous_step)
            ratio = min(new_dt / max(last_dt, 1e-12), 2.0)
            seeds.extend(secant_seeds(previous, previous_previous, ratio))
        if not seeds or is_anchor(float(step), checkpoint_steps):
            seeds.extend(deterministic_anchor_seeds(record, h0, rng))
        points = solve_seed_set(record, seeds)
        # Correct at the current parameter first, then fan out along the local
        # critical directions.  This is what resolves branches born at +1.
        expanded = solve_seed_set(
            record, list(points) + critical_seeds(record, points, float(step)))
        points = deduplicate(
            list(points) + list(expanded), tolerance=ROOT_TOLERANCE)
        roots_by_step[float(step)] = points
        previous_previous, previous = previous, points
        previous_previous_step, previous_step = previous_step, float(step)
        if index % 200 == 0 or index == len(ordered) - 1:
            print(
                f"  {direction}: {index + 1}/{len(ordered)} "
                f"step {step:,.3f}, {len(points)} roots",
                flush=True)
    return roots_by_step


def neighbor_closure(records, grid, h0, roots_by_step):
    """One deterministic bidirectional correction pass over the union."""
    corrected = {}
    checkpoint_steps = {
        float(record["step"]) for record in records if record["step"] <= LIMIT}
    rng = np.random.default_rng(31847)
    for index, step in enumerate(grid):
        record = model_at_parameter(records, float(step))
        seeds = list(roots_by_step[float(step)])
        if index:
            seeds.extend(roots_by_step[float(grid[index - 1])])
        if index + 1 < len(grid):
            seeds.extend(roots_by_step[float(grid[index + 1])])
        if is_anchor(float(step), checkpoint_steps):
            seeds.extend(deterministic_anchor_seeds(record, h0, rng))
        points = solve_seed_set(record, seeds)
        points = solve_seed_set(
            record, list(points) + critical_seeds(record, points, float(step)))
        corrected[float(step)] = points
    return corrected


def merge_sweeps(records, grid, h0, forward, backward):
    union = {}
    additions = 0
    disagreements = 0
    for step in grid:
        left = forward[float(step)]
        right = backward[float(step)]
        if len(left) != len(right):
            disagreements += 1
        merged = deduplicate(
            list(left) + list(right), tolerance=ROOT_TOLERANCE)
        additions += len(merged) - max(len(left), len(right))
        union[float(step)] = merged
    closed = neighbor_closure(records, grid, h0, union)
    return closed, {
        "forward_backward_count_disagreements": disagreements,
        "union_roots_beyond_larger_sweep": additions,
    }


def assign_branch_ids(records, grid, roots_by_step):
    """Track roots with full-state secant prediction and stability-aware cost."""
    next_id = 0
    tracks = {}
    active = {}
    previous_step = None
    before_previous_step = None
    rows = []
    states = []
    for step in grid:
        record = model_at_parameter(records, float(step))
        items = [
            point_metrics(record, point)
            for point in roots_by_step[float(step)]]
        items.sort(key=lambda item: item["point"][0])
        assigned = {}
        if active and items:
            branch_ids = list(active)
            cost = np.empty((len(branch_ids), len(items)))
            for i, branch_id in enumerate(branch_ids):
                last = tracks[branch_id][-1]
                prediction = last["point"]
                if len(tracks[branch_id]) >= 2:
                    older = tracks[branch_id][-2]
                    old_dt = last["step"] - older["step"]
                    new_dt = float(step) - last["step"]
                    if old_dt > 0:
                        ratio = min(new_dt / old_dt, 2.0)
                        prediction = (
                            last["point"]
                            + ratio * (last["point"] - older["point"]))
                for j, item in enumerate(items):
                    distance = np.linalg.norm(prediction - item["point"])
                    stability_penalty = (
                        .12 if last["stable"] != item["stable"] else 0.0)
                    cost[i, j] = distance + stability_penalty
            row_indices, col_indices = linear_sum_assignment(cost)
            median_step = (
                float(step) - previous_step
                if previous_step is not None else 1.0)
            max_cost = .45 + .00002 * median_step
            for i, j in zip(row_indices, col_indices):
                if cost[i, j] <= max_cost:
                    assigned[j] = branch_ids[i]
        new_active = {}
        for index, item in enumerate(items):
            branch_id = assigned.get(index)
            if branch_id is None:
                branch_id = next_id
                next_id += 1
                tracks[branch_id] = []
            entry = {
                **item, "step": float(step), "branch_id": branch_id}
            tracks[branch_id].append(entry)
            new_active[branch_id] = entry
            point = item["point"]
            states.append(point)
            rows.append({
                "step": float(step),
                "branch_id": branch_id,
                "readout_1": float(point[0]),
                "readout_2": float(point[1]),
                "state_norm": float(np.linalg.norm(point)),
                "residual": item["residual"],
                "spectral_radius": item["spectral_radius"],
                "n_unstable": item["n_unstable"],
                "stable": int(item["stable"]),
                "closest_plus_real": item["closest_plus_real"],
                "closest_plus_imag": item["closest_plus_imag"],
                "closest_plus_distance": item["closest_plus_distance"],
                "closest_minus_distance": item["closest_minus_distance"],
                "leading_complex_modulus": item[
                    "leading_complex_modulus"],
                "max_real_multiplier": item["max_real_multiplier"],
                "interpolated": int(record["interpolated"]),
                "checkpoint_bracket_start": record["bracket_start"],
                "checkpoint_bracket_end": record["bracket_end"],
            })
        active = new_active
        before_previous_step, previous_step = previous_step, float(step)
    return rows, np.asarray(states), tracks


def branch_count_intervals(grid, roots_by_step):
    intervals = []
    for left, right in zip(grid[:-1], grid[1:]):
        n_left = len(roots_by_step[float(left)])
        n_right = len(roots_by_step[float(right)])
        if n_left != n_right:
            intervals.append({
                "step_before": float(left),
                "step_after": float(right),
                "roots_before": n_left,
                "roots_after": n_right,
                "root_count_change": n_right - n_left,
            })
    return intervals


def complex_crossing_at_parameter(records, step, seed):
    record = model_at_parameter(records, step)
    point, error, ok = solve_fixed_point(record["W"], record["b"], seed)
    if not ok or error >= SOLVER_TOLERANCE:
        raise RuntimeError(
            f"complex-crossing root correction failed at step {step:g}")
    values = np.linalg.eigvals(jacobian(record["W"], point))
    complex_values = values[np.abs(values.imag) >= 1e-7]
    if not len(complex_values):
        raise RuntimeError(f"no complex multiplier at step {step:g}")
    multiplier = complex_values[
        np.argmin(np.abs(np.abs(complex_values) - 1))]
    return float(abs(multiplier) - 1), point, multiplier


def refine_complex_crossings(records, tracks):
    """Refine every complex unit-circle crossing on a tracked FP branch."""
    events = []
    for branch_id, entries in tracks.items():
        entries = sorted(entries, key=lambda entry: entry["step"])
        for before, after in zip(entries[:-1], entries[1:]):
            left = before["leading_complex_modulus"] - 1
            right = after["leading_complex_modulus"] - 1
            if (
                    not np.isfinite(left) or not np.isfinite(right)
                    or left * right >= 0
                    or abs(after["n_unstable"] - before["n_unstable"]) != 2):
                continue
            seed = .5 * (before["point"] + after["point"])
            step = brentq(
                lambda value: complex_crossing_at_parameter(
                    records, value, seed)[0],
                before["step"], after["step"], xtol=1e-10)
            gap, point, multiplier = complex_crossing_at_parameter(
                records, step, seed)
            role = (
                "central" if abs(point[0]) < .1
                else ("negative side" if point[0] < 0 else "positive side"))
            events.append({
                "event": "neimark_sacker",
                "branch_id": int(branch_id),
                "branch_role": role,
                "step": float(step),
                "bracket_start": float(before["step"]),
                "bracket_end": float(after["step"]),
                "readout_1": float(point[0]),
                "readout_2": float(point[1]),
                "multiplier_real": float(multiplier.real),
                "multiplier_imag": float(abs(multiplier.imag)),
                "multiplier_modulus": float(abs(multiplier)),
                "multiplier_angle": float(abs(np.angle(multiplier))),
                "implied_linear_period": float(
                    2 * np.pi / max(abs(np.angle(multiplier)), 1e-12)),
                "n_unstable_before": int(before["n_unstable"]),
                "n_unstable_after": int(after["n_unstable"]),
                "fixed_point_residual": residual(
                    model_at_parameter(records, step)["W"],
                    model_at_parameter(records, step)["b"], point),
            })
    return sorted(events, key=lambda event: event["step"])


def plot_secondary_complex_crossings(output, tracks, complex_events):
    secondary = [
        event for event in complex_events if event["step"] > 60_000]
    if not secondary:
        return
    selected_ids = sorted(tracks)
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(selected_ids), 3)))
    colors = dict(zip(selected_ids, palette))

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.15))
    for branch_id in selected_ids:
        entries = [
            entry for entry in tracks[branch_id]
            if 0 <= entry["step"] <= LIMIT]
        entries.sort(key=lambda entry: entry["step"])
        if not entries:
            continue
        median_x = np.median([entry["point"][0] for entry in entries])
        label = f"branch {branch_id}"
        axes[0].plot(
            [entry["step"] for entry in entries],
            [entry["point"][0] for entry in entries],
            color=colors[branch_id], lw=1.45, label=label)
        axes[1].plot(
            [entry["step"] for entry in entries],
            [entry["leading_complex_modulus"] for entry in entries],
            color=colors[branch_id], lw=1.45, label=label)
    for event in complex_events:
        for ax in axes:
            ax.axvline(
                event["step"], color=colors[event["branch_id"]],
                ls=":", lw=1)
    axes[0].set(
        title="A  Fixed-point branches with complex crossings",
        xlabel="SGD step", ylabel="fixed-point readout 1",
        xlim=(0, LIMIT))
    axes[1].axhline(1, color=".2", ls="--", lw=.9)
    axes[1].set(
        title="B  Complex multiplier moduli",
        xlabel="SGD step", ylabel="leading complex multiplier modulus",
        xlim=(0, LIMIT), ylim=(.2, 1.4))
    for ax in axes:
        ax.grid(alpha=.13)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Resolved complex unit-circle crossings", fontsize=13)
    fig.tight_layout()
    stem = "fixed_point_secondary_complex_crossings_first_240k"
    fig.savefig(output / f"{stem}.png", dpi=350, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def read_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_resolved_branches(output, rows, count_intervals):
    setup()
    fig, axes = plt.subplots(
        2, 2, figsize=(13.2, 8.4),
        gridspec_kw={"height_ratios": [1.15, 1]})
    by_branch = defaultdict(list)
    for row in rows:
        by_branch[row["branch_id"]].append(row)

    def draw_branches(ax, xlim=None):
        for branch_rows in by_branch.values():
            branch_rows = sorted(branch_rows, key=lambda row: row["step"])
            for stable_value, linestyle, alpha in (
                    (1, "-", .95), (0, "--", .72)):
                subset = [
                    row for row in branch_rows
                    if row["stable"] == stable_value]
                # Split stability sections to avoid drawing across gaps.
                sections = []
                current = []
                for row in subset:
                    if (
                            current
                            and row["step"] - current[-1]["step"] > 1000):
                        sections.append(current)
                        current = []
                    current.append(row)
                if current:
                    sections.append(current)
                for section in sections:
                    ax.plot(
                        [row["step"] for row in section],
                        [row["readout_1"] for row in section],
                        color=FP_COLOR if stable_value else ".3",
                        ls=linestyle, lw=1.15, alpha=alpha,
                        rasterized=False)
        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.axhline(0, color=".8", lw=.6)
        ax.grid(alpha=.13)

    ax = axes[0, 0]
    draw_branches(ax, (0, LIMIT))
    ax.set(
        title="A  Resolved fixed-point branches",
        xlabel="SGD step", ylabel="fixed-point readout 1")
    ax.plot([], [], color=FP_COLOR, label="stable")
    ax.plot([], [], color=".3", ls="--", label="unstable")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    draw_branches(ax, (5380, 5510))
    ax.axvline(FOLD_STEPS[0], color=FP_COLOR, ls=":", lw=1)
    ax.set(
        title="B  First +1 event (one-update resolution)",
        xlabel="SGD step", ylabel="fixed-point readout 1")

    ax = axes[1, 0]
    draw_branches(ax, (110_250, 111_000))
    ax.axvline(FOLD_STEPS[1], color=FP_COLOR, ls=":", lw=1)
    ax.set(
        title="C  Second +1 event (two-update resolution)",
        xlabel="SGD step", ylabel="fixed-point readout 1")

    ax = axes[1, 1]
    draw_branches(ax, (223_750, 224_250))
    for event in FOLD_STEPS[2:]:
        ax.axvline(event, color=FP_COLOR, ls=":", lw=1)
    ax.set(
        title="D  Brief branch annihilation and rebirth",
        xlabel="SGD step", ylabel="fixed-point readout 1")

    for event in FOLD_STEPS:
        axes[0, 0].axvline(event, color=FP_COLOR, ls=":", lw=.8, alpha=.7)

    fig.suptitle(
        "Fixed-point branch resolution along the first 240k updates",
        fontsize=14)
    fig.tight_layout()
    for stem in (
            "fixed_point_branches_first_240k_resolved",
            "bifurcation_diagram_first_240k_branches_resolved"):
        fig.savefig(output / f"{stem}.png", dpi=350, bbox_inches="tight")
        fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    axes[0, 0].set_xscale("symlog", linthresh=1000)
    fig.suptitle(
        "Fixed-point branch resolution along the first 240k updates "
        "(compressed training axis)",
        fontsize=14)
    fig.savefig(
        output / "fixed_point_branches_first_240k_resolved_symlog_x.png",
        dpi=350, bbox_inches="tight")
    fig.savefig(
        output / "fixed_point_branches_first_240k_resolved_symlog_x.pdf",
        bbox_inches="tight")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlim(100, LIMIT)
    fig.suptitle(
        "Fixed-point branch resolution along the first 240k updates "
        "(log training axis)",
        fontsize=14)
    fig.savefig(
        output / "fixed_point_branches_first_240k_resolved_log_x.png",
        dpi=350, bbox_inches="tight")
    fig.savefig(
        output / "fixed_point_branches_first_240k_resolved_log_x.pdf",
        bbox_inches="tight")
    plt.close(fig)


def plot_updated_four_panel(experiment, output, rows, complex_events):
    """Resolved fixed-point continuation and training losses."""
    history = load_history(
        experiment / "long_2m/equal_joint_continued_from_500k")
    keep = history["step"] <= LIMIT
    events = list(FOLD_EVENTS) + list(complex_events)
    by_step = defaultdict(list)
    for row in rows:
        by_step[row["step"]].append(row)
    steps = np.asarray(sorted(by_step))
    central_rows = [
        min(by_step[step], key=lambda row: np.hypot(
            row["readout_1"], row["readout_2"]))
        for step in steps]

    setup()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    ax = axes[0, 0]
    for stable_value, color, linestyle in (
            (1, FP_COLOR, "-"), (0, ".3", "--")):
        by_branch = defaultdict(list)
        for row in rows:
            if row["stable"] == stable_value:
                by_branch[row["branch_id"]].append(row)
        for branch_rows in by_branch.values():
            branch_rows.sort(key=lambda row: row["step"])
            ax.plot(
                [row["step"] for row in branch_rows],
                [row["readout_1"] for row in branch_rows],
                color=color, ls=linestyle, lw=1.0)
    ax.set(
        title="A  Fixed-point branches on the replayed trajectory",
        xlabel="SGD step", ylabel="fixed-point readout 1",
        xlim=(0, LIMIT))
    ax.grid(alpha=.13)

    ax = axes[0, 1]
    ax.plot(
        steps, [row["max_real_multiplier"] for row in central_rows],
        color=FP_COLOR, label="largest real multiplier")
    ax.plot(
        steps, [row["leading_complex_modulus"] for row in central_rows],
        color=ORBIT_COLOR, label="leading complex modulus")
    ax.axhline(1, color=".25", lw=.9, ls="--")
    ax.set(
        title="B  Central fixed-point multipliers", xlabel="SGD step",
        ylabel="multiplier / modulus", xlim=(0, LIMIT), ylim=(.2, 1.36))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.13)

    ax = axes[1, 0]
    counts = np.asarray([len(by_step[step]) for step in steps])
    gaps = np.asarray([
        min(row["closest_plus_distance"] for row in by_step[step])
        for step in steps])
    ax.step(
        steps, counts, where="mid", color=".25", lw=1.25,
        label="distinct fixed points")
    twin = ax.twinx()
    twin.semilogy(
        steps, np.maximum(gaps, 1e-14), color=FP_COLOR, lw=1,
        label=r"minimum $|\mu-1|$")
    twin.set_ylabel(r"minimum multiplier distance $|\mu-1|$")
    ax.set(
        title="C  Root count and +1 degeneracy",
        xlabel="SGD step", ylabel="number of fixed points",
        xlim=(0, LIMIT), ylim=(.5, counts.max() + .5))
    ax.grid(alpha=.13)

    ax = axes[1, 1]
    ax.semilogy(
        history["step"][keep], history["loss_task_fp"][keep],
        color=FP_COLOR, label="fixed points")
    ax.semilogy(
        history["step"][keep], history["loss_task_orbit"][keep],
        color=ORBIT_COLOR, label="orbit")
    ax.set(
        title="D  Losses through the early bifurcation sequence",
        xlabel="SGD step", ylabel="MSE", xlim=(0, LIMIT))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.13)

    event_colors = {
        "steady_state_fold": FP_COLOR, "neimark_sacker": ORBIT_COLOR}
    for axis in axes.flat:
        for event in events:
            axis.axvline(
                event["step"], color=event_colors[event["event"]],
                lw=1, ls="--", alpha=.72)
    fig.suptitle(
        "Fixed-point continuation through the first 240k updates "
        "using exact replay checkpoints",
        fontsize=14)
    fig.tight_layout()
    stem = "bifurcation_diagram_first_240k_highres_branches_resolved"
    fig.savefig(output / f"{stem}.png", dpi=350, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    for axis in axes.flat:
        axis.set_xscale("symlog", linthresh=1000)
        axis.set_xlim(0, LIMIT)
    fig.suptitle(
        "Fixed-point continuation through the first 240k updates "
        "(exact replay; compressed training axis)",
        fontsize=14)
    symlog_stem = f"{stem}_symlog_x"
    fig.savefig(output / f"{symlog_stem}.png", dpi=350, bbox_inches="tight")
    fig.savefig(output / f"{symlog_stem}.pdf", bbox_inches="tight")
    for axis in axes.flat:
        axis.set_xscale("log")
        axis.set_xlim(100, LIMIT)
    fig.suptitle(
        "Fixed-point continuation through the first 240k updates "
        "(exact replay; log training axis)",
        fontsize=14)
    log_stem = f"{stem}_log_x"
    fig.savefig(output / f"{log_stem}.png", dpi=350, bbox_inches="tight")
    fig.savefig(output / f"{log_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    experiment = Path(args.experiment_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    context = torch.load(
        experiment / "run_context.pt",
        map_location="cpu", weights_only=False)
    h0 = context["h0"].double().numpy()
    records = load_checkpoint_chain(experiment)
    grid = make_parameter_grid(records, args.post_100k_stride)
    print(
        f"Resolving roots at {len(grid)} parameter values "
        f"from 0 to {LIMIT:,.0f}...", flush=True)
    forward = sweep(records, grid, h0, forward=True)
    backward = sweep(records, grid, h0, forward=False)
    roots_by_step, sweep_diagnostics = merge_sweeps(
        records, grid, h0, forward, backward)
    rows, states, tracks = assign_branch_ids(records, grid, roots_by_step)
    intervals = branch_count_intervals(grid, roots_by_step)
    complex_events = refine_complex_crossings(records, tracks)

    write_csv(
        output / "fixed_point_branches_first_240k_resolved.csv", rows)
    write_csv(
        output / "fixed_point_branch_count_changes_first_240k_resolved.csv",
        intervals)
    write_csv(
        output / "fixed_point_complex_crossings_first_240k_resolved.csv",
        complex_events)
    np.savez_compressed(
        output / "fixed_point_states_first_240k_resolved.npz",
        states=states,
        steps=np.asarray([row["step"] for row in rows]),
        branch_ids=np.asarray([row["branch_id"] for row in rows]),
    )
    plot_resolved_branches(output, rows, intervals)
    plot_updated_four_panel(experiment, output, rows, complex_events)
    plot_secondary_complex_crossings(output, tracks, complex_events)

    counts = Counter(len(roots_by_step[float(step)]) for step in grid)
    max_residual = max(row["residual"] for row in rows)
    track_lengths = {
        str(branch_id): len(entries)
        for branch_id, entries in tracks.items()}
    summary = {
        "range": [0, int(LIMIT)],
        "method": (
            "bidirectional full-state root continuation with secant "
            "predictors, critical +1 eigenvector seeding, deterministic "
            "multistart anchors, and one neighbor-closure pass"),
        "training_parameter": (
            "piecewise-linear interpolation of W and b between exact saved "
            "SGD checkpoints, including the deterministic 1k-step replay "
            "from 100k onward; no model training performed"),
        "base_resolution": (
            "native saved checkpoints through 100k, exact replay checkpoints "
            "every 1,000 updates through 240k, and "
            f"{args.post_100k_stride:g}-update interpolation between them"),
        "local_resolution": {
            "first_plus_one_event": (
                "one-update spacing from 5350 through 5550, plus the "
                "augmented-system event estimate"),
            "second_plus_one_event": (
                "two-update spacing from 110250 through 111000, plus the "
                "augmented-system event estimate"),
            "late_fold_pair": (
                "one-update spacing from 223750 through 224250, plus both "
                "augmented-system event estimates"),
        },
        "steady_state_fold_events": list(FOLD_EVENTS),
        "n_parameter_values": int(len(grid)),
        "n_root_rows": int(len(rows)),
        "root_count_histogram": {
            str(key): int(value) for key, value in sorted(counts.items())},
        "root_count_changes": intervals,
        "complex_unit_circle_crossings": complex_events,
        "n_tracked_branches": len(tracks),
        "track_lengths": track_lengths,
        "maximum_fixed_point_residual": max_residual,
        "deduplication_tolerance_full_state": ROOT_TOLERANCE,
        "solver_acceptance_residual": SOLVER_TOLERANCE,
        "sweep_diagnostics": sweep_diagnostics,
        "scope_note": (
            "Deterministic multistart and bidirectional continuation provide "
            "a strong numerical completeness check but are not a formal proof "
            "that no additional remote fixed points exist."),
        "preserved_outputs": (
            "The earlier sparse-chord resolved outputs were copied to files "
            "with suffix sparse_chord before the replay-resolved canonical "
            "files were generated."),
        "outputs": {
            "branches_csv": (
                "fixed_point_branches_first_240k_resolved.csv"),
            "count_changes_csv": (
                "fixed_point_branch_count_changes_first_240k_resolved.csv"),
            "complex_crossings_csv": (
                "fixed_point_complex_crossings_first_240k_resolved.csv"),
            "full_states_npz": (
                "fixed_point_states_first_240k_resolved.npz"),
            "branch_figure": (
                "fixed_point_branches_first_240k_resolved.png"),
            "branch_figure_symlog_x": (
                "fixed_point_branches_first_240k_resolved_symlog_x.png"),
            "branch_figure_log_x": (
                "fixed_point_branches_first_240k_resolved_log_x.png"),
            "updated_four_panel": (
                "bifurcation_diagram_first_240k_highres_"
                "branches_resolved.png"),
            "updated_four_panel_symlog_x": (
                "bifurcation_diagram_first_240k_highres_"
                "branches_resolved_symlog_x.png"),
            "updated_four_panel_log_x": (
                "bifurcation_diagram_first_240k_highres_"
                "branches_resolved_log_x.png"),
            "secondary_complex_crossings": (
                "fixed_point_secondary_complex_crossings_first_240k.png"),
        },
    }
    (output / "fixed_point_branches_first_240k_resolved_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Saved {len(rows)} roots; count changes: {intervals}; "
        f"max residual {max_residual:.2e}", flush=True)


if __name__ == "__main__":
    main()
