"""Regenerate the numerical figures from the KPFlow operator paper.

The implementation is intentionally one experiment program. Shared task and
implicit-cell plumbing live in ``research._shared``; no legacy operator stack
is copied into this paper directory.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from gentk import BasicRNN, Model
from research._io import clone_state_dict
from research._shared import (
    MemoryTaskConfig,
    memory_task,
    mixed_memory_tasks,
    recurrent_cell,
    recurrent_constraint,
    rollout_cell,
    seed_all,
)


FIGURES = {
    1: ("Gradient-flow schematic", "editorial"),
    2: ("Memory-Pro dynamic collapse", "numeric"),
    3: ("K/PPt/PKPt consensus spectra", "numeric"),
    4: ("Four-task sharing and interference", "numeric"),
    5: ("K consensus modes", "numeric"),
    6: ("PPt consensus modes", "numeric"),
    7: ("NTK cases schematic", "editorial"),
    8: ("Adjoint schematic", "editorial"),
    9: ("Weight-view schematic", "editorial"),
    10: ("RNN Lyapunov dimension", "numeric"),
    11: ("GRU Memory-Pro scale sweep", "numeric"),
    12: ("ReLU RNN dynamics", "numeric"),
    13: ("Multi-task GRU activity dimension", "numeric"),
    14: ("Multi-task hidden sharing over scale", "numeric"),
    15: ("Multi-task objective alignment over scale", "numeric"),
}


@dataclass(frozen=True)
class Preset:
    hidden_size: int
    train_samples: int
    batch_size: int
    eval_samples: int
    multi_eval_samples: int
    single_steps: int
    single_eval_every: int
    multi_steps: int
    multi_main_eval_every: int
    multi_sweep_eval_every: int
    multi_repeats: int
    rnn_scales: Tuple[float, ...]
    gru_scales: Tuple[float, ...]
    multitask_scales: Tuple[float, ...]
    operator_modes: int
    operator_rank_components: int
    task: MemoryTaskConfig
    multitask: MemoryTaskConfig


PRESETS = {
    "smoke": Preset(
        hidden_size=8,
        train_samples=24,
        batch_size=8,
        eval_samples=8,
        multi_eval_samples=8,
        single_steps=8,
        single_eval_every=4,
        multi_steps=8,
        multi_main_eval_every=4,
        multi_sweep_eval_every=4,
        multi_repeats=1,
        rnn_scales=(0.5, 1.5, 2.5),
        gru_scales=(0.0, 4.0, 8.0),
        multitask_scales=(0.5, 4.0, 8.0),
        operator_modes=3,
        operator_rank_components=16,
        task=MemoryTaskConfig(3, 3, 3),
        multitask=MemoryTaskConfig(3, 3, 3, context_steps=3),
    ),
    "paper": Preset(
        hidden_size=256,
        train_samples=3000,
        batch_size=200,
        eval_samples=30,
        multi_eval_samples=40,
        single_steps=10000,
        single_eval_every=100,
        multi_steps=5000,
        multi_main_eval_every=10,
        multi_sweep_eval_every=100,
        multi_repeats=20,
        rnn_scales=tuple(np.linspace(0.0, 3.0, 500)),
        gru_scales=tuple(np.linspace(0.0, 10.0, 500)),
        multitask_scales=tuple(np.linspace(0.0, 10.0, 500)),
        operator_modes=6,
        operator_rank_components=90,
        task=MemoryTaskConfig(30, 30, 30),
        multitask=MemoryTaskConfig(30, 30, 30, context_steps=30),
    ),
}


def _load_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    model.load_state_dict(state)


def _initialize_recurrent(model: Model, scale: float, lineage: str, kind: str) -> None:
    weight = model.rnn.weight_hh_l0
    with torch.no_grad():
        if lineage == "paper-equation":
            if kind != "rnn" or not isinstance(model.rnn, BasicRNN):
                raise ValueError(
                    "paper-equation semantics are defined only for the rate RNN; "
                    "the paper's GRU experiments use archived-pytorch initialization"
                )
            weight.normal_(mean=0.0, std=scale / math.sqrt(model.hidden_size))
        elif lineage == "archived-pytorch":
            weight.mul_(scale)
        else:
            raise ValueError("unknown lineage: {}".format(lineage))


def _make_model(kind, input_size, hidden_size, output_size, activation, scale, lineage, device):
    if lineage == "paper-equation":
        if kind != "rnn":
            raise ValueError(
                "paper-equation has no GRU definition; use --lineage archived-pytorch"
            )
        rnn = BasicRNN
        kwargs = {"activation": activation, "rnn_bias": False}
    else:
        rnn = nn.GRU if kind == "gru" else nn.RNN
        kwargs = {} if kind == "gru" else {"nonlinearity": activation}
    model = Model(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        rnn=rnn,
        **kwargs,
    ).to(device)
    _initialize_recurrent(model, scale, lineage, kind)
    return model


def _nearest_state(states, step):
    key = min(states, key=lambda value: abs(value - step))
    return key, states[key]


def _variance_curve(variances: torch.Tensor) -> torch.Tensor:
    variances = variances.real.clamp_min(0)
    total = variances.sum()
    if total <= torch.finfo(variances.dtype).eps:
        return torch.zeros_like(variances)
    return torch.cumsum(variances, dim=0) / total


def _variance_dimension(variances: torch.Tensor, threshold: float = 0.95) -> float:
    """Historical 95%-variance dimension with fractional interpolation."""

    cumulative = _variance_curve(variances)
    if not len(cumulative) or cumulative[-1] <= torch.finfo(cumulative.dtype).eps:
        return 0.0
    upper = int(torch.searchsorted(cumulative, threshold, right=True).item())
    upper = min(upper, len(cumulative) - 1)
    lower = upper - 1
    high = float(cumulative[upper])
    low = 0.0 if lower < 0 else float(cumulative[lower])
    if high <= low:
        return float(upper + 1)
    fraction = (threshold - low) / (high - low)
    return float(1 + lower + fraction)


def _operator_dimension(values: torch.Tensor, threshold: float = 0.95) -> float:
    # The archived code treated eigenvalues of the PSD operators as singular
    # values, then squared them to obtain explained spectral variance.
    return _variance_dimension(values.real.clamp_min(0).square(), threshold)


def _activity_dimension(hidden: torch.Tensor, threshold: float = 0.95) -> float:
    points = hidden.reshape(-1, hidden.shape[-1])
    points = points - points.mean(dim=0, keepdim=True)
    return _variance_dimension(torch.linalg.svdvals(points).square(), threshold)


def _pca_projection(hidden: torch.Tensor, components: int = 3):
    points = hidden.reshape(-1, hidden.shape[-1])
    centered = points - points.mean(dim=0, keepdim=True)
    _, singular, vectors = torch.linalg.svd(centered, full_matrices=False)
    count = min(components, vectors.shape[0])
    projected = (centered @ vectors[:count].T).reshape(hidden.shape[0], hidden.shape[1], count)
    return projected.detach().cpu().numpy(), _variance_dimension(singular.square())


def _operator_bundle(model: Model, inputs: torch.Tensor):
    cell = recurrent_cell(model.rnn)
    hidden = rollout_cell(cell, inputs).detach()
    constraint = recurrent_constraint(cell, inputs, state=hidden)
    jacobian = constraint.param_jac()
    green = constraint.green(
        max_iter=inputs.shape[1] + 1,
        tol=0.0,
        relative=False,
        early_stop=False,
    )
    return {
        "K": jacobian.gram(),
        "PPt": green.gram(),
        "PKPt": (green @ jacobian).gram(),
    }


def _consensus_spectrum(operator, trace_dims, ncomps=None):
    """Return modes of the published all-ones consensus reduction.

    Small smoke systems are diagonalized densely.  Paper-size hidden-only
    reductions retain trial x time and therefore use the canonical matrix-free
    eigensolver instead of materializing a 2700 by 2700 matrix.
    """

    reduced = operator.ones_average(trace_dims)
    dimension = reduced.shape_in.numel()
    requested = dimension if ncomps is None else min(int(ncomps), dimension)
    if dimension <= 512 or requested >= dimension:
        matrix = reduced.full_matrix()
        matrix = (matrix + matrix.mT) / 2
        values, vectors = torch.linalg.eigh(matrix)
        order = torch.argsort(values, descending=True)
        values = values[order].clamp_min(0)
        modes = vectors[:, order].mT.reshape((-1, *reduced.shape_in.as_tuple()))
        return values, modes

    # scipy.eigsh requires k < N.  This matches the archived top-mode analysis,
    # which used 90 components for the 2700-dimensional reductions.
    count = min(requested, dimension - 1)
    values, modes = reduced.eigsh(count, compute_vecs=True, tol=1e-2)
    # scipy's descending slices have negative strides; materialize contiguous
    # arrays before handing them back to torch.
    return (
        torch.as_tensor(np.array(values, copy=True)).clamp_min(0),
        torch.as_tensor(np.array(modes, copy=True)),
    )


def _operator_cumulative(values: torch.Tensor) -> np.ndarray:
    return _variance_curve(values.detach().cpu().clamp_min(0).square()).numpy()


def _cosine_matrix(vectors) -> np.ndarray:
    result = np.zeros((len(vectors), len(vectors)), dtype=np.float64)
    flat = [vector.detach().reshape(-1).double() for vector in vectors]
    for row, left in enumerate(flat):
        for column, right in enumerate(flat):
            denominator = left.norm() * right.norm()
            result[row, column] = float(torch.dot(left, right) / denominator) if denominator else 0.0
    return result


def _pair_scores(matrix: np.ndarray) -> Tuple[float, float]:
    """Return (same response sign, same timing) for [MP, MA, DP, DA]."""

    same_response_sign = np.mean(
        [matrix[0, 2], matrix[2, 0], matrix[1, 3], matrix[3, 1]]
    )
    same_timing = np.mean(
        [matrix[0, 1], matrix[1, 0], matrix[2, 3], matrix[3, 2]]
    )
    return float(same_response_sign), float(same_timing)


def _hidden_alignment(hidden: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    return _cosine_matrix([hidden[labels == index] for index in range(4)])


def _objective_alignment(model: Model, inputs, targets, labels) -> np.ndarray:
    """Cross-task first-order hidden updates through the canonical K/P API."""
    cell = recurrent_cell(model.rnn)
    parameters = dict(cell.named_parameters())
    groups = [(inputs[labels == index], targets[labels == index]) for index in range(4)]
    constraints = [recurrent_constraint(cell, group[0]) for group in groups]
    flows = [
        constraint.green(
            max_iter=group[0].shape[1] + 1,
            tol=0.0,
            relative=False,
            early_stop=False,
        ) @ constraint.param_jac()
        for constraint, group in zip(constraints, groups)
    ]
    gradients = []
    for group_inputs, group_targets in groups:
        hidden = rollout_cell(cell, group_inputs, parameters)
        loss = nn.functional.mse_loss(model.Wout(hidden), group_targets)
        values = torch.autograd.grad(loss, tuple(parameters.values()))
        gradients.append({name: -value for name, value in zip(parameters.keys(), values)})
    updates = [
        [flow(gradient) for gradient in gradients]
        for flow in flows
    ]
    return _row_conditioned_alignment(updates)


def _row_conditioned_alignment(updates) -> np.ndarray:
    """Compute M_ij = cos(delta z_ii, delta z_ij)."""

    count = len(updates)
    result = np.zeros((count, count), dtype=np.float64)
    for destination in range(count):
        reference = updates[destination][destination].detach().reshape(-1).double()
        for source in range(count):
            candidate = updates[destination][source].detach().reshape(-1).double()
            denominator = reference.norm() * candidate.norm()
            result[destination, source] = (
                float(torch.dot(reference, candidate) / denominator)
                if denominator
                else 0.0
            )
    return result


class RunContext:
    def __init__(self, args, preset: Preset, output_dir: Path):
        self.args = args
        self.preset = preset
        self.output_dir = output_dir
        self.device = torch.device(args.device)
        self.figures = tuple(args.selected_figures)
        self.cache = {}
        self.outputs: List[str] = []

    def single_run(self, kind: str, scale: float, activation: str = "tanh"):
        key = ("single", kind, float(scale), activation)
        if key not in self.cache:
            self.cache[key] = self._train_single(kind, scale, activation)
        return self.cache[key]

    def _train_single(self, kind: str, scale: float, activation: str):
        seed = self.args.seed + int(round(scale * 1000)) + (100000 if kind == "gru" else 0)
        generator = seed_all(seed)
        model = _make_model(
            kind, 3, self.preset.hidden_size, 3, activation, scale,
            self.args.lineage, self.device,
        )
        train_inputs, train_targets = memory_task(
            self.preset.train_samples, self.preset.task, noise=True,
            generator=generator, device=self.device,
        )
        eval_inputs, eval_targets = memory_task(
            self.preset.eval_samples, self.preset.task, noise=False, device=self.device,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        snapshots = {0: clone_state_dict(model)}
        history = []
        snapshot_steps = {0, self.preset.single_steps}
        snapshot_steps.update((1000, 5000) if self.args.preset == "paper" else (self.preset.single_steps // 2,))
        converged = self.preset.single_steps
        for step in range(1, self.preset.single_steps + 1):
            indices = torch.randint(
                len(train_inputs), (self.preset.batch_size,), generator=generator
            ).to(self.device)
            loss = nn.functional.mse_loss(model(train_inputs[indices])[0], train_targets[indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-4)
            optimizer.step()
            if step % self.preset.single_eval_every == 0 or step in snapshot_steps:
                with torch.no_grad():
                    eval_loss = nn.functional.mse_loss(model(eval_inputs)[0], eval_targets)
                history.append((step, float(eval_loss)))
                if eval_loss < 0.01665 and converged == self.preset.single_steps:
                    converged = step
            if step in snapshot_steps:
                snapshots[step] = clone_state_dict(model)
        snapshots[self.preset.single_steps] = clone_state_dict(model)
        return {
            "model": model, "states": snapshots, "history": history,
            "converged": converged, "eval_inputs": eval_inputs, "eval_targets": eval_targets,
        }

    def save_figure(self, figure, name: str) -> Path:
        path = self.output_dir / name
        figure.savefig(path, bbox_inches="tight")
        self.outputs.append(str(path))
        return path


def _state_hidden(run, state) -> torch.Tensor:
    _load_state(run["model"], state)
    with torch.no_grad():
        return run["model"](run["eval_inputs"])[1]


def _operator_at_state(run, state):
    _load_state(run["model"], state)
    return _operator_bundle(run["model"], run["eval_inputs"])


def _single_sweep(context: RunContext, kind: str, scales, activation="tanh"):
    key = ("sweep", kind, activation, tuple(scales))
    if key in context.cache:
        return context.cache[key]
    rows = []
    for scale in scales:
        run = context.single_run(kind, scale, activation)
        operator_dimension, activity_dimension = [], []
        for state in (run["states"][0], run["states"][context.preset.single_steps]):
            activity_dimension.append(_activity_dimension(_state_hidden(run, state)))
            values, _ = _consensus_spectrum(
                _operator_at_state(run, state)["K"],
                (2,),
                context.preset.operator_rank_components,
            )
            operator_dimension.append(_operator_dimension(values))
        rows.append({
            "scale": float(scale), "converged": int(run["converged"]),
            "operator_dimension_initial": operator_dimension[0],
            "operator_dimension_final": operator_dimension[1],
            "activity_dimension_initial": activity_dimension[0],
            "activity_dimension_final": activity_dimension[1],
        })
    context.cache[key] = rows
    return rows


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figure_2(context: RunContext):
    plt = _plt()
    rows = _single_sweep(context, "rnn", context.preset.rnn_scales)
    scales = np.array([row["scale"] for row in rows])
    figure = plt.figure(figsize=(15, 7))
    grid = figure.add_gridspec(2, 4)
    axis = figure.add_subplot(grid[0, 0])
    run = context.single_run("rnn", context.preset.rnn_scales[0])
    axis.plot(run["eval_inputs"][0].cpu(), alpha=0.8)
    axis.plot(run["eval_targets"][0].cpu(), linestyle="--", alpha=0.8)
    axis.set_title("A  Memory-Pro task")
    axis = figure.add_subplot(grid[0, 1])
    axis.plot(scales, [row["converged"] for row in rows], color="#A30B37")
    axis.set(title="B  convergence", xlabel="initial scale g", ylabel="iterations")
    axis = figure.add_subplot(grid[0, 2])
    axis.plot(
        scales,
        [row["operator_dimension_initial"] for row in rows],
        label="initial",
    )
    axis.plot(
        scales,
        [row["operator_dimension_final"] for row in rows],
        label="trained",
    )
    axis.set(title="C  consensus K: 95% variance dimension", xlabel="initial scale g")
    axis.legend()
    axis = figure.add_subplot(grid[0, 3])
    axis.plot(
        scales,
        [row["activity_dimension_initial"] for row in rows],
        label="initial",
    )
    axis.plot(
        scales,
        [row["activity_dimension_final"] for row in rows],
        label="trained",
    )
    axis.set(title="hidden activity: 95% variance dimension", xlabel="initial scale g")
    axis.legend()
    examples = (
        min(context.preset.rnn_scales, key=lambda value: abs(value - 1.33)),
        min(context.preset.rnn_scales, key=lambda value: abs(value - 2.33)),
    )
    for column, scale in enumerate(examples):
        run = context.single_run("rnn", scale)
        for offset, step in enumerate((0, context.preset.single_steps)):
            projected, dimension = _pca_projection(_state_hidden(run, run["states"][step]), 2)
            axis = figure.add_subplot(grid[1, column * 2 + offset])
            for trajectory in projected:
                axis.plot(trajectory[:, 0], trajectory[:, 1], alpha=0.5)
                axis.scatter(*trajectory[-1], s=5, color="black")
            axis.set_title("g={:.2f}, step {}, dim={}".format(scale, step, dimension))
            axis.set(xticks=[], yticks=[])
    figure.suptitle("KPFlow Figure 2 — clean numerical reconstruction")
    path = context.save_figure(figure, "figure_02_dynamic_collapse.pdf")
    plt.close(figure)
    return path


def figure_3(context: RunContext):
    plt = _plt()
    run = context.single_run("rnn", 1.0)
    operators = _operator_at_state(run, run["states"][0])
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for axis, key, title in zip(
        axes, ("K", "PPt", "PKPt"), ("K", "P P*", "P K P*")
    ):
        values, _ = _consensus_spectrum(operators[key], (0, 2))
        axis.plot(
            np.arange(1, len(values) + 1),
            _operator_cumulative(values),
            linewidth=2.5,
        )
        axis.axvline(_operator_dimension(values), color="black", linestyle="--")
        axis.set(title=title, xlabel="number of modes", ylim=(0, 1.02))
    axes[0].set_ylabel("cumulative explained spectrum")
    figure.suptitle("KPFlow Figure 3 — historical all-ones consensus")
    path = context.save_figure(figure, "figure_03_operator_spectra.pdf")
    plt.close(figure)
    return path


def _operator_modes(context: RunContext, key: str, figure_number: int):
    plt = _plt()
    run = context.single_run("rnn", 1.33)
    figure, axes = plt.subplots(2, 2, figsize=(10, 6))
    for row, step in enumerate((0, context.preset.single_steps)):
        values, modes = _consensus_spectrum(
            _operator_at_state(run, run["states"][step])[key],
            (2,),
            context.preset.operator_rank_components,
        )
        count = min(context.preset.operator_modes, modes.shape[0])
        for mode in range(count):
            scaled = values[mode] * modes[mode, ..., 0]
            axes[row, 0].plot(scaled.detach().cpu().mT, alpha=0.65)
        axes[row, 0].set(
            title="step {}: scaled trial x time modes".format(step),
            xlabel="time",
        )
        axes[row, 1].plot(_operator_cumulative(values), linewidth=2.5)
        axes[row, 1].axvline(_operator_dimension(values), color="black", linestyle="--")
        axes[row, 1].set(title="step {}: spectrum".format(step), ylim=(0, 1.02))
    figure.suptitle("KPFlow Figure {} — {} consensus modes".format(figure_number, key))
    path = context.save_figure(figure, "figure_{:02d}_{}_modes.pdf".format(figure_number, key.lower()))
    plt.close(figure)
    return path


def figure_5(context):
    return _operator_modes(context, "K", 5)


def figure_6(context):
    return _operator_modes(context, "PPt", 6)


def _kaplan_yorke_from_exponents(exponents: torch.Tensor) -> float:
    exponents = torch.sort(exponents, descending=True).values
    cumulative = torch.cumsum(exponents, 0)
    nonnegative = torch.nonzero(cumulative >= 0).reshape(-1)
    if not len(nonnegative):
        return 0.0
    if int(nonnegative[-1]) == len(exponents) - 1:
        return float(len(exponents))
    index = int(nonnegative[-1])
    return float(index + 1 + cumulative[index] / exponents[index + 1].abs())


def _consensus_fundamental_singular_values(final_maps: torch.Tensor) -> torch.Tensor:
    """Historical trial-consensus SVD, including its published /B scaling."""

    batch, hidden, _ = final_maps.shape
    stacked = final_maps.swapaxes(0, 1).reshape(hidden, batch * hidden) / batch
    return torch.linalg.svdvals(stacked)


def _kaplan_yorke(model: Model, inputs: torch.Tensor) -> float:
    """Kaplan-Yorke dimension of the archived cross-trial consensus map."""

    with torch.no_grad():
        hidden = model(inputs)[1]
        weight = model.rnn.weight_hh_l0
        batch = hidden.shape[0]
        maps = torch.eye(
            model.hidden_size, device=hidden.device, dtype=hidden.dtype
        ).expand(batch, -1, -1).clone()

        if isinstance(model.rnn, BasicRNN):
            cell = model.rnn.cell
            previous = torch.zeros_like(hidden[:, 0])
            identity = torch.eye(
                model.hidden_size, device=hidden.device, dtype=hidden.dtype
            )
            for state in hidden.unbind(dim=1):
                derivative = cell.dsigma(previous)
                jacobian = (1.0 - cell.dt) * identity
                jacobian = jacobian + cell.dt * (
                    weight.unsqueeze(0) * derivative[:, None, :]
                )
                maps = jacobian @ maps
                previous = state
        else:
            for state in hidden.unbind(dim=1):
                derivative = (
                    1.0 - state.square()
                    if model.rnn.nonlinearity == "tanh"
                    else (state > 0).to(state)
                )
                jacobian = derivative[:, :, None] * weight.unsqueeze(0)
                maps = jacobian @ maps

        singular = _consensus_fundamental_singular_values(maps)
        exponents = torch.log(singular.clamp_min(1e-12)) / hidden.shape[1]
    return _kaplan_yorke_from_exponents(exponents)


def figure_10(context: RunContext):
    plt = _plt()
    initial, trained = [], []
    for scale in context.preset.rnn_scales:
        run = context.single_run("rnn", scale)
        for collection, step in ((initial, 0), (trained, context.preset.single_steps)):
            _load_state(run["model"], run["states"][step])
            collection.append(_kaplan_yorke(run["model"], run["eval_inputs"]))
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(context.preset.rnn_scales, initial, label="initial")
    axis.plot(context.preset.rnn_scales, trained, label="trained")
    axis.set(xlabel="initial scale g", ylabel="Kaplan–Yorke dimension", title="KPFlow Figure 10")
    axis.legend()
    path = context.save_figure(figure, "figure_10_lyapunov_dimension.pdf")
    plt.close(figure)
    return path


def figure_11(context: RunContext):
    plt = _plt()
    rows = _single_sweep(context, "gru", context.preset.gru_scales)
    scales = [row["scale"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(scales, [row["converged"] for row in rows])
    axes[0].set(xlabel="initial scale g", ylabel="iterations", title="convergence")
    axes[1].plot(
        scales,
        [row["operator_dimension_initial"] for row in rows],
        label="initial",
    )
    axes[1].plot(
        scales,
        [row["operator_dimension_final"] for row in rows],
        label="trained",
    )
    axes[1].set(
        xlabel="initial scale g",
        title="consensus K: 95% variance dimension",
    )
    axes[1].legend()
    figure.suptitle("KPFlow Figure 11 — GRU extension")
    path = context.save_figure(figure, "figure_11_gru_scale_sweep.pdf")
    plt.close(figure)
    return path


def figure_12(context: RunContext):
    plt = _plt()
    figure, axes = plt.subplots(2, 3, figsize=(11, 7))
    for row, scale in enumerate((1.5, 3.0)):
        run = context.single_run("rnn", scale, activation="relu")
        desired = (
            (0, 1000, 5000)
            if context.args.preset == "paper"
            else (0, context.preset.single_steps // 2, context.preset.single_steps)
        )
        for column, step in enumerate(desired):
            _, state = _nearest_state(run["states"], step)
            projected, dimension = _pca_projection(_state_hidden(run, state), 2)
            for trajectory in projected:
                axes[row, column].plot(trajectory[:, 0], trajectory[:, 1], alpha=0.5)
            axes[row, column].set_title("g={}, step {}, dim={}".format(scale, step, dimension))
            axes[row, column].set(xticks=[], yticks=[])
    figure.suptitle("KPFlow Figure 12 — ReLU RNN dynamics")
    path = context.save_figure(figure, "figure_12_relu_dynamics.pdf")
    plt.close(figure)
    return path


def _train_multitask(
    context: RunContext,
    scale: float,
    repeat: int,
    scale_sweep=False,
    include_objective=True,
):
    key = ("multi", float(scale), repeat, bool(scale_sweep), bool(include_objective))
    if key in context.cache:
        return context.cache[key]
    preset = context.preset
    generator = seed_all(context.args.seed + 200000 + repeat + int(round(scale * 1000)))
    model = _make_model("gru", 7, preset.hidden_size, 3, "tanh", scale, context.args.lineage, context.device)
    train_x, train_y, _ = mixed_memory_tasks(
        preset.train_samples, preset.multitask, noise=True,
        generator=generator, device=context.device,
    )
    eval_x, eval_y, labels = mixed_memory_tasks(
        preset.multi_eval_samples,
        preset.multitask,
        noise=False,
        device=context.device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    evaluation_steps = {0, preset.multi_steps}
    if scale_sweep and include_objective:
        evaluation_steps.update(
            range(0, preset.multi_steps + 1, preset.multi_sweep_eval_every)
        )
        evaluation_steps.update((min(100, preset.multi_steps), min(500, preset.multi_steps)))
    elif not scale_sweep:
        evaluation_steps.update(
            range(0, preset.multi_steps + 1, preset.multi_main_eval_every)
        )
    rows = []

    def evaluate(step):
        with torch.no_grad():
            hidden = model(eval_x)[1]
        row = {
            "step": step,
            "dimension": _activity_dimension(hidden),
            "hidden": _hidden_alignment(hidden, labels),
        }
        if include_objective:
            row["objective"] = _objective_alignment(
                model, eval_x, eval_y, labels
            )
        rows.append(row)

    evaluate(0)
    for step in range(1, preset.multi_steps + 1):
        indices = torch.randint(len(train_x), (preset.batch_size,), generator=generator).to(context.device)
        loss = nn.functional.mse_loss(model(train_x[indices])[0], train_y[indices])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-4)
        optimizer.step()
        if step in evaluation_steps:
            evaluate(step)
    result = {"rows": rows}
    context.cache[key] = result
    return result


def _multitask_main(context):
    key = "multitask-main"
    if key not in context.cache:
        context.cache[key] = [
            _train_multitask(context, 1.0, repeat)
            for repeat in context.args.repeat_indices
        ]
    return context.cache[key]


def _multitask_sweep(context):
    key = "multitask-sweep"
    if key not in context.cache:
        context.cache[key] = [
            (
                scale,
                _train_multitask(
                    context,
                    scale,
                    0,
                    scale_sweep=True,
                    include_objective=15 in context.figures,
                ),
            )
            for scale in context.preset.multitask_scales
        ]
    return context.cache[key]


def figure_4(context: RunContext):
    plt = _plt()
    runs = _multitask_main(context)
    bold = runs[0]["rows"]
    selected = [bold[0], bold[len(bold) // 2], bold[-1]]
    figure = plt.figure(figsize=(13, 7))
    grid = figure.add_gridspec(2, 4)
    for column, row in enumerate(selected):
        axis = figure.add_subplot(grid[0, column])
        image = axis.imshow(row["hidden"], vmin=-1, vmax=1, cmap="coolwarm")
        axis.set_title("hidden, step {}".format(row["step"]))
    figure.colorbar(image, ax=figure.axes[:3], shrink=0.7)
    axis = figure.add_subplot(grid[0, 3])
    image = axis.imshow(selected[-1]["objective"], vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_title("objective updates, final")
    figure.colorbar(image, ax=axis, shrink=0.7)
    axis = figure.add_subplot(grid[1, :2])
    for index, run in enumerate(runs):
        steps = [row["step"] for row in run["rows"]]
        scores = np.array([_pair_scores(row["hidden"]) for row in run["rows"]])
        alpha = 1.0 if index == 0 else 0.25
        axis.plot(steps, scores[:, 0], color="#A30B37", alpha=alpha)
        axis.plot(steps, scores[:, 1], color="#3E6FB0", alpha=alpha)
    axis.set(title="hidden sharing", xlabel="GD iteration", ylabel="cosine similarity")
    axis = figure.add_subplot(grid[1, 2:])
    for index, run in enumerate(runs):
        steps = [row["step"] for row in run["rows"]]
        scores = np.array([_pair_scores(row["objective"]) for row in run["rows"]])
        alpha = 1.0 if index == 0 else 0.25
        axis.plot(steps, np.cumsum(scores[:, 0]), color="#A30B37", alpha=alpha)
        axis.plot(steps, np.cumsum(scores[:, 1]), color="#3E6FB0", alpha=alpha)
    axis.set(title="cumulative objective alignment", xlabel="GD iteration")
    figure.suptitle("KPFlow Figure 4 — Pro/Anti (red) vs Memory/Delay (blue)")
    path = context.save_figure(figure, "figure_04_multitask_interference.pdf")
    plt.close(figure)
    return path


def figure_13(context):
    plt = _plt()
    sweep = _multitask_sweep(context)
    scales = [entry[0] for entry in sweep]
    initial = [entry[1]["rows"][0]["dimension"] for entry in sweep]
    final = [entry[1]["rows"][-1]["dimension"] for entry in sweep]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(scales, initial, label="initial")
    axis.plot(scales, final, label="trained")
    axis.set(xlabel="initial GRU scale g", ylabel="95% activity dimension", title="KPFlow Figure 13")
    axis.legend()
    path = context.save_figure(figure, "figure_13_multitask_dimension.pdf")
    plt.close(figure)
    return path


def figure_14(context):
    plt = _plt()
    sweep = _multitask_sweep(context)
    scales = [entry[0] for entry in sweep]
    initial = np.array([_pair_scores(entry[1]["rows"][0]["hidden"]) for entry in sweep])
    final = np.array([_pair_scores(entry[1]["rows"][-1]["hidden"]) for entry in sweep])
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for axis, values, title in zip(axes, (initial, final), ("initial", "trained")):
        axis.plot(scales, values[:, 0], color="#A30B37", label="Pro/Anti")
        axis.plot(scales, values[:, 1], color="#3E6FB0", label="Memory/Delay")
        axis.set(title=title, xlabel="initial GRU scale g")
    axes[0].set_ylabel("hidden cosine similarity")
    axes[1].legend()
    figure.suptitle("KPFlow Figure 14")
    path = context.save_figure(figure, "figure_14_hidden_multiscale.pdf")
    plt.close(figure)
    return path


def figure_15(context):
    plt = _plt()
    sweep = _multitask_sweep(context)
    target_steps = tuple(
        dict.fromkeys(
            (
                0,
                min(100, context.preset.multi_steps),
                min(500, context.preset.multi_steps),
                context.preset.multi_steps,
            )
        )
    )
    count = len(target_steps)
    figure, axes = plt.subplots(1, count, figsize=(4 * count, 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for target_step, axis in zip(target_steps, axes):
        scales, scores = [], []
        for scale, result in sweep:
            rows = result["rows"]
            row_index = min(
                range(len(rows)),
                key=lambda index: abs(rows[index]["step"] - target_step),
            )
            pair_history = np.asarray(
                [_pair_scores(row["objective"]) for row in rows]
            )
            cumulative = np.cumsum(pair_history, axis=0)
            scales.append(scale)
            scores.append(cumulative[row_index])
        scores = np.asarray(scores)
        axis.plot(scales, scores[:, 0], color="#A30B37", label="Pro/Anti")
        axis.plot(scales, scores[:, 1], color="#3E6FB0", label="Memory/Delay")
        axis.set(title="step {}".format(target_step), xlabel="initial GRU scale g")
    axes[0].set_ylabel("cumulative objective-update cosine")
    axes[-1].legend()
    figure.suptitle("KPFlow Figure 15")
    path = context.save_figure(figure, "figure_15_objective_multiscale.pdf")
    plt.close(figure)
    return path


RUNNERS = {
    2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5, 6: figure_6,
    10: figure_10, 11: figure_11, 12: figure_12,
    13: figure_13, 14: figure_14, 15: figure_15,
}


SCALE_SWEEP_FIGURES = {2, 10, 11, 13, 14, 15}
GRU_FIGURES = {4, 11, 13, 14, 15}


def _parse_figures(values: Sequence[str], run_all: bool = False) -> List[int]:
    if run_all and values:
        raise ValueError("use either --all or --figure, not both")
    if run_all:
        return list(FIGURES)
    if not values:
        raise ValueError("select at least one --figure, or pass --all explicitly")
    result = []
    for value in values:
        for item in value.split(","):
            number = int(item)
            if number not in FIGURES:
                raise ValueError("paper has no Figure {}".format(number))
            if number not in result:
                result.append(number)
    return result


def _slice_values(values, start, stop, label):
    start = 0 if start is None else start
    stop = len(values) if stop is None else stop
    if start < 0 or stop > len(values) or start >= stop:
        raise ValueError(
            "invalid {} slice [{}:{}] for {} values".format(
                label, start, stop, len(values)
            )
        )
    return tuple(values[start:stop])


def _configured_preset(args) -> Preset:
    preset = PRESETS[args.preset]
    return replace(
        preset,
        rnn_scales=_slice_values(
            preset.rnn_scales, args.scale_start, args.scale_stop, "RNN scale"
        ),
        gru_scales=_slice_values(
            preset.gru_scales, args.scale_start, args.scale_stop, "GRU scale"
        ),
        multitask_scales=_slice_values(
            preset.multitask_scales,
            args.scale_start,
            args.scale_stop,
            "multi-task scale",
        ),
    )


def _preset_summary(preset: Preset):
    config = asdict(preset)
    for field in ("rnn_scales", "gru_scales", "multitask_scales"):
        values = config[field]
        config[field] = {
            "count": len(values),
            "first": values[0],
            "last": values[-1],
        }
    return config


def _plan(args, figures, output_dir, preset):
    return {
        "paper": "arXiv:2507.06381v1",
        "preset": args.preset,
        "lineage": args.lineage,
        "device": args.device,
        "seed": args.seed,
        "figures": [
            {"number": number, "title": FIGURES[number][0], "kind": FIGURES[number][1]}
            for number in figures
        ],
        "output_dir": str(output_dir) if output_dir is not None else "<dry-run only>",
        "config": _preset_summary(preset),
        "scale_slice": [args.scale_start, args.scale_stop],
        "repeat_indices": list(args.repeat_indices),
        "consensus_reduction": {
            "figure_3": "legacy all-ones mean over trial and hidden axes",
            "figures_2_5_6_11": "legacy all-ones mean over hidden axis only",
        },
        "scientific_status": (
            "paper-scale shard" if args.preset == "paper" and (
                args.scale_start is not None or args.scale_stop is not None
                or args.repeat_start is not None or args.repeat_stop is not None
            ) else "smoke reconstruction" if args.preset == "smoke" else "paper-scale"
        ),
        "generated_assets_tracked": False,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all", action="store_true", help="select every paper figure explicitly")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    parser.add_argument("--figure", action="append", default=[])
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="required for execution; dry-runs do not write",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=250706381)
    parser.add_argument(
        "--lineage",
        choices=("paper-equation", "archived-pytorch"),
        default="archived-pytorch",
    )
    parser.add_argument("--scale-start", type=int)
    parser.add_argument("--scale-stop", type=int)
    parser.add_argument("--repeat-start", type=int)
    parser.add_argument("--repeat-stop", type=int)
    parser.add_argument("--confirm-paper-scale", action="store_true")
    parser.add_argument(
        "--allow-unsharded-paper",
        action="store_true",
        help="acknowledge that an unsharded paper sweep is not resumable",
    )
    return parser


def main(argv: Sequence[str] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        for number, (title, kind) in FIGURES.items():
            status = "smoke route" if number in RUNNERS else "listed only"
            print("{:>2}  {:9}  {:11}  {}".format(number, kind, status, title))
        return 0
    try:
        figures = _parse_figures(args.figure, args.all)
        preset = _configured_preset(args)
    except ValueError as error:
        raise SystemExit(str(error))

    if args.lineage == "paper-equation" and GRU_FIGURES.intersection(figures):
        raise SystemExit(
            "paper-equation is defined only for rate-RNN figures; select "
            "--lineage archived-pytorch for GRU Figures 4, 11, and 13-15"
        )

    repeat_start = 0 if args.repeat_start is None else args.repeat_start
    repeat_stop = preset.multi_repeats if args.repeat_stop is None else args.repeat_stop
    if repeat_start < 0 or repeat_stop > preset.multi_repeats or repeat_start >= repeat_stop:
        raise SystemExit(
            "invalid repeat slice [{}:{}] for {} repeats".format(
                repeat_start, repeat_stop, preset.multi_repeats
            )
        )
    args.repeat_indices = tuple(range(repeat_start, repeat_stop))
    args.selected_figures = tuple(figures)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")

    output_dir = args.output_dir.resolve() if args.output_dir is not None else None
    plan = _plan(args, figures, output_dir, preset)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if output_dir is None:
        raise SystemExit("--output-dir is required for a real run")
    if args.preset == "paper":
        if not args.confirm_paper_scale:
            raise SystemExit(
                "paper scale requires --confirm-paper-scale after reviewing the dry-run"
            )
        unsharded_scales = args.scale_start is None and args.scale_stop is None
        unsharded_repeats = args.repeat_start is None and args.repeat_stop is None
        needs_scales = bool(SCALE_SWEEP_FIGURES.intersection(figures))
        needs_repeats = 4 in figures
        if (
            (needs_scales and unsharded_scales)
            or (needs_repeats and unsharded_repeats)
        ) and not args.allow_unsharded_paper:
            raise SystemExit(
                "unsharded paper execution is disabled: pass scale/repeat bounds, "
                "or additionally acknowledge it with --allow-unsharded-paper"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(plan)
    manifest["status"] = "running"
    manifest["outputs"] = []
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    context = RunContext(args, preset, output_dir)
    try:
        for number in figures:
            if number not in RUNNERS:
                print("Figure {} is editorial; see FIGURE_MAP.md.".format(number))
                continue
            print("Running Figure {}: {}".format(number, FIGURES[number][0]))
            RUNNERS[number](context)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        manifest["outputs"] = context.outputs
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    manifest["status"] = "complete"
    manifest["outputs"] = context.outputs
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote {}".format(manifest_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
