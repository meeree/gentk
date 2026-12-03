"""Figure 3: Memory-Pro core/GeNTK modes and spectra.

The v2 manuscript uses a GRU, whereas the recovered generating tree uses a
``BasicRNN``.  Both lineages share this one experiment driver and the
canonical recurrent adapter in :mod:`research._shared`; no legacy operator or
model-adapter implementation is copied here.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from gentk import BasicRNNCell, MatrixWrapper
from research._shared import (
    MemoryTaskConfig,
    memory_task,
    recurrent_constraint,
    rollout_cell,
    seed_all,
)


@dataclass(frozen=True)
class MemoryProConfig:
    hidden_size: int
    stimulus_steps: int
    memory_steps: int
    response_steps: int
    training_samples: int
    batch_size: int
    evaluation_trials: int
    input_noise_variance: float
    learning_rate: float
    training_steps: int
    checkpoint_interval: int
    tolerance: float
    rank_probes: int
    reduction_probes: int
    modes: int
    seed: int
    lineage: str

    @property
    def sequence_length(self) -> int:
        return self.stimulus_steps + self.memory_steps + self.response_steps


class MemoryProModel(nn.Module):
    """A paper model assembled from a canonical recurrent cell and readout."""

    def __init__(self, cell: nn.Module, hidden_size: int):
        super().__init__()
        self.cell = cell
        self.readout = nn.Linear(hidden_size, 3)
        nn.init.xavier_normal_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, inputs: torch.Tensor):
        hidden = rollout_cell(self.cell, inputs)
        return self.readout(hidden), hidden


def _make_model(config: MemoryProConfig) -> MemoryProModel:
    seed_all(config.seed)
    if config.lineage == "manuscript":
        cell: nn.Module = nn.GRUCell(3, config.hidden_size)
        with torch.no_grad():
            nn.init.xavier_normal_(cell.weight_ih)
            nn.init.xavier_normal_(cell.weight_hh)
            nn.init.zeros_(cell.bias_ih)
            nn.init.zeros_(cell.bias_hh)
    elif config.lineage == "archive":
        cell = BasicRNNCell(3, config.hidden_size, dt=0.7)
    else:
        raise ValueError("lineage must be 'manuscript' or 'archive'")
    return MemoryProModel(cell, config.hidden_size)


def _config(preset: str, lineage: str) -> MemoryProConfig:
    if preset == "smoke":
        return MemoryProConfig(
            hidden_size=4,
            stimulus_steps=2,
            memory_steps=2,
            response_steps=2,
            training_samples=4,
            batch_size=2,
            evaluation_trials=2,
            input_noise_variance=0.1,
            learning_rate=1e-3 if lineage == "manuscript" else 1e-2,
            training_steps=2,
            checkpoint_interval=2,
            tolerance=0.0,
            rank_probes=3,
            reduction_probes=3,
            modes=2,
            seed=310,
            lineage=lineage,
        )
    return MemoryProConfig(
        hidden_size=256,
        stimulus_steps=30,
        memory_steps=30,
        response_steps=30,
        training_samples=5000,
        batch_size=500,
        evaluation_trials=20,
        input_noise_variance=3.2,
        learning_rate=1e-3 if lineage == "manuscript" else 1e-2,
        training_steps=10_000,
        checkpoint_interval=300,
        tolerance=1e-3,
        rank_probes=21,
        reduction_probes=16,
        modes=30,
        seed=0,
        lineage=lineage,
    )


def _task_config(config: MemoryProConfig) -> MemoryTaskConfig:
    return MemoryTaskConfig(
        stimulus_steps=config.stimulus_steps,
        memory_steps=config.memory_steps,
        response_steps=config.response_steps,
        noise_std=0.0,
    )


def _temporal_reduction(operator, config: MemoryProConfig, seed: int):
    if config.lineage == "archive":
        return operator.ones_average(2)
    return operator.partial_trace_estimate(
        2, nsamp=config.reduction_probes, seed=seed, reduction="mean",
    )


def _core_operator(hidden: torch.Tensor, inputs: torch.Tensor):
    sites = torch.cat((hidden, inputs), dim=-1).reshape(-1, hidden.shape[-1] + 3)
    core = sites @ sites.T
    return MatrixWrapper(core, dev=str(hidden.device)).reshape(
        hidden.shape[:2], hidden.shape[:2]
    )


def _cumulative(values: Sequence[float]) -> list[float]:
    squared = np.square(np.asarray(values, dtype=float))
    total = squared.sum()
    return (np.cumsum(squared) / total).tolist() if total else [0.0] * len(values)


def _mode_array(values) -> np.ndarray:
    array = np.asarray(values)
    return array[..., 0] if array.ndim == 4 and array.shape[-1] == 1 else array


def _measure(
    model: MemoryProModel,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    config: MemoryProConfig,
    step: int,
    *,
    spectra: bool,
):
    with torch.no_grad():
        outputs, hidden = model(inputs)
        loss = float(torch.nn.functional.mse_loss(outputs, targets))
    constraint = recurrent_constraint(model.cell, inputs, state=hidden.detach())
    ntk = constraint.ntk(
        max_iter=config.sequence_length + 1, tol=0.0, relative=False, early_stop=False,
    )
    temporal_ntk = _temporal_reduction(ntk, config, config.seed + step + 11)
    core = _core_operator(hidden.detach(), inputs)
    torch.manual_seed(config.seed + step + 29)
    alignment = float(temporal_ntk.alignment(core, nsamp=config.rank_probes))
    measured: dict[str, object] = {
        "step": step,
        "evaluation_loss": loss,
        "temporal_ntk_core_alignment": alignment,
    }
    if not spectra:
        return measured

    dimension = inputs.shape[0] * inputs.shape[1]
    components = min(config.modes, max(1, dimension - 1))
    ntk_values, ntk_modes = temporal_ntk.svd(
        components, grammian=False, compute_vecs=True
    )
    core_values, core_modes = core.svd(components, grammian=False, compute_vecs=True)
    green = constraint.green(
        max_iter=config.sequence_length + 1, tol=0.0, relative=False, early_stop=False,
    )
    if config.lineage == "archive":
        temporal_green = green.ones_average(2)
    else:
        # P is not PSD; use the reduced P P* spectrum as in the archived SVD.
        temporal_green = green.gram().partial_trace_estimate(
            2, nsamp=config.reduction_probes, seed=config.seed + 47, reduction="mean",
        )
    green_values = temporal_green.svd(components, grammian=False)
    measured["spectra"] = {
        "ntk": np.asarray(ntk_values).tolist(),
        "core": np.asarray(core_values).tolist(),
        "propagator": np.asarray(green_values).tolist(),
    }
    measured["modes"] = {
        "ntk": _mode_array(ntk_modes).tolist(),
        "core": _mode_array(core_modes).tolist(),
    }
    return measured


def _train(config: MemoryProConfig):
    generator = seed_all(config.seed)
    model = _make_model(config)
    task = _task_config(config)
    clean_inputs, clean_targets = memory_task(
        config.training_samples, task, noise=False, generator=generator
    )
    evaluation_inputs = clean_inputs[: config.evaluation_trials]
    evaluation_targets = clean_targets[: config.evaluation_trials]
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)

    history = [
        _measure(model, evaluation_inputs, evaluation_targets, config, 0, spectra=True,)
    ]
    for step in range(1, config.training_steps + 1):
        indices = torch.randint(
            config.training_samples, (config.batch_size,), generator=generator,
        )
        batch_inputs = clean_inputs[indices].clone()
        if config.input_noise_variance:
            noise = torch.randn(
                batch_inputs.shape, generator=generator, dtype=batch_inputs.dtype,
            )
            batch_inputs += math.sqrt(config.input_noise_variance) * noise
        batch_targets = clean_targets[indices]
        optimizer.zero_grad()
        outputs, _ = model(batch_inputs)
        loss = torch.nn.functional.mse_loss(outputs, batch_targets)
        loss.backward()
        optimizer.step()
        analyze = (
            step % config.checkpoint_interval == 0 or step == config.training_steps
        )
        if analyze:
            history.append(
                _measure(
                    model,
                    evaluation_inputs,
                    evaluation_targets,
                    config,
                    step,
                    spectra=False,
                )
            )
        if config.tolerance and float(loss) < config.tolerance:
            break
    return history, evaluation_inputs, evaluation_targets


def _write_outputs(
    output_dir: Path,
    history: Sequence[dict[str, object]],
    inputs: torch.Tensor,
    targets: torch.Tensor,
):
    history_path = output_dir / "figure_3_training.csv"
    with history_path.open("w", newline="") as handle:
        fields = ("step", "evaluation_loss", "temporal_ntk_core_alignment")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in history)

    initial = history[0]
    spectra = initial["spectra"]
    assert isinstance(spectra, dict)
    spectrum_path = output_dir / "figure_3_spectra.csv"
    with spectrum_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("operator", "mode", "singular_value", "cumulative_variance"))
        for operator, values in spectra.items():
            cumulative = _cumulative(values)
            for index, (value, variance) in enumerate(zip(values, cumulative), 1):
                writer.writerow((operator, index, value, variance))

    modes = initial["modes"]
    assert isinstance(modes, dict)
    mode_path = output_dir / "figure_3_modes.csv"
    with mode_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("operator", "mode", "trial", "time", "value"))
        for operator, values in modes.items():
            array = np.asarray(values)
            for mode in range(array.shape[0]):
                for trial in range(array.shape[1]):
                    for time in range(array.shape[2]):
                        writer.writerow(
                            (operator, mode + 1, trial, time, array[mode, trial, time])
                        )

    figure_path = output_dir / "figure_3_memory_pro.pdf"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    axes[0, 0].plot(inputs[0].detach().cpu())
    axes[0, 0].plot(targets[0].detach().cpu(), linestyle="--")
    axes[0, 0].set(title="Memory-Pro input / target", xlabel="time")
    steps = [int(row["step"]) for row in history]
    axes[0, 1].plot(
        steps,
        [float(row["temporal_ntk_core_alignment"]) for row in history],
        marker="o",
    )
    axes[0, 1].set(title="Temporal GeNTK/core alignment", xlabel="GD step")
    for operator, values in spectra.items():
        axes[1, 0].plot(range(1, len(values) + 1), _cumulative(values), label=operator)
    axes[1, 0].set(title="Cumulative spectral variance", xlabel="mode")
    axes[1, 0].legend(frameon=False)
    ntk_modes = np.asarray(modes["ntk"])
    for index in range(min(3, ntk_modes.shape[0])):
        axes[1, 1].plot(ntk_modes[index].T, alpha=0.55)
    axes[1, 1].set(title="Dominant temporal GeNTK modes", xlabel="time")
    figure.savefig(figure_path)
    plt.close(figure)
    return history_path, spectrum_path, mode_path, figure_path


def run(
    output_dir: Path,
    preset: str,
    figures: Sequence[int],
    lineage: str,
    shard: tuple[int, int] = (0, 1),
) -> dict[str, object]:
    if tuple(figures) != (3,):
        raise ValueError("memory_pro owns only Figure 3")
    if shard != (0, 1):
        raise ValueError("Figure 3 is a sequential training run and cannot be sharded")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _config(preset, lineage)
    history, inputs, targets = _train(config)
    history_path, spectrum_path, mode_path, figure_path = _write_outputs(
        output_dir, history, inputs, targets
    )
    result: dict[str, object] = {
        "scope": (
            "v2 GRU source reconstruction"
            if lineage == "manuscript"
            else "recovered BasicRNN source lineage"
        ),
        "figure": 3,
        "config": asdict(config),
        "reduction": (
            "fixed-probe tensor partial-trace estimate"
            if lineage == "manuscript"
            else "archived all-ones average"
        ),
        "outputs": {
            "training_csv": str(history_path),
            "spectra_csv": str(spectrum_path),
            "modes_csv": str(mode_path),
            "figure": str(figure_path),
        },
        "provenance_notes": [
            "The v2 paper specifies a GRU, H=256, 30/30/30 phases, batch 500, "
            "5000 samples, noise variance 3.2, and learning rate 1e-3.",
            "The recovered mem_pro_init_example source instead constructs a "
            "BasicRNN with dt=0.7 and its recorded-data path names lr=1e-2.",
            "The archive saves every 100 steps and analyzes every third checkpoint; "
            "this is represented directly as a 300-step analysis interval.",
            "No exact GRU Figure-3 generator was recovered, so gate initialization "
            "and clean-pool sampling are explicit rather than hidden assumptions.",
        ],
    }
    manifest = output_dir / "memory_pro_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def run_smoke(output_dir: Path, seed: int = 310) -> dict[str, object]:
    del seed
    return run(output_dir, "smoke", (3,), "manuscript")
