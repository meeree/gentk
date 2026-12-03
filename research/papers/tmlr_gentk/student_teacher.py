"""Figures 5, 6, and 11: vanilla-RNN GeNTK measurements and training.

The recovered campaigns copied the same student/teacher model three times.
This module owns it once and makes the manuscript/archive differences explicit:
the manuscript uses Xavier-normal recurrent weights, teacher gain one, and
both input/recurrent blocks for the width sweep; the revision script used an
orthogonal recurrent matrix, teacher gain 1.2, and recurrent weights only.

Figure 5 additionally owns the six loss/rank/overlap trajectories selected by
the archived script.  They are intentionally archive-only: the manuscript and
source disagree on input channels and recurrent initialization, and the source
never calls its three-trajectory-panel helper when assembling the final figure.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn

from research._io import atomic_json, atomic_torch_save
from research._shared import recurrent_constraint, rollout_cell, seed_all

from .metrics import (
    participation_rank_from_gram,
    seeded_effective_ranks,
    temporal_spatial_reductions,
)
from .plotting import merge_rows_csv, select_shard, write_rows_csv


@dataclass(frozen=True)
class RNNConfig:
    sequence_length: int = 40
    input_size: int = 16
    input_rank: int = 4
    hidden_size: int = 64
    output_size: int = 1
    batch_size: int = 32
    student_gain: float = 1.0
    teacher_gain: float = 1.0
    trainable: str = "recurrent"
    probes: int = 21
    reduction_probes: int = 16
    normalize_latent: bool = False
    seed: int = 0
    lineage: str = "manuscript"
    device: str = "cpu"


class VanillaRNNCell(nn.Module):
    """Exact ``tanh(W_in x + b_in + W h)`` cell used in the campaigns."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.bias_ih = nn.Parameter(torch.zeros(hidden_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(
            torch.nn.functional.linear(inputs, self.weight_ih, self.bias_ih)
            + torch.nn.functional.linear(hidden, self.weight_hh)
        )


@dataclass
class TeacherStudent:
    config: RNNConfig
    teacher: VanillaRNNCell
    student: VanillaRNNCell
    readout_weight: torch.Tensor
    readout_bias: torch.Tensor
    input_basis: torch.Tensor

    @torch.no_grad()
    def sample(
        self, batch_size: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = self.config.batch_size if batch_size is None else batch_size
        latent = torch.randn(
            batch_size,
            self.config.sequence_length,
            self.config.input_rank,
            device=self.config.device,
        )
        if self.config.normalize_latent:
            latent = latent / self.config.input_rank ** 0.5
        inputs = latent @ self.input_basis.T
        teacher_hidden = rollout_cell(self.teacher, inputs)
        targets = torch.nn.functional.linear(
            teacher_hidden, self.readout_weight, self.readout_bias
        )
        return inputs, targets


def _initialize_weight(weight: torch.Tensor, gain: float, lineage: str) -> None:
    if lineage == "manuscript":
        nn.init.xavier_normal_(weight, gain=gain)
    elif lineage == "archive":
        nn.init.orthogonal_(weight, gain=gain)
    else:
        raise ValueError("lineage must be 'manuscript' or 'archive'")


def make_system(config: RNNConfig) -> TeacherStudent:
    if config.trainable not in ("recurrent", "input", "both"):
        raise ValueError("trainable must be recurrent, input, or both")
    if config.input_rank > config.input_size:
        raise ValueError("input_rank cannot exceed input_size")
    seed_all(config.seed)
    teacher = VanillaRNNCell(config.input_size, config.hidden_size).to(config.device)
    student = VanillaRNNCell(config.input_size, config.hidden_size).to(config.device)
    with torch.no_grad():
        nn.init.xavier_normal_(teacher.weight_ih)
        _initialize_weight(teacher.weight_hh, config.teacher_gain, config.lineage)
        teacher.bias_ih.zero_()
        student.load_state_dict(teacher.state_dict())
        if config.trainable in ("recurrent", "both"):
            _initialize_weight(student.weight_hh, config.student_gain, config.lineage)
        if config.trainable in ("input", "both"):
            nn.init.xavier_normal_(student.weight_ih, gain=config.student_gain)
            student.bias_ih.zero_()
        readout_weight = torch.empty(
            config.output_size, config.hidden_size, device=config.device
        )
        nn.init.xavier_normal_(readout_weight)
        readout_bias = torch.zeros(config.output_size, device=config.device)
        basis, _ = torch.linalg.qr(
            torch.randn(config.input_size, config.input_rank, device=config.device),
            mode="reduced",
        )
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        student.weight_ih.requires_grad_(config.trainable in ("input", "both"))
        student.bias_ih.requires_grad_(config.trainable in ("input", "both"))
        student.weight_hh.requires_grad_(config.trainable in ("recurrent", "both"))
    return TeacherStudent(config, teacher, student, readout_weight, readout_bias, basis)


def _active_parameters(
    cell: VanillaRNNCell, trainable: str
) -> Mapping[str, torch.Tensor]:
    parameters = dict(cell.named_parameters())
    if trainable == "recurrent":
        return {"weight_hh": parameters["weight_hh"]}
    if trainable == "input":
        return {
            "weight_ih": parameters["weight_ih"],
            "bias_ih": parameters["bias_ih"],
        }
    return parameters


def _measure_system(
    system: TeacherStudent, inputs: torch.Tensor, targets: torch.Tensor,
) -> dict[str, float]:
    """Measure one existing student without reconstructing its parameters."""

    config = system.config
    hidden = rollout_cell(system.student, inputs).detach()
    parameters = _active_parameters(system.student, config.trainable)
    constraint = recurrent_constraint(
        system.student, inputs, state=hidden, theta=parameters
    )
    ntk = constraint.ntk(
        max_iter=config.sequence_length + 1, tol=0.0, relative=False, early_stop=False,
    )
    temporal, spatial = temporal_spatial_reductions(
        ntk, config.lineage, config.reduction_probes, config.seed
    )
    temporal_rank, spatial_rank, full_rank = seeded_effective_ranks(
        ntk, temporal, spatial, config.probes, config.seed
    )
    target_alignment = float(temporal.rayleigh_coef(targets))
    torch.manual_seed(config.seed + 40_000)
    # The current Hutch++ trace estimator needs at least three probes. Paper
    # and smoke configurations already satisfy this; the guard keeps tiny API
    # checks well-defined without changing publication settings.
    full_trace = float(ntk.trace(nsamp=max(config.probes, 3)))

    activity = torch.cat((hidden, inputs), dim=-1).reshape(
        -1, hidden.shape[-1] + inputs.shape[-1]
    )
    activity_gram = activity.T @ activity
    identity = torch.eye(config.hidden_size, device=hidden.device, dtype=hidden.dtype)
    resolvent = torch.linalg.inv(identity - system.student.weight_hh.detach())
    resolvent_gram = resolvent @ resolvent.T
    return {
        "temporal_effective_rank": temporal_rank,
        "spatial_effective_rank": spatial_rank,
        "target_rayleigh_coefficient": target_alignment,
        "relative_target_overlap": target_alignment / max(full_trace, 1e-12),
        "full_effective_rank": full_rank,
        "full_trace": full_trace,
        "activity_effective_rank": participation_rank_from_gram(activity_gram),
        "resolvent_effective_rank": participation_rank_from_gram(resolvent_gram),
    }


def measure(config: RNNConfig) -> dict[str, float]:
    """Compute the paper's temporal/spatial ranks for one initialization."""

    system = make_system(config)
    inputs, targets = system.sample()
    return _measure_system(system, inputs, targets)


def _figure5_configs(preset: str, lineage: str) -> Iterable[tuple[int, RNNConfig]]:
    if preset == "smoke":
        gains = (0.5, 1.5)
        ranks = (1, 3)
        seeds = (0,)
        hidden = 5
        sequence = 4
        batch = 2
        probes = 3
    else:
        gains = tuple(float(value) for value in np.linspace(0.0, 3.0, 50))
        ranks = tuple(range(2, 63, 4))
        seeds = (0, 1, 2)
        hidden = 64
        sequence = 40
        batch = 200
        probes = 50
    for trainable in ("recurrent", "input"):
        for seed in seeds:
            for rank in ranks:
                # The archived code fixed input_size=16 and clipped requested
                # ranks. The manuscript varies the actual input dimension.
                input_size = rank if lineage == "manuscript" else max(16, min(rank, 16))
                effective_rank = rank if lineage == "manuscript" else min(rank, 16)
                for gain in gains:
                    yield rank, RNNConfig(
                        sequence_length=sequence,
                        input_size=input_size,
                        input_rank=effective_rank,
                        hidden_size=hidden,
                        batch_size=batch,
                        student_gain=gain,
                        teacher_gain=1.0,
                        trainable=trainable,
                        probes=probes,
                        # The Figure-5 source leaves the rank-dependent
                        # normalization commented out in both lineages.
                        normalize_latent=False,
                        seed=seed,
                        lineage=lineage,
                    )


def _figure6_configs(preset: str, lineage: str) -> Iterable[RNNConfig]:
    widths = (
        (4, 8)
        if preset == "smoke"
        else (
            # Exact final campaign grid recovered from
            # rnn_width_rank_21probe_final_outputs/settings.json.
            32,
            64,
            128,
            256,
            512,
            768,
            1024,
            1280,
            1536,
            1792,
            2048,
            2560,
            3072,
            3584,
            4096,
            4608,
            5120,
            5632,
        )
    )
    seeds = (0,) if preset == "smoke" else (0, 1, 2)
    for width in widths:
        for seed in seeds:
            yield RNNConfig(
                sequence_length=4 if preset == "smoke" else 40,
                input_size=3 if preset == "smoke" else 16,
                input_rank=2 if preset == "smoke" else 4,
                hidden_size=width,
                batch_size=2 if preset == "smoke" else 32,
                teacher_gain=1.0 if lineage == "manuscript" else 1.2,
                student_gain=1.0,
                trainable="both" if lineage == "manuscript" else "recurrent",
                probes=3 if preset == "smoke" else 21,
                normalize_latent=lineage == "archive",
                seed=seed,
                lineage=lineage,
            )


def _figure11_configs(
    preset: str, lineage: str
) -> Iterable[tuple[str, int, RNNConfig]]:
    if preset == "smoke":
        controls = {
            "sequence_length": (3, 5),
            "batch_size": (1, 2),
            "input_rank": (1, 3),
        }
        width, seeds, probes = 6, (0,), 3
        base = RNNConfig(
            sequence_length=4,
            input_size=3,
            input_rank=2,
            hidden_size=width,
            batch_size=2,
        )
    else:
        controls = {
            "sequence_length": (20, 40, 80),
            "batch_size": (8, 16, 32, 64),
            "input_rank": (1, 2, 4, 8, 16),
        }
        width, seeds, probes = 1024, (0, 1, 2), 21
        base = RNNConfig(hidden_size=width)
    base = replace(
        base,
        teacher_gain=1.0 if lineage == "manuscript" else 1.2,
        trainable="both" if lineage == "manuscript" else "recurrent",
        probes=probes,
        normalize_latent=lineage == "archive",
        lineage=lineage,
    )
    for control, values in controls.items():
        for value in values:
            for seed in seeds:
                config = replace(base, seed=seed)
                if control == "sequence_length":
                    config = replace(config, sequence_length=value)
                elif control == "batch_size":
                    config = replace(config, batch_size=value)
                else:
                    config = replace(config, input_rank=value)
                yield control, value, config


@dataclass(frozen=True)
class Figure5TrainingConfig:
    """One source-derived student/teacher training trajectory."""

    run_id: str
    requested_input_rank: int
    rnn: RNNConfig
    steps: int
    eval_every: int
    learning_rate: float
    momentum: float
    weight_decay: float
    grad_clip: Optional[float]
    eval_batch_size: int


def _figure5_training_configs(
    preset: str, lineage: str
) -> Iterable[Figure5TrainingConfig]:
    """Return only the six training cases selected by the archived source.

    The v2 manuscript changes architecture/initialization semantics but does
    not specify a replacement selection grid for these trajectory panels.
    Consequently, full training is defined for ``archive`` only; the
    manuscript lineage remains a provenance blocker in the registry.
    """

    if lineage != "archive":
        return
    if preset == "smoke":
        cases = (("recurrent", 0.5, 1), ("input", 1.5, 3))
        hidden, sequence, input_size = 5, 4, 3
        steps, eval_every, batch, eval_batch, probes = 4, 1, 2, 3, 3
    elif preset == "paper":
        cases = (
            ("recurrent", 0.5, 15),
            ("recurrent", 1.5, 15),
            ("recurrent", 2.0, 15),
            ("input", 0.5, 15),
            ("input", 1.5, 30),
            ("input", 2.0, 30),
        )
        hidden, sequence, input_size = 64, 40, 16
        steps, eval_every, batch, eval_batch, probes = 100_000, 250, 128, 512, 50
    else:
        raise ValueError("preset must be 'smoke' or 'paper'")

    for trainable, gain, requested_rank in cases:
        effective_rank = min(requested_rank, input_size)
        name = "{}_g{:g}_rank{:02d}".format(trainable, gain, requested_rank)
        yield Figure5TrainingConfig(
            run_id=name,
            requested_input_rank=requested_rank,
            rnn=RNNConfig(
                sequence_length=sequence,
                input_size=input_size,
                input_rank=effective_rank,
                hidden_size=hidden,
                batch_size=batch,
                student_gain=gain,
                teacher_gain=1.0,
                trainable=trainable,
                probes=probes,
                reduction_probes=3 if preset == "smoke" else 16,
                normalize_latent=False,
                seed=0,
                lineage="archive",
            ),
            steps=steps,
            eval_every=eval_every,
            learning_rate=1e-2,
            momentum=0.0,
            weight_decay=0.0,
            grad_clip=None,
            eval_batch_size=eval_batch,
        )


def _atomic_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    write_rows_csv(temporary, rows)
    temporary.replace(path)


def _system_state(system: TeacherStudent) -> dict[str, object]:
    """Serialize every tensor needed to evaluate a trained student."""

    return {
        "student": system.student.state_dict(),
        "teacher": system.teacher.state_dict(),
        "readout_weight": system.readout_weight,
        "readout_bias": system.readout_bias,
        "input_basis": system.input_basis,
    }


def _load_system_state(system: TeacherStudent, state: Mapping[str, object]) -> None:
    system.student.load_state_dict(state["student"])
    system.teacher.load_state_dict(state["teacher"])
    with torch.no_grad():
        system.readout_weight.copy_(state["readout_weight"])
        system.readout_bias.copy_(state["readout_bias"])
        system.input_basis.copy_(state["input_basis"])


def _output_loss(system: TeacherStudent, inputs, targets) -> torch.Tensor:
    hidden = rollout_cell(system.student, inputs)
    predictions = torch.nn.functional.linear(
        hidden, system.readout_weight, system.readout_bias
    )
    return torch.nn.functional.mse_loss(predictions, targets)


def _evaluate_training_run(
    system: TeacherStudent, training: Figure5TrainingConfig, last_loss: float
) -> dict[str, float]:
    with torch.no_grad():
        train_inputs, train_targets = system.sample(training.rnn.batch_size)
        train_loss = float(_output_loss(system, train_inputs, train_targets))
        inputs, targets = system.sample(training.eval_batch_size)
        test_loss = float(_output_loss(system, inputs, targets))

    # Probe randomness is isolated from the training-data stream. The old
    # script coupled both through global RNG state; manifests disclose this
    # intentional reproducibility repair.
    devices = []
    if inputs.device.type == "cuda":
        devices = [inputs.device]
    with torch.random.fork_rng(devices=devices):
        metrics = _measure_system(system, inputs, targets)
    return {
        "last_minibatch_loss": last_loss,
        "train_loss": train_loss,
        "test_loss": test_loss,
        **metrics,
    }


def _train_figure5_run(
    output_dir: Path, training: Figure5TrainingConfig
) -> list[dict[str, object]]:
    """Run or resume one archived trajectory, committing every evaluation."""

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "training_manifest.json"
    state_path = output_dir / "training_state.pt"
    final_path = output_dir / "model_final.pt"
    expected = asdict(training)
    existing = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    )
    if existing is not None and existing.get("config") != expected:
        raise ValueError("Figure-5 training config changed in " + str(output_dir))
    if existing is None and any(output_dir.iterdir()):
        raise ValueError(
            "Figure-5 run directory is nonempty without a manifest: " + str(output_dir)
        )
    if existing is not None and existing.get("status") == "complete":
        if not final_path.is_file():
            raise ValueError("completed Figure-5 run is missing " + str(final_path))
        return list(existing["history"])

    system = make_system(training.rnn)
    parameters = list(
        _active_parameters(system.student, training.rnn.trainable).values()
    )
    optimizer = torch.optim.SGD(
        parameters,
        lr=training.learning_rate,
        momentum=training.momentum,
        weight_decay=training.weight_decay,
    )
    completed_step = 0
    history: list[dict[str, object]] = []
    if state_path.is_file():
        state = torch.load(state_path, map_location=training.rnn.device)
        _load_system_state(system, state["system"])
        optimizer.load_state_dict(state["optimizer"])
        completed_step = int(state["completed_step"])
        history = list(state["history"])
        torch.set_rng_state(state["torch_rng_state"])
        cuda_state = state.get("cuda_rng_state_all")
        if training.rnn.device.startswith("cuda") and cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    elif existing is not None and int(existing.get("completed_step", 0)):
        raise ValueError("Figure-5 manifest records progress but state is missing")

    manifest = {
        "schema": 2,
        "paper": "arXiv:2605.08746v2 Figure 5",
        "scope": "archive-lineage reconstruction; not a manuscript reproduction",
        "config": expected,
        "completed_step": completed_step,
        "history": history,
        "rng_note": (
            "operator probes use fixed per-run seeds and are isolated from "
            "training-data RNG; the archived script drew fresh probes from and "
            "advanced one global stream"
        ),
        "source_discrepancies": [
            "the source fixes 16 channels and clips requested rank 30 to 16",
            "the source uses orthogonal recurrence while v2 says Xavier normal",
            "the source default teacher gain is 1.2 but base_cfg() selects 1.0",
            "rank-dependent latent normalization is commented out",
            "the trajectory helper is never called by the final assembly",
            "fixed isolated probes replace the source's globally coupled probes",
        ],
        "status": "running",
    }
    atomic_json(manifest_path, manifest)
    last_loss = float("nan")
    try:
        for step in range(completed_step + 1, training.steps + 1):
            system.student.train()
            inputs, targets = system.sample(training.rnn.batch_size)
            optimizer.zero_grad(set_to_none=True)
            loss = _output_loss(system, inputs, targets)
            loss.backward()
            if training.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(parameters, training.grad_clip)
            optimizer.step()
            last_loss = float(loss.detach())

            if step == 1 or step % training.eval_every == 0:
                metrics = _evaluate_training_run(system, training, last_loss)
                history.append(
                    {
                        "run_id": training.run_id,
                        "trainable": training.rnn.trainable,
                        "student_gain": training.rnn.student_gain,
                        "requested_input_rank": training.requested_input_rank,
                        "effective_input_rank": training.rnn.input_rank,
                        "seed": training.rnn.seed,
                        "step": step,
                        **metrics,
                    }
                )
                completed_step = step
                atomic_torch_save(
                    state_path,
                    {
                        "system": _system_state(system),
                        "optimizer": optimizer.state_dict(),
                        "completed_step": completed_step,
                        "history": history,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state_all": (
                            torch.cuda.get_rng_state_all()
                            if training.rnn.device.startswith("cuda")
                            else None
                        ),
                    },
                )
                manifest["completed_step"] = completed_step
                manifest["history"] = history
                atomic_json(manifest_path, manifest)

        atomic_torch_save(
            final_path,
            {"system": _system_state(system), "config": expected, "history": history,},
        )
        manifest["completed_step"] = training.steps
        manifest["status"] = "complete"
        atomic_json(manifest_path, manifest)
        return history
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise


def _figure5_training_expected(preset: str, lineage: str):
    expected = []
    for training in _figure5_training_configs(preset, lineage):
        steps = tuple(
            sorted(
                {
                    1,
                    *range(
                        training.eval_every, training.steps + 1, training.eval_every
                    ),
                }
            )
        )
        expected.extend({"run_id": training.run_id, "step": step} for step in steps)
    return expected


def _plot_figure5_training(output_dir: Path, rows: Sequence[dict[str, object]]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = output_dir / "figure_5_training.pdf"
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for run_id in sorted({str(row["run_id"]) for row in rows}):
        selected = sorted(
            (row for row in rows if str(row["run_id"]) == run_id),
            key=lambda row: int(row["step"]),
        )
        steps = [int(row["step"]) for row in selected]
        axes[0].plot(steps, [float(row["test_loss"]) for row in selected], label=run_id)
        axes[1].plot(
            steps,
            [float(row["temporal_effective_rank"]) for row in selected],
            label=run_id,
        )
        overlap = [float(row["relative_target_overlap"]) for row in selected]
        finite_overlap = np.asarray(overlap) < 1e8
        axes[2].plot(
            np.asarray(steps)[finite_overlap],
            np.asarray(overlap)[finite_overlap],
            label=run_id,
        )
    axes[0].set(xlabel="training step", ylabel="test MSE", yscale="log")
    axes[1].set(xlabel="training step", ylabel="temporal GeNTK rank")
    axes[2].set(xlabel="training step", ylabel="relative target overlap")
    axes[0].legend(frameon=False, fontsize=6)
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.savefig(path)
    plt.close(figure)
    return str(path)


def _plot(output_dir: Path, figure: int, rows: Sequence[dict[str, object]]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = output_dir / ("figure_{}_rnn.pdf".format(figure))
    if figure == 5:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
        for row_index, trainable in enumerate(("recurrent", "input")):
            # The recovered campaign computed through gain 3.0 but the final
            # heatmap explicitly displayed only gains <= 2.5.
            subset = [
                row
                for row in rows
                if row["trainable"] == trainable and float(row["student_gain"]) <= 2.5
            ]
            gains = sorted({float(row["student_gain"]) for row in subset})
            ranks = sorted({int(row["requested_input_rank"]) for row in subset})
            for axis, key, title in zip(
                axes[row_index],
                (
                    "spatial_effective_rank",
                    "temporal_effective_rank",
                    "relative_target_overlap",
                ),
                ("spatial", "temporal", "target overlap"),
            ):
                matrix = np.array(
                    [
                        [
                            np.mean(
                                [
                                    float(row[key])
                                    for row in subset
                                    if int(row["requested_input_rank"]) == rank
                                    and float(row["student_gain"]) == gain
                                ]
                            )
                            for gain in gains
                        ]
                        for rank in ranks
                    ]
                )
                image = axis.imshow(matrix, aspect="auto", origin="lower")
                axis.set(
                    title="{}: {}".format(trainable, title),
                    xlabel="gain index",
                    ylabel="input-rank index",
                )
                fig.colorbar(image, ax=axis)
    elif figure == 6:
        fig, axis = plt.subplots(figsize=(5, 3.4), constrained_layout=True)
        widths = sorted({int(row["hidden_size"]) for row in rows})
        for key, label in (
            ("temporal_effective_rank", "temporal"),
            ("spatial_effective_rank", "spatial"),
        ):
            means = [
                np.mean(
                    [
                        float(row[key])
                        for row in rows
                        if int(row["hidden_size"]) == width
                    ]
                )
                for width in widths
            ]
            axis.plot(widths, means, marker="o", label=label)
        axis.set_xscale("log", base=2)
        axis.set(
            xlabel="hidden width", ylabel="effective rank", title="RNN width scaling"
        )
        axis.legend(frameon=False)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
        for axis, control in zip(axes, ("sequence_length", "batch_size", "input_rank")):
            subset = [row for row in rows if row["control"] == control]
            values = sorted({int(row["control_value"]) for row in subset})
            for key, label in (
                ("temporal_effective_rank", "temporal NTK"),
                ("activity_effective_rank", "activity"),
                ("resolvent_effective_rank", "resolvent"),
            ):
                means = [
                    np.mean(
                        [
                            float(row[key])
                            for row in subset
                            if int(row["control_value"]) == value
                        ]
                    )
                    for value in values
                ]
                axis.plot(values, means, marker="o", label=label)
            axis.set(xlabel=control.replace("_", " "), ylabel="effective rank")
        axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def run(
    output_dir: Path,
    preset: str,
    figures: Sequence[int],
    lineage: str,
    shard: tuple[int, int] = (0, 1),
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "scope": "paper configurations"
        if preset == "paper"
        else "bounded structural smoke",
        "lineage": lineage,
        "shard": {"index": shard[0], "count": shard[1]},
        "effective_rank": "participation ratio tr(A)^2 / tr(A^2)",
        "reduction": (
            "fixed-probe tensor partial-trace estimate"
            if lineage == "manuscript"
            else "historical all-ones average"
        ),
        "figures": {},
    }
    figure_results = result["figures"]
    assert isinstance(figure_results, dict)
    for figure in figures:
        rows = []
        training_rows: list[dict[str, object]] = []
        training_configs: list[Figure5TrainingConfig] = []
        csv_path = output_dir / ("figure_{}_rnn.csv".format(figure))
        if figure == 5:
            configs = list(select_shard(_figure5_configs(preset, lineage), shard))
            expected = [
                {**asdict(config), "requested_input_rank": requested_rank}
                for requested_rank, config in configs
            ]
            if csv_path.is_file():
                rows = merge_rows_csv((csv_path,), expected_configurations=expected)
            else:
                for requested_rank, config in configs:
                    rows.append(
                        {
                            **asdict(config),
                            "requested_input_rank": requested_rank,
                            **measure(config),
                        }
                    )
            training_configs = list(
                select_shard(_figure5_training_configs(preset, lineage), shard)
            )
        elif figure == 6:
            for config in select_shard(_figure6_configs(preset, lineage), shard):
                rows.append({**asdict(config), **measure(config)})
        elif figure == 11:
            configs = select_shard(_figure11_configs(preset, lineage), shard)
            for control, value, config in configs:
                rows.append(
                    {
                        "control": control,
                        "control_value": value,
                        **asdict(config),
                        **measure(config),
                    }
                )
        else:
            raise ValueError("student_teacher does not own Figure {}".format(figure))
        if not rows:
            raise ValueError(
                "selected shard has no Figure {} configurations".format(figure)
            )
        _atomic_rows(csv_path, rows)
        for training in training_configs:
            training_rows.extend(
                _train_figure5_run(
                    output_dir / "figure_5_training_runs" / training.run_id, training,
                )
            )
        figure_path = None if shard[1] > 1 else _plot(output_dir, figure, rows)
        training_csv = None
        training_figure = None
        if figure == 5 and training_rows:
            training_csv_path = output_dir / "figure_5_training.csv"
            _atomic_rows(training_csv_path, training_rows)
            training_csv = str(training_csv_path)
            if shard[1] == 1:
                training_figure = _plot_figure5_training(output_dir, training_rows)
        figure_results[str(figure)] = {
            "rows": len(rows),
            "csv": str(csv_path),
            "figure": figure_path,
            "training_csv": training_csv,
            "training_figure": training_figure,
            "training_scope": (
                "archive selected trajectories"
                if figure == 5 and lineage == "archive"
                else None
            ),
            "plot_note": (
                "merge all shard CSVs before rendering the complete panel"
                if shard[1] > 1
                else None
            ),
        }
    manifest = output_dir / "student_teacher_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def _expected_configurations(
    figure: int, preset: str, lineage: str
) -> list[dict[str, object]]:
    if figure == 5:
        return [
            {**asdict(config), "requested_input_rank": requested_rank}
            for requested_rank, config in _figure5_configs(preset, lineage)
        ]
    if figure == 6:
        return [asdict(config) for config in _figure6_configs(preset, lineage)]
    if figure == 11:
        return [
            {"control": control, "control_value": value, **asdict(config)}
            for control, value, config in _figure11_configs(preset, lineage)
        ]
    raise ValueError("student_teacher does not own Figure {}".format(figure))


def finalize(
    output_dir: Path,
    preset: str,
    figures: Sequence[int],
    lineage: str,
    shard_csvs: Mapping[int, Sequence[Path]],
) -> dict[str, object]:
    """Validate a complete shard set and render full-grid paper panels."""

    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "scope": "validated aggregate of complete paper shards",
        "lineage": lineage,
        "figures": {},
    }
    figure_results = result["figures"]
    assert isinstance(figure_results, dict)
    for figure in figures:
        paths = tuple(shard_csvs[figure])
        rows = merge_rows_csv(
            paths,
            expected_configurations=_expected_configurations(figure, preset, lineage),
        )
        csv_path = output_dir / "figure_{}_rnn.csv".format(figure)
        _atomic_rows(csv_path, rows)
        figure_path = _plot(output_dir, figure, rows)
        training_csv = None
        training_figure = None
        training_rows = []
        if figure == 5 and lineage == "archive":
            training_paths = [
                path.with_name("figure_5_training.csv")
                for path in paths
                if path.with_name("figure_5_training.csv").is_file()
            ]
            training_rows = merge_rows_csv(
                training_paths,
                expected_configurations=_figure5_training_expected(preset, lineage),
            )
            training_csv_path = output_dir / "figure_5_training.csv"
            _atomic_rows(training_csv_path, training_rows)
            training_csv = str(training_csv_path)
            training_figure = _plot_figure5_training(output_dir, training_rows)
        figure_results[str(figure)] = {
            "rows": len(rows),
            "source_shards": [str(path) for path in paths],
            "csv": str(csv_path),
            "figure": figure_path,
            "training_rows": len(training_rows),
            "training_csv": training_csv,
            "training_figure": training_figure,
        }
    manifest = output_dir / "student_teacher_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def run_smoke(output_dir: Path, seed: int = 511) -> dict[str, object]:
    del seed
    return run(output_dir, "smoke", (5, 6, 11), "manuscript")
