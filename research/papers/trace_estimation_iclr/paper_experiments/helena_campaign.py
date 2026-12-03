"""Raw Figure-5 sequential-MNIST campaign on canonical GeNTK operators.

The historical experiment spread training, checkpoint analysis, estimator
code, workers, and aggregation across a large TBTT tree.  This module keeps
one paper-specific CTRNN and orchestration path.  Jacobian and operator
algebra remain owned by :mod:`gentk`; generated states live only below an
explicit external output root.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import time
from typing import Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call

from gentk import JacobianOperator

from research._io import atomic_json, atomic_torch_save, parse_shard_spec

from .campaigns import (
    HELENA_MATCHED_FIELDS,
    HELENA_TRAJECTORY_FIELDS,
    ExternalRequirementError,
    VERIFY_AGGREGATE_HASHES_ENV,
    render_helena,
)
from .estimators import (
    historical_helena_budget_hutchpp,
    historical_helena_budget_one_sided,
)
from .idx_data import idx_dataset_fingerprint
from .mnist_metrics import load_mnist_split, preflight_mnist_dataset
from .runtime import backend_record


PAPER_RANKS = (
    5,
    7,
    10,
    12,
    15,
    20,
    25,
    30,
    35,
    45,
    60,
    70,
    80,
    100,
    125,
    150,
    175,
    200,
    250,
    300,
)
PAPER_SEEDS = (8021, 8022, 8023)
PAPER_STEPS = tuple(
    list(range(0, 101, 4))
    + list(range(110, 501, 10))
    + list(range(550, 1001, 50))
    + list(range(1100, 3001, 100))
    + [3500, 4000, 5000, 7000, 10000]
)
ACCURACY_LEVELS = (
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.85,
    0.90,
    0.925,
    0.95,
    0.96,
)

METRIC_FIELDS = (
    "rank",
    "seed",
    "checkpoint_step",
    "epoch",
    "train_loss",
    "train_accuracy",
    "test_loss",
    "test_accuracy",
    "relative_recurrent_change",
    "hidden_alignment",
    "probe_examples",
    "probes",
    "repeats",
    "probe_seed",
    "trace_side",
    "parameter_scope",
    "output_scope",
    "ntk_alignment",
    "ntk_alignment_std",
    "ntk_effective_rank",
    "ntk_effective_rank_std",
    "ntk_trace",
    "ntk_trace_std",
    "ntk_fro_norm",
    "ntk_fro_norm_std",
    "ntk_cross_trace",
    "ntk_cross_trace_std",
)


@dataclass(frozen=True)
class HelenaConfig:
    hidden: int
    ranks: Tuple[int, ...]
    seeds: Tuple[int, ...]
    total_steps: int
    evaluation_steps: Tuple[int, ...]
    batch_size: int
    learning_rate: float
    momentum: float
    clip_norm: float
    gain: float
    dt_ms: float
    tau_ms: float
    train_examples: int
    validation_examples: int
    test_examples: int
    fixed_eval_examples: int
    probe_examples: int
    probes: int
    repeats: int
    probe_batch_size: int
    probe_seed: int
    data_seed: int


def preset_config(preset: str) -> HelenaConfig:
    if preset == "smoke":
        return HelenaConfig(
            hidden=6,
            ranks=(2, 6),
            seeds=(17,),
            total_steps=4,
            evaluation_steps=(0, 2, 4),
            batch_size=8,
            learning_rate=0.02,
            momentum=0.0,
            clip_norm=10.0,
            gain=1.5,
            dt_ms=100.0,
            tau_ms=100.0,
            train_examples=40,
            validation_examples=20,
            test_examples=20,
            fixed_eval_examples=20,
            probe_examples=10,
            probes=6,
            repeats=1,
            probe_batch_size=2,
            probe_seed=91021,
            data_seed=8021,
        )
    if preset == "paper":
        return HelenaConfig(
            hidden=300,
            ranks=PAPER_RANKS,
            seeds=PAPER_SEEDS,
            total_steps=10000,
            evaluation_steps=PAPER_STEPS,
            batch_size=200,
            learning_rate=0.003,
            momentum=0.9,
            clip_norm=10.0,
            gain=1.5,
            dt_ms=100.0,
            tau_ms=100.0,
            train_examples=55000,
            validation_examples=5000,
            test_examples=10000,
            fixed_eval_examples=1024,
            probe_examples=20,
            probes=24,
            repeats=3,
            probe_batch_size=2,
            probe_seed=91021,
            data_seed=8021,
        )
    raise ValueError("preset must be 'smoke' or 'paper'")


class RankedSequentialMNIST(nn.Module):
    """Bias-free CTRNN used by the published hidden-state campaign."""

    def __init__(self, hidden: int, gain: float, dt_ms: float, tau_ms: float):
        super().__init__()
        self.hidden_size = int(hidden)
        self.register_buffer(
            "rho",
            torch.tensor(math.exp(-float(dt_ms) / float(tau_ms))),
            persistent=False,
        )
        self.gain = float(gain)
        self.W_in = nn.Parameter(torch.empty(hidden, 28))
        self.W_rec = nn.Parameter(torch.empty(hidden, hidden))
        self.W_out = nn.Parameter(torch.empty(10, hidden))
        nn.init.normal_(self.W_in, std=1.0 / math.sqrt(28))
        nn.init.normal_(self.W_rec, std=gain / math.sqrt(hidden))
        nn.init.normal_(self.W_out, std=1.0 / math.sqrt(hidden))

    def forward(self, inputs: torch.Tensor):
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != (28, 28):
            raise ValueError("row-wise sequential MNIST inputs must be Bx28x28")
        hidden = inputs.new_zeros(inputs.shape[0], self.hidden_size)
        states = []
        for row in inputs.unbind(1):
            hidden = self.rho * hidden + (1.0 - self.rho) * (
                F.linear(F.relu(hidden), self.W_rec) + F.linear(row, self.W_in)
            )
            states.append(hidden)
        return F.linear(F.relu(hidden), self.W_out), torch.stack(states, 1)


def build_ranked_model(
    config: HelenaConfig, rank: int, seed: int, device: torch.device
):
    if rank < 1 or rank > config.hidden:
        raise ValueError("initialization rank must lie in [1, hidden]")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = RankedSequentialMNIST(
        config.hidden, config.gain, config.dt_ms, config.tau_ms
    ).to(device)
    with torch.no_grad():
        base = model.W_rec.detach().clone()
        if rank == config.hidden:
            initialized = base
        else:
            left, singular, right = torch.linalg.svd(base, full_matrices=False)
            initialized = (left[:, :rank] * singular[:rank]) @ right[:rank]
            initialized *= torch.linalg.vector_norm(base) / torch.linalg.vector_norm(
                initialized
            ).clamp_min(1e-30)
        model.W_rec.copy_(initialized)
    return model


@dataclass(frozen=True)
class DataBundle:
    train_inputs: torch.Tensor
    train_labels: torch.Tensor
    validation_inputs: torch.Tensor
    validation_labels: torch.Tensor
    test_inputs: torch.Tensor
    test_labels: torch.Tensor


def _balanced_split(labels: torch.Tensor, per_class: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for label in range(10):
        candidates = torch.nonzero(labels == label, as_tuple=False).flatten()
        if candidates.numel() <= per_class:
            raise ExternalRequirementError(
                "MNIST class {} has too few examples for the Helena split".format(label)
            )
        order = torch.randperm(candidates.numel(), generator=generator)
        shuffled = candidates[order]
        validation.append(shuffled[:per_class])
        train.append(shuffled[per_class:])
    train = torch.cat(train)
    validation = torch.cat(validation)
    train = train[torch.randperm(train.numel(), generator=generator)]
    validation = validation[torch.randperm(validation.numel(), generator=generator)]
    return train, validation


def _paper_data(config: HelenaConfig, root: Path) -> DataBundle:
    train_images, train_labels = load_mnist_split(root, "train", normalize=False)
    test_images, test_labels = load_mnist_split(root, "test", normalize=False)
    if train_images.shape[0] != 60000 or test_images.shape[0] != 10000:
        raise ExternalRequirementError(
            "Figure 5 requires the standard 60000/10000 MNIST train/test splits"
        )
    train_images = train_images.squeeze(1)
    test_images = test_images.squeeze(1)
    train_indices, validation_indices = _balanced_split(
        train_labels, 500, config.data_seed
    )
    test_generator = torch.Generator().manual_seed(config.data_seed + 2)
    test_indices = torch.randperm(test_labels.numel(), generator=test_generator)
    train_indices = train_indices[: config.train_examples]
    validation_indices = validation_indices[: config.validation_examples]
    test_indices = test_indices[: config.test_examples]
    return DataBundle(
        train_images[train_indices],
        train_labels[train_indices],
        train_images[validation_indices],
        train_labels[validation_indices],
        test_images[test_indices],
        test_labels[test_indices],
    )


def _smoke_data(config: HelenaConfig) -> DataBundle:
    generator = torch.Generator().manual_seed(50505)

    def split(count):
        labels = torch.arange(count) % 10
        images = 0.05 * torch.randn(count, 28, 28, generator=generator)
        rows = torch.arange(28, dtype=torch.float32)[None, :, None] / 28
        images += rows * (labels[:, None, None] + 1) / 10
        return images, labels

    train = split(config.train_examples)
    validation = split(config.validation_examples)
    test = split(config.test_examples)
    return DataBundle(*train, *validation, *test)


def load_campaign_data(
    preset: str, dataset_root: Optional[Path] = None
) -> Tuple[Optional[Path], DataBundle]:
    config = preset_config(preset)
    if preset == "smoke":
        return None, _smoke_data(config)
    root = preflight_mnist_dataset(dataset_root, require_train=True)
    return root, _paper_data(config, root)


def _balanced_anchor_indices(labels: torch.Tensor, count: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    if count < 10:
        raise ValueError("balanced Helena anchors require at least ten examples")
    base, remainder = divmod(count, 10)
    pieces = []
    for label in range(10):
        candidates = torch.nonzero(labels == label, as_tuple=False).flatten()
        if candidates.numel() < base + (label < remainder):
            raise ValueError("not enough examples for balanced Helena anchors")
        order = torch.randperm(candidates.numel(), generator=generator)
        pieces.append(candidates[order[: base + (label < remainder)]])
    indices = torch.cat(pieces)
    return indices[torch.randperm(indices.numel(), generator=generator)]


def _recurrent_jacobian(model, inputs):
    fixed = {
        "W_in": model.W_in.detach().clone(),
        "W_out": model.W_out.detach().clone(),
    }
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    active = model.W_rec.detach().clone().requires_grad_(True)

    def recurrent_to_hidden(primals):
        parameters = dict(fixed)
        parameters["W_rec"] = primals[0]
        return functional_call(model, (parameters, buffers), (inputs,))[1][:, -1]

    operator = JacobianOperator(
        recurrent_to_hidden,
        (active,),
        argnums=0,
        names=("W_rec", "final_hidden"),
        dev=inputs.device,
    )
    operator.dtype = inputs.dtype
    return operator


def _sample_summary(values: Sequence[float]):
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def _estimate_reference(jacobian, config: HelenaConfig):
    kernel = jacobian.gram()
    traces, norm_squares = [], []
    for repeat in range(config.repeats):
        seed = config.probe_seed + 1009 * repeat
        trace = float(
            historical_helena_budget_one_sided(
                jacobian,
                config.probes,
                seed=seed + 101,
                batch_size=config.probe_batch_size,
            )
        )
        scale = max(abs(trace), 1e-30)
        normalized = kernel / scale
        norm_square = (
            float(
                historical_helena_budget_hutchpp(
                    normalized @ normalized,
                    config.probes,
                    seed=seed + 211,
                    batch_size=config.probe_batch_size,
                )
            )
            * scale
            * scale
        )
        traces.append(trace)
        norm_squares.append(norm_square)
    return tuple(traces), tuple(norm_squares)


def _estimate_current(initial, current, reference, config: HelenaConfig):
    initial_kernel, current_kernel = initial.gram(), current.gram()
    initial_traces, initial_norm_squares = reference
    traces, norms, crosses, alignments, ranks = [], [], [], [], []
    for repeat in range(config.repeats):
        seed = config.probe_seed + 1009 * repeat
        trace = float(
            historical_helena_budget_one_sided(
                current,
                config.probes,
                seed=seed + 101,
                batch_size=config.probe_batch_size,
            )
        )
        initial_scale = max(abs(initial_traces[repeat]), 1e-30)
        current_scale = max(abs(trace), 1e-30)
        normalized_initial = initial_kernel / initial_scale
        normalized_current = current_kernel / current_scale
        norm_square = (
            float(
                historical_helena_budget_hutchpp(
                    normalized_current @ normalized_current,
                    config.probes,
                    seed=seed + 211,
                    batch_size=config.probe_batch_size,
                )
            )
            * current_scale
            * current_scale
        )
        cross = (
            float(
                historical_helena_budget_hutchpp(
                    normalized_initial @ normalized_current,
                    config.probes,
                    seed=seed + 211,
                    batch_size=config.probe_batch_size,
                )
            )
            * initial_scale
            * current_scale
        )
        initial_norm = max(initial_norm_squares[repeat], 1e-30)
        norm_square = max(norm_square, 1e-30)
        traces.append(trace)
        norms.append(math.sqrt(norm_square))
        crosses.append(cross)
        alignments.append(cross / math.sqrt(initial_norm * norm_square))
        ranks.append(trace * trace / norm_square)
    result = {}
    for name, values in (
        ("ntk_trace", traces),
        ("ntk_fro_norm", norms),
        ("ntk_cross_trace", crosses),
        ("ntk_alignment", alignments),
        ("ntk_effective_rank", ranks),
    ):
        result[name], result[name + "_std"] = _sample_summary(values)
    return result


def _evaluate(model, inputs, labels, indices, device, batch_size=256):
    loss, correct = 0.0, 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            values = inputs[selected].to(device)
            targets = labels[selected].to(device)
            logits = model(values)[0]
            loss += float(F.cross_entropy(logits, targets, reduction="sum"))
            correct += int((logits.argmax(1) == targets).sum())
    return loss / len(indices), correct / len(indices)


def _write_rows(path: Path, fields: Sequence[str], rows) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_rows(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != METRIC_FIELDS:
            raise ValueError("Figure-5 metric schema mismatch: " + str(path))
        return list(reader)


def _config_digest(config, rank, seed, dataset_sha256, backend) -> str:
    payload = {
        "config": asdict(config),
        "rank": rank,
        "seed": seed,
        "dataset_sha256": dataset_sha256,
        "backend": backend,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _job_name(rank: int, seed: int):
    return "rank_{:03d}_seed_{:04d}".format(rank, seed)


def _run_job(
    root: Path,
    preset: str,
    config: HelenaConfig,
    data: DataBundle,
    dataset_root: Optional[Path],
    dataset_sha256: str,
    rank: int,
    seed: int,
    device: torch.device,
):
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "job_manifest.json"
    state_path = root / "training_state.pt"
    initial_path = root / "initial_model.pt"
    metrics_path = root / "metrics.csv"
    backend = backend_record(device)
    digest = _config_digest(config, rank, seed, dataset_sha256, backend)
    existing = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    )
    if existing and existing.get("config_sha256") != digest:
        raise ValueError("incompatible Figure-5 resume: " + str(root))
    if existing and existing.get("status") == "complete":
        rows = _read_rows(metrics_path)
        observed = [int(row["checkpoint_step"]) for row in rows]
        if observed != list(config.evaluation_steps):
            raise ValueError("completed Figure-5 job has incomplete metrics")
        return existing

    model = build_ranked_model(config, rank, seed, device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.learning_rate, momentum=config.momentum
    )
    generator = torch.Generator().manual_seed(seed + 1)
    rows = _read_rows(metrics_path)
    observed = [int(row["checkpoint_step"]) for row in rows]
    if observed != list(config.evaluation_steps[: len(observed)]):
        raise ValueError("Figure-5 metrics are not a checkpoint-grid prefix")
    completed = int(rows[-1]["checkpoint_step"]) if rows else -1
    if not initial_path.is_file():
        atomic_torch_save(initial_path, model.state_dict())

    initial_state = torch.load(initial_path, map_location=device, weights_only=True)
    expected_initial = model.state_dict()
    if set(initial_state) != set(expected_initial) or any(
        not torch.equal(initial_state[name], expected_initial[name])
        for name in expected_initial
    ):
        raise ValueError("incompatible Figure-5 initial model: " + str(root))
    initial = build_ranked_model(config, rank, seed, device)
    initial.load_state_dict(initial_state)
    initial.eval()

    state_step = -1
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("config_sha256") != digest:
            raise ValueError("incompatible Figure-5 training state: " + str(root))
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        state_step = int(state["step"])
        next_step = (
            config.evaluation_steps[len(rows)]
            if len(rows) < len(config.evaluation_steps)
            else None
        )
        if state_step < completed or (
            state_step > completed and state_step != next_step
        ):
            raise ValueError("Figure-5 state/metrics resume boundary disagrees")
    elif rows:
        raise ValueError("Figure-5 metrics exist without resumable state")
    evaluation_generator = torch.Generator().manual_seed(config.probe_seed + seed)
    train_indices = torch.randperm(
        len(data.train_inputs), generator=evaluation_generator
    )[: config.fixed_eval_examples]
    test_indices = torch.randperm(
        len(data.test_inputs), generator=evaluation_generator
    )[: config.fixed_eval_examples]
    anchor_indices = _balanced_anchor_indices(
        data.validation_labels, config.probe_examples, config.probe_seed + seed
    )
    anchors = data.validation_inputs[anchor_indices].to(device)
    with torch.no_grad():
        initial_hidden = initial(anchors)[1][:, -1]
        initial_gram = initial_hidden @ initial_hidden.T
    initial_jacobian = _recurrent_jacobian(initial, anchors)
    reference = _estimate_reference(initial_jacobian, config)
    initial_recurrent = initial.W_rec.detach()

    manifest = {
        "schema": 1,
        "paper": "arXiv:2511.10796v2 Figure 5",
        "preset": preset,
        "rank": rank,
        "seed": seed,
        "config": asdict(config),
        "config_sha256": digest,
        "dataset_root": str(dataset_root) if dataset_root else "synthetic-smoke",
        "dataset_sha256": dataset_sha256,
        "device": str(device),
        "backend": backend,
        "state": "final_hidden",
        "parameter_scope": "W_rec",
        "trace_side": "forward",
        "historical_trap": (
            "run_job.py used analyze_one.py's output-state default; the paper "
            "figure is the later explicit hidden-state analysis"
        ),
        "status": "running",
        "completed_step": completed,
        "metrics_csv": str(metrics_path),
    }
    atomic_json(manifest_path, manifest)
    started = time.monotonic()
    try:
        targets = set(config.evaluation_steps)
        pending_analysis = state_step if state_step > completed else None
        start_step = (
            pending_analysis if pending_analysis is not None else state_step + 1
        )
        for step in range(start_step, config.total_steps + 1):
            if step > 0 and step != pending_analysis:
                indices = torch.randint(
                    0,
                    len(data.train_inputs),
                    (config.batch_size,),
                    generator=generator,
                )
                inputs = data.train_inputs[indices].to(device)
                labels = data.train_labels[indices].to(device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inputs)[0], labels)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.clip_norm
                )
                if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(norm)):
                    raise FloatingPointError("non-finite Figure-5 training value")
                optimizer.step()
            if step not in targets:
                continue

            expected_step = config.evaluation_steps[len(rows)]
            if step != expected_step:
                raise RuntimeError(
                    "Figure-5 analysis checkpoint order disagrees with metrics"
                )
            if step != pending_analysis:
                atomic_torch_save(
                    state_path,
                    {
                        "config_sha256": digest,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "generator": generator.get_state(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state_all": (
                            torch.cuda.get_rng_state_all()
                            if device.type == "cuda"
                            else None
                        ),
                    },
                )

            train_loss, train_accuracy = _evaluate(
                model, data.train_inputs, data.train_labels, train_indices, device,
            )
            test_loss, test_accuracy = _evaluate(
                model, data.test_inputs, data.test_labels, test_indices, device,
            )
            with torch.no_grad():
                current_hidden = model(anchors)[1][:, -1]
                current_gram = current_hidden @ current_hidden.T
                hidden_alignment = float(
                    (initial_gram * current_gram).sum()
                    / (
                        torch.linalg.matrix_norm(initial_gram)
                        * torch.linalg.matrix_norm(current_gram)
                    ).clamp_min(1e-30)
                )
                recurrent_change = float(
                    torch.linalg.vector_norm(model.W_rec - initial_recurrent)
                    / torch.linalg.vector_norm(initial_recurrent).clamp_min(1e-30)
                )
            current_jacobian = (
                initial_jacobian if step == 0 else _recurrent_jacobian(model, anchors)
            )
            estimates = _estimate_current(
                initial_jacobian, current_jacobian, reference, config
            )
            if current_jacobian is not initial_jacobian:
                del current_jacobian
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(
                {
                    "rank": rank,
                    "seed": seed,
                    "checkpoint_step": step,
                    "epoch": step * config.batch_size / len(data.train_inputs),
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "test_loss": test_loss,
                    "test_accuracy": test_accuracy,
                    "relative_recurrent_change": recurrent_change,
                    "hidden_alignment": hidden_alignment,
                    "probe_examples": config.probe_examples,
                    "probes": config.probes,
                    "repeats": config.repeats,
                    "probe_seed": config.probe_seed,
                    "trace_side": "forward",
                    "parameter_scope": "W_rec",
                    "output_scope": "final_hidden",
                    **estimates,
                }
            )
            _write_rows(metrics_path, METRIC_FIELDS, rows)
            pending_analysis = None
            manifest["completed_step"] = step
            manifest["elapsed_seconds"] = time.monotonic() - started
            atomic_json(manifest_path, manifest)

        observed = [int(row["checkpoint_step"]) for row in rows]
        if observed != list(config.evaluation_steps):
            raise RuntimeError("Figure-5 job did not produce the full checkpoint grid")
        manifest["status"] = "complete"
        manifest["metric_rows"] = len(rows)
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise


def parse_shard(value: Optional[str], preset: str):
    if value is None:
        if preset == "paper":
            raise ValueError(
                "paper Figure-5 generation requires --figure5-shard INDEX/COUNT"
            )
        return (0, 1)
    return parse_shard_spec(
        value,
        2 if preset == "paper" else 1,
        "Figure-5 shard must have form INDEX/COUNT",
        "invalid Figure-5 shard " + value,
    )


def work_plan(preset: str, shard: Tuple[int, int]):
    config = preset_config(preset)
    index, count = shard
    if count < (2 if preset == "paper" else 1) or index < 0 or index >= count:
        raise ValueError("invalid Figure-5 shard {!r}".format(shard))
    jobs = [(rank, seed) for seed in config.seeds for rank in config.ranks]
    selected = jobs[index::count]
    if not selected:
        raise ValueError("Figure-5 shard selects no rank/seed jobs")
    return {
        "config": asdict(config),
        "shard": {"index": index, "count": count},
        "jobs": [{"rank": rank, "seed": seed} for rank, seed in selected],
        "total_jobs": len(jobs),
        "selected_jobs": len(selected),
        "is_partial": len(selected) < len(jobs),
    }


def generate_shard(
    output_dir: Path,
    preset: str,
    shard: Tuple[int, int],
    device: str,
    dataset_root: Optional[Path] = None,
):
    config = preset_config(preset)
    root, data = load_campaign_data(preset, dataset_root)
    dataset_sha256 = (
        idx_dataset_fingerprint(root, "MNIST")
        if root is not None
        else hashlib.sha256(b"helena-synthetic-smoke-v1").hexdigest()
    )
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    backend = backend_record(target)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = work_plan(preset, shard)
    manifest = {
        "schema": 1,
        "paper": "arXiv:2511.10796v2 Figure 5",
        "preset": preset,
        "device": str(target),
        "backend": backend,
        "dataset_sha256": dataset_sha256,
        **plan,
        "status": "running",
        "completed_jobs": [],
    }
    manifest_path = output_dir / "campaign_manifest.json"
    atomic_json(manifest_path, manifest)
    try:
        for job in plan["jobs"]:
            result = _run_job(
                output_dir / "jobs" / _job_name(job["rank"], job["seed"]),
                preset,
                config,
                data,
                root,
                dataset_sha256,
                job["rank"],
                job["seed"],
                target,
            )
            manifest["completed_jobs"].append(
                {"rank": job["rank"], "seed": job["seed"], "status": result["status"]}
            )
            atomic_json(manifest_path, manifest)
        manifest["status"] = "complete"
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise


def _sem(values):
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def _aggregate_rows(rows, config: HelenaConfig):
    matched = []
    trajectories = []
    grouped = {}
    for row in rows:
        grouped.setdefault((int(row["rank"]), int(row["seed"])), []).append(row)
    threshold_rows = {}
    crossing_rows = {}
    for job, selected in grouped.items():
        selected.sort(key=lambda row: int(row["checkpoint_step"]))
        reached = [
            row for row in selected if float(row["test_accuracy"]) >= 0.95
        ]
        if not reached:
            raise ValueError("Figure-5 run never reached 95% accuracy: {}".format(job))
        threshold_rows[job] = reached[0]
        for level in ACCURACY_LEVELS:
            reached = [
                row for row in selected if float(row["test_accuracy"]) >= level
            ]
            if not reached:
                raise ValueError(
                    "Figure-5 run {} never reached accuracy {}".format(job, level)
                )
            crossing_rows[(job[0], job[1], level)] = reached[0]

    threshold_metrics = (
        "checkpoint_step",
        "ntk_alignment",
        "relative_recurrent_change",
        "hidden_alignment",
    )
    progress_metrics = (
        "checkpoint_step",
        "ntk_alignment",
        "hidden_alignment",
        "relative_recurrent_change",
        "ntk_effective_rank",
    )
    for rank in config.ranks:
        selected = [threshold_rows[(rank, seed)] for seed in config.seeds]
        record = {"rank": rank}
        for metric in threshold_metrics:
            values = [float(row[metric]) for row in selected]
            record[metric + "_mean"] = mean(values)
            record[metric + "_sem"] = _sem(values)
        matched.append(record)
        for level in ACCURACY_LEVELS:
            selected = [crossing_rows[(rank, seed, level)] for seed in config.seeds]
            record = {"rank": rank, "progress_level": level}
            for metric in progress_metrics:
                values = [float(row[metric]) for row in selected]
                record[metric + "_mean"] = mean(values)
                record[metric + "_sem"] = _sem(values)
            trajectories.append(record)
    return matched, trajectories


def _validate_paper_job(path: Path, payload, config: HelenaConfig):
    rank, seed = int(payload["rank"]), int(payload["seed"])
    expected_config = json.loads(json.dumps(asdict(config)))
    expected_digest = _config_digest(
        config, rank, seed, payload["dataset_sha256"], payload["backend"],
    )
    semantic_fields = {
        "preset": "paper",
        "status": "complete",
        "state": "final_hidden",
        "parameter_scope": "W_rec",
        "trace_side": "forward",
        "completed_step": config.total_steps,
    }
    if payload.get("config") != expected_config:
        raise ValueError("Figure-5 job config mismatch: " + str(path))
    if payload.get("config_sha256") != expected_digest:
        raise ValueError("Figure-5 job digest mismatch: " + str(path))
    for field, expected in semantic_fields.items():
        if payload.get(field) != expected:
            raise ValueError(
                "Figure-5 job {} mismatch in {}: {!r} != {!r}".format(
                    path, field, payload.get(field), expected
                )
            )

    rows = _read_rows(path.parent / "metrics.csv")
    if [int(row["checkpoint_step"]) for row in rows] != list(PAPER_STEPS):
        raise ValueError("Figure-5 checkpoint grid mismatch: " + str(path))
    numeric = tuple(
        field
        for field in METRIC_FIELDS
        if field not in ("parameter_scope", "output_scope", "trace_side")
    )
    for row in rows:
        if int(row["rank"]) != rank or int(row["seed"]) != seed:
            raise ValueError("Figure-5 row/job identity mismatch: " + str(path))
        if (
            row["parameter_scope"] != "W_rec"
            or row["output_scope"] != "final_hidden"
            or row["trace_side"] != "forward"
            or int(row["probe_examples"]) != config.probe_examples
            or int(row["probes"]) != config.probes
            or int(row["repeats"]) != config.repeats
            or int(row["probe_seed"]) != config.probe_seed
        ):
            raise ValueError("Figure-5 row semantics mismatch: " + str(path))
        try:
            values = [float(row[field]) for field in numeric]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("non-numeric Figure-5 metric: " + str(path)) from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError("non-finite Figure-5 metric: " + str(path))
    return (rank, seed), rows


def finalize_campaign(campaign_root: Path, output_dir: Path):
    config = preset_config("paper")
    manifests = sorted(
        Path(campaign_root).expanduser().resolve().rglob("job_manifest.json")
    )
    expected = {(rank, seed) for seed in config.seeds for rank in config.ranks}
    found = {}
    rows = []
    dataset_fingerprints = set()
    backends = set()
    for path in manifests:
        payload = json.loads(path.read_text())
        key, job_rows = _validate_paper_job(path, payload, config)
        if key in found:
            raise ValueError("duplicate Figure-5 job {}".format(key))
        dataset_fingerprints.add(payload["dataset_sha256"])
        backends.add(json.dumps(payload["backend"], sort_keys=True))
        found[key] = path
        rows.extend(job_rows)
    if set(found) != expected:
        missing = sorted(expected - set(found))
        extra = sorted(set(found) - expected)
        raise ValueError(
            "Figure-5 campaign grid mismatch: missing {}, extra {}".format(
                missing[:8], extra[:8]
            )
        )
    if len(dataset_fingerprints) != 1:
        raise ValueError("Figure-5 jobs disagree on MNIST content")
    if len(backends) != 1:
        raise ValueError("Figure-5 jobs mix numerical backends")

    matched, trajectories = _aggregate_rows(rows, config)
    if len(matched) != 20 or len(trajectories) != 240:
        raise RuntimeError("Figure-5 aggregate dimensions are inconsistent")
    verify = os.environ.get(VERIFY_AGGREGATE_HASHES_ENV, "").strip().lower()
    if verify in ("1", "true", "yes", "on"):
        raise ValueError(
            "unset {} when finalizing regenerated Figure-5 aggregates; frozen "
            "identity verification applies only to archived inputs".format(
                VERIFY_AGGREGATE_HASHES_ENV
            )
        )
    output_dir = Path(output_dir).expanduser().resolve()
    aggregates = output_dir / "aggregates"
    aggregates.mkdir(parents=True, exist_ok=True)
    _write_rows(aggregates / "first_95pct_summary.csv", HELENA_MATCHED_FIELDS, matched)
    _write_rows(
        aggregates / "accuracy_first_crossings_summary.csv",
        HELENA_TRAJECTORY_FIELDS,
        trajectories,
    )
    rendered = render_helena(output_dir, aggregates)
    manifest = {
        "schema": 1,
        "paper": "arXiv:2511.10796v2 Figure 5",
        "status": "complete",
        "source_campaign": str(Path(campaign_root).expanduser().resolve()),
        "jobs": len(found),
        "metric_rows": len(rows),
        "matched_rows": len(matched),
        "trajectory_rows": len(trajectories),
        "aggregates": str(aggregates),
        "render": rendered,
    }
    atomic_json(output_dir / "figure_5_finalization_manifest.json", manifest)
    return manifest
