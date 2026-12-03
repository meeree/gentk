"""Raw Fashion-MNIST campaign for trace-paper Figure 6.

The only paper-specific numerical primitive here is the differentiable
teacher-sketch cosine used as a training loss. Jacobian and Gram actions are
provided by the canonical :class:`gentk.JacobianOperator` in its explicit
higher-order mode; this module does not carry a second operator stack.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.utils.data import DataLoader, TensorDataset

from gentk import JacobianOperator

from research._io import (
    atomic_json,
    atomic_torch_save,
    file_sha256,
    parse_shard_spec,
)

from .campaigns import (
    ExternalRequirementError,
    FASHION_FOCUS_FIELDS,
    FASHION_SUMMARY_FIELDS,
    VERIFY_AGGREGATE_HASHES_ENV,
)
from .idx_data import idx_dataset_fingerprint, load_idx_split
from .runtime import backend_record


LOGITS_TEACHER_SHA256 = (
    "5e1f0deb2fd24caf2009e329b316b321c2c56d5e05eb9760bd6a39815e138c9b"
)
HIDDEN_TEACHER_SHA256 = (
    "b6a8df7503ef2caa7f595abb5181c4ccd6a94b0e4e390badc470dd768c9976db"
)
FASHION_RAW_FIELDS = (
    "family",
    "student_size",
    "seed",
    "lambda",
    "epoch",
    "train_ce",
    "train_accuracy",
    "test_ce",
    "test_accuracy",
    "generalization_gap",
    "ce_generalization_gap",
    "ntk_alignment",
)


@dataclass(frozen=True)
class FashionArm:
    family: str
    student_size: int
    seed: int
    weight: float
    epochs: int
    snapshot_every: int
    input_width: int = 784
    classes: int = 10
    teacher_hidden: int = 512
    student_hidden: int = 128
    depth: int = 1
    student_batch_size: int = 64
    ntk_batch_size: int = 16
    eval_batch_size: int = 512
    student_lr: float = 2e-3
    probes: int = 12
    hidden_trace_probes: int = 4

    def __post_init__(self):
        if self.family not in ("logits", "hidden", "focus"):
            raise ValueError("unknown Fashion campaign family: " + self.family)
        if (
            min(
                self.student_size,
                self.epochs,
                self.snapshot_every,
                self.input_width,
                self.classes,
                self.teacher_hidden,
                self.student_hidden,
                self.depth,
                self.student_batch_size,
                self.ntk_batch_size,
                self.eval_batch_size,
                self.probes,
                self.hidden_trace_probes,
            )
            < 1
        ):
            raise ValueError("Fashion arm dimensions and budgets must be positive")
        if not 0 <= self.weight <= 1:
            raise ValueError("Fashion objective weight must lie in [0, 1]")
        if self.probes < 3 or self.probes % 3:
            raise ValueError("Fashion Hutch++ budget must be divisible by three")

    @property
    def ntk_space(self) -> str:
        return "hidden" if self.family == "hidden" else "logits"

    @property
    def key(self) -> str:
        return "{}-n{:04d}-s{:04d}-l{:g}".format(
            self.family, self.student_size, self.seed, self.weight
        )

    @property
    def snapshot_epochs(self) -> Tuple[int, ...]:
        values = (1,) + tuple(
            range(self.snapshot_every, self.epochs + 1, self.snapshot_every)
        )
        if values[-1] != self.epochs:
            values += (self.epochs,)
        return tuple(dict.fromkeys(values))


def campaign_arms(preset: str) -> Tuple[FashionArm, ...]:
    if preset == "smoke":
        common = dict(
            student_size=12,
            seed=7,
            epochs=2,
            snapshot_every=1,
            input_width=6,
            classes=3,
            teacher_hidden=5,
            student_hidden=4,
            student_batch_size=6,
            ntk_batch_size=2,
            eval_batch_size=8,
            probes=3,
            hidden_trace_probes=2,
        )
        return (
            FashionArm("logits", weight=0.0, depth=1, **common),
            FashionArm("logits", weight=0.4, depth=1, **common),
            FashionArm("hidden", weight=0.0, depth=2, **common),
            FashionArm("hidden", weight=0.5, depth=2, **common),
            FashionArm("focus", weight=0.0, depth=1, **common),
            FashionArm("focus", weight=0.4, depth=1, **common),
        )
    if preset != "paper":
        raise ValueError("preset must be 'smoke' or 'paper'")
    result = []
    logits_seeds = (7, 17, 27, 37, 47, 57)
    for size in (250, 500, 1000):
        for seed in logits_seeds:
            for weight in (0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1):
                result.append(FashionArm("logits", size, seed, weight, 200, 10))
    for size in (250, 500, 1000):
        for seed in (7, 27, 47):
            for weight in (0, 0.1, 0.3, 0.5, 0.7):
                result.append(
                    FashionArm(
                        "hidden",
                        size,
                        seed,
                        weight,
                        150,
                        10,
                        depth=2,
                        hidden_trace_probes=2,
                    )
                )
    for size in (250, 500):
        for seed in logits_seeds:
            for weight in (0, 0.4):
                result.append(FashionArm("focus", size, seed, weight, 2000, 25))
    return tuple(result)


def campaign_jobs(preset: str) -> Tuple[Tuple[FashionArm, ...], ...]:
    """Group paired lambda arms that share data, teacher, and NTK sketches."""

    grouped = {}
    for arm in campaign_arms(preset):
        key = (arm.family, arm.student_size, arm.seed)
        grouped.setdefault(key, []).append(arm)
    return tuple(tuple(arms) for arms in grouped.values())


def _job_key(arms: Sequence[FashionArm]) -> str:
    first = arms[0]
    return "{}-n{:04d}-s{:04d}".format(first.family, first.student_size, first.seed)


def parse_shard(value: Optional[str], preset: str) -> Tuple[int, int]:
    if value is None:
        if preset == "paper":
            raise ValueError(
                "paper Figure-6 generation requires --figure6-shard INDEX/COUNT"
            )
        return (0, 1)
    minimum = 2 if preset == "paper" else 1
    return parse_shard_spec(
        value,
        minimum,
        "Figure-6 shard must have form INDEX/COUNT",
        "invalid Figure-6 shard " + value,
    )


def work_plan(preset: str, shard: Tuple[int, int]):
    index, count = shard
    minimum = 2 if preset == "paper" else 1
    if count < minimum or index < 0 or index >= count:
        raise ValueError("invalid Figure-6 shard {!r}".format(shard))
    jobs = campaign_jobs(preset)
    if count > len(jobs):
        raise ValueError(
            "Figure-6 shard count exceeds the {} paired jobs".format(len(jobs))
        )
    selected = jobs[index::count]
    if not selected:
        raise ValueError("Figure-6 shard has no paired campaign jobs")
    selected_arms = tuple(arm for job in selected for arm in job)
    return {
        "shard": {"index": index, "count": count},
        "job_keys": [_job_key(job) for job in selected],
        "arm_keys": [arm.key for arm in selected_arms],
        "total_jobs": len(jobs),
        "selected_jobs": len(selected),
        "total_arms": sum(len(job) for job in jobs),
        "selected_arms": len(selected_arms),
        "is_partial": len(selected) < len(jobs),
    }


class FashionMLP(nn.Module):
    """Equal-width MLP with historical ``net.*`` checkpoint keys."""

    def __init__(self, input_width: int, hidden: int, classes: int, depth: int):
        super().__init__()
        if min(input_width, hidden, classes, depth) < 1:
            raise ValueError("FashionMLP dimensions must be positive")
        layers = [nn.Flatten()]
        for index in range(depth):
            layers.extend(
                (nn.Linear(input_width if index == 0 else hidden, hidden), nn.ReLU())
            )
        layers.append(nn.Linear(hidden, classes))
        self.net = nn.Sequential(*layers)
        self.depth = depth

    def forward(self, inputs, return_hidden: bool = False):
        hidden = self.net[0](inputs)
        activations = []
        for index in range(self.depth):
            hidden = self.net[2 * index + 2](self.net[2 * index + 1](hidden))
            activations.append(hidden)
        if return_hidden:
            return torch.stack(activations, dim=1)
        return self.net[-1](hidden)


def live_ntk(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    space: str,
    hidden_trace_probes: int,
    hidden_trace_seed: int,
    differentiable: bool = False,
):
    """Return a canonical live-parameter NTK operator."""

    parameters = {
        name: value for name, value in model.named_parameters() if value.requires_grad
    }
    static = {
        name: value
        for name, value in model.named_parameters()
        if not value.requires_grad
    }
    buffers = dict(model.named_buffers())

    def output(primals):
        values = {**static, **primals[0]}
        return functional_call(
            model,
            (values, buffers),
            (inputs,),
            {"return_hidden": space == "hidden"},
            strict=True,
        )

    jacobian = JacobianOperator(
        output,
        (parameters,),
        argnums=0,
        names=("theta", space),
        dev=inputs.device,
        differentiable=differentiable,
    )
    operator = jacobian.gram()
    if space == "hidden":
        operator = operator.partial_trace_estimate(
            -1, nsamp=hidden_trace_probes, seed=hidden_trace_seed, reduction="mean",
        )
    return operator


def _actions(operator, probes: torch.Tensor) -> torch.Tensor:
    # Nested higher-order transforms are deliberately sequential. The paper
    # budget is at most 12, and avoiding vmap keeps graph lifetimes explicit.
    return torch.stack([operator(probe) for probe in probes])


def _rademacher(shape, seed: int, device, dtype) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randint(0, 2, shape, generator=generator, dtype=torch.float32)
    dimension = max(int(np.prod(shape[1:])), 1)
    return ((2 * values - 1) / math.sqrt(dimension)).to(device=device, dtype=dtype)


@torch.no_grad()
def teacher_sketch(
    teacher: nn.Module,
    inputs: torch.Tensor,
    *,
    probes: int,
    seed: int,
    space: str,
    hidden_trace_probes: int,
) -> Dict[str, object]:
    if probes < 3 or probes % 3:
        raise ValueError("Fashion Hutch++ budget must be divisible by three")
    operator = live_ntk(
        teacher,
        inputs,
        space=space,
        hidden_trace_probes=hidden_trace_probes,
        hidden_trace_seed=seed + 2,
        differentiable=False,
    )
    rank = probes // 3
    shape = operator.shape_in.as_tuple()
    dimension = operator.shape_in.numel()
    first = _rademacher((rank, *shape), seed, inputs.device, inputs.dtype)
    first_actions = _actions(operator, first)
    basis_flat = torch.linalg.qr(first_actions.reshape(rank, -1).T, mode="reduced").Q.T
    basis = basis_flat.reshape(rank, *shape)
    raw = _rademacher((rank, *shape), seed + 1, inputs.device, inputs.dtype)
    raw_flat = raw.reshape(rank, -1)
    residual = (raw_flat - (raw_flat @ basis_flat.T) @ basis_flat).reshape(rank, *shape)
    features = _actions(operator, torch.cat((basis, residual)))
    scale = math.sqrt(dimension / rank)
    weights = features.new_ones((2 * rank,) + (1,) * (features.ndim - 1))
    weights[rank:] = scale
    return {
        "basis": basis.detach(),
        "residual": residual.detach(),
        "teacher_features": (features * weights).detach(),
        "residual_scale": scale,
        "rank": rank,
        "space": space,
        "hidden_trace_probes": hidden_trace_probes,
        "hidden_trace_seed": seed + 2,
    }


def sketch_alignment(
    student: nn.Module, inputs: torch.Tensor, sketch: Mapping[str, object]
) -> torch.Tensor:
    operator = live_ntk(
        student,
        inputs,
        space=str(sketch["space"]),
        hidden_trace_probes=int(sketch["hidden_trace_probes"]),
        hidden_trace_seed=int(sketch["hidden_trace_seed"]),
        differentiable=True,
    )
    probes = torch.cat((sketch["basis"], sketch["residual"]))
    features = _actions(operator, probes)
    rank = int(sketch["rank"])
    weights = features.new_ones((2 * rank,) + (1,) * (features.ndim - 1))
    weights[rank:] = float(sketch["residual_scale"])
    left = (features * weights).reshape(-1)
    right = sketch["teacher_features"].reshape(-1)
    return (left @ right) / (left.norm() * right.norm()).clamp_min(1e-12)


def _paper_teacher_path(arm: FashionArm) -> Path:
    hidden = arm.family == "hidden"
    variable = (
        "GENTK_TRACE_FASHION_HIDDEN_TEACHER"
        if hidden
        else "GENTK_TRACE_FASHION_LOGITS_TEACHER"
    )
    value = os.environ.get(variable)
    if not value:
        raise ExternalRequirementError(
            "raw Figure 6 generation requires {} pointing to the selected "
            "published teacher checkpoint".format(variable)
        )
    path = Path(value).expanduser().resolve()
    expected = HIDDEN_TEACHER_SHA256 if hidden else LOGITS_TEACHER_SHA256
    if not path.is_file() or file_sha256(path) != expected:
        raise ExternalRequirementError(
            "{} is missing or does not match the frozen SHA-256: {}".format(
                variable, path
            )
        )
    return path


def _load_teacher(arm: FashionArm, device, checkpoint: Optional[Path] = None):
    if checkpoint is None:
        torch.manual_seed(arm.seed + 70_000)
        return (
            FashionMLP(arm.input_width, arm.teacher_hidden, arm.classes, arm.depth)
            .to(device)
            .eval()
        )
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = payload.get("config", {})
    saved_hidden = int(config.get("teacher_hidden", -1))
    saved_depth = int(config.get("teacher_depth", 1))
    if saved_hidden != arm.teacher_hidden or saved_depth != arm.depth:
        raise ExternalRequirementError(
            "selected Fashion teacher architecture does not match the campaign: "
            + str(checkpoint)
        )
    if "model" not in payload:
        raise ExternalRequirementError(
            "selected Fashion teacher has no model state: " + str(checkpoint)
        )
    model = FashionMLP(784, arm.teacher_hidden, 10, arm.depth).to(device)
    model.load_state_dict(payload["model"])
    return model.eval()


def _smoke_data(arm: FashionArm):
    generator = torch.Generator().manual_seed(606)
    weights = torch.randn(arm.input_width, arm.classes, generator=generator)
    train = torch.randn(24, arm.input_width, generator=generator)
    test = torch.randn(12, arm.input_width, generator=generator)
    return (
        (train, (train @ weights).argmax(1)),
        (test, (test @ weights).argmax(1)),
    )


def preflight_paper_inputs(dataset_root: Optional[Path] = None) -> Dict[str, str]:
    value = dataset_root or os.environ.get("GENTK_TRACE_FASHION_DATA_ROOT")
    if value is None:
        raise ExternalRequirementError(
            "raw Figure 6 generation requires GENTK_TRACE_FASHION_DATA_ROOT"
        )
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ExternalRequirementError(
            "GENTK_TRACE_FASHION_DATA_ROOT is not a directory: " + str(root)
        )
    train, test = _paper_data(str(root))
    if len(train[0]) != 60_000 or len(test[0]) != 10_000:
        raise ExternalRequirementError(
            "Figure 6 requires the standard 60000/10000 Fashion-MNIST splits"
        )
    logits = _paper_teacher_path(campaign_arms("paper")[0])
    hidden_arm = next(arm for arm in campaign_arms("paper") if arm.family == "hidden")
    hidden = _paper_teacher_path(hidden_arm)
    return {
        "dataset_root": str(root),
        "dataset_sha256": idx_dataset_fingerprint(root, "FashionMNIST"),
        "logits_teacher": str(logits),
        "logits_teacher_sha256": LOGITS_TEACHER_SHA256,
        "hidden_teacher": str(hidden),
        "hidden_teacher_sha256": HIDDEN_TEACHER_SHA256,
    }


@lru_cache(maxsize=1)
def _paper_data(root_text: str):
    root = Path(root_text)
    return (
        load_idx_split(
            root, dataset="FashionMNIST", split="train", mean=0.2860, std=0.3530
        ),
        load_idx_split(
            root, dataset="FashionMNIST", split="test", mean=0.2860, std=0.3530
        ),
    )


def _data(arm: FashionArm, preset: str, dataset_root: Optional[Path]):
    if preset == "smoke":
        return _smoke_data(arm)
    value = dataset_root or os.environ.get("GENTK_TRACE_FASHION_DATA_ROOT")
    if value is None:
        raise ExternalRequirementError("GENTK_TRACE_FASHION_DATA_ROOT is required")
    root = Path(value).expanduser().resolve()
    return _paper_data(str(root))


@torch.no_grad()
def _metrics(model, loader, device):
    model.eval()
    loss = correct = count = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss += float(nn.functional.cross_entropy(logits, targets, reduction="sum"))
        correct += int((logits.argmax(1) == targets).sum())
        count += targets.numel()
    return {"ce": loss / count, "accuracy": correct / count}


def _write_rows(path: Path, rows: Sequence[Mapping[str, object]], fields=None):
    if not rows:
        raise ValueError("cannot write an empty Fashion campaign table")
    fields = list(fields or rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


@dataclass(frozen=True)
class _FashionContext:
    target: torch.device
    train_loader: DataLoader
    test_loader: DataLoader
    ntk_batches: Sequence[torch.Tensor]
    sketches: Sequence[Mapping[str, object]]
    source: Mapping[str, object]


def _job_source(
    arm: FashionArm,
    *,
    preset: str,
    dataset_root: Optional[Path],
    dataset_sha256: str,
    backend: Mapping[str, object],
):
    checkpoint = None if preset == "smoke" else _paper_teacher_path(arm)
    source = {
        "dataset": (
            "synthetic:606"
            if preset == "smoke"
            else str(
                Path(dataset_root or os.environ["GENTK_TRACE_FASHION_DATA_ROOT"])
                .expanduser()
                .resolve()
            )
        ),
        "dataset_sha256": dataset_sha256,
        "teacher": (
            "synthetic:{:d}".format(arm.seed + 70_000)
            if checkpoint is None
            else str(checkpoint)
        ),
        "teacher_sha256": (
            None
            if checkpoint is None
            else (
                HIDDEN_TEACHER_SHA256
                if arm.family == "hidden"
                else LOGITS_TEACHER_SHA256
            )
        ),
        "backend": dict(backend),
    }
    return checkpoint, source


def _prepare_job(
    arms: Sequence[FashionArm],
    *,
    preset: str,
    dataset_root: Optional[Path],
    checkpoint: Optional[Path],
    source: Mapping[str, object],
    device: str,
) -> _FashionContext:
    if not arms:
        raise ValueError("a Fashion paired job must contain at least one arm")
    first = arms[0]
    shared = asdict(first)
    shared.pop("weight")
    for arm in arms[1:]:
        candidate = asdict(arm)
        candidate.pop("weight")
        if candidate != shared:
            raise ValueError("Fashion paired-job arms do not share one configuration")

    target = torch.device(device)
    train, test = _data(first, preset, dataset_root)
    generator = torch.Generator().manual_seed(first.seed)
    indices = torch.randperm(len(train[0]), generator=generator)[: first.student_size]
    subset = TensorDataset(train[0][indices], train[1][indices])
    train_loader = DataLoader(
        subset, batch_size=first.student_batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(*test), batch_size=first.eval_batch_size, shuffle=False
    )
    teacher = _load_teacher(first, target, checkpoint)
    ntk_batches = tuple(
        inputs[: first.ntk_batch_size].to(target) for inputs, _ in train_loader
    )
    sketches = tuple(
        teacher_sketch(
            teacher,
            inputs,
            probes=first.probes,
            seed=first.seed + 10_000 + index,
            space=first.ntk_space,
            hidden_trace_probes=first.hidden_trace_probes,
        )
        for index, inputs in enumerate(ntk_batches)
    )
    return _FashionContext(
        target, train_loader, test_loader, ntk_batches, sketches, dict(source)
    )


def _run_arm(
    arm: FashionArm, *, preset: str, output_dir: Path, context: _FashionContext,
):
    target = context.target
    train_loader = context.train_loader
    test_loader = context.test_loader
    ntk_batches = context.ntk_batches
    sketches = context.sketches
    source = dict(context.source)

    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "state.pt"
    manifest_path = output_dir / "manifest.json"
    torch.manual_seed(arm.seed + 1000)
    student = FashionMLP(
        arm.input_width, arm.student_hidden, arm.classes, arm.depth
    ).to(target)
    optimizer = torch.optim.Adam(student.parameters(), lr=arm.student_lr)
    completed = 0
    history = []
    if state_path.is_file():
        state = torch.load(state_path, map_location=target, weights_only=False)
        if state["config"] != asdict(arm):
            raise ValueError("Fashion arm resume config mismatch: " + arm.key)
        if state.get("source") != source:
            raise ValueError("Fashion arm resume source mismatch: " + arm.key)
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed = int(state["completed_epoch"])
        history = list(state["history"])
    manifest = {
        "schema": 1,
        "paper": "arXiv:2511.10796v2 Figure 6",
        "preset": preset,
        "config": asdict(arm),
        "source": source,
        "status": "running",
        "completed_epoch": completed,
    }
    atomic_json(manifest_path, manifest)
    try:
        for epoch in range(completed + 1, arm.epochs + 1):
            student.train()
            for batch_index, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(target), targets.to(target)
                optimizer.zero_grad(set_to_none=True)
                task = nn.functional.cross_entropy(student(inputs), targets)
                if arm.weight:
                    alignment = sketch_alignment(
                        student,
                        ntk_batches[batch_index % len(sketches)],
                        sketches[batch_index % len(sketches)],
                    )
                    regularizer = 1 - alignment
                else:
                    regularizer = task.new_zeros(())
                objective = (1 - arm.weight) * task + arm.weight * regularizer
                objective.backward()
                optimizer.step()
            if epoch in arm.snapshot_epochs:
                train_metrics = _metrics(student, train_loader, target)
                test_metrics = _metrics(student, test_loader, target)
                diagnostic = (epoch // arm.snapshot_every) % len(sketches)
                alignment = float(
                    sketch_alignment(
                        student, ntk_batches[diagnostic], sketches[diagnostic]
                    ).detach()
                )
                history.append(
                    {
                        "family": arm.family,
                        "student_size": arm.student_size,
                        "seed": arm.seed,
                        "lambda": arm.weight,
                        "epoch": epoch,
                        "train_ce": train_metrics["ce"],
                        "train_accuracy": train_metrics["accuracy"],
                        "test_ce": test_metrics["ce"],
                        "test_accuracy": test_metrics["accuracy"],
                        "generalization_gap": train_metrics["accuracy"]
                        - test_metrics["accuracy"],
                        "ce_generalization_gap": test_metrics["ce"]
                        - train_metrics["ce"],
                        "ntk_alignment": alignment,
                    }
                )
                atomic_torch_save(
                    state_path,
                    {
                        "config": asdict(arm),
                        "source": source,
                        "model": student.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "completed_epoch": epoch,
                        "history": history,
                    },
                )
                manifest["completed_epoch"] = epoch
                atomic_json(manifest_path, manifest)
        if [row["epoch"] for row in history] != list(arm.snapshot_epochs):
            raise RuntimeError("Fashion arm snapshot schedule is incomplete")
        _write_rows(output_dir / "history.csv", history, FASHION_RAW_FIELDS)
        manifest.update({"status": "complete", "rows": len(history)})
        atomic_json(manifest_path, manifest)
        return history
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise


def _completed_arm_rows(
    output_dir: Path, arm: FashionArm, *, preset: str, source: Mapping[str, object],
):
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text())
    if payload.get("status") != "complete":
        return None
    if (
        payload.get("schema") != 1
        or payload.get("paper") != "arXiv:2511.10796v2 Figure 6"
        or payload.get("preset") != preset
        or payload.get("config") != asdict(arm)
        or payload.get("source") != source
        or int(payload.get("completed_epoch", -1)) != arm.epochs
        or int(payload.get("rows", -1)) != len(arm.snapshot_epochs)
    ):
        raise ValueError("completed Fashion arm metadata mismatch: " + arm.key)
    rows = _read_rows(output_dir / "history.csv", FASHION_RAW_FIELDS)
    if [int(float(row["epoch"])) for row in rows] != list(arm.snapshot_epochs):
        raise ValueError("completed Fashion arm history mismatch: " + arm.key)
    return rows


def run_shard(
    output_dir: Path,
    *,
    preset: str,
    shard: Tuple[int, int],
    dataset_root: Optional[Path] = None,
    device: str = "cpu",
):
    index, count = shard
    plan = work_plan(preset, shard)
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    external = preflight_paper_inputs(dataset_root) if preset == "paper" else None
    dataset_sha256 = (
        external["dataset_sha256"]
        if external is not None
        else hashlib.sha256(b"fashion-synthetic-smoke-v1").hexdigest()
    )
    backend = backend_record(target)
    jobs = campaign_jobs(preset)
    selected = jobs[index::count]
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "schema": 1,
        "paper": "arXiv:2511.10796v2 Figure 6",
        "preset": preset,
        **plan,
        "external_inputs": external,
        "dataset_sha256": dataset_sha256,
        "backend": backend,
        "device": str(target),
        "status": "running",
    }
    atomic_json(manifest_path, manifest)
    rows = []
    try:
        for job in selected:
            checkpoint, source = _job_source(
                job[0],
                preset=preset,
                dataset_root=dataset_root,
                dataset_sha256=dataset_sha256,
                backend=backend,
            )
            completed = {
                arm.key: _completed_arm_rows(
                    output_dir / "arms" / arm.key, arm, preset=preset, source=source,
                )
                for arm in job
            }
            context = None
            if any(value is None for value in completed.values()):
                context = _prepare_job(
                    job,
                    preset=preset,
                    dataset_root=dataset_root,
                    checkpoint=checkpoint,
                    source=source,
                    device=str(target),
                )
            for arm in job:
                existing = completed[arm.key]
                if existing is not None:
                    rows.extend(existing)
                else:
                    assert context is not None
                    rows.extend(
                        _run_arm(
                            arm,
                            preset=preset,
                            output_dir=output_dir / "arms" / arm.key,
                            context=context,
                        )
                    )
        _write_rows(output_dir / "raw_rows.csv", rows, FASHION_RAW_FIELDS)
        manifest.update({"status": "complete", "rows": len(rows)})
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise


def _read_rows(path: Path, fields=None):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if fields is not None and tuple(reader.fieldnames or ()) != tuple(fields):
        raise ValueError("unexpected Fashion campaign schema: " + str(path))
    return rows


def _number(row, name):
    return float(row[name])


def _sem(values):
    values = np.asarray(values, dtype=float)
    return (
        float(values.std(ddof=1) / math.sqrt(len(values)))
        if len(values) > 1
        else math.nan
    )


def _arm_summaries(rows):
    grouped = {}
    for row in rows:
        key = (
            row["family"],
            int(float(row["student_size"])),
            int(float(row["seed"])),
            float(row["lambda"]),
        )
        grouped.setdefault(key, []).append(row)
    summaries = []
    for key, values in grouped.items():
        values.sort(key=lambda row: _number(row, "epoch"))
        final = values[-1]
        best = max(values, key=lambda row: _number(row, "test_accuracy"))
        best_ce = min(values, key=lambda row: _number(row, "test_ce"))
        max_accuracy_gap = max(
            values, key=lambda row: _number(row, "generalization_gap")
        )
        max_ce_gap = max(values, key=lambda row: _number(row, "ce_generalization_gap"))
        near = [row for row in values if _number(row, "train_accuracy") >= 0.99]
        exact = [row for row in values if _number(row, "train_accuracy") >= 1]
        summaries.append(
            {
                "family": key[0],
                "student_size": key[1],
                "seed": key[2],
                "lambda": key[3],
                "final_train_accuracy": _number(final, "train_accuracy"),
                "final_train_ce": _number(final, "train_ce"),
                "final_test_accuracy": _number(final, "test_accuracy"),
                "final_test_ce": _number(final, "test_ce"),
                "final_accuracy_gap": _number(final, "generalization_gap"),
                "final_ce_gap": _number(final, "ce_generalization_gap"),
                "final_ntk_alignment": _number(final, "ntk_alignment"),
                "best_accuracy": _number(best, "test_accuracy"),
                "best_accuracy_epoch": _number(best, "epoch"),
                "minimum_test_ce_epoch": _number(best_ce, "epoch"),
                "test_ce_overfit": _number(final, "test_ce")
                - _number(best_ce, "test_ce"),
                "near_interpolation_epoch": _number(near[0], "epoch")
                if near
                else math.nan,
                "interpolation_epoch": _number(exact[0], "epoch")
                if exact
                else math.nan,
                "max_accuracy_gap": _number(max_accuracy_gap, "generalization_gap"),
                "max_accuracy_gap_epoch": _number(max_accuracy_gap, "epoch"),
                "max_ce_gap": _number(max_ce_gap, "ce_generalization_gap"),
                "max_ce_gap_epoch": _number(max_ce_gap, "epoch"),
            }
        )
    by_baseline = {
        (row["family"], row["student_size"], row["seed"]): row
        for row in summaries
        if row["lambda"] == 0
    }
    for row in summaries:
        baseline = by_baseline[(row["family"], row["student_size"], row["seed"])]
        for name, scale in (
            ("final_test_accuracy", 100),
            ("best_accuracy", 100),
            ("final_test_ce", 1),
            ("test_ce_overfit", 1),
            ("final_accuracy_gap", 100),
            ("final_ce_gap", 1),
            ("final_ntk_alignment", 1),
        ):
            row[name + "_delta"] = scale * (row[name] - baseline[name])
    return summaries


def _summary_rows(summaries, family):
    selected = [row for row in summaries if row["family"] == family]
    result = []
    keys = sorted({(row["student_size"], row["lambda"]) for row in selected})
    metric_fields = [
        field[:-5] for field in FASHION_SUMMARY_FIELDS if field.endswith("_mean")
    ]
    for size, weight in keys:
        group = [
            row
            for row in selected
            if row["student_size"] == size and row["lambda"] == weight
        ]
        output = {"student_size": size, "lambda": weight}
        for metric in metric_fields:
            values = [row[metric] for row in group]
            finite = [value for value in values if np.isfinite(value)]
            output[metric + "_mean"] = float(np.mean(finite)) if finite else math.nan
            output[metric + "_sem"] = _sem(finite)
        output["accuracy_win_fraction"] = float(
            np.mean([row["final_test_accuracy_delta"] > 0 for row in group])
        )
        result.append(output)
    return result


def _focus_rows(rows):
    selected = [row for row in rows if row["family"] == "focus"]
    baseline = {
        (
            int(float(row["student_size"])),
            int(float(row["seed"])),
            int(float(row["epoch"])),
        ): row
        for row in selected
        if float(row["lambda"]) == 0
    }
    paired = []
    for row in selected:
        key = (
            int(float(row["student_size"])),
            int(float(row["seed"])),
            int(float(row["epoch"])),
        )
        base = baseline[key]
        item = dict(row)
        item["test_accuracy_delta_pp"] = 100 * (
            _number(row, "test_accuracy") - _number(base, "test_accuracy")
        )
        item["test_ce_delta"] = _number(row, "test_ce") - _number(base, "test_ce")
        item["ce_gap_delta"] = _number(row, "ce_generalization_gap") - _number(
            base, "ce_generalization_gap"
        )
        item["accuracy_gap_delta_pp"] = 100 * (
            _number(row, "generalization_gap") - _number(base, "generalization_gap")
        )
        paired.append(item)
    result = []
    keys = sorted(
        {
            (
                int(float(row["student_size"])),
                float(row["lambda"]),
                int(float(row["epoch"])),
            )
            for row in paired
        }
    )
    sources = {
        "test_accuracy": "test_accuracy",
        "test_accuracy_delta_pp": "test_accuracy_delta_pp",
        "test_ce": "test_ce",
        "test_ce_delta": "test_ce_delta",
        "ce_gap": "ce_generalization_gap",
        "ce_gap_delta": "ce_gap_delta",
        "accuracy_gap": "generalization_gap",
        "accuracy_gap_delta_pp": "accuracy_gap_delta_pp",
        "train_accuracy": "train_accuracy",
        "ntk_alignment": "ntk_alignment",
    }
    for size, weight, epoch in keys:
        group = [
            row
            for row in paired
            if int(float(row["student_size"])) == size
            and float(row["lambda"]) == weight
            and int(float(row["epoch"])) == epoch
        ]
        output = {"student_size": size, "lambda": weight, "epoch": epoch}
        for destination, source in sources.items():
            values = [_number(row, source) for row in group]
            output[destination + "_mean"] = float(np.mean(values))
            output[destination + "_sem"] = _sem(values)
        result.append(output)
    return result


def finalize_shards(campaign_dir: Path, output_dir: Path, *, preset: str):
    campaign_dir = Path(campaign_dir).expanduser().resolve()
    manifests = sorted(campaign_dir.glob("*/manifest.json"))
    if (campaign_dir / "manifest.json").is_file():
        manifests.append(campaign_dir / "manifest.json")
    if not manifests:
        raise ValueError("no Fashion shard manifests found")
    payloads = [json.loads(path.read_text()) for path in manifests]
    if any(
        payload.get("schema") != 1
        or payload.get("paper") != "arXiv:2511.10796v2 Figure 6"
        or payload.get("preset") != preset
        or payload.get("status") != "complete"
        for payload in payloads
    ):
        raise ValueError("every Fashion shard must be complete")
    counts = {payload["shard"]["count"] for payload in payloads}
    if len(counts) != 1:
        raise ValueError("Fashion shard counts disagree")
    count = counts.pop()
    indices = [payload["shard"]["index"] for payload in payloads]
    if set(indices) != set(range(count)) or len(indices) != count:
        raise ValueError("Fashion campaign is missing or duplicates shard indices")
    expected_jobs = campaign_jobs(preset)
    expected = tuple(arm for job in expected_jobs for arm in job)
    if any(payload.get("total_jobs") != len(expected_jobs) for payload in payloads):
        raise ValueError("Fashion shard total-job counts disagree")
    if any(payload.get("total_arms") != len(expected) for payload in payloads):
        raise ValueError("Fashion shard total-arm counts disagree")
    dataset_fingerprints = {payload.get("dataset_sha256") for payload in payloads}
    if len(dataset_fingerprints) != 1 or None in dataset_fingerprints:
        raise ValueError("Fashion shards disagree on Fashion-MNIST content")
    backends = {
        json.dumps(payload.get("backend"), sort_keys=True) for payload in payloads
    }
    if len(backends) != 1 or "null" in backends:
        raise ValueError("Fashion shards mix numerical backends")
    rows = []
    for path, payload in zip(manifests, payloads):
        index = int(payload["shard"]["index"])
        shard_jobs = expected_jobs[index::count]
        shard_arms = tuple(arm for job in shard_jobs for arm in job)
        if payload.get("job_keys") != [_job_key(job) for job in shard_jobs]:
            raise ValueError(
                "Fashion shard paired-job assignment mismatch: " + str(path)
            )
        if payload.get("arm_keys") != [arm.key for arm in shard_arms]:
            raise ValueError("Fashion shard arm assignment mismatch: " + str(path))
        expected_rows = sum(len(arm.snapshot_epochs) for arm in shard_arms)
        if int(payload.get("rows", -1)) != expected_rows:
            raise ValueError("Fashion shard row count mismatch: " + str(path))
        for arm in shard_arms:
            arm_manifest_path = path.parent / "arms" / arm.key / "manifest.json"
            if not arm_manifest_path.is_file():
                raise ValueError("missing Fashion arm manifest: " + arm.key)
            arm_payload = json.loads(arm_manifest_path.read_text())
            expected_teacher_sha256 = (
                None
                if preset == "smoke"
                else (
                    HIDDEN_TEACHER_SHA256
                    if arm.family == "hidden"
                    else LOGITS_TEACHER_SHA256
                )
            )
            if (
                arm_payload.get("status") != "complete"
                or arm_payload.get("preset") != preset
                or arm_payload.get("config") != asdict(arm)
                or arm_payload.get("source", {}).get("dataset_sha256")
                != payload["dataset_sha256"]
                or arm_payload.get("source", {}).get("backend") != payload["backend"]
                or arm_payload.get("source", {}).get("teacher_sha256")
                != expected_teacher_sha256
                or int(arm_payload.get("completed_epoch", -1)) != arm.epochs
                or int(arm_payload.get("rows", -1)) != len(arm.snapshot_epochs)
            ):
                raise ValueError("Fashion arm manifest mismatch: " + arm.key)
        rows.extend(_read_rows(path.parent / "raw_rows.csv", FASHION_RAW_FIELDS))
    expected_keys = {arm.key for arm in expected}
    observed_keys = {
        "{}-n{:04d}-s{:04d}-l{:g}".format(
            row["family"],
            int(float(row["student_size"])),
            int(float(row["seed"])),
            float(row["lambda"]),
        )
        for row in rows
    }
    if observed_keys != expected_keys:
        raise ValueError("Fashion aggregate does not cover the exact campaign grid")
    for arm in expected:
        epochs = sorted(
            int(float(row["epoch"]))
            for row in rows
            if row["family"] == arm.family
            and int(float(row["student_size"])) == arm.student_size
            and int(float(row["seed"])) == arm.seed
            and float(row["lambda"]) == arm.weight
        )
        if epochs != list(arm.snapshot_epochs):
            raise ValueError(
                "Fashion arm has an incomplete snapshot schedule: " + arm.key
            )
    for row in rows:
        try:
            numeric = [float(row[field]) for field in FASHION_RAW_FIELDS[1:]]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("non-numeric Fashion campaign metric") from error
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("non-finite Fashion campaign metric")

    output_dir = Path(output_dir).expanduser().resolve()
    summaries = _arm_summaries(rows)
    logits = _summary_rows(summaries, "logits")
    hidden = _summary_rows(summaries, "hidden")
    focus = _focus_rows(rows)
    if preset == "paper" and (len(logits), len(hidden), len(focus)) != (33, 15, 324):
        raise RuntimeError("Fashion aggregate dimensions are inconsistent")
    verify = os.environ.get(VERIFY_AGGREGATE_HASHES_ENV, "").strip().lower()
    if verify in ("1", "true", "yes", "on"):
        raise ValueError(
            "unset {} when finalizing regenerated Figure-6 aggregates; frozen "
            "identity verification applies only to archived inputs".format(
                VERIFY_AGGREGATE_HASHES_ENV
            )
        )
    _write_rows(
        output_dir / "runs/long_sweep/long_summary.csv", logits, FASHION_SUMMARY_FIELDS,
    )
    _write_rows(
        output_dir / "runs/hidden_sweep/hidden_summary.csv",
        hidden,
        FASHION_SUMMARY_FIELDS,
    )
    _write_rows(
        output_dir / "runs/lambda04_2000/lambda04_trajectory_summary.csv",
        focus,
        FASHION_FOCUS_FIELDS,
    )
    manifest = {
        "schema": 1,
        "preset": preset,
        "status": "complete",
        "source_manifests": [str(path) for path in manifests],
        "arms": len(expected),
        "raw_rows": len(rows),
        "aggregate_rows": {
            "logits": len(logits),
            "hidden": len(hidden),
            "focus": len(focus),
        },
    }
    atomic_json(output_dir / "generation_manifest.json", manifest)
    return manifest
