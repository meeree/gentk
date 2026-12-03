"""Raw generator for Figure 5's residual Gauss--Newton comparison.

The historical experiment was split across a task generator, a vanilla-SGD
continuation chain, and separate rank-one/rank-three scripts.  This module
keeps the one distinct algorithm in one place.  It intentionally omits the
unused randomized-spectrum diagnostics and all legacy GeNTK code.

The published panel stops every curve at update 236,500 because the rank-three
job was interrupted there.  Reaching that horizon reproduces the displayed
measurement; it does *not* turn the interrupted rank-three lineage into a
completed 240,001-update experiment.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from torch.func import jvp, vjp

from research._io import atomic_json, atomic_torch_save

from .dynamics import tanh_rollout


PUBLISHED_COMMON_HORIZON = 236_500
PUBLISHED_INITIAL_HASHES = {
    "W": "dc6b6ae13488981c218bd65afd3533fafb72a5c6090e3b66100994250c689eb0",
    "h0": "7ce4d83a94b2e452eefb17c12e0799a2a936ba58a6a536c838011e9be217f5e6",
    "target": "e88b9c369c53d44c827fa4015debe7f1be35e3570af96ecbe5f5336fee7ad9ba",
}


@dataclass(frozen=True)
class Figure5Config:
    hidden: int
    horizon: int
    updates: int
    learning_rate: float
    damping: float
    eigensolver_tolerance: float
    eigensolver_max_iterations: int
    log_interval: int
    seed: int
    fixed_point_location: float = 1.4
    fixed_point_repeats: int = 8
    fixed_point_noise: float = 0.08
    fixed_point_relaxation: float = 5.0
    orbit_phases: int = 8
    orbit_initial_radii: Tuple[float, ...] = (0.3, 1.0)
    orbit_radius: float = 0.6
    orbit_period: float = 12.0
    orbit_relaxation: float = 5.0
    initialization_scale: float = 0.65


def preset_config(preset: str) -> Figure5Config:
    if preset == "smoke":
        return Figure5Config(
            hidden=4,
            horizon=4,
            updates=4,
            learning_rate=0.002,
            damping=0.1,
            eigensolver_tolerance=1e-5,
            eigensolver_max_iterations=3,
            log_interval=1,
            seed=0,
            fixed_point_repeats=1,
            fixed_point_noise=0.02,
            orbit_phases=2,
            orbit_initial_radii=(0.6,),
        )
    if preset == "paper":
        return Figure5Config(
            hidden=64,
            horizon=32,
            updates=PUBLISHED_COMMON_HORIZON + 1,
            learning_rate=0.002,
            damping=0.1,
            eigensolver_tolerance=1e-5,
            eigensolver_max_iterations=12,
            log_interval=100,
            seed=0,
        )
    raise ValueError("preset must be 'smoke' or 'paper'")


def _tensor_digest(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _make_task(config: Figure5Config):
    generator = torch.Generator(device="cpu").manual_seed(config.seed + 101)
    points = torch.tensor(
        [[-config.fixed_point_location, 0.0], [config.fixed_point_location, 0.0],],
        dtype=torch.float32,
    )
    labels = torch.arange(2).repeat_interleave(config.fixed_point_repeats)
    fixed_initial = points[labels] + config.fixed_point_noise * torch.randn(
        2 * config.fixed_point_repeats, 2, generator=generator
    )
    time_axis = torch.arange(1, config.horizon + 1, dtype=torch.float32)
    decay = torch.exp(-time_axis / config.fixed_point_relaxation)
    fixed_target = (
        points[labels, None, :]
        + (fixed_initial[:, None, :] - points[labels, None, :]) * decay[None, :, None]
    )

    phases = (
        2
        * torch.pi
        * torch.arange(config.orbit_phases, dtype=torch.float32)
        / config.orbit_phases
    )
    radii = torch.tensor(config.orbit_initial_radii, dtype=torch.float32)
    orbit_phase = phases.repeat_interleave(len(radii))
    orbit_initial_radius = radii.repeat(config.orbit_phases)
    orbit_initial = orbit_initial_radius[:, None] * torch.stack(
        (torch.cos(orbit_phase), torch.sin(orbit_phase)), dim=1
    )
    orbit_decay = torch.exp(-time_axis / config.orbit_relaxation)
    target_radius = (
        config.orbit_radius
        + (orbit_initial_radius[:, None] - config.orbit_radius) * orbit_decay[None, :]
    )
    target_phase = orbit_phase[:, None] + (
        2 * torch.pi * time_axis[None, :] / config.orbit_period
    )
    orbit_target = target_radius[:, :, None] * torch.stack(
        (torch.cos(target_phase), torch.sin(target_phase)), dim=2
    )

    readout_initial = torch.cat((fixed_initial, orbit_initial), dim=0)
    readout_target = torch.cat((fixed_target, orbit_target), dim=0)
    initial = torch.zeros(len(readout_initial), config.hidden)
    target = torch.zeros(len(readout_initial), config.horizon, config.hidden)
    initial[:, :2] = readout_initial
    target[:, :, :2] = readout_target
    fixed_mask = torch.arange(len(readout_initial)) < len(fixed_initial)

    rng = np.random.default_rng(config.seed + 17)
    matrix = rng.standard_normal((config.hidden, config.hidden))
    matrix /= np.linalg.svd(matrix, compute_uv=False)[0]
    weight = torch.as_tensor(config.initialization_scale * matrix, dtype=torch.float32)
    bias = torch.zeros(config.hidden, dtype=torch.float32)
    return weight, bias, initial, target, fixed_mask, ~fixed_mask, points


def initial_hashes(config: Figure5Config) -> Dict[str, str]:
    weight, _, initial, target, _, _, _ = _make_task(config)
    return {
        "W": _tensor_digest(weight),
        "h0": _tensor_digest(initial),
        "target": _tensor_digest(target),
    }


def _split(vector: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    count = weight.numel()
    return vector[:count].view_as(weight), vector[count:].view_as(bias)


def _leading_modes(
    residual_function,
    weight: torch.Tensor,
    bias: torch.Tensor,
    rank: int,
    workspace: torch.Tensor,
    tolerance: float,
    maximum_iterations: int,
):
    residual, vjp_function = vjp(residual_function, weight, bias)
    scale = 2.0 / residual.numel()

    def multiply(vector):
        tangent_weight, tangent_bias = _split(vector, weight, bias)
        _, tangent = jvp(
            residual_function, (weight, bias), (tangent_weight, tangent_bias),
        )
        gradient_weight, gradient_bias = vjp_function(tangent)
        return scale * torch.cat(
            (gradient_weight.reshape(-1), gradient_bias.reshape(-1))
        )

    vectors = torch.linalg.qr(workspace, mode="reduced").Q
    residual_error = float("inf")
    eigenvalues = torch.zeros(rank, device=weight.device, dtype=weight.dtype)
    for iteration in range(1, maximum_iterations + 1):
        products = torch.stack(
            [multiply(vectors[:, index]) for index in range(vectors.shape[1])], dim=1,
        )
        rayleigh = 0.5 * (vectors.T @ products + products.T @ vectors)
        values, rotation = torch.linalg.eigh(rayleigh)
        order = torch.argsort(values, descending=True)
        values = values[order].clamp_min(0)
        rotation = rotation[:, order]
        vectors = vectors @ rotation
        products = products @ rotation
        top_vectors = vectors[:, :rank]
        top_products = products[:, :rank]
        eigenvalues = values[:rank]
        denominator = values.abs().max().clamp_min(1e-30)
        residual_error = float(
            (top_products - top_vectors * eigenvalues[None, :]).norm() / denominator
        )
        if residual_error <= tolerance:
            break
        vectors = torch.linalg.qr(products, mode="reduced").Q
    return (
        residual,
        vjp_function,
        top_vectors.detach(),
        eigenvalues.detach(),
        vectors.detach(),
        iteration,
        residual_error,
    )


_LOG_FIELDS = (
    "step",
    "loss",
    "loss_fp",
    "loss_orbit",
    "rho_W",
    "gradient_norm",
    "corrected_gradient_norm",
    "correction_norm",
    "GN_eigenvalue_1",
    "GN_eigenvalue_2",
    "GN_eigenvalue_3",
    "eigensolver_iterations",
    "eigensolver_residual",
    "elapsed_s",
)


def _trim_log(path: Path, next_step: int) -> None:
    if not path.is_file():
        return
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["step"]) < next_step]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def _append_row(path: Path, row: Dict[str, object]) -> None:
    with path.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=_LOG_FIELDS).writerow(row)


def _condition_config(
    config: Figure5Config, condition: str, device: str
) -> Dict[str, object]:
    rank = {"sgd": 0, "rank_1": 1, "rank_3": 3}[condition]
    return {
        **asdict(config),
        "condition": condition,
        "rank": rank,
        "device": device,
        "operator": "(2/M) J_residual^T J_residual",
        "metric_refresh": "every update" if rank else None,
        "update": (
            "vanilla full-batch SGD"
            if rank == 0
            else "delta*(G_rank+delta I)^(-1) gradient; SGD complement retained"
        ),
        "displayed_common_horizon": config.updates - 1,
    }


def _run_condition(
    root: Path, config: Figure5Config, condition: str, device: str, resume: bool,
) -> Dict[str, object]:
    condition_root = root / condition
    condition_root.mkdir(parents=True, exist_ok=True)
    # Normalize tuples to the JSON representation used by the persisted
    # config so resume equality is structural rather than type-sensitive.
    requested = json.loads(json.dumps(_condition_config(config, condition, device)))
    config_path = condition_root / "config.json"
    manifest_path = condition_root / "generation_manifest.json"
    state_path = condition_root / "resume_state.pt"
    log_path = condition_root / "training_log.csv"

    if config_path.exists():
        existing = json.loads(config_path.read_text())
        comparable = dict(existing)
        comparable.pop("device", None)
        expected = dict(requested)
        expected.pop("device", None)
        if comparable != expected:
            raise ValueError("Figure-5 resume configuration mismatch for " + condition)
        if not resume:
            raise FileExistsError(
                "Figure-5 condition already exists; pass the resume flag: "
                + str(condition_root)
            )
    elif resume:
        raise FileNotFoundError(
            "cannot resume missing Figure-5 condition: " + str(condition_root)
        )
    else:
        atomic_json(config_path, requested)

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for Figure 5 but is unavailable")
    weight0, bias0, initial0, target0, fixed0, orbit0, points = _make_task(config)
    rank = int(requested["rank"])

    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        next_step = int(state["next_step"])
        weight = state["W"].to(target_device).requires_grad_(True)
        bias = state["b"].to(target_device).requires_grad_(True)
        workspace = (
            None
            if state.get("workspace") is None
            else state["workspace"].to(target_device)
        )
        best_loss = float(state["best_loss"])
        best_step = int(state["best_step"])
        best_weight = state["best_W"]
        best_bias = state["best_b"]
        initial_loss = float(state["initial_loss"])
        elapsed_offset = float(state.get("elapsed_seconds", 0.0))
        _trim_log(log_path, next_step)
    else:
        next_step = 0
        weight = weight0.to(target_device).clone().requires_grad_(True)
        bias = bias0.to(target_device).clone().requires_grad_(True)
        workspace = None
        if rank:
            generator = torch.Generator(device=target_device).manual_seed(10_000 + rank)
            dimension = weight.numel() + bias.numel()
            workspace = torch.randn(
                dimension,
                min(rank + 2, dimension),
                generator=generator,
                dtype=weight.dtype,
                device=target_device,
            )
        best_loss = float("inf")
        best_step = -1
        best_weight = weight.detach().cpu().clone()
        best_bias = bias.detach().cpu().clone()
        initial_loss = float("nan")
        elapsed_offset = 0.0
        with log_path.open("w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=_LOG_FIELDS).writeheader()

    initial = initial0.to(target_device)
    target = target0.to(target_device)
    fixed_mask = fixed0.to(target_device)
    orbit_mask = orbit0.to(target_device)
    atomic_torch_save(
        condition_root / "run_context.pt",
        {
            "W_init": weight0,
            "b_init": bias0,
            "h0": initial0,
            "target": target0,
            "fp_mask": fixed0,
            "orbit_mask": orbit0,
            "fp_target_points": points,
            "condition": condition,
            "config": requested,
        },
    )

    manifest = {
        "schema": 1,
        "status": "running",
        "condition": condition,
        "rank": rank,
        "next_step": next_step,
        "requested_updates": config.updates,
        "scientific_status": (
            "published rank-three interruption horizon"
            if condition == "rank_3" and config.updates == PUBLISHED_COMMON_HORIZON + 1
            else "displayed common-horizon reproduction"
        ),
    }
    atomic_json(manifest_path, manifest)
    started = time.time()
    try:
        for step in range(next_step, config.updates):
            weight = weight.detach().requires_grad_(True)
            bias = bias.detach().requires_grad_(True)

            def residual_function(weight_value, bias_value):
                return (
                    tanh_rollout(weight_value, initial, config.horizon, bias_value)[
                        :, :, :2
                    ]
                    - target[:, :, :2]
                ).reshape(-1)

            if rank:
                (
                    residual,
                    vjp_function,
                    modes,
                    eigenvalues,
                    workspace,
                    iterations,
                    eigen_residual,
                ) = _leading_modes(
                    residual_function,
                    weight,
                    bias,
                    rank,
                    workspace,
                    config.eigensolver_tolerance,
                    config.eigensolver_max_iterations,
                )
                gradient_weight, gradient_bias = vjp_function(
                    (2.0 / residual.numel()) * residual
                )
                gradient = torch.cat(
                    (gradient_weight.reshape(-1), gradient_bias.reshape(-1))
                )
                projection = modes.T @ gradient
                gain = config.damping / (eigenvalues + config.damping)
                corrected = gradient + modes @ ((gain - 1) * projection)
            else:
                residual = residual_function(weight, bias)
                loss_for_gradient = residual.square().mean()
                gradient_weight, gradient_bias = torch.autograd.grad(
                    loss_for_gradient, (weight, bias)
                )
                gradient = torch.cat(
                    (gradient_weight.reshape(-1), gradient_bias.reshape(-1))
                )
                corrected = gradient
                eigenvalues = torch.empty(0, device=target_device)
                iterations, eigen_residual = 0, float("nan")

            shaped = residual.view(initial.shape[0], config.horizon, 2)
            per_condition = shaped.square().mean((1, 2))
            loss_fixed = per_condition[fixed_mask].mean()
            loss_orbit = per_condition[orbit_mask].mean()
            loss = 0.5 * loss_fixed + 0.5 * loss_orbit
            value = float(loss)
            if step == 0:
                initial_loss = value
            if value < best_loss:
                best_loss = value
                best_step = step
                best_weight = weight.detach().cpu().clone()
                best_bias = bias.detach().cpu().clone()

            delta_weight, delta_bias = _split(
                -config.learning_rate * corrected, weight, bias
            )
            should_record = (
                step % config.log_interval == 0 or step == config.updates - 1
            )
            if should_record:
                spectrum = torch.linalg.eigvals(weight.detach().float()).abs()
                values = eigenvalues.detach().cpu().tolist()
                _append_row(
                    log_path,
                    {
                        "step": step,
                        "loss": value,
                        "loss_fp": float(loss_fixed),
                        "loss_orbit": float(loss_orbit),
                        "rho_W": float(spectrum.max()),
                        "gradient_norm": float(gradient.norm()),
                        "corrected_gradient_norm": float(corrected.norm()),
                        "correction_norm": float((corrected - gradient).norm()),
                        "GN_eigenvalue_1": values[0] if values else np.nan,
                        "GN_eigenvalue_2": values[1] if len(values) > 1 else np.nan,
                        "GN_eigenvalue_3": values[2] if len(values) > 2 else np.nan,
                        "eigensolver_iterations": iterations,
                        "eigensolver_residual": eigen_residual,
                        "elapsed_s": elapsed_offset + time.time() - started,
                    },
                )
            with torch.no_grad():
                weight = weight + delta_weight
                bias = bias + delta_bias
            if should_record:
                state = {
                    "next_step": step + 1,
                    "W": weight.detach().cpu(),
                    "b": bias.detach().cpu(),
                    "workspace": (
                        None if workspace is None else workspace.detach().cpu()
                    ),
                    "best_loss": best_loss,
                    "best_step": best_step,
                    "best_W": best_weight,
                    "best_b": best_bias,
                    "initial_loss": initial_loss,
                    "elapsed_seconds": elapsed_offset + time.time() - started,
                }
                atomic_torch_save(state_path, state)
                manifest["next_step"] = step + 1
                atomic_json(manifest_path, manifest)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise

    atomic_torch_save(
        condition_root / "model_last.pt",
        {
            "step": config.updates - 1,
            "W": weight.detach().cpu(),
            "b": bias.detach().cpu(),
            "config": requested,
        },
    )
    atomic_torch_save(
        condition_root / "model_best.pt",
        {
            "step": best_step,
            "W": best_weight,
            "b": best_bias,
            "loss": best_loss,
            "config": requested,
        },
    )
    summary = {
        "condition": condition,
        "rank": rank,
        "training_updates": config.updates,
        "last_logged_step": config.updates - 1,
        "best_step": best_step,
        "best_loss": best_loss,
        "initial_loss": initial_loss,
        "initial_hashes": initial_hashes(config),
        "elapsed_seconds": elapsed_offset + time.time() - started,
        "published_rank3_completion": (
            "interrupted at step 236500; no source completion summary"
            if condition == "rank_3" and config.updates == PUBLISHED_COMMON_HORIZON + 1
            else None
        ),
    }
    atomic_json(condition_root / "summary.json", summary)
    manifest.update({"status": "complete", "next_step": config.updates})
    atomic_json(manifest_path, manifest)
    return summary


def generate_figure5_source(
    root: Path,
    preset: str,
    *,
    device: str = "cpu",
    resume: bool = False,
    conditions: Sequence[str] = ("sgd", "rank_1", "rank_3"),
) -> Dict[str, object]:
    """Generate the three Figure-5 histories below an explicit output root."""

    config = preset_config(preset)
    allowed = {"sgd", "rank_1", "rank_3"}
    conditions = tuple(dict.fromkeys(conditions))
    if not conditions or any(condition not in allowed for condition in conditions):
        raise ValueError("Figure-5 conditions must be sgd, rank_1, or rank_3")
    root.mkdir(parents=True, exist_ok=True)
    paper_hashes = initial_hashes(config)
    if preset == "paper" and paper_hashes != PUBLISHED_INITIAL_HASHES:
        raise AssertionError("Figure-5 paper task no longer matches frozen hashes")
    top_manifest_path = root / "generation_manifest.json"
    top_manifest = {
        "schema": 1,
        "status": "running",
        "preset": preset,
        "config": asdict(config),
        "conditions_requested": list(conditions),
        "initial_hashes": paper_hashes,
        "published_common_horizon": (
            PUBLISHED_COMMON_HORIZON if preset == "paper" else config.updates - 1
        ),
        "rank_3_lineage": (
            "published job interrupted at step 236500; this generator reproduces "
            "that displayed horizon and does not claim a completed rank-three run"
        ),
        "condition_results": {},
    }
    atomic_json(top_manifest_path, top_manifest)
    try:
        for condition in conditions:
            top_manifest["condition_results"][condition] = _run_condition(
                root, config, condition, device, resume
            )
            atomic_json(top_manifest_path, top_manifest)
    except Exception as error:
        top_manifest["status"] = "failed"
        top_manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(top_manifest_path, top_manifest)
        raise
    top_manifest["status"] = "complete"
    top_manifest["ready_for_render"] = all(
        (root / condition / "training_log.csv").is_file() for condition in allowed
    )
    atomic_json(top_manifest_path, top_manifest)
    return top_manifest
