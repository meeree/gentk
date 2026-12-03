"""Raw Figure-1 student/teacher generator with resumable checkpoints.

This is the compact, source-only form of the historical 1,071-line training
script.  It preserves the float64 map, task, optimizer, dense diagnostic, and
fixed-point search that produced ``out_zoom_dense_3``.  Plotting stays in
``external_figures.py`` so frozen and freshly generated runs share one
renderer.

Generated checkpoints and arrays always live below an explicit output root;
none are package data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from research._io import atomic_json, atomic_torch_save

from .dynamics import tanh_rollout, tanh_step


SOURCE_SHA256 = "1ccb32166877a3a372a8066c76e938c6d0785f1321f99a9901fcb2468a825871"


@dataclass(frozen=True)
class GenerationConfig:
    hidden: int
    time: int
    batch: int
    steps: int
    learning_rate: float
    seed: int
    snapshot_steps: Tuple[int, ...]
    diagnostic_every: int
    checkpoint_every: int
    fixed_point_seeds: int
    fixed_point_steps: int
    teacher_amplitude: float = 1.5
    teacher_coupling: float = 0.08
    latent_decay: float = 0.25


def preset_config(preset: str) -> GenerationConfig:
    if preset == "smoke":
        return GenerationConfig(
            hidden=4,
            time=5,
            batch=12,
            steps=8,
            learning_rate=5e-3,
            seed=2,
            snapshot_steps=(0, 3, 7),
            diagnostic_every=1,
            checkpoint_every=1,
            fixed_point_seeds=24,
            fixed_point_steps=35,
        )
    if preset == "paper":
        # Exact run_context.pt settings and snapshot schedule from the frozen
        # numerical lineage used by Figure 1.
        snapshots = (0,) + tuple(range(2500, 7501, 20)) + (7999,)
        return GenerationConfig(
            hidden=16,
            time=25,
            batch=256,
            steps=8000,
            learning_rate=5e-3,
            seed=2,
            snapshot_steps=snapshots,
            diagnostic_every=50,
            checkpoint_every=100,
            fixed_point_seeds=2048,
            fixed_point_steps=900,
        )
    raise ValueError("preset must be 'smoke' or 'paper'")


def _teacher(config: GenerationConfig):
    gain = config.teacher_amplitude / np.tanh(config.teacher_amplitude)
    weight = np.zeros((config.hidden, config.hidden), dtype=np.float64)
    weight[:2, :2] = np.array(
        [[gain, config.teacher_coupling], [config.teacher_coupling, gain]],
        dtype=np.float64,
    )
    if config.hidden > 2:
        weight[2:, 2:] = config.latent_decay * np.eye(config.hidden - 2)
    return weight, np.zeros(config.hidden, dtype=np.float64)


def _student_initial(config: GenerationConfig):
    rng = np.random.default_rng(config.seed + 17)
    weight = rng.standard_normal((config.hidden, config.hidden))
    weight /= np.linalg.svd(weight, compute_uv=False)[0]
    return 0.65 * weight, np.zeros(config.hidden, dtype=np.float64)


def _map_numpy(weight, state, bias):
    return weight @ np.tanh(state) + bias


def _jacobian(weight, fixed_point):
    return weight @ np.diag(1.0 - np.tanh(fixed_point) ** 2)


def _polish(weight, bias, initial, max_steps=25, tolerance=1e-12):
    point = initial.astype(np.float64).copy()
    for _ in range(max_steps):
        residual = _map_numpy(weight, point, bias) - point
        residual_norm = np.linalg.norm(residual)
        if residual_norm < tolerance:
            return point, float(residual_norm), True
        matrix = _jacobian(weight, point) - np.eye(len(point))
        try:
            delta = np.linalg.solve(matrix, -residual)
        except np.linalg.LinAlgError:
            return point, float(residual_norm), False
        point += delta
    residual_norm = np.linalg.norm(_map_numpy(weight, point, bias) - point)
    return point, float(residual_norm), residual_norm < 1e-10


def _classify(weight, point, tolerance=5e-3):
    eigenvalues = np.linalg.eigvals(_jacobian(weight, point))
    radii = np.abs(eigenvalues)
    unstable = int(np.sum(radii > 1.0 + tolerance))
    marginal = int(np.sum(np.abs(radii - 1.0) <= tolerance))
    kind = (
        "stable"
        if unstable == 0 and marginal == 0
        else ("unstable" if unstable > 0 and marginal == 0 else "marginal")
    )
    return {
        "kind": kind,
        "eigvals": eigenvalues,
        "spectral_radius": float(radii.max()),
        "n_unstable": unstable,
        "n_marginal": marginal,
    }


def find_fixed_points(
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    seed: int,
    seeds: int,
    steps: int,
    box_radius: float = 3.0,
) -> List[Dict[str, object]]:
    """Historical many-start Adam search followed by Newton polishing."""

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hidden = weight.shape[0]
    starts = rng.uniform(-box_radius, box_radius, size=(seeds, hidden))
    if hidden > 2:
        starts[:, 2:] *= 0.15
    starts[0] = 0.0
    if seeds > 4:
        starts[1:5] = 0.0
        starts[1, 0], starts[2, 0] = 1e-2, -1e-2
        starts[3, 1], starts[4, 1] = 1e-2, -1e-2

    weight_tensor = torch.tensor(weight, dtype=torch.float64)
    bias_tensor = torch.tensor(bias, dtype=torch.float64)
    points = torch.tensor(starts, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([points], lr=2e-2)
    for _ in range(steps):
        optimizer.zero_grad()
        residual = tanh_step(weight_tensor, points, bias_tensor) - points
        residual.square().sum(dim=1).mean().backward()
        optimizer.step()

    candidates = []
    final = points.detach().cpu().numpy()
    residual = (
        tanh_step(weight_tensor, points.detach(), bias_tensor).cpu().numpy() - final
    )
    for index, norm in enumerate(np.linalg.norm(residual, axis=1)):
        if norm >= 1e-4:
            continue
        point, polished_norm, converged = _polish(weight, bias, final[index])
        if converged and polished_norm < 1e-8:
            if all(np.linalg.norm(point - other) >= 5e-3 for other in candidates):
                candidates.append(point)

    records = []
    for point in candidates:
        classification = _classify(weight, point)
        records.append(
            {
                "point": point,
                "residual": float(
                    np.linalg.norm(_map_numpy(weight, point, bias) - point)
                ),
                **classification,
            }
        )
    return sorted(
        records,
        key=lambda item: (
            str(item["kind"]),
            float(item["residual"]),
            np.linalg.norm(item["point"]),
        ),
    )


def _entropy_rank(values, epsilon=1e-12):
    values = np.asarray(values, dtype=float)
    values = values[values > epsilon]
    if not len(values):
        return 0.0
    probability = values / values.sum()
    return float(np.exp(-(probability * np.log(probability + epsilon)).sum()))


def _diagnostics(weight: np.ndarray, states: np.ndarray, time: int):
    hidden = weight.shape[0]
    propagation = np.zeros((time * hidden, time * hidden), dtype=np.float64)
    powers = [np.eye(hidden)]
    for _ in range(1, time):
        powers.append(powers[-1] @ weight)
    for target in range(time):
        for source in range(target + 1):
            propagation[
                target * hidden : (target + 1) * hidden,
                source * hidden : (source + 1) * hidden,
            ] = powers[target - source]
    mean_state = states.mean(axis=0)
    core = mean_state @ mean_state.T + np.ones((time, time))
    kernel = np.kron(core, np.eye(hidden))
    gentk = propagation @ kernel @ propagation.T
    gentk = 0.5 * (gentk + gentk.T)
    singular = np.linalg.svd(propagation, compute_uv=False)
    spectrum = np.maximum(np.linalg.eigvalsh(gentk), 0.0)
    ordered = np.sort(spectrum)[::-1]
    total = ordered.sum()
    return {
        "P_op": float(singular.max()),
        "P_erank": _entropy_rank(singular),
        "P_stable_rank": float(
            np.square(singular).sum() / (singular.max() ** 2 + 1e-12)
        ),
        "Theta_op": float(ordered[0]) if len(ordered) else 0.0,
        "Theta_erank": _entropy_rank(spectrum),
        "Theta_stable_rank": float(total / (ordered[0] + 1e-12))
        if len(ordered)
        else 0.0,
        "top1": float(ordered[0] / total) if total > 1e-12 else 0.0,
        "top2": float(ordered[:2].sum() / total) if total > 1e-12 else 0.0,
    }


def _serialized_fixed_points(records):
    result = []
    for record in records:
        eigenvalues = np.asarray(record["eigvals"])
        result.append(
            {
                "kind": str(record["kind"]),
                "point": np.asarray(record["point"], dtype=np.float64),
                "residual": float(record["residual"]),
                "spectral_radius": float(record["spectral_radius"]),
                "n_unstable": int(record["n_unstable"]),
                "n_marginal": int(record["n_marginal"]),
                "eigvals_real": eigenvalues.real.astype(np.float64),
                "eigvals_imag": eigenvalues.imag.astype(np.float64),
            }
        )
    return result


def _config_digest(config: GenerationConfig) -> str:
    value = json.dumps(asdict(config), sort_keys=True).encode()
    return hashlib.sha256(value).hexdigest()


def _snapshot_row(step, path, fixed_points, metrics):
    counts = {name: 0 for name in ("stable", "unstable", "marginal")}
    for fixed_point in fixed_points:
        counts[str(fixed_point["kind"])] += 1
    return (
        {
            "step": int(step),
            "path": path.name,
            "n_stable": counts["stable"],
            "n_unstable": counts["unstable"],
            "n_marginal": counts["marginal"],
            **{name: float(value) for name, value in metrics.items()},
        },
        counts,
    )


def _prepare_fresh(config: GenerationConfig, root: Path):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    teacher_weight, teacher_bias = _teacher(config)
    initial_weight, initial_bias = _student_initial(config)
    initial = torch.zeros(config.batch, config.hidden, dtype=torch.float64)
    initial[:, :2] = torch.randn(config.batch, 2, dtype=torch.float64) * 0.8
    teacher_states = tanh_rollout(
        torch.tensor(teacher_weight), initial, config.time, torch.tensor(teacher_bias),
    ).detach()
    context = {
        "n": config.hidden,
        "T": config.time,
        "batch_size": config.batch,
        "steps": config.steps,
        "lr": config.learning_rate,
        "seed": config.seed,
        "teacher_a": config.teacher_amplitude,
        "coupling": config.teacher_coupling,
        "latent_decay": config.latent_decay,
        "latent_h0_noise": 0.0,
        "optimizer": "SGD",
        "W_teacher": torch.tensor(teacher_weight),
        "b_teacher": torch.tensor(teacher_bias),
        "W_init": torch.tensor(initial_weight),
        "b_init": torch.tensor(initial_bias),
        "h0": initial,
        "H_teacher": teacher_states,
        "snapshot_steps": list(config.snapshot_steps),
    }
    atomic_torch_save(root / "model_snapshots" / "run_context.pt", context)
    return context, initial_weight, initial_bias, 0, None


def _resume_state(config: GenerationConfig, root: Path):
    context = torch.load(
        root / "model_snapshots" / "run_context.pt", map_location="cpu"
    )
    state = torch.load(root / "training_state.pt", map_location="cpu")
    if state.get("config_sha256") != _config_digest(config):
        raise ValueError("Figure-1 generation config does not match resumable state")
    start = int(state["next_step"])
    # A crash after appending an index row but before the atomic state update
    # must not create a duplicate row when that step is replayed.
    index = root / "model_snapshots" / "snapshot_index.jsonl"
    if index.is_file():
        rows = [json.loads(line) for line in index.read_text().splitlines() if line]
        kept = [row for row in rows if int(row["step"]) < start]
        index.write_text("".join(json.dumps(row) + "\n" for row in kept))
    return (
        context,
        state["weight"].cpu().numpy(),
        state["bias"].cpu().numpy(),
        start,
        state.get("last_diagnostic"),
    )


def generate_figure1_source(
    output_root: Path, preset: str, *, resume: bool = False,
) -> Dict[str, object]:
    """Generate the raw Figure-1 run and return a JSON-safe summary."""

    config = preset_config(preset)
    root = output_root.expanduser().resolve()
    manifest_path = root / "generation_manifest.json"
    digest = _config_digest(config)
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if existing.get("config_sha256") != digest:
            raise ValueError("existing Figure-1 output uses a different config")
        if existing.get("status") == "complete":
            return existing
        if not resume:
            raise ValueError(
                "incomplete Figure-1 output exists; pass --resume-figure1-generation"
            )
    elif root.exists() and any(root.iterdir()):
        raise ValueError(
            "Figure-1 generation output exists without a manifest: " + str(root)
        )

    snapshot_dir = root / "model_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "paper": "arXiv:2605.12763v2 Figure 1",
        "preset": preset,
        "config": asdict(config),
        "config_sha256": digest,
        "historical_source_sha256": SOURCE_SHA256,
        "paper_composite": "manual v8 unavailable; this regenerates the v7 numerical lineage",
        "status": "running",
        "completed_step": -1,
    }
    atomic_json(manifest_path, manifest)

    try:
        if resume:
            context, weight_np, bias_np, start, last_diagnostic = _resume_state(
                config, root
            )
        else:
            index = snapshot_dir / "snapshot_index.jsonl"
            index.write_text("")
            context, weight_np, bias_np, start, last_diagnostic = _prepare_fresh(
                config, root
            )

        weight = torch.tensor(weight_np, dtype=torch.float64, requires_grad=True)
        bias = torch.tensor(bias_np, dtype=torch.float64, requires_grad=True)
        initial = context["h0"].to(torch.float64)
        teacher_states = context["H_teacher"].to(torch.float64)
        optimizer = torch.optim.SGD((weight, bias), lr=config.learning_rate)
        snapshot_steps = set(config.snapshot_steps)

        for step in range(start, config.steps):
            optimizer.zero_grad()
            states = tanh_rollout(weight, initial, config.time, bias)
            readout_loss = (states[:, :, :2] - teacher_states[:, :, :2]).square().mean()
            latent_loss = (
                states[:, :, 2:].square().mean()
                if config.hidden > 2
                else torch.zeros((), dtype=torch.float64)
            )
            loss = readout_loss + 1e-3 * latent_loss
            loss.backward()
            optimizer.step()

            weight_np = weight.detach().cpu().numpy()
            bias_np = bias.detach().cpu().numpy()
            if (
                last_diagnostic is None
                or step % config.diagnostic_every == 0
                or step in snapshot_steps
                or step == config.steps - 1
            ):
                last_diagnostic = _diagnostics(
                    weight_np, states.detach().cpu().numpy(), config.time
                )

            if step in snapshot_steps:
                fixed_points = find_fixed_points(
                    weight_np,
                    bias_np,
                    seed=config.seed + step,
                    seeds=config.fixed_point_seeds,
                    steps=config.fixed_point_steps,
                )
                metrics = {
                    "loss": float(loss),
                    "loss_readout": float(readout_loss),
                    "loss_latent": float(latent_loss),
                    "rho": float(np.max(np.abs(np.linalg.eigvals(weight_np)))),
                    "op_norm": float(np.linalg.svd(weight_np, compute_uv=False)[0]),
                    "bias_norm": float(np.linalg.norm(bias_np)),
                    **last_diagnostic,
                }
                path = snapshot_dir / "snapshot_step_{:06d}.pt".format(step)
                row, counts = _snapshot_row(step, path, fixed_points, metrics)
                atomic_torch_save(
                    path,
                    {
                        "step": step,
                        "W": torch.tensor(weight_np),
                        "b": torch.tensor(bias_np),
                        "fps": _serialized_fixed_points(fixed_points),
                        "counts": counts,
                        "metrics": metrics,
                    },
                )
                with (snapshot_dir / "snapshot_index.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")

            if (
                step in snapshot_steps
                or (step + 1) % config.checkpoint_every == 0
                or step == config.steps - 1
            ):
                atomic_torch_save(
                    root / "training_state.pt",
                    {
                        "config_sha256": digest,
                        "next_step": step + 1,
                        "weight": torch.tensor(weight_np),
                        "bias": torch.tensor(bias_np),
                        "last_diagnostic": last_diagnostic,
                    },
                )
                manifest["completed_step"] = step
                atomic_json(manifest_path, manifest)

        rows = [
            json.loads(line)
            for line in (snapshot_dir / "snapshot_index.jsonl").read_text().splitlines()
            if line
        ]
        if [int(row["step"]) for row in rows] != list(config.snapshot_steps):
            raise RuntimeError("generated snapshot schedule is incomplete")
        manifest.update(
            {
                "status": "complete",
                "completed_step": config.steps - 1,
                "snapshot_count": len(rows),
                "source_root": str(root),
            }
        )
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        atomic_json(manifest_path, manifest)
        raise
