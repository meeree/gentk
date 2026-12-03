"""Figure 9: non-trivial fixed points in an autonomous tanh RNN.

The manuscript construction is self-contained, so it does not need the
historical ``ModelRNNv3`` class. This module implements Equation (17)
directly and keeps the materially different notebook lineage available as an
explicit comparison. It never imports or copies the legacy model tree.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .plotting import select_shard


@dataclass(frozen=True)
class FixedPointConfig:
    hidden_size: int
    gains: tuple[float, ...]
    steps: int
    dt: float
    fixed_point_amplitude: float
    seed: int
    lineage: str


def _coordinate_fixed_points(
    hidden_size: int,
    count: int,
    amplitude: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scaled coordinate directions suggested immediately after Eq. (18)."""

    if count > hidden_size:
        raise ValueError("fixed-point count cannot exceed hidden size")
    return amplitude * torch.eye(hidden_size, dtype=dtype)[:count]


def insert_fixed_points(
    base_weight: torch.Tensor, fixed_points: torch.Tensor
) -> torch.Tensor:
    """Apply Equation (17), preserving the base map off the site span."""

    if fixed_points.numel() == 0:
        return base_weight.clone()
    sites = torch.tanh(fixed_points)
    gram = sites @ sites.T
    tolerance = 100 * torch.finfo(sites.dtype).eps
    off_diagonal = gram - torch.diag_embed(torch.diagonal(gram))
    if float(off_diagonal.abs().max()) > tolerance:
        raise ValueError("Equation (17) requires mutually orthogonal transformed sites")
    inverse_norms = torch.diagonal(gram).reciprocal()
    projector = sites.T @ (inverse_norms[:, None] * sites)
    inserted = fixed_points.T @ (inverse_norms[:, None] * sites)
    identity = torch.eye(
        base_weight.shape[0], dtype=base_weight.dtype, device=base_weight.device,
    )
    return inserted + base_weight @ (identity - projector)


def _archive_insert(
    base_weight: torch.Tensor, fixed_points: torch.Tensor
) -> torch.Tensor:
    """Recovered notebook's sequential update for provenance comparisons."""

    weight = base_weight.clone()
    identity = torch.eye(weight.shape[0], dtype=weight.dtype, device=weight.device)
    for point in fixed_points:
        site = torch.tanh(point)
        norm_squared = site.square().sum()
        projector = torch.outer(site, site) / norm_squared
        weight = torch.outer(point, site) / norm_squared + weight @ (
            identity - projector
        )
    return weight


def _rollout(weight: torch.Tensor, initial: torch.Tensor, steps: int, dt: float):
    hidden = initial
    states = [hidden]
    for _ in range(steps):
        update = torch.tanh(hidden) @ weight.T
        hidden = (1.0 - dt) * hidden + dt * update
        states.append(hidden)
    return torch.stack(states)


def _config(preset: str, lineage: str) -> FixedPointConfig:
    if lineage not in ("manuscript", "archive"):
        raise ValueError("lineage must be 'manuscript' or 'archive'")
    if preset == "smoke":
        return FixedPointConfig(
            hidden_size=8,
            gains=(1.0, 1.5),
            steps=16,
            dt=1.0 if lineage == "manuscript" else 0.3,
            fixed_point_amplitude=1.0,
            seed=909,
            lineage=lineage,
        )
    if lineage == "manuscript":
        # H and gain range are in the v2 caption. Equation (17) permits any
        # nonzero coordinate scale; v2 does not report the one used for the
        # plotted asset, so the unit scale is declared in the manifest.
        return FixedPointConfig(
            hidden_size=256,
            gains=tuple(float(value) for value in np.linspace(1.0, 2.0, 100)),
            steps=1000,
            dt=1.0,
            fixed_point_amplitude=1.0,
            seed=3,
            lineage=lineage,
        )
    return FixedPointConfig(
        hidden_size=100,
        gains=tuple(float(value) for value in np.linspace(0.0, 2.0, 100)),
        steps=1000,
        dt=0.3,
        fixed_point_amplitude=1.0,
        seed=3,
        lineage=lineage,
    )


def _simulate(config: FixedPointConfig):
    generator = torch.Generator().manual_seed(config.seed)
    torch.manual_seed(config.seed)
    base_weight = torch.empty(config.hidden_size, config.hidden_size)
    torch.nn.init.xavier_normal_(base_weight)
    if config.lineage == "manuscript":
        fixed = _coordinate_fixed_points(
            config.hidden_size, 2, config.fixed_point_amplitude
        )
    else:
        fixed = torch.randn(2, config.hidden_size, generator=generator)

    # Matching initial conditions in all panels isolate the fixed-point change.
    initials = torch.randn(len(config.gains), config.hidden_size, generator=generator)
    trajectories = []
    residual_rows = []
    for count in (0, 1, 2):
        panel = []
        for gain_index, gain in enumerate(config.gains):
            scaled = gain * base_weight
            if config.lineage == "manuscript":
                weight = insert_fixed_points(scaled, fixed[:count])
            else:
                weight = _archive_insert(scaled, fixed[:count])
            panel.append(
                _rollout(weight, initials[gain_index], config.steps, config.dt)
            )
            if count:
                residual = torch.tanh(fixed[:count]) @ weight.T - fixed[:count]
                maximum = float(residual.norm(dim=1).max())
            else:
                maximum = 0.0
            residual_rows.append(
                {
                    "inserted_fixed_points": count,
                    "gain": gain,
                    "maximum_fixed_point_residual": maximum,
                }
            )
        trajectories.append(torch.stack(panel))
    return torch.stack(trajectories), residual_rows


def _shared_pca(trajectories: torch.Tensor):
    # Fit on a bounded temporal subsample, then project every plotted point.
    stride = max(1, trajectories.shape[2] // 100)
    sample = trajectories[:, :, ::stride].reshape(-1, trajectories.shape[-1])
    mean = sample.mean(dim=0)
    centered = sample - mean
    _, _, axes = torch.linalg.svd(centered, full_matrices=False)
    projected = (trajectories - mean) @ axes[:2].T
    return projected


def _write_projection(path: Path, projected: torch.Tensor, gains: Sequence[float]):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("inserted_fixed_points", "gain", "step", "pc1", "pc2"))
        for count in range(projected.shape[0]):
            for gain_index, gain in enumerate(gains):
                for step, point in enumerate(projected[count, gain_index]):
                    writer.writerow(
                        (count, gain, step, float(point[0]), float(point[1]))
                    )


def _plot(path: Path, projected: torch.Tensor, gains: Sequence[float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(11, 3.5), constrained_layout=True)
    for count in range(3):
        axis = figure.add_subplot(1, 3, count + 1, projection="3d")
        for gain_index, _ in enumerate(gains):
            points = projected[count, gain_index].detach().cpu().numpy()
            axis.plot(
                points[:, 0],
                points[:, 1],
                np.arange(points.shape[0]),
                alpha=0.25,
                linewidth=0.8,
            )
        axis.set(
            title="{} inserted NTFP{}".format(count, "" if count == 1 else "s"),
            xlabel="shared PC1",
            ylabel="shared PC2",
            zlabel="time",
        )
    figure.savefig(path)
    plt.close(figure)


def run(
    output_dir: Path,
    preset: str,
    figures: Sequence[int],
    lineage: str,
    shard: tuple[int, int] = (0, 1),
) -> dict[str, object]:
    if tuple(figures) != (9,):
        raise ValueError("fixed_points owns only Figure 9")
    if shard != (0, 1):
        raise ValueError(
            "Figure 9 needs one shared PCA basis and cannot use independent shards"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _config(preset, lineage)
    config = replace(config, gains=tuple(select_shard(config.gains, shard)))
    if not config.gains:
        raise ValueError("selected shard contains no Figure 9 gain values")
    trajectories, residual_rows = _simulate(config)
    projected = _shared_pca(trajectories)

    projection_path = output_dir / "figure_9_fixed_point_projection.csv"
    residual_path = output_dir / "figure_9_fixed_point_residuals.csv"
    figure_path = output_dir / "figure_9_fixed_points.pdf"
    _write_projection(projection_path, projected, config.gains)
    with residual_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=residual_rows[0].keys())
        writer.writeheader()
        writer.writerows(residual_rows)
    _plot(figure_path, projected, config.gains)

    result: dict[str, object] = {
        "scope": (
            "manuscript-equation source reconstruction"
            if lineage == "manuscript"
            else "recovered-notebook lineage reconstruction"
        ),
        "figure": 9,
        "config": asdict(config),
        "shard": {"index": shard[0], "count": shard[1]},
        "outputs": {
            "projection_csv": str(projection_path),
            "residual_csv": str(residual_path),
            "figure": str(figure_path),
        },
        "provenance_notes": [
            "v2 specifies H=256, gains 1--2, and scaled coordinate directions.",
            "v2 does not report coordinate amplitude or trajectory horizon; "
            "the unit amplitude and recovered 1000-step horizon are explicit here.",
            "The recovered notebook instead uses H=100, gains 0--2, dt=0.3, "
            "and random sequential insertions.",
            "The notebook's final model_dict path bypasses gain/insertion; this "
            "port executes the stated construction instead of preserving that bug.",
        ],
    }
    manifest = output_dir / "fixed_points_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def run_smoke(output_dir: Path, seed: int = 909) -> dict[str, object]:
    del seed
    return run(output_dir, "smoke", (9,), "manuscript")
