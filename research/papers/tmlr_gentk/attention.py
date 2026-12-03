"""Figures 7, 12, and 13: weight-site GeNTK in self-attention.

This is one cleaned implementation of the architecture used by the recovered
``transformer_validation`` scripts. The model is paper-specific; all
Jacobian, Gram, reduction, and effective-rank operations come from ``gentk``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from gentk import GlobalConstraint, IdentityOperator

from .metrics import (
    participation_rank,
    seeded_effective_ranks,
    temporal_spatial_reductions,
)
from .plotting import merge_rows_csv, select_shard, write_rows_csv


@dataclass(frozen=True)
class AttentionConfig:
    input_size: int = 8
    width: int = 64
    heads: int = 1
    mlp_hidden: int = 128
    mlp_layers: int = 3
    output_size: int = 1
    time: int = 50
    batch: int = 10
    probes: int = 100
    reduction_probes: int = 16
    seed: int = 0
    fourier_frequencies: int = 0


class DeterministicFourierFeatures(nn.Module):
    """One-dimensional powers-of-two embedding from the archived source."""

    def __init__(self, frequencies: int):
        super().__init__()
        values = 2.0 ** torch.arange(frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", values)

    @property
    def output_size(self) -> int:
        return 1 + 2 * self.frequencies.numel()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * inputs * self.frequencies
        return torch.cat((inputs, torch.sin(angles), torch.cos(angles)), dim=-1)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("attention width must be divisible by head count")
        self.heads = heads
        self.head_size = width // heads
        self.register_buffer(
            "score_scale", torch.tensor(self.head_size ** -0.5), persistent=False,
        )
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor):
        batch, time, width = hidden.shape
        shape = (batch, time, self.heads, self.head_size)
        query = self.query(hidden).reshape(shape).transpose(1, 2)
        key = self.key(hidden).reshape(shape).transpose(1, 2)
        value = self.value(hidden).reshape(shape).transpose(1, 2)
        weights = torch.softmax(
            (query @ key.transpose(-2, -1)) * self.score_scale, dim=-1
        )
        per_head = weights @ value
        merged = per_head.transpose(1, 2).reshape(batch, time, width)
        return self.output(merged), per_head


class DeepMLP(nn.Module):
    """Archived GELU-before-linear convention, including the final site."""

    def __init__(self, width: int, hidden: int, layers: int, output: int):
        super().__init__()
        if layers < 1:
            raise ValueError("mlp_layers must be positive")
        dimensions = [width] + [hidden] * max(0, layers - 1)
        self.hidden = nn.ModuleList(
            nn.Linear(dimensions[index], dimensions[index + 1], bias=False)
            for index in range(len(dimensions) - 1)
        )
        self.readout = nn.Linear(dimensions[-1], output, bias=False)

    def forward(self, values: torch.Tensor):
        sites = []
        for layer in self.hidden:
            values = torch.nn.functional.gelu(values)
            sites.append(values)
            values = layer(values)
        sites.append(values)
        return self.readout(values), sites


class WeightSiteAttention(nn.Module):
    """Single attention block and the exact archived weight-site collection."""

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.fourier = (
            DeterministicFourierFeatures(config.fourier_frequencies)
            if config.fourier_frequencies
            else None
        )
        input_size = (
            self.fourier.output_size if self.fourier is not None else config.input_size
        )
        self.input = nn.Linear(input_size, config.width)
        self.attention = MultiHeadSelfAttention(config.width, config.heads)
        self.mlp = DeepMLP(
            config.width, config.mlp_hidden, config.mlp_layers, config.output_size
        )

    def forward(self, inputs: torch.Tensor):
        embedded = self.fourier(inputs) if self.fourier is not None else inputs
        projected = self.input(embedded)
        attended, per_head = self.attention(projected)
        output, mlp_sites = self.mlp(attended)
        # Q, K, and V each multiply projected input. Each attention head then
        # contributes its value mixture, followed by every MLP weight site.
        sites = [projected, projected, projected]
        sites.extend(list(per_head.transpose(0, 1)))
        sites.extend(mlp_sites)
        return output, torch.cat(sites, dim=-1), embedded


def _weight_site_ntk(model: WeightSiteAttention, inputs: torch.Tensor):
    sites = model(inputs)[1].detach()
    parameters = dict(model.named_parameters())

    def residual(values):
        state, theta, data = values
        predicted = functional_call(model, theta, (data,))[1]
        return state - predicted

    constraint = GlobalConstraint(
        residual,
        (sites, parameters, inputs),
        jacobians={"state": IdentityOperator(sites.shape, dtype=sites.dtype)},
    )
    return sites, constraint.ntk(max_iter=1, early_stop=False)


def _operator_bundle(config: AttentionConfig, lineage: str):
    """Build one initialization and its shared full/temporal/spatial operators."""

    torch.manual_seed(config.seed)
    model = WeightSiteAttention(config)
    inputs = torch.randn(config.batch, config.time, config.input_size)
    sites, ntk = _weight_site_ntk(model, inputs)
    temporal, spatial = temporal_spatial_reductions(
        ntk, lineage, config.reduction_probes, config.seed
    )
    embedded = model(inputs)[2].detach()
    return sites, ntk, temporal, spatial, embedded


def measure(config: AttentionConfig, lineage: str = "manuscript") -> dict[str, float]:
    """Measure the three paper reductions for one initialization."""

    sites, ntk, temporal, spatial, embedded = _operator_bundle(config, lineage)
    temporal_rank, spatial_rank, full_rank = seeded_effective_ranks(
        ntk, temporal, spatial, config.probes, config.seed
    )
    return {
        "temporal_effective_rank": temporal_rank,
        "spatial_effective_rank": spatial_rank,
        "full_effective_rank": full_rank,
        "embedded_input_effective_rank": participation_rank(embedded),
        "weight_site_size": int(sites.shape[-1]),
    }


def _canonicalize_mode_sign(values: np.ndarray) -> np.ndarray:
    """Choose a deterministic representative of an eigenvector's free sign."""

    flat = values.reshape(-1)
    pivot = int(np.argmax(np.abs(flat)))
    return -values if flat[pivot] < 0 else values


def temporal_mode_rows(
    config: AttentionConfig,
    lineage: str = "manuscript",
    *,
    ncomps: int = 10,
    nmodes: int = 4,
) -> list[dict[str, object]]:
    """Return Figure 7C's weighted leading temporal eigenmodes.

    The archived source called these values ``svals`` even though it invoked
    ``svd(..., grammian=False)`` on a positive-semidefinite temporal NTK. They
    are therefore eigenvalues, and the published weighting is their square
    normalized over the requested leading components. Eigenvector sign is
    mathematically arbitrary; the clean runner fixes it by making the largest
    absolute entry positive so reruns have a stable orientation.
    """

    if ncomps < nmodes or nmodes < 1:
        raise ValueError("mode extraction requires ncomps >= nmodes >= 1")
    _, _, temporal, _, _ = _operator_bundle(config, lineage)
    dimension = temporal.shape_in.numel()
    components = min(int(ncomps), dimension - 1)
    if components < nmodes:
        raise ValueError(
            "temporal operator dimension {} cannot provide {} modes".format(
                dimension, nmodes
            )
        )
    eigenvalues, eigenvectors = temporal.svd(
        components, grammian=False, compute_vecs=True,
    )
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    masses = eigenvalues ** 2
    total = float(masses.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("temporal mode spectrum has no positive finite mass")
    weights = masses / total

    rows: list[dict[str, object]] = []
    for mode_index in range(nmodes):
        mode = _canonicalize_mode_sign(
            np.asarray(eigenvectors[mode_index, ..., 0], dtype=float)
        )
        if mode.shape != (config.batch, config.time):
            raise ValueError(
                "unexpected temporal eigenvector shape: {}".format(mode.shape)
            )
        weighted = float(weights[mode_index]) * mode
        for batch_index in range(config.batch):
            for time_index in range(config.time):
                rows.append(
                    {
                        "input_size": config.input_size,
                        "batch": config.batch,
                        "time": config.time,
                        "seed": config.seed,
                        "mode_index": mode_index,
                        "batch_index": batch_index,
                        "time_index": time_index,
                        "eigenvalue": float(eigenvalues[mode_index]),
                        "spectral_weight": float(weights[mode_index]),
                        "weighted_mode": float(weighted[batch_index, time_index]),
                    }
                )
    return rows


def _mode_configs(preset: str) -> tuple[AttentionConfig, ...]:
    """Exact Figure 7C inputs, with a bounded dimensional smoke analogue."""

    if preset == "smoke":
        base = AttentionConfig(
            width=4, mlp_hidden=6, time=6, batch=2, probes=3, reduction_probes=3,
        )
        return tuple(
            replace(base, input_size=value, seed=7_200 + value) for value in (1, 5, 100)
        )
    if preset == "paper":
        base = AttentionConfig(
            width=64,
            heads=1,
            mlp_hidden=128,
            mlp_layers=3,
            output_size=1,
            time=50,
            batch=10,
            probes=100,
            reduction_probes=16,
        )
        return tuple(
            replace(base, input_size=value, seed=7_200_000 + value)
            for value in (1, 5, 100)
        )
    raise ValueError("preset must be 'smoke' or 'paper'")


def _figure7_mode_rows(preset: str, lineage: str) -> list[dict[str, object]]:
    return [
        row
        for config in _mode_configs(preset)
        for row in temporal_mode_rows(config, lineage)
    ]


def _configs(figure: int, preset: str) -> Iterable[AttentionConfig]:
    if preset == "smoke":
        base = AttentionConfig(
            width=4, mlp_hidden=6, time=3, batch=1, probes=3, reduction_probes=3,
        )
        if figure == 7:
            for input_size in (1, 3):
                yield replace(base, input_size=input_size, seed=700 + input_size)
            yield replace(base, input_size=1, fourier_frequencies=2, seed=709)
        elif figure == 12:
            for width in (4, 6):
                for input_size in (1, 3):
                    yield replace(
                        base,
                        width=width,
                        input_size=input_size,
                        seed=1200 + width + input_size,
                    )
        elif figure == 13:
            for batch in (1, 2):
                for heads in (1, 2):
                    yield replace(
                        base,
                        width=4,
                        batch=batch,
                        heads=heads,
                        input_size=3,
                        seed=1300 + 10 * batch + heads,
                    )
        return

    base = AttentionConfig(width=64, mlp_hidden=128, time=50, probes=100)
    if figure == 7:
        input_sizes = np.unique(np.linspace(1, 1000, 50).astype(int))
        for batch in (5, 10, 15):
            for input_size in input_sizes:
                yield replace(
                    base,
                    batch=batch,
                    input_size=int(input_size),
                    seed=700_000 + 1000 * batch + int(input_size),
                )
        for batch in (5, 10, 15):
            for frequencies in np.unique(np.linspace(1, 120, 100).astype(int)):
                yield replace(
                    base,
                    batch=batch,
                    input_size=1,
                    fourier_frequencies=int(frequencies),
                    seed=710_000 + 1000 * batch + int(frequencies),
                )
    elif figure == 12:
        input_sizes = np.unique(np.linspace(1, 256, 24).astype(int))
        for width in (8, 12, 16, 24, 32, 48, 64, 96, 128):
            for input_size in input_sizes:
                yield replace(
                    base,
                    batch=10,
                    width=width,
                    heads=1,
                    input_size=int(input_size),
                    seed=1_200_000 + 1000 * width + int(input_size),
                )
    elif figure == 13:
        input_sizes = np.unique(np.linspace(1, 512, 28).astype(int))
        for batch in (5, 10, 15):
            for heads in (1, 2, 4, 8):
                for input_size in input_sizes:
                    yield replace(
                        base,
                        batch=batch,
                        heads=heads,
                        input_size=int(input_size),
                        seed=1_300_000
                        + 10_000 * batch
                        + 1000 * heads
                        + int(input_size),
                    )


def _plot_figure7(
    output_dir: Path,
    rows: Sequence[dict[str, object]],
    mode_rows: Sequence[dict[str, object]],
) -> dict[str, str]:
    """Render the three distinct numerical panels from the archived source."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: dict[str, str] = {}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    standard = [row for row in rows if int(row["fourier_frequencies"]) == 0]
    if not standard:
        raise ValueError("Figure 7 panel B has no input-dimension rows")
    figure, axis = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    for color, batch in zip(colors, sorted({int(row["batch"]) for row in standard})):
        selected = sorted(
            (row for row in standard if int(row["batch"]) == batch),
            key=lambda row: int(row["input_size"]),
        )
        inputs = [int(row["input_size"]) for row in selected]
        axis.plot(
            inputs,
            [float(row["temporal_effective_rank"]) for row in selected],
            color=color,
            label=r"$n_x={}$ GeNTK".format(batch),
        )
        axis.plot(
            inputs,
            [float(row["embedded_input_effective_rank"]) for row in selected],
            color=color,
            linestyle="--",
            label=r"$n_x={}$ input".format(batch),
        )
    axis.set(
        xlabel="Input dimension",
        ylabel="Temporal effective rank",
        title="B  Input bottleneck",
    )
    axis.legend(frameon=False, fontsize=7, ncol=2)
    path = output_dir / "figure_7_panel_b_input_bottleneck.pdf"
    figure.savefig(path)
    plt.close(figure)
    paths["B"] = str(path)

    input_sizes = sorted({int(row["input_size"]) for row in mode_rows})
    if input_sizes != [1, 5, 100]:
        raise ValueError("Figure 7 panel C requires input dimensions 1, 5, and 100")
    figure, axes = plt.subplots(
        len(input_sizes), 1, figsize=(5.2, 6.6), constrained_layout=True
    )
    for axis, input_size in zip(axes, input_sizes):
        selected_input = [
            row for row in mode_rows if int(row["input_size"]) == input_size
        ]
        modes = sorted({int(row["mode_index"]) for row in selected_input})
        if modes != [0, 1, 2, 3]:
            raise ValueError("Figure 7 panel C requires four leading modes")
        for color, mode_index in zip(colors, modes):
            selected_mode = [
                row for row in selected_input if int(row["mode_index"]) == mode_index
            ]
            for batch_index in sorted(
                {int(row["batch_index"]) for row in selected_mode}
            ):
                trajectory = sorted(
                    (
                        row
                        for row in selected_mode
                        if int(row["batch_index"]) == batch_index
                    ),
                    key=lambda row: int(row["time_index"]),
                )
                axis.plot(
                    [int(row["time_index"]) for row in trajectory],
                    [float(row["weighted_mode"]) for row in trajectory],
                    color=color,
                    alpha=0.75,
                    linewidth=1.0,
                    label=("Mode {}".format(mode_index) if batch_index == 0 else None),
                )
        axis.set_title(r"$n_{{in}}={}$".format(input_size))
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[1].set_ylabel("Weighted temporal mode")
    axes[-1].set_xlabel("Time")
    path = output_dir / "figure_7_panel_c_temporal_modes.pdf"
    figure.savefig(path)
    plt.close(figure)
    paths["C"] = str(path)

    fourier = [row for row in rows if int(row["fourier_frequencies"]) > 0]
    if not fourier:
        raise ValueError("Figure 7 panel D has no Fourier-feature rows")
    figure, axis = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    for color, batch in zip(
        colors[3:] + colors[:3], sorted({int(row["batch"]) for row in fourier})
    ):
        selected = sorted(
            (row for row in fourier if int(row["batch"]) == batch),
            key=lambda row: int(row["fourier_frequencies"]),
        )
        frequencies = [int(row["fourier_frequencies"]) for row in selected]
        axis.plot(
            frequencies,
            [float(row["temporal_effective_rank"]) for row in selected],
            color=color,
            label=r"$n_x={}$ GeNTK".format(batch),
        )
        axis.plot(
            frequencies,
            [float(row["embedded_input_effective_rank"]) for row in selected],
            color=color,
            linestyle="--",
            label=r"$n_x={}$ input".format(batch),
        )
    axis.set(
        xlabel="Fourier feature count",
        ylabel="Temporal effective rank",
        title="D  Fourier-feature control",
    )
    axis.legend(frameon=False, fontsize=7, ncol=2)
    path = output_dir / "figure_7_panel_d_fourier_control.pdf"
    figure.savefig(path)
    plt.close(figure)
    paths["D"] = str(path)
    return paths


def _plot(
    output_dir: Path,
    figure: int,
    rows: Sequence[dict[str, object]],
    mode_rows: Sequence[dict[str, object]] = (),
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if figure == 7:
        return _plot_figure7(output_dir, rows, mode_rows)

    path = output_dir / ("figure_{}_attention.pdf".format(figure))
    if figure == 12:
        widths = sorted({int(row["width"]) for row in rows})
        inputs = sorted({int(row["input_size"]) for row in rows})
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for axis, key, title in zip(
            axes,
            (
                "temporal_effective_rank",
                "spatial_effective_rank",
                "full_effective_rank",
            ),
            ("Temporal", "Spatial", "Overall"),
        ):
            matrix = np.array(
                [
                    [
                        next(
                            float(row[key])
                            for row in rows
                            if int(row["width"]) == width
                            and int(row["input_size"]) == value
                        )
                        for value in inputs
                    ]
                    for width in widths
                ]
            )
            image = axis.imshow(
                matrix,
                aspect="auto",
                origin="lower",
                extent=(inputs[0], inputs[-1], widths[0], widths[-1]),
            )
            axis.set(
                title=title, xlabel="input dimension", ylabel="attention width",
            )
            fig.colorbar(image, ax=axis)
    else:
        fig, axis = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
        groups = sorted(
            {
                (
                    int(row["batch"]),
                    int(row["heads"]),
                    int(row["fourier_frequencies"]) > 0,
                )
                for row in rows
            }
        )
        for batch, heads, fourier in groups:
            subset = [
                row
                for row in rows
                if int(row["batch"]) == batch
                and int(row["heads"]) == heads
                and (int(row["fourier_frequencies"]) > 0) == fourier
            ]
            subset.sort(
                key=lambda row: int(row["fourier_frequencies"] or row["input_size"])
            )
            x = [int(row["fourier_frequencies"] or row["input_size"]) for row in subset]
            y = [float(row["temporal_effective_rank"]) for row in subset]
            label = "B={}, H={}{}".format(batch, heads, ", Fourier" if fourier else "")
            axis.plot(x, y, marker="o", label=label)
        for batch in sorted({int(row["batch"]) for row in rows}):
            subset = [row for row in rows if int(row["batch"]) == batch]
            inputs = sorted({int(row["input_size"]) for row in subset})
            input_ranks = [
                float(
                    np.mean(
                        [
                            float(row["embedded_input_effective_rank"])
                            for row in subset
                            if int(row["input_size"]) == input_size
                        ]
                    )
                )
                for input_size in inputs
            ]
            axis.plot(
                inputs, input_ranks, linestyle="--", label="B={} input".format(batch),
            )
        axis.set(
            xlabel="input dimension / Fourier frequencies",
            ylabel="temporal effective rank",
            title="Figure {} attention sweep".format(figure),
        )
        axis.legend(frameon=False, fontsize=8)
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
        "scope": (
            "paper configurations" if preset == "paper" else "bounded structural smoke"
        ),
        "lineage": lineage,
        "shard": {"index": shard[0], "count": shard[1]},
        "seed_schedule": "independent deterministic seed recorded per configuration",
        "seed_discrepancy": (
            "The archive seeded once with torch.manual_seed(0) and consumed RNG "
            "in execution order; independent row seeds make shards reproducible "
            "but do not recreate those exact cached random draws."
        ),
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
        for config in select_shard(_configs(figure, preset), shard):
            rows.append({**asdict(config), **measure(config, lineage)})
        if not rows:
            raise ValueError(
                "selected shard has no Figure {} configurations".format(figure)
            )
        csv_path = output_dir / ("figure_{}_attention.csv".format(figure))
        write_rows_csv(csv_path, rows)
        mode_rows = (
            _figure7_mode_rows(preset, lineage) if figure == 7 and shard[1] == 1 else []
        )
        mode_csv = None
        if mode_rows:
            mode_path = output_dir / "figure_7_temporal_modes.csv"
            write_rows_csv(mode_path, mode_rows)
            mode_csv = str(mode_path)
        figure_path = (
            None if shard[1] > 1 else _plot(output_dir, figure, rows, mode_rows)
        )
        figure_results[str(figure)] = {
            "rows": len(rows),
            "csv": str(csv_path),
            "figure": figure_path,
            "mode_rows": len(mode_rows),
            "mode_csv": mode_csv,
            "plot_note": (
                "merge all shard CSVs, then compute the three deterministic "
                "mode configurations before rendering complete panels"
                if shard[1] > 1
                else None
            ),
        }
    manifest = output_dir / "attention_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def finalize(
    output_dir: Path,
    preset: str,
    figures: Sequence[int],
    lineage: str,
    shard_csvs: Mapping[int, Sequence[Path]],
) -> dict[str, object]:
    """Validate a complete shard set and render the full attention grids."""

    prepared = {}
    for figure in figures:
        paths = tuple(shard_csvs[figure])
        expected_configurations = [
            asdict(config) for config in _configs(figure, preset)
        ]
        rows = merge_rows_csv(paths, expected_configurations=expected_configurations)
        mode_rows = _figure7_mode_rows(preset, lineage) if figure == 7 else []
        prepared[figure] = (paths, rows, mode_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "scope": "validated aggregate of complete paper shards",
        "lineage": lineage,
        "figures": {},
    }
    figure_results = result["figures"]
    assert isinstance(figure_results, dict)
    for figure in figures:
        paths, rows, mode_rows = prepared[figure]
        csv_path = output_dir / "figure_{}_attention.csv".format(figure)
        write_rows_csv(csv_path, rows)
        mode_csv = None
        if mode_rows:
            mode_path = output_dir / "figure_7_temporal_modes.csv"
            write_rows_csv(mode_path, mode_rows)
            mode_csv = str(mode_path)
        figure_path = _plot(output_dir, figure, rows, mode_rows)
        figure_results[str(figure)] = {
            "rows": len(rows),
            "source_shards": [str(path) for path in paths],
            "csv": str(csv_path),
            "figure": figure_path,
            "mode_rows": len(mode_rows),
            "mode_csv": mode_csv,
        }
    manifest = output_dir / "attention_manifest.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["manifest"] = str(manifest)
    return result


def run_smoke(output_dir: Path, seed: int = 713) -> dict[str, object]:
    """Compatibility hook for the first manifest implementation."""

    del seed
    return run(output_dir, "smoke", (7, 12, 13), "manuscript")
