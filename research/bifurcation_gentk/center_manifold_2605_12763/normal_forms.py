"""Normal-form sensitivity landscapes used by Figure 2.

The published raster and Table 1 do not use identical normal forms.  This
module makes that distinction executable instead of silently choosing one:

``paper-faithful`` reproduces the equations used by the original figure
generator; ``corrected`` follows the signs and rotation placement in Table 1.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DIVERGENCE_THRESHOLD = 1.0e8
DISPLAY_CUTOFF = 1.0e7


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    mu_limits: Tuple[float, float]
    initial_limits: Tuple[float, float]
    initial_label: str


MODEL_SPECS = (
    ModelSpec("pitchfork", "Pitchfork", (-2.0, 2.0), (-2.0, 2.0), r"initial state $\alpha_0$"),
    ModelSpec("transcritical", "Transcritical", (-3.0, 3.0), (-3.0, 3.0), r"initial state $\alpha_0$"),
    ModelSpec("saddle_node", "Saddle-node", (-2.0, 2.0), (-2.0, 3.0), r"initial state $\alpha_0$"),
    ModelSpec("flip", "Flip", (-4.0, 1.0), (-2.0, 2.0), r"initial state $\alpha_0$"),
    ModelSpec("neimark_sacker", "Neimark–Sacker", (-2.0, 1.0), (0.0, 1.5), r"initial radius $r_0$"),
)


def preset_parameters(preset: str) -> Dict[str, int]:
    if preset == "smoke":
        return {"resolution": 81, "steps": 25, "chunk_rows": 27}
    if preset == "paper":
        return {"resolution": 1536, "steps": 25, "chunk_rows": 64}
    raise ValueError("unknown preset: {!r}".format(preset))


def _scalar_step(
    model: str,
    mu: np.ndarray,
    alpha: np.ndarray,
    sensitivity: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if model == "pitchfork":
        next_sensitivity = alpha + (1.0 + mu - 3.0 * alpha ** 2) * sensitivity
        next_alpha = (1.0 + mu) * alpha - alpha ** 3
    elif model == "transcritical":
        next_sensitivity = alpha + (1.0 + mu - 2.0 * alpha) * sensitivity
        next_alpha = (1.0 + mu) * alpha - alpha ** 2
    elif model == "saddle_node":
        parameter_sign = -1.0 if mode == "paper-faithful" else 1.0
        next_sensitivity = parameter_sign + (1.0 - 2.0 * alpha) * sensitivity
        next_alpha = alpha + parameter_sign * mu - alpha ** 2
    elif model == "flip":
        cubic_sign = -1.0 if mode == "paper-faithful" else 1.0
        next_sensitivity = -alpha + (
            -1.0 - mu + 3.0 * cubic_sign * alpha ** 2
        ) * sensitivity
        next_alpha = -(1.0 + mu) * alpha + cubic_sign * alpha ** 3
    else:
        raise ValueError("unknown scalar model: {!r}".format(model))
    return next_alpha, next_sensitivity


def scalar_landscape(
    model: str,
    mu_grid: np.ndarray,
    initial_grid: np.ndarray,
    steps: int,
    chunk_rows: int,
    mode: str,
) -> np.ndarray:
    """Return ``||d_mu alpha||`` over a parameter/initial-state grid."""
    mu = np.asarray(mu_grid, dtype=np.float64)[None, :]
    output = np.full((len(initial_grid), len(mu_grid)), np.nan, dtype=np.float64)
    for start in range(0, len(initial_grid), chunk_rows):
        stop = min(start + chunk_rows, len(initial_grid))
        alpha = np.broadcast_to(
            np.asarray(initial_grid[start:stop], dtype=np.float64)[:, None],
            (stop - start, len(mu_grid)),
        ).copy()
        sensitivity = np.zeros_like(alpha)
        norm_sq = np.zeros_like(alpha)
        valid = np.ones_like(alpha, dtype=bool)
        for _ in range(steps):
            safe_alpha = np.where(valid, alpha, 0.0)
            safe_sensitivity = np.where(valid, sensitivity, 0.0)
            with np.errstate(over="ignore", invalid="ignore"):
                next_alpha, next_sensitivity = _scalar_step(
                    model, mu, safe_alpha, safe_sensitivity, mode
                )
            next_valid = (
                valid
                & np.isfinite(next_alpha)
                & np.isfinite(next_sensitivity)
                & (np.abs(next_alpha) <= DIVERGENCE_THRESHOLD)
                & (np.abs(next_sensitivity) <= DIVERGENCE_THRESHOLD)
            )
            norm_sq += np.where(next_valid, next_sensitivity ** 2, 0.0)
            alpha = np.where(next_valid, next_alpha, np.nan)
            sensitivity = np.where(next_valid, next_sensitivity, np.nan)
            valid = next_valid
        output[start:stop] = np.where(valid, np.sqrt(norm_sq), np.nan)
    return output


def neimark_sacker_landscape(
    mu_grid: np.ndarray,
    radius_grid: np.ndarray,
    steps: int,
    chunk_rows: int,
    mode: str,
) -> np.ndarray:
    """Return the two-real-dimensional Neimark--Sacker sensitivity norm."""
    mu = np.asarray(mu_grid, dtype=np.float64)[None, :]
    output = np.full((len(radius_grid), len(mu_grid)), np.nan, dtype=np.float64)
    cosine, sine = np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)
    for start in range(0, len(radius_grid), chunk_rows):
        stop = min(start + chunk_rows, len(radius_grid))
        x = np.broadcast_to(
            np.asarray(radius_grid[start:stop], dtype=np.float64)[:, None],
            (stop - start, len(mu_grid)),
        ).copy()
        y = np.zeros_like(x)
        sx, sy = np.zeros_like(x), np.zeros_like(x)
        norm_sq = np.zeros_like(x)
        valid = np.ones_like(x, dtype=bool)
        for _ in range(steps):
            safe_x, safe_y = np.where(valid, x, 0.0), np.where(valid, y, 0.0)
            safe_sx, safe_sy = np.where(valid, sx, 0.0), np.where(valid, sy, 0.0)
            radius_sq = safe_x ** 2 + safe_y ** 2
            rotation_x = cosine * safe_x - sine * safe_y
            rotation_y = sine * safe_x + cosine * safe_y
            gain = 1.0 + mu
            with np.errstate(over="ignore", invalid="ignore"):
                if mode == "paper-faithful":
                    # Figure source: (1+mu) R h - ||h||^2 h.
                    j11 = gain * cosine - radius_sq - 2.0 * safe_x ** 2
                    j12 = -gain * sine - 2.0 * safe_x * safe_y
                    j21 = gain * sine - 2.0 * safe_x * safe_y
                    j22 = gain * cosine - radius_sq - 2.0 * safe_y ** 2
                    next_sx = rotation_x + j11 * safe_sx + j12 * safe_sy
                    next_sy = rotation_y + j21 * safe_sx + j22 * safe_sy
                    next_x = gain * rotation_x - radius_sq * safe_x
                    next_y = gain * rotation_y - radius_sq * safe_y
                else:
                    # Table 1: R[(1+mu)h - ||h||^2 h].
                    dot = safe_x * safe_sx + safe_y * safe_sy
                    scale = gain - radius_sq
                    inner_sx = scale * safe_sx - 2.0 * dot * safe_x
                    inner_sy = scale * safe_sy - 2.0 * dot * safe_y
                    next_sx = rotation_x + cosine * inner_sx - sine * inner_sy
                    next_sy = rotation_y + sine * inner_sx + cosine * inner_sy
                    next_x = scale * rotation_x
                    next_y = scale * rotation_y
            next_valid = (
                valid
                & np.isfinite(next_x)
                & np.isfinite(next_y)
                & np.isfinite(next_sx)
                & np.isfinite(next_sy)
                & (np.abs(next_x) <= DIVERGENCE_THRESHOLD)
                & (np.abs(next_y) <= DIVERGENCE_THRESHOLD)
                & (np.abs(next_sx) <= DIVERGENCE_THRESHOLD)
                & (np.abs(next_sy) <= DIVERGENCE_THRESHOLD)
            )
            norm_sq += np.where(next_valid, next_sx ** 2 + next_sy ** 2, 0.0)
            x, y = np.where(next_valid, next_x, np.nan), np.where(next_valid, next_y, np.nan)
            sx, sy = np.where(next_valid, next_sx, np.nan), np.where(next_valid, next_sy, np.nan)
            valid = next_valid
        output[start:stop] = np.where(valid, np.sqrt(norm_sq), np.nan)
    return output


def _reference_branches(ax, model: str, mode: str) -> None:
    color = "white"
    if model == "pitchfork":
        mu = np.linspace(0.0, 2.0, 500)
        branch = np.sqrt(mu)
        ax.axhline(0.0, color=color, linewidth=0.9)
        ax.plot(mu, branch, "--", color=color, linewidth=0.9)
        ax.plot(mu, -branch, "--", color=color, linewidth=0.9)
    elif model == "transcritical":
        mu = np.linspace(-3.0, 3.0, 500)
        ax.axhline(0.0, color=color, linewidth=0.9)
        ax.plot(mu, mu, "--", color=color, linewidth=0.9)
    elif model == "saddle_node":
        sign = -1.0 if mode == "paper-faithful" else 1.0
        mu = np.linspace(-2.0, 0.0, 500) if sign < 0 else np.linspace(0.0, 2.0, 500)
        branch = np.sqrt(np.abs(mu))
        ax.plot(mu, branch, color=color, linewidth=0.9)
        ax.plot(mu, -branch, "--", color=color, linewidth=0.9)
    elif model == "flip":
        mu = np.linspace(-4.0, 0.0, 500) if mode == "paper-faithful" else np.linspace(0.0, 1.0, 500)
        branch = np.sqrt(np.abs(mu))
        ax.axhline(0.0, color=color, linewidth=0.9)
        ax.plot(mu, branch, "--", color=color, linewidth=0.9)
        ax.plot(mu, -branch, "--", color=color, linewidth=0.9)


def reproduce_figure2(output_dir: Path, preset: str, mode: str) -> List[Path]:
    """Compute and plot the six-panel Figure 2 replacement."""
    if mode not in ("paper-faithful", "corrected"):
        raise ValueError("mode must be 'paper-faithful' or 'corrected'")
    parameters = preset_parameters(preset)
    results = []
    for spec in MODEL_SPECS:
        mu_grid = np.linspace(spec.mu_limits[0], spec.mu_limits[1], parameters["resolution"])
        initial_grid = np.linspace(
            spec.initial_limits[0], spec.initial_limits[1], parameters["resolution"]
        )
        if spec.key == "neimark_sacker":
            landscape = neimark_sacker_landscape(
                mu_grid, initial_grid, parameters["steps"], parameters["chunk_rows"], mode
            )
        else:
            landscape = scalar_landscape(
                spec.key,
                mu_grid,
                initial_grid,
                parameters["steps"],
                parameters["chunk_rows"],
                mode,
            )
        results.append((spec, mu_grid, initial_grid, landscape))

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    output_dir.mkdir(parents=True, exist_ok=True)
    positive = np.concatenate(
        [z[np.isfinite(z) & (z > 0.0) & (z <= DISPLAY_CUTOFF)] for _, _, _, z in results]
    )
    vmin = max(float(np.percentile(positive, 1.0)), 1.0e-8)
    vmax = min(float(np.percentile(positive, 99.5)), DISPLAY_CUTOFF)
    vmax = max(vmax, 10.0 * vmin)
    # ``Colormap.copy`` is unavailable in the older Matplotlib shipped with
    # the default Python environment.
    cmap = copy.copy(plt.get_cmap("viridis"))
    cmap.set_bad("0.72")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.7), constrained_layout=True)
    flat_axes = list(axes.flat)
    image = None
    for label, ax, (spec, mu_grid, initial_grid, landscape) in zip(
        "ABCDE", flat_axes[:5], results
    ):
        masked = np.ma.masked_where(
            (~np.isfinite(landscape)) | (landscape <= 0.0) | (landscape > DISPLAY_CUTOFF),
            landscape,
        )
        image = ax.imshow(
            masked,
            origin="lower",
            extent=(mu_grid[0], mu_grid[-1], initial_grid[0], initial_grid[-1]),
            aspect="auto",
            cmap=cmap,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            interpolation="nearest",
        )
        ax.axvline(0.0, color="#3ddc84", linestyle="--", linewidth=1.1)
        _reference_branches(ax, spec.key, mode)
        ax.set(title=spec.title, xlabel=r"bifurcation parameter $\mu$", ylabel=spec.initial_label)
        ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=12)

    slice_ax = flat_axes[5]
    for spec, mu_grid, _, _ in results:
        # Evaluate the stated slice exactly. On a small even/odd smoke grid,
        # selecting the nearest row can otherwise land on alpha_0=0, whose
        # sensitivity is identically zero for several symmetric forms.
        if spec.key == "neimark_sacker":
            values = neimark_sacker_landscape(
                mu_grid, np.asarray([0.001]), parameters["steps"], 1, mode
            )[0]
        else:
            values = scalar_landscape(
                spec.key, mu_grid, np.asarray([0.001]), parameters["steps"], 1, mode
            )[0]
        valid = np.isfinite(values) & (values > 0.0) & (values <= DISPLAY_CUTOFF)
        slice_ax.semilogy(mu_grid[valid], values[valid], linewidth=1.5, label=spec.title)
    slice_ax.axvline(0.0, color="#3ddc84", linestyle="--", linewidth=1.1)
    slice_ax.set(
        title=r"Slices near $\alpha_0=0.001$",
        xlabel=r"bifurcation parameter $\mu$",
        ylabel=r"$\|d_\mu\alpha\|_2$",
    )
    slice_ax.grid(alpha=0.18)
    slice_ax.legend(fontsize=7, frameon=False)
    slice_ax.text(-0.13, 1.06, "F", transform=slice_ax.transAxes, fontweight="bold", fontsize=12)
    if image is not None:
        colorbar = fig.colorbar(image, ax=flat_axes[:5], shrink=0.88, pad=0.02)
        colorbar.set_label(r"$\|d_\mu\alpha\|_2$")
    fig.suptitle("Normal-form sensitivity ({})".format(mode), fontsize=14)
    stem = "figure2_normal_forms_{}".format(mode.replace("-", "_"))
    png_path, pdf_path = output_dir / (stem + ".png"), output_dir / (stem + ".pdf")
    fig.savefig(str(png_path), dpi=220, bbox_inches="tight")
    fig.savefig(str(pdf_path), bbox_inches="tight")
    plt.close(fig)

    summary_path = output_dir / (stem + "_summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "figure": 2,
                "mode": mode,
                "preset": preset,
                "parameters": parameters,
                "display_cutoff": DISPLAY_CUTOFF,
                "scientific_note": (
                    "paper-faithful follows the published figure generator; corrected follows "
                    "Table 1 signs and rotates the complete Neimark-Sacker normal form"
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return [png_path, pdf_path, summary_path]
