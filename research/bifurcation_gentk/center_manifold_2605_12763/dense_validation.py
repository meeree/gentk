"""Canonical dense-RNN construction shared by paper Figures 3 and 7.

This is a clean consolidation of the two final external scripts.  Model
construction, event location, tangent propagation, CMRL projection, metrics,
and plotting all call the same definitions here; no legacy GeNTK operator or
``kpflow`` adapter is vendored.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import brentq, root


CASES = ("pitchfork", "transcritical", "saddle-node", "flip", "neimark-sacker")
TITLES = {
    "pitchfork": "Pitchfork",
    "transcritical": "Transcritical",
    "saddle-node": "Saddle-node",
    "flip": "Flip",
    "neimark-sacker": "Neimark–Sacker",
}
COLORS = {
    "pitchfork": "C0",
    "transcritical": "C1",
    "saddle-node": "#2a9d8f",
    "flip": "C3",
    "neimark-sacker": "C4",
}
PAPER_DISTANCES = tuple(
    float(value)
    for value in np.r_[np.geomspace(1.0e-1, 2.0e-2, 5), np.geomspace(1.0e-2, 2.0e-4, 9)]
)


@dataclass(frozen=True)
class DenseConfig:
    preset: str
    hidden: int
    seeds: int
    distances: Tuple[float, ...]
    tangent_steps: int
    keep: int
    batch: int
    relax_steps: int
    coupling: float = 0.05


def preset_config(preset: str) -> DenseConfig:
    if preset == "smoke":
        return DenseConfig(
            preset="smoke",
            hidden=8,
            seeds=1,
            distances=(5.0e-2, 1.0e-2, 2.0e-3),
            tangent_steps=64,
            keep=4,
            batch=1,
            relax_steps=300,
        )
    if preset == "paper":
        return DenseConfig(
            preset="paper",
            hidden=32,
            seeds=5,
            distances=PAPER_DISTANCES,
            tangent_steps=1024,
            keep=6,
            batch=2,
            relax_steps=5000,
        )
    raise ValueError("unknown preset: {!r}".format(preset))


def orthogonal(rng: np.random.Generator, dimension: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    q *= np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]
    return q


def complex_bulk(rng: np.random.Generator, dimension: int) -> np.ndarray:
    """Stable real matrix with randomized conjugate-pair eigenvalues."""
    blocks = []
    for _ in range(dimension // 2):
        radius = rng.uniform(0.28, 0.72)
        angle = rng.uniform(0.28, np.pi - 0.28)
        blocks.append(
            radius
            * np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
        )
    if dimension % 2:
        blocks.append(np.array([[rng.uniform(-0.45, 0.45)]]))
    matrix = np.zeros((dimension, dimension), dtype=np.float64)
    offset = 0
    for block in blocks:
        width = block.shape[0]
        matrix[offset : offset + width, offset : offset + width] = block
        offset += width
    mixing = orthogonal(rng, dimension)
    return mixing @ matrix @ mixing.T


def coupled_linear_family(
    case: str, seed: int, coupling_strength: float, hidden: int
) -> Callable[[float], np.ndarray]:
    """Construct the one-parameter dense linearization used by both figures."""
    rng = np.random.default_rng(seed)
    critical_dimension = 2 if case == "neimark-sacker" else 1
    bulk_dimension = hidden - critical_dimension
    mixing = orthogonal(rng, hidden)
    bulk = complex_bulk(rng, bulk_dimension)
    latent_coupling = np.zeros((hidden, hidden), dtype=np.float64)
    latent_coupling[:critical_dimension, critical_dimension:] = rng.normal(
        size=(critical_dimension, bulk_dimension)
    )
    latent_coupling[critical_dimension:, :critical_dimension] = rng.normal(
        size=(bulk_dimension, critical_dimension)
    )
    latent_coupling /= np.linalg.svd(latent_coupling, compute_uv=False)[0]
    dense_coupling = mixing @ latent_coupling @ mixing.T
    angle = 0.63

    def critical_block(mu: float) -> np.ndarray:
        if case in ("pitchfork", "transcritical", "saddle-node"):
            return np.array([[mu]])
        if case == "flip":
            return np.array([[-mu]])
        return mu * np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )

    def linearization(mu: float) -> np.ndarray:
        latent = np.zeros((hidden, hidden), dtype=np.float64)
        latent[:critical_dimension, :critical_dimension] = critical_block(mu)
        latent[critical_dimension:, critical_dimension:] = bulk
        return mixing @ latent @ mixing.T + coupling_strength * dense_coupling

    return linearization


def critical_value(values: np.ndarray, case: str) -> complex:
    if case in ("pitchfork", "transcritical", "saddle-node"):
        return values[int(np.argmin(np.abs(values - 1.0)))]
    if case == "flip":
        return values[int(np.argmin(np.abs(values + 1.0)))]
    positive = values[values.imag > 1.0e-5]
    return positive[int(np.argmin(np.abs(positive - np.exp(0.63j))))]


def locate_event(linearization: Callable[[float], np.ndarray], case: str) -> float:
    target = -1.0 if case == "flip" else 1.0

    def crossing(mu: float) -> float:
        value = critical_value(np.linalg.eigvals(linearization(mu)), case)
        return float(abs(value) - 1.0) if case == "neimark-sacker" else float(value.real - target)

    grid = np.linspace(0.35, 1.65, 261)
    values = [crossing(float(mu)) for mu in grid]
    brackets = [
        (float(left), float(right))
        for left, right, f_left, f_right in zip(grid[:-1], grid[1:], values[:-1], values[1:])
        if f_left * f_right <= 0.0
    ]
    if not brackets:
        raise RuntimeError("no {} crossing found".format(case))
    left, right = min(brackets, key=lambda pair: abs(np.mean(pair) - 1.0))
    return float(brentq(crossing, left, right, xtol=1.0e-13))


def critical_bases(jacobian: np.ndarray, case: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, rights = np.linalg.eig(jacobian)
    target = -1.0 if case == "flip" else (np.exp(0.63j) if case == "neimark-sacker" else 1.0)
    index = int(np.argmin(np.abs(values - target)))
    eigenvalue, right = values[index], rights[:, index]
    left_values, lefts = np.linalg.eig(jacobian.T)
    left = lefts[:, int(np.argmin(np.abs(left_values - eigenvalue)))]
    if case == "neimark-sacker":
        right_basis = np.stack((right.real, right.imag), axis=1)
        left_basis = np.stack((left.real, left.imag), axis=1)
    else:
        right_basis, left_basis = right.real[:, None], left.real[:, None]
    normalized_left = left_basis @ np.linalg.inv(left_basis.T @ right_basis).T
    orthonormal_right, _ = np.linalg.qr(right_basis)
    return right_basis, normalized_left, orthonormal_right


def _nonzero_setup(
    case: str, seed: int, coupling: float, hidden: int
) -> Tuple[np.ndarray, float, Callable[[float], Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Construct stable nonzero branches for transcritical and saddle-node cases."""
    linearization = coupled_linear_family(case, seed, coupling, hidden)
    latent_event = locate_event(linearization, case)
    event_jacobian = linearization(latent_event)
    reference = np.full(hidden, 0.22)
    derivative = 1.0 - reference[0] ** 2
    values, rights = np.linalg.eig(event_jacobian)
    right = rights[:, int(np.argmin(np.abs(values - 1.0)))].real
    right /= np.linalg.norm(right)
    left_values, lefts = np.linalg.eig(event_jacobian.T)
    left = lefts[:, int(np.argmin(np.abs(left_values - 1.0)))].real
    left /= left @ right

    if case == "transcritical":
        def weight(mu: float) -> np.ndarray:
            return linearization(mu) / derivative

        def bias(mu: float) -> np.ndarray:
            return np.arctanh(reference) - weight(mu) @ reference

        event_weight = weight(latent_event)
        second = -2.0 * reference * derivative * (event_weight @ right) ** 2
        quadratic = 0.5 * float(left @ second)
        step = 1.0e-5
        slope_matrix = (linearization(latent_event + step) - linearization(latent_event - step)) / (2.0 * step)
        slope = float(left @ slope_matrix @ right)

        def state_at_distance(distance: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            target_mu = latent_event + distance
            coordinate = -slope * distance / quadratic

            def augmented(vector: np.ndarray) -> np.ndarray:
                state, mu = vector[:-1], float(vector[-1])
                fixed_point = np.tanh(weight(mu) @ state + bias(mu)) - state
                return np.r_[fixed_point, right @ (state - reference) - coordinate]

            first = root(
                augmented,
                np.r_[reference + coordinate * right, target_mu],
                method="hybr",
                options={"xtol": 1.0e-10, "maxfev": 5000},
            )
            guesses = [first.x[:-1]] if first.success else []
            guesses.extend(reference + factor * coordinate * right for factor in (0.35, 0.6, 1.0, 1.5, 2.0))
            candidates = []
            for initial in guesses:
                result = root(
                    lambda state: np.tanh(weight(target_mu) @ state + bias(target_mu)) - state,
                    initial,
                    method="hybr",
                    options={"xtol": 1.0e-10, "maxfev": 5000},
                )
                separation = np.linalg.norm(result.x - reference)
                if result.success and np.linalg.norm(result.fun) < 1.0e-7 and separation > 1.0e-5:
                    jacobian = np.diag(1.0 - result.x ** 2) @ weight(target_mu)
                    multiplier = critical_value(np.linalg.eigvals(jacobian), case).real
                    if multiplier < 1.0 + 1.0e-7:
                        candidates.append((separation, result.x))
            if not candidates:
                raise RuntimeError("no stable nontrivial transcritical branch found")
            state = min(candidates, key=lambda item: item[0])[1]
            return weight(target_mu), bias(target_mu), state

        return event_jacobian, latent_event, state_at_distance

    weight_matrix = event_jacobian / derivative
    base_bias = np.arctanh(reference) - weight_matrix @ reference
    forcing = right / derivative
    second = -2.0 * reference * derivative * (weight_matrix @ right) ** 2
    quadratic = 0.5 * float(left @ second)
    parameter_coefficient = float(left @ (derivative * forcing))
    side = -np.sign(quadratic * parameter_coefficient)

    def state_at_distance(distance: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = float(side * distance)
        amplitude = np.sqrt(abs(parameter_coefficient * mu / quadratic))
        candidates = []
        for sign in (-1.0, 1.0):
            result = root(
                lambda state: np.tanh(weight_matrix @ state + base_bias + mu * forcing) - state,
                reference + sign * amplitude * right,
                method="hybr",
                options={"xtol": 1.0e-10, "maxfev": 5000},
            )
            if result.success and np.linalg.norm(result.fun) < 1.0e-7:
                jacobian = np.diag(1.0 - result.x ** 2) @ weight_matrix
                multiplier = critical_value(np.linalg.eigvals(jacobian), case).real
                candidates.append((multiplier, result.x))
        stable = [item for item in candidates if item[0] < 1.0]
        if not stable:
            raise RuntimeError("no stable saddle-node branch found")
        state = min(stable, key=lambda item: abs(item[0] - 1.0))[1]
        return weight_matrix, base_bias + mu * forcing, state

    return event_jacobian, 0.0, state_at_distance


def _relax(
    weight: torch.Tensor, bias: torch.Tensor, state: torch.Tensor, steps: int
) -> torch.Tensor:
    with torch.no_grad():
        for _ in range(steps):
            state = torch.tanh(state @ weight.T + bias)
    return state


def tangent_metrics(
    weight_np: np.ndarray,
    bias_np: np.ndarray,
    state: torch.Tensor,
    bases: Tuple[np.ndarray, np.ndarray, np.ndarray],
    steps: int,
    keep: int,
    random_seed: int,
) -> Dict[str, float]:
    """Propagate the exact and CMRL full-parameter trajectory Jacobians."""
    device = state.device
    weight = torch.as_tensor(weight_np, dtype=torch.float32, device=device)
    bias = torch.as_tensor(bias_np, dtype=torch.float32, device=device)
    right_np, left_np, orthonormal_np = bases
    right = torch.as_tensor(right_np, dtype=torch.float32, device=device)
    left = torch.as_tensor(left_np, dtype=torch.float32, device=device)
    orthonormal = torch.as_tensor(orthonormal_np, dtype=torch.float32, device=device)
    batch, hidden = state.shape
    rank = right.shape[1]
    parameter_count = hidden * hidden + hidden
    sensitivity = torch.zeros(batch, hidden, parameter_count, dtype=torch.float32, device=device)
    amplitude = torch.zeros(batch, rank, parameter_count, dtype=torch.float32, device=device)
    exact_saved, predicted_saved = [], []
    indices = torch.arange(hidden, device=device)
    weight_right = weight @ right
    with torch.no_grad():
        for time_index in range(steps):
            next_state = torch.tanh(state @ weight.T + bias)
            derivative = 1.0 - next_state.square()
            sensitivity = derivative.unsqueeze(-1) * torch.matmul(weight, sensitivity)
            sensitivity_weight = sensitivity[:, :, : hidden * hidden].view(
                batch, hidden, hidden, hidden
            )
            sensitivity_weight[:, indices, indices, :] += derivative[:, :, None] * state[:, None, :]
            sensitivity_bias = sensitivity[:, :, hidden * hidden :]
            sensitivity_bias[:, indices, indices] += derivative

            left_derivative = derivative[:, :, None] * left[None, :, :]
            forcing_weight = torch.einsum("bak,bj->bkaj", left_derivative, state).reshape(
                batch, rank, hidden * hidden
            )
            forcing_bias = left_derivative.permute(0, 2, 1)
            forcing = torch.cat((forcing_weight, forcing_bias), dim=2)
            reduced = torch.einsum(
                "hk,bhl->bkl", left, derivative[:, :, None] * weight_right[None, :, :]
            )
            amplitude = torch.bmm(reduced, amplitude) + forcing
            predicted = torch.einsum("hk,bkp->bhp", right, amplitude)
            state = next_state
            if time_index >= steps - keep:
                exact_saved.append(sensitivity.clone())
                predicted_saved.append(predicted.clone())

    tensor = torch.stack(exact_saved, dim=1)
    predicted_tensor = torch.stack(predicted_saved, dim=1)
    exact = tensor.reshape(-1, parameter_count)
    cmrl = predicted_tensor.reshape(-1, parameter_count)
    jacobian_norm = torch.linalg.vector_norm(exact)
    kernel, cmrl_kernel = exact @ exact.T, cmrl @ cmrl.T
    kernel_norm = torch.linalg.vector_norm(kernel)
    eigenvalues = torch.linalg.eigvalsh(kernel).clamp_min(0.0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1.0e-30)
    nonzero = probabilities > 1.0e-12
    coefficients = torch.einsum("hk,bthp->btkp", orthonormal, tensor)
    spatial = torch.einsum("hk,btkp->bthp", orthonormal, coefficients)
    generator = torch.Generator(device=device)
    generator.manual_seed(10000 + random_seed)
    random_basis = torch.linalg.qr(
        torch.randn(hidden, rank, generator=generator, device=device)
    )[0]
    random_coefficients = torch.einsum("hk,bthp->btkp", random_basis, tensor)
    random_tensor = torch.einsum("hk,btkp->bthp", random_basis, random_coefficients)
    descending = torch.flip(eigenvalues, dims=(0,))
    return {
        "jacobian_fro_norm": float(jacobian_norm.cpu()),
        "ntk_fro_norm": float(kernel_norm.cpu()),
        "ntk_entropy_effective_rank": float(
            torch.exp(-(probabilities[nonzero] * torch.log(probabilities[nonzero])).sum()).cpu()
        ),
        "cmrl_j_relative_error": float(
            (torch.linalg.vector_norm(exact - cmrl) / jacobian_norm).cpu()
        ),
        "cmrl_ntk_relative_error": float(
            (torch.linalg.vector_norm(kernel - cmrl_kernel) / kernel_norm).cpu()
        ),
        "best_rank_k_relative_error": float(
            torch.sqrt(descending[rank:].sum() / descending.sum()).cpu()
        ),
        "spatial_only_relative_error": float(
            (torch.linalg.vector_norm(tensor - spatial) / jacobian_norm).cpu()
        ),
        "random_direction_relative_error": float(
            (torch.linalg.vector_norm(tensor - random_tensor) / jacobian_norm).cpu()
        ),
    }


def run_validation(config: DenseConfig) -> List[Dict[str, float]]:
    rows = []
    device = torch.device("cpu")
    for case in CASES:
        for seed in range(config.seeds):
            if case in ("transcritical", "saddle-node"):
                event_jacobian, event_mu, state_at_distance = _nonzero_setup(
                    case, seed, config.coupling, config.hidden
                )
                family = None
            else:
                family = coupled_linear_family(case, seed, config.coupling, config.hidden)
                event_mu = locate_event(family, case)
                event_jacobian = family(event_mu)
                state_at_distance = None
            bases = critical_bases(event_jacobian, case)
            rng = np.random.default_rng(5000 + seed)
            state = torch.as_tensor(
                rng.normal(scale=0.12, size=(config.batch, config.hidden)),
                dtype=torch.float32,
                device=device,
            )
            for distance in config.distances:
                if state_at_distance is None:
                    assert family is not None
                    weight_np = family(event_mu + distance)
                    bias_np = np.zeros(config.hidden)
                    state = _relax(
                        torch.as_tensor(weight_np, dtype=torch.float32, device=device),
                        torch.zeros(config.hidden, dtype=torch.float32, device=device),
                        state,
                        config.relax_steps,
                    )
                else:
                    weight_np, bias_np, fixed_point = state_at_distance(distance)
                    state = torch.as_tensor(
                        np.repeat(fixed_point[None, :], config.batch, axis=0),
                        dtype=torch.float32,
                        device=device,
                    )
                metrics = tangent_metrics(
                    weight_np,
                    bias_np,
                    state,
                    bases,
                    config.tangent_steps,
                    config.keep,
                    seed,
                )
                rows.append(
                    {
                        "case": case,
                        "seed": seed,
                        "epsilon": config.coupling,
                        "distance": distance,
                        "event_mu": event_mu,
                        "tangent_steps": config.tangent_steps,
                        "batch": config.batch,
                        "hidden": config.hidden,
                        "parameter_count": config.hidden * config.hidden + config.hidden,
                        **metrics,
                    }
                )
    return rows


def _fixed_point_jacobian(weight: np.ndarray, state: np.ndarray) -> np.ndarray:
    return np.diag(1.0 - state ** 2) @ weight


def _spectrum_cases(config: DenseConfig) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, dict]]:
    """Build before/after Jacobians for the Figure 3 spectrum row."""
    matrices, metadata = {}, {}
    for case in ("pitchfork", "flip", "neimark-sacker"):
        family = coupled_linear_family(case, 0, config.coupling, config.hidden)
        event = locate_event(family, case)
        matrices[case] = (family(event - 0.10), family(event + 0.10))
        metadata[case] = {"event_mu": event, "before_mu": event - 0.10, "after_mu": event + 0.10}

    # Use the same branch construction as the validation, sampled on either
    # side in center coordinate for TC and on both fold branches for SN.
    family = coupled_linear_family("transcritical", 0, config.coupling, config.hidden)
    event = locate_event(family, "transcritical")
    reference = np.full(config.hidden, 0.22)
    derivative = 1.0 - reference[0] ** 2
    weight = lambda mu: family(mu) / derivative
    bias = lambda mu: np.arctanh(reference) - weight(mu) @ reference
    values, vectors = np.linalg.eig(family(event))
    right = vectors[:, int(np.argmin(np.abs(values - 1.0)))].real
    right /= np.linalg.norm(right)

    def solve_tc(coordinate: float) -> Tuple[np.ndarray, float, np.ndarray]:
        def augmented(vector: np.ndarray) -> np.ndarray:
            state, mu = vector[:-1], float(vector[-1])
            return np.r_[
                np.tanh(weight(mu) @ state + bias(mu)) - state,
                right @ (state - reference) - coordinate,
            ]

        result = root(
            augmented,
            np.r_[reference + coordinate * right, event - 0.05 * np.sign(coordinate)],
            method="hybr",
            options={"xtol": 1.0e-11, "maxfev": 5000},
        )
        if not result.success or np.linalg.norm(result.fun) > 1.0e-8:
            raise RuntimeError("transcritical spectrum branch solve failed: {}".format(result.message))
        state, mu = result.x[:-1], float(result.x[-1])
        return state, mu, _fixed_point_jacobian(weight(mu), state)

    tc_solutions = sorted((solve_tc(0.30), solve_tc(-0.30)), key=lambda item: item[1])
    matrices["transcritical"] = (tc_solutions[0][2], tc_solutions[1][2])
    metadata["transcritical"] = {
        "event_mu": event,
        "before_mu": tc_solutions[0][1],
        "after_mu": tc_solutions[1][1],
    }

    family = coupled_linear_family("saddle-node", 0, config.coupling, config.hidden)
    latent_event = locate_event(family, "saddle-node")
    event_jacobian = family(latent_event)
    weight_matrix = event_jacobian / derivative
    base_bias = np.arctanh(reference) - weight_matrix @ reference
    values, vectors = np.linalg.eig(event_jacobian)
    right = vectors[:, int(np.argmin(np.abs(values - 1.0)))].real
    right /= np.linalg.norm(right)
    left_values, left_vectors = np.linalg.eig(event_jacobian.T)
    left = left_vectors[:, int(np.argmin(np.abs(left_values - 1.0)))].real
    left /= left @ right
    forcing = right / derivative
    second = -2.0 * reference * derivative * (weight_matrix @ right) ** 2
    quadratic = 0.5 * float(left @ second)
    parameter_coefficient = float(left @ (derivative * forcing))
    mu = float(-np.sign(quadratic * parameter_coefficient) * 0.002)
    amplitude = np.sqrt(abs(parameter_coefficient * mu / quadratic))
    solutions = []
    for sign in (-1.0, 1.0):
        result = root(
            lambda state: np.tanh(weight_matrix @ state + base_bias + mu * forcing) - state,
            reference + sign * amplitude * right,
            method="hybr",
            options={"xtol": 1.0e-11, "maxfev": 5000},
        )
        if not result.success or np.linalg.norm(result.fun) > 1.0e-8:
            raise RuntimeError("saddle-node spectrum branch solve failed: {}".format(result.message))
        jacobian = _fixed_point_jacobian(weight_matrix, result.x)
        multiplier = float(critical_value(np.linalg.eigvals(jacobian), "saddle-node").real)
        solutions.append((multiplier, jacobian))
    solutions.sort(key=lambda item: item[0])
    matrices["saddle-node"] = (solutions[0][1], solutions[1][1])
    metadata["saddle-node"] = {
        "event_mu": 0.0,
        "branch_mu": mu,
        "critical_latent_scale": latent_event,
        "critical_multipliers": [solutions[0][0], solutions[1][0]],
    }
    return matrices, metadata


def _aggregates(
    rows: Sequence[Mapping[str, float]], case: str, field: str, distances: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    means, deviations = [], []
    for distance in distances:
        values = [
            float(row[field])
            for row in rows
            if row["case"] == case and np.isclose(float(row["distance"]), distance)
        ]
        means.append(float(np.mean(values)))
        deviations.append(float(np.std(values)))
    return np.asarray(means), np.asarray(deviations)


def _style_axis(ax) -> None:
    ax.grid(alpha=0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_figure3(
    rows: Sequence[Mapping[str, float]],
    matrices: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    config: DenseConfig,
    output_dir: Path,
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.2, 5.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 10, height_ratios=(1.0, 1.25))
    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    for index, case in enumerate(CASES):
        ax = fig.add_subplot(grid[0, 2 * index : 2 * index + 2])
        before, after = (np.linalg.eigvals(matrix) for matrix in matrices[case])
        target = -1.0 if case == "flip" else (np.exp(0.63j) if case == "neimark-sacker" else 1.0)
        if case == "neimark-sacker":
            before_upper = int(np.argmin(np.abs(before - target)))
            after_upper = int(np.argmin(np.abs(after - target)))
            before_critical = np.asarray(
                [before_upper, int(np.argmin(np.abs(before - np.conj(before[before_upper]))))]
            )
            after_critical = np.asarray(
                [after_upper, int(np.argmin(np.abs(after - np.conj(after[after_upper]))))]
            )
        else:
            before_critical = np.asarray([int(np.argmin(np.abs(before - target)))])
            after_critical = np.asarray([int(np.argmin(np.abs(after - target)))])
        before_bulk = np.ones(before.size, dtype=bool)
        after_bulk = np.ones(after.size, dtype=bool)
        before_bulk[before_critical], after_bulk[after_critical] = False, False
        ax.plot(np.cos(angle), np.sin(angle), color="0.7", linewidth=0.7)
        ax.scatter(before.real[before_bulk], before.imag[before_bulk], s=8, facecolors="none", edgecolors="0.65")
        ax.scatter(after.real[after_bulk], after.imag[after_bulk], s=8, color="0.5", alpha=0.5)
        ax.scatter(before.real[before_critical], before.imag[before_critical], s=22, facecolors="white", edgecolors=COLORS[case])
        ax.scatter(after.real[after_critical], after.imag[after_critical], s=22, color=COLORS[case])
        ax.set(title=TITLES[case], xlim=(-1.16, 1.16), ylim=(-1.16, 1.16), aspect="equal")
        ax.set_xticks((-1, 0, 1))
        ax.set_yticks((-1, 0, 1))
        ax.tick_params(labelsize=7)
        if index == 0:
            ax.text(-0.24, 1.12, "A", transform=ax.transAxes, fontweight="bold", fontsize=12)

    distances = tuple(sorted(config.distances, reverse=True))
    for label, field, title, column_slice in (
        (
            "B",
            "ntk_entropy_effective_rank",
            "GeNTK entropy effective rank",
            slice(0, 5),
        ),
        ("C", "cmrl_ntk_relative_error", "CMRL GeNTK relative error", slice(5, 10)),
    ):
        ax = fig.add_subplot(grid[1, column_slice])
        for case in CASES:
            mean, deviation = _aggregates(rows, case, field, distances)
            x = np.asarray(distances)
            ax.plot(x, mean, color=COLORS[case], linewidth=1.7, label=TITLES[case])
            ax.fill_between(x, np.maximum(0.0, mean - deviation), mean + deviation, color=COLORS[case], alpha=0.13)
        ax.set_xscale("log")
        ax.set_xlim(max(distances), min(distances))
        ax.set(title=title, xlabel=r"distance $|\mu-\mu_c|$")
        _style_axis(ax)
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=12)
        if field == "ntk_entropy_effective_rank":
            ax.legend(fontsize=7, frameon=False, ncol=2)
    stem = output_dir / "figure3_dense_cmrl_validation"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(str(png), dpi=240, bbox_inches="tight")
    fig.savefig(str(pdf), bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def _plot_figure7(
    rows: Sequence[Mapping[str, float]], config: DenseConfig, output_dir: Path
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fields = (
        ("jacobian_fro_norm", r"$\|J\|_F$", "Jacobian norm"),
        ("ntk_fro_norm", r"$\|\Theta\|_F$", "GeNTK norm"),
        (
            "ntk_entropy_effective_rank",
            "entropy effective rank exp(H)",
            "GeNTK entropy rank",
        ),
        ("cmrl_j_relative_error", "relative error", "CMRL Jacobian error"),
        ("cmrl_ntk_relative_error", "relative error", "CMRL GeNTK error"),
    )
    distances = tuple(sorted(config.distances, reverse=True))
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.15), constrained_layout=True)
    for case in CASES:
        for ax, (field, _, _) in zip(axes, fields):
            mean, deviation = _aggregates(rows, case, field, distances)
            x = np.asarray(distances)
            ax.plot(x, mean, color=COLORS[case], linewidth=1.7, label=TITLES[case])
            ax.fill_between(x, np.maximum(0.0, mean - deviation), mean + deviation, color=COLORS[case], alpha=0.13)
    for ax, (_, ylabel, title) in zip(axes, fields):
        ax.set_xscale("log")
        ax.set_xlim(max(distances), min(distances))
        ax.set(title=title, xlabel=r"distance $|\mu-\mu_c|$", ylabel=ylabel)
        _style_axis(ax)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7, frameon=False)
    stem = output_dir / "figure7_dense_cmrl_full_validation"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(str(png), dpi=240, bbox_inches="tight")
    fig.savefig(str(pdf), bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def reproduce_dense_figures(
    output_dir: Path, preset: str, figures: Iterable[int]
) -> List[Path]:
    """Reproduce Figures 3/7, computing their shared measurements once."""
    selected = set(figures)
    if not selected or not selected.issubset({3, 7}):
        raise ValueError("dense figures must be a nonempty subset of {3, 7}")
    config = preset_config(preset)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = run_validation(config)
    matrices, construction_metadata = _spectrum_cases(config)
    written = []
    if 3 in selected:
        written.extend(_plot_figure3(rows, matrices, config, output_dir))
    if 7 in selected:
        written.extend(_plot_figure7(rows, config, output_dir))

    csv_path = output_dir / "dense_validation_rows.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / "dense_validation_summary.json"
    closest = min(config.distances)
    summary = {
        "figures": sorted(selected),
        "config": asdict(config),
        "construction": construction_metadata,
        "closest_distance": {
            case: {
                field: float(
                    np.mean(
                        [
                            row[field]
                            for row in rows
                            if row["case"] == case and np.isclose(row["distance"], closest)
                        ]
                    )
                )
                for field in (
                    "ntk_entropy_effective_rank",
                    "cmrl_j_relative_error",
                    "cmrl_ntk_relative_error",
                )
            }
            for case in CASES
        },
    }
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    written.extend((csv_path, json_path))
    return written
