#!/usr/bin/env python3
"""Five dense-coupled tanh-RNN bifurcation families and spectrum figure.

The construction is intended as a compact paper schematic.  Each family has
a randomized stable bulk dominated by complex-conjugate eigenvalue pairs, a
dense orthogonal mixing, and critical--bulk coupling.  PF/flip/NS live on the
origin branch.  TC uses a preserved nonzero fixed-point branch; SN uses a
parameter-dependent bias and the two branches on the existing side of the
fold.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, root


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "dense_coupled_validation" / "five_spectrum_crossings"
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
    "saddle-node": "#2ca09c",
    "flip": "C3",
    "neimark-sacker": "C4",
}


def orthogonal(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    q *= np.where(np.diag(r) >= 0, 1.0, -1.0)[None, :]
    return q


def complex_bulk(rng, n):
    """Real stable matrix with random conjugate pairs distributed in a disk."""
    blocks = []
    for _ in range(n // 2):
        radius = rng.uniform(0.28, 0.72)
        angle = rng.uniform(0.28, np.pi - 0.28)
        blocks.append(radius * np.array([[np.cos(angle), -np.sin(angle)],
                                         [np.sin(angle), np.cos(angle)]]))
    if n % 2:
        # One real eigenvalue is unavoidable in an odd-dimensional real bulk.
        blocks.append(np.array([[rng.uniform(-0.45, 0.45)]]))
    matrix = np.zeros((n, n))
    offset = 0
    for block in blocks:
        width = block.shape[0]
        matrix[offset:offset + width, offset:offset + width] = block
        offset += width
    u = orthogonal(rng, n)
    return u @ matrix @ u.T


def coupled_linear_family(case, seed=0, eps=0.05, hidden=32):
    rng = np.random.default_rng(seed)
    critical_dim = 2 if case == "neimark-sacker" else 1
    bulk_dim = hidden - critical_dim
    q = orthogonal(rng, hidden)
    bulk = complex_bulk(rng, bulk_dim)
    glat = np.zeros((hidden, hidden))
    glat[:critical_dim, critical_dim:] = rng.normal(size=(critical_dim, bulk_dim))
    glat[critical_dim:, :critical_dim] = rng.normal(size=(bulk_dim, critical_dim))
    glat /= np.linalg.svd(glat, compute_uv=False)[0]
    coupling = q @ glat @ q.T
    theta = 0.63

    def critical(mu):
        if case in ("pitchfork", "transcritical", "saddle-node"):
            return np.array([[mu]])
        if case == "flip":
            return np.array([[-mu]])
        return mu * np.array([[np.cos(theta), -np.sin(theta)],
                              [np.sin(theta), np.cos(theta)]])

    def linearization(mu):
        latent = np.zeros((hidden, hidden))
        latent[:critical_dim, :critical_dim] = critical(mu)
        latent[critical_dim:, critical_dim:] = bulk
        return q @ latent @ q.T + eps * coupling

    return linearization


def critical_value(values, case):
    if case in ("pitchfork", "transcritical", "saddle-node"):
        return values[np.argmin(np.abs(values - 1))]
    if case == "flip":
        return values[np.argmin(np.abs(values + 1))]
    positive = values[values.imag > 1e-5]
    return positive[np.argmin(np.abs(positive - np.exp(0.63j)))]


def locate_event(linearization, case):
    target = 1.0 if case != "flip" else -1.0

    def crossing(mu):
        value = critical_value(np.linalg.eigvals(linearization(mu)), case)
        return abs(value) - 1 if case == "neimark-sacker" else value.real - target

    grid = np.linspace(0.35, 1.65, 261)
    values = [crossing(mu) for mu in grid]
    brackets = [(a, b) for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:])
                if fa * fb <= 0]
    if not brackets:
        raise RuntimeError(f"No {case} crossing found")
    a, b = min(brackets, key=lambda pair: abs(np.mean(pair) - 1))
    return float(brentq(crossing, a, b, xtol=1e-13))


def fixed_point_jacobian(weight, state):
    return np.diag(1 - state**2) @ weight


def origin_case(case, seed=0, eps=0.05, delta=0.10):
    linearization = coupled_linear_family(case, seed, eps)
    mu_c = locate_event(linearization, case)
    before_mu, after_mu = mu_c - delta, mu_c + delta
    # At the origin, tanh'(0)=1 and the RNN state Jacobian is W itself.
    return linearization(before_mu), linearization(after_mu), {
        "mu_critical": mu_c,
        "before_mu": before_mu,
        "after_mu": after_mu,
        "fixed_point_norm": 0.0,
    }


def transcritical(seed=0, eps=0.05, branch_coordinate=0.30):
    """Continue the nontrivial TC branch through the preserved reference branch."""
    case = "transcritical"
    linearization = coupled_linear_family(case, seed, eps)
    mu_c = locate_event(linearization, case)

    # Preserve a dense nonzero branch exactly.  Its Jacobian is the requested
    # randomized linearization; nonzero hbar supplies the quadratic term that
    # distinguishes TC from the odd-symmetric pitchfork.
    hidden = 32
    hbar = np.full(hidden, 0.22)
    derivative = 1 - hbar[0] ** 2

    def weight(mu):
        return linearization(mu) / derivative

    def bias(mu):
        return np.arctanh(hbar) - weight(mu) @ hbar

    event = linearization(mu_c)
    values, vectors = np.linalg.eig(event)
    v = vectors[:, np.argmin(np.abs(values - 1))].real
    v /= np.linalg.norm(v)

    def solve_branch(coordinate):
        def augmented(z):
            state, mu = z[:-1], z[-1]
            fp = np.tanh(weight(mu) @ state + bias(mu)) - state
            return np.r_[fp, v @ (state - hbar) - coordinate]

        initial_mu = mu_c - 0.05 * np.sign(coordinate)
        result = root(augmented, np.r_[hbar + coordinate * v, initial_mu], method="hybr",
                      options={"xtol": 1e-11, "maxfev": 5000})
        if not result.success or np.linalg.norm(result.fun) > 1e-8:
            raise RuntimeError(f"Transcritical branch solve failed: {result.message}")
        state, mu = result.x[:-1], float(result.x[-1])
        return state, mu, fixed_point_jacobian(weight(mu), state), float(np.linalg.norm(result.fun))

    positive = solve_branch(branch_coordinate)
    negative = solve_branch(-branch_coordinate)
    before, after = sorted((positive, negative), key=lambda item: item[1])
    reference_residual = max(float(np.linalg.norm(np.tanh(weight(mu) @ hbar + bias(mu)) - hbar))
                             for mu in (before[1], after[1]))
    return before[2], after[2], {
        "mu_critical": mu_c,
        "before_mu": before[1],
        "after_mu": after[1],
        "fixed_point_norm": float(np.linalg.norm(hbar)),
        "maximum_fixed_point_residual": max(reference_residual, before[3], after[3]),
        "nontrivial_branch_distances": [float(np.linalg.norm(before[0] - hbar)),
                                        float(np.linalg.norm(after[0] - hbar))],
        "critical_multipliers": [float(critical_value(np.linalg.eigvals(before[2]), case).real),
                                 float(critical_value(np.linalg.eigvals(after[2]), case).real)],
        "branch_preserved_by_parameter_dependent_bias": True,
    }


def saddle_node(seed=0, eps=0.05, branch_mu=0.002):
    """Build and solve the two local SN branches of a dense tanh RNN."""
    linearization = coupled_linear_family("saddle-node", seed, eps)
    latent_event = locate_event(linearization, "saddle-node")
    event_jacobian = linearization(latent_event)
    hidden = event_jacobian.shape[0]
    hbar = np.full(hidden, 0.22)
    derivative = 1 - hbar[0] ** 2
    weight = event_jacobian / derivative
    b0 = np.arctanh(hbar) - weight @ hbar

    values, rights = np.linalg.eig(event_jacobian)
    index = int(np.argmin(np.abs(values - 1)))
    v = rights[:, index].real
    v /= np.linalg.norm(v)
    left_values, left_vectors = np.linalg.eig(event_jacobian.T)
    left = left_vectors[:, np.argmin(np.abs(left_values - 1))].real
    left /= left @ v
    forcing = v / derivative

    # Reduced quadratic coefficient of F(h,mu)-h at the fold.
    preactivation_direction = weight @ v
    second = -2 * hbar * derivative * preactivation_direction**2
    quadratic = 0.5 * float(left @ second)
    parameter_coefficient = float(left @ (derivative * forcing))
    signed_mu = -np.sign(quadratic * parameter_coefficient) * abs(branch_mu)
    amplitude = np.sqrt(abs(parameter_coefficient * signed_mu / quadratic))

    def bias(mu):
        return b0 + mu * forcing

    def residual(state, mu):
        return np.tanh(weight @ state + bias(mu)) - state

    solutions = []
    for sign in (-1, 1):
        result = root(lambda state: residual(state, signed_mu), hbar + sign * amplitude * v,
                      method="hybr", options={"xtol": 1e-11, "maxfev": 5000})
        if not result.success or np.linalg.norm(result.fun) > 1e-8:
            raise RuntimeError(f"Saddle-node branch solve failed: {result.message}")
        solutions.append(result.x)

    jacobians = [fixed_point_jacobian(weight, state) for state in solutions]
    multipliers = [critical_value(np.linalg.eigvals(jac), "saddle-node").real
                   for jac in jacobians]
    order = np.argsort(multipliers)
    jacobians = [jacobians[i] for i in order]
    solutions = [solutions[i] for i in order]
    return jacobians[0], jacobians[1], {
        "mu_critical": 0.0,
        "branch_mu": float(signed_mu),
        "critical_latent_scale": latent_event,
        "quadratic_coefficient": quadratic,
        "parameter_coefficient": parameter_coefficient,
        "fixed_point_separation": float(np.linalg.norm(solutions[1] - solutions[0])),
        "maximum_fixed_point_residual": max(float(np.linalg.norm(residual(s, signed_mu)))
                                             for s in solutions),
        "critical_multipliers": [float(multipliers[i]) for i in order],
    }


def critical_indices(values, case):
    if case in ("pitchfork", "transcritical", "saddle-node"):
        return [int(np.argmin(np.abs(values - 1)))]
    if case == "flip":
        return [int(np.argmin(np.abs(values + 1)))]
    upper = int(np.argmin(np.abs(values - np.exp(0.63j))))
    lower = int(np.argmin(np.abs(values - np.conj(values[upper]))))
    return [upper, lower]


def build_cases():
    cases = {}
    metadata = {}
    for case in ("pitchfork", "flip", "neimark-sacker"):
        before, after, info = origin_case(case)
        cases[case] = (before, after)
        metadata[case] = info
    tc_before, tc_after, tc_info = transcritical()
    cases["transcritical"] = (tc_before, tc_after)
    metadata["transcritical"] = tc_info
    sn_before, sn_after, sn_info = saddle_node()
    cases["saddle-node"] = (sn_before, sn_after)
    metadata["saddle-node"] = sn_info
    return cases, metadata


def plot(cases):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.65,
    })
    fig, axes = plt.subplots(1, 5, figsize=(9.7, 2.05), constrained_layout=True)
    angle = np.linspace(0, 2 * np.pi, 600)
    for ax, case in zip(axes, CASES):
        before_matrix, after_matrix = cases[case]
        before, after = np.linalg.eigvals(before_matrix), np.linalg.eigvals(after_matrix)
        ib, ia = critical_indices(before, case), critical_indices(after, case)
        before_bulk = np.ones(before.size, dtype=bool); before_bulk[ib] = False
        after_bulk = np.ones(after.size, dtype=bool); after_bulk[ia] = False
        ax.plot(np.cos(angle), np.sin(angle), color="0.64", lw=0.75, zorder=0)
        ax.axhline(0, color="0.91", lw=0.5, zorder=-1)
        ax.axvline(0, color="0.91", lw=0.5, zorder=-1)
        ax.scatter(before.real[before_bulk], before.imag[before_bulk], s=7,
                   facecolors="none", edgecolors="0.72", linewidths=0.5, zorder=1)
        ax.scatter(after.real[after_bulk], after.imag[after_bulk], s=7,
                   color="0.46", alpha=0.55, linewidths=0, zorder=2)
        color = COLORS[case]
        for old_index, new_index in zip(ib, ia):
            old, new = before[old_index], after[new_index]
            ax.scatter(old.real, old.imag, s=21, facecolors="white", edgecolors=color,
                       linewidths=1.05, zorder=4)
            ax.scatter(new.real, new.imag, s=21, color=color, linewidths=0, zorder=5)
            ax.annotate("", xy=(new.real, new.imag), xytext=(old.real, old.imag),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.05,
                                    "shrinkA": 4.5, "shrinkB": 4.5}, zorder=3)
        ax.set_title(TITLES[case], color=color, fontsize=9, pad=4)
        ax.set_aspect("equal"); ax.set_xlim(-1.16, 1.16); ax.set_ylim(-1.16, 1.16)
        ax.set_xticks((-1, 0, 1)); ax.set_yticks((-1, 0, 1))
        ax.tick_params(length=2.2, width=0.55, labelsize=6.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.savefig(OUT / "dense_rnn_five_eigenvalue_crossings.pdf", transparent=True)
    fig.savefig(OUT / "dense_rnn_five_eigenvalue_crossings.png", dpi=400, transparent=True)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, metadata = build_cases()
    plot(cases)
    (OUT / "construction_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
