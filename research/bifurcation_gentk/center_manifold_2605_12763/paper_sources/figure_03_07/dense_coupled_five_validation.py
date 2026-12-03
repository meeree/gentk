#!/usr/bin/env python3
"""Full-parameter CMRL validation for five dense-coupled tanh RNN families."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from scipy.optimize import root

from dense_coupled_five_spectra import (
    CASES,
    COLORS,
    TITLES,
    coupled_linear_family,
    critical_value,
    locate_event,
)


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "dense_coupled_validation" / "five_type_validation"
# Preserve the fine local grid and add a wider far-field window.
DISTANCES = np.r_[np.geomspace(1e-1, 2e-2, 5), np.geomspace(1e-2, 2e-4, 9)]


def critical_bases(jacobian, case):
    values, rights = np.linalg.eig(jacobian)
    if case in ("pitchfork", "transcritical", "saddle-node"):
        target = 1.0
    elif case == "flip":
        target = -1.0
    else:
        target = np.exp(0.63j)
    index = int(np.argmin(np.abs(values - target)))
    lam, right = values[index], rights[:, index]
    left_values, lefts = np.linalg.eig(jacobian.T)
    left = lefts[:, np.argmin(np.abs(left_values - lam))]
    if case != "neimark-sacker":
        v, u = right.real[:, None], left.real[:, None]
    else:
        v = np.stack((right.real, right.imag), axis=1)
        u = np.stack((left.real, left.imag), axis=1)
    l = u @ np.linalg.inv(u.T @ v).T
    qv, _ = np.linalg.qr(v)
    return v, l, qv


def nonzero_setup(case, seed, eps):
    linearization = coupled_linear_family(case, seed, eps)
    latent_event = locate_event(linearization, case)
    event_jacobian = linearization(latent_event)
    hidden = event_jacobian.shape[0]
    hbar = np.full(hidden, 0.22)
    derivative = 1 - hbar[0] ** 2
    values, rights = np.linalg.eig(event_jacobian)
    v = rights[:, np.argmin(np.abs(values - 1))].real
    v /= np.linalg.norm(v)
    left_values, lefts = np.linalg.eig(event_jacobian.T)
    left = lefts[:, np.argmin(np.abs(left_values - 1))].real
    left /= left @ v

    if case == "transcritical":
        def weight(mu):
            return linearization(mu) / derivative

        def bias(mu):
            return np.arctanh(hbar) - weight(mu) @ hbar

        event_weight = weight(latent_event)
        second = -2 * hbar * derivative * (event_weight @ v) ** 2
        quadratic = 0.5 * float(left @ second)
        step = 1e-5
        slope_matrix = (linearization(latent_event + step) - linearization(latent_event - step)) / (2 * step)
        slope = float(left @ slope_matrix @ v)

        def state_at_distance(distance):
            target_mu = latent_event + distance
            coordinate = -slope * distance / quadratic

            def augmented(z):
                state, mu = z[:-1], z[-1]
                fp = np.tanh(weight(mu) @ state + bias(mu)) - state
                return np.r_[fp, v @ (state - hbar) - coordinate]

            first = root(augmented, np.r_[hbar + coordinate * v, target_mu], method="hybr",
                         options={"xtol": 1e-10, "maxfev": 5000})
            seeds = [first.x[:-1]] if first.success else []
            # The normal-form coordinate is reliable locally.  Farther out,
            # multistart along the critical direction robustly selects the
            # continuation-connected nontrivial branch.
            seeds += [hbar + factor * coordinate * v for factor in (0.35, 0.6, 1.0, 1.5, 2.0)]
            candidates = []
            for initial in seeds:
                corrected = root(lambda state: np.tanh(weight(target_mu) @ state + bias(target_mu)) - state,
                                 initial, method="hybr", options={"xtol": 1e-10, "maxfev": 5000})
                separation = np.linalg.norm(corrected.x - hbar)
                if corrected.success and np.linalg.norm(corrected.fun) < 1e-7 and separation > 1e-5:
                    jacobian = np.diag(1 - corrected.x**2) @ weight(target_mu)
                    multiplier = critical_value(np.linalg.eigvals(jacobian), case).real
                    if multiplier < 1 + 1e-7:
                        candidates.append((separation, corrected.x))
            if not candidates:
                raise RuntimeError("No stable nontrivial transcritical branch found")
            state = min(candidates, key=lambda item: item[0])[1]
            return weight(target_mu), bias(target_mu), state

        return event_jacobian, latent_event, state_at_distance

    # Saddle-node: the event is fixed at mu=0 and bias unfolds the fold.
    weight_matrix = event_jacobian / derivative
    b0 = np.arctanh(hbar) - weight_matrix @ hbar
    forcing = v / derivative
    second = -2 * hbar * derivative * (weight_matrix @ v) ** 2
    quadratic = 0.5 * float(left @ second)
    parameter_coefficient = float(left @ (derivative * forcing))
    side = -np.sign(quadratic * parameter_coefficient)

    def state_at_distance(distance):
        mu = side * distance
        amplitude = np.sqrt(abs(parameter_coefficient * mu / quadratic))
        candidates = []
        for sign in (-1, 1):
            result = root(lambda state: np.tanh(weight_matrix @ state + b0 + mu * forcing) - state,
                          hbar + sign * amplitude * v, method="hybr",
                          options={"xtol": 1e-10, "maxfev": 5000})
            if result.success and np.linalg.norm(result.fun) < 1e-7:
                jac = np.diag(1 - result.x**2) @ weight_matrix
                lam = critical_value(np.linalg.eigvals(jac), case).real
                candidates.append((lam, result.x))
        stable = [item for item in candidates if item[0] < 1]
        if not stable:
            raise RuntimeError("No stable saddle-node branch found")
        state = min(stable, key=lambda item: abs(item[0] - 1))[1]
        return weight_matrix, b0 + mu * forcing, state

    return event_jacobian, 0.0, state_at_distance


def relax(weight, bias, state, steps=5000):
    with torch.no_grad():
        for _ in range(steps):
            state = torch.tanh(state @ weight.T + bias)
    return state


def tangent_metrics(weight_np, bias_np, state, bases, steps, keep, random_seed):
    device = state.device
    weight = torch.as_tensor(weight_np, dtype=torch.float32, device=device)
    bias = torch.as_tensor(bias_np, dtype=torch.float32, device=device)
    v_np, l_np, qv_np = bases
    v = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    l = torch.as_tensor(l_np, dtype=torch.float32, device=device)
    qv = torch.as_tensor(qv_np, dtype=torch.float32, device=device)
    batch, hidden = state.shape
    rank, nparam = v.shape[1], hidden * hidden + hidden
    sensitivity = torch.zeros(batch, hidden, nparam, dtype=torch.float32, device=device)
    amplitude = torch.zeros(batch, rank, nparam, dtype=torch.float32, device=device)
    exact_saved, predicted_saved = [], []
    indices = torch.arange(hidden, device=device)
    weight_v = weight @ v
    with torch.no_grad():
        for t in range(steps):
            next_state = torch.tanh(state @ weight.T + bias)
            derivative = 1 - next_state.square()
            sensitivity = derivative.unsqueeze(-1) * torch.matmul(weight, sensitivity)
            sw = sensitivity[:, :, :hidden * hidden].view(batch, hidden, hidden, hidden)
            sw[:, indices, indices, :] += derivative[:, :, None] * state[:, None, :]
            sb = sensitivity[:, :, hidden * hidden:]
            sb[:, indices, indices] += derivative

            left_d = derivative[:, :, None] * l[None, :, :]
            forcing_w = torch.einsum("bak,bj->bkaj", left_d, state).reshape(batch, rank, hidden * hidden)
            forcing_b = left_d.permute(0, 2, 1)
            forcing = torch.cat((forcing_w, forcing_b), dim=2)
            reduced = torch.einsum("hk,bhl->bkl", l, derivative[:, :, None] * weight_v[None, :, :])
            amplitude = torch.bmm(reduced, amplitude) + forcing
            predicted = torch.einsum("hk,bkp->bhp", v, amplitude)
            state = next_state
            if t >= steps - keep:
                exact_saved.append(sensitivity.clone())
                predicted_saved.append(predicted.clone())

    tensor = torch.stack(exact_saved, dim=1)
    predicted_tensor = torch.stack(predicted_saved, dim=1)
    j = tensor.reshape(-1, nparam)
    jc = predicted_tensor.reshape(-1, nparam)
    jnorm = torch.linalg.vector_norm(j)
    kernel, kernel_c = j @ j.T, jc @ jc.T
    knorm = torch.linalg.vector_norm(kernel)
    eigenvalues = torch.linalg.eigvalsh(kernel).clamp_min(0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-30)
    nz = probabilities > 1e-12

    coefficients = torch.einsum("hk,bthp->btkp", qv, tensor)
    spatial = torch.einsum("hk,btkp->bthp", qv, coefficients)
    generator = torch.Generator(device=device); generator.manual_seed(10000 + random_seed)
    random_basis = torch.linalg.qr(torch.randn(hidden, rank, generator=generator, device=device))[0]
    random_coefficients = torch.einsum("hk,bthp->btkp", random_basis, tensor)
    random_tensor = torch.einsum("hk,btkp->bthp", random_basis, random_coefficients)
    descending = torch.flip(eigenvalues, dims=(0,))
    return {
        "jacobian_fro_norm": float(jnorm.cpu()),
        "ntk_fro_norm": float(knorm.cpu()),
        "ntk_effective_rank": float(torch.exp(-(probabilities[nz] * torch.log(probabilities[nz])).sum()).cpu()),
        "cmrl_j_relative_error": float((torch.linalg.vector_norm(j - jc) / jnorm).cpu()),
        "cmrl_ntk_relative_error": float((torch.linalg.vector_norm(kernel - kernel_c) / knorm).cpu()),
        "best_rank_k_relative_error": float(torch.sqrt(descending[rank:].sum() / descending.sum()).cpu()),
        "spatial_only_relative_error": float((torch.linalg.vector_norm(tensor - spatial) / jnorm).cpu()),
        "random_direction_relative_error": float((torch.linalg.vector_norm(tensor - random_tensor) / jnorm).cpu()),
    }


def run_job(case, seed, device, eps=0.05, steps=2048, keep=6, batch=2):
    checkpoint = OUT / "checkpoints" / f"{case}_seed{seed}_eps{eps:.3f}_T{steps}_wide.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    if case in ("transcritical", "saddle-node"):
        event_jacobian, event_mu, state_at_distance = nonzero_setup(case, seed, eps)
        family = None
    else:
        family = coupled_linear_family(case, seed, eps)
        event_mu = locate_event(family, case)
        event_jacobian = family(event_mu)
        state_at_distance = None
    bases = critical_bases(event_jacobian, case)
    rng = np.random.default_rng(5000 + seed)
    state = torch.as_tensor(rng.normal(scale=0.12, size=(batch, 32)), dtype=torch.float32, device=device)
    rows = []
    for distance in DISTANCES:
        if state_at_distance is None:
            mu = event_mu + float(distance)
            weight_np, bias_np = family(mu), np.zeros(32)
            weight_t = torch.as_tensor(weight_np, dtype=torch.float32, device=device)
            bias_t = torch.zeros(32, dtype=torch.float32, device=device)
            state = relax(weight_t, bias_t, state)
        else:
            weight_np, bias_np, fixed_point = state_at_distance(float(distance))
            state = torch.as_tensor(np.repeat(fixed_point[None, :], batch, axis=0),
                                    dtype=torch.float32, device=device)
        metrics = tangent_metrics(weight_np, bias_np, state, bases, steps, keep, seed)
        row = {"case": case, "seed": seed, "epsilon": eps, "distance": float(distance),
               "event_mu": event_mu, "tangent_steps": steps, "batch": batch,
               "parameter_count": 1056, **metrics}
        rows.append(row)
        print(f"{case:16s} seed={seed} d={distance:.1e} rank={metrics['ntk_effective_rank']:.2f} "
              f"Jerr={metrics['cmrl_j_relative_error']:.3f}", flush=True)
    payload = {"case": case, "seed": seed, "rows": rows}
    temporary = checkpoint.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(checkpoint)
    return payload


def collect(steps):
    rows = []
    for case in CASES:
        for seed in range(5):
            path = OUT / "checkpoints" / f"{case}_seed{seed}_eps0.050_T{steps}_wide.json"
            if path.exists():
                rows.extend(json.loads(path.read_text())["rows"])
    return rows


def plot(rows, steps):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
    fields = (("jacobian_fro_norm", r"$\|J\|_F$", "Jacobian norm"),
              ("ntk_fro_norm", r"$\|\Theta\|_F$", "NTK norm"),
              ("ntk_effective_rank", "effective rank", "NTK rank"),
              ("cmrl_j_relative_error", "relative error", "CMRL Jacobian error"),
              ("cmrl_ntk_relative_error", "relative error", "CMRL NTK error"))
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.25), constrained_layout=True)
    for case in CASES:
        for ax, (field, _, _) in zip(axes, fields):
            means, stds = [], []
            for distance in DISTANCES[::-1]:
                values = [r[field] for r in rows if r["case"] == case and np.isclose(r["distance"], distance)]
                means.append(np.mean(values)); stds.append(np.std(values))
            x, means, stds = np.asarray(DISTANCES[::-1]), np.asarray(means), np.asarray(stds)
            ax.plot(x, means, color=COLORS[case], lw=2, label=TITLES[case])
            ax.fill_between(x, np.maximum(0, means - stds), means + stds,
                            color=COLORS[case], alpha=0.14, linewidth=0)
    for ax, (_, ylabel, title) in zip(axes, fields):
        ax.set_xscale("log"); ax.set_xlim(1e-1, 2e-4)
        ax.set(xlabel=r"distance $|\mu-\mu_c|$", ylabel=ylabel, title=title)
        ax.grid(alpha=0.13); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_yscale("log"); axes[1].set_yscale("log")
    handles = [Line2D([0], [0], color=COLORS[case], lw=2, label=TITLES[case]) for case in CASES]
    axes[0].legend(handles=handles, frameon=False, fontsize=7.1)
    fig.savefig(OUT / "dense_coupled_five_main.pdf")
    fig.savefig(OUT / "dense_coupled_five_main.png", dpi=320)
    plt.close(fig)

    # Compact paper-facing version: the three direct signatures used in the text.
    compact_fields = (("ntk_fro_norm", r"$\|\Theta\|_F$", "NTK norm"),
                      ("ntk_effective_rank", "effective rank", "NTK rank"),
                      ("cmrl_ntk_relative_error", "relative error", "CMRL NTK error"))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0), constrained_layout=True)
    for case in CASES:
        for ax, (field, _, _) in zip(axes, compact_fields):
            means, stds = [], []
            for distance in DISTANCES[::-1]:
                values = [r[field] for r in rows if r["case"] == case and np.isclose(r["distance"], distance)]
                means.append(np.mean(values)); stds.append(np.std(values))
            x, mean, std = np.asarray(DISTANCES[::-1]), np.asarray(means), np.asarray(stds)
            ax.plot(x, mean, color=COLORS[case], lw=2)
            ax.fill_between(x, np.maximum(0, mean - std), mean + std,
                            color=COLORS[case], alpha=0.14, linewidth=0)
    for ax, (_, ylabel, title) in zip(axes, compact_fields):
        ax.set_xscale("log"); ax.set_xlim(1e-1, 2e-4)
        ax.set(xlabel=r"distance $|\mu-\mu_c|$", ylabel=ylabel, title=title)
        ax.grid(alpha=0.13); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].legend(handles=handles, frameon=False, fontsize=7.1)
    fig.savefig(OUT / "dense_coupled_five_paper.pdf")
    fig.savefig(OUT / "dense_coupled_five_paper.png", dpi=320)
    plt.close(fig)
    (OUT / "all_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (OUT / "all_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"seeds": len(set(r["seed"] for r in rows)), "epsilon": 0.05,
               "tangent_steps": steps, "distance_range": [float(DISTANCES.min()), float(DISTANCES.max())],
               "closest_distance": {}}
    for case in CASES:
        sample = [r for r in rows if r["case"] == case and np.isclose(r["distance"], DISTANCES.min())]
        summary["closest_distance"][case] = {
            field: {"mean": float(np.mean([r[field] for r in sample])),
                    "std": float(np.std([r[field] for r in sample]))}
            for field in ("ntk_effective_rank", "cmrl_j_relative_error", "cmrl_ntk_relative_error")
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        selected_cases = (args.case,) if args.case else CASES
        selected_seeds = (args.seed,) if args.seed is not None else range(args.seeds)
        device = torch.device(args.device)
        for case in selected_cases:
            for seed in selected_seeds:
                run_job(case, seed, device, steps=args.steps)
    rows = collect(args.steps)
    expected = len(CASES) * args.seeds * len(DISTANCES)
    if len(rows) == expected:
        plot(rows, args.steps)
    else:
        print(f"Collected {len(rows)}/{expected} rows; checkpoints retained, plot deferred.")


if __name__ == "__main__":
    main()
