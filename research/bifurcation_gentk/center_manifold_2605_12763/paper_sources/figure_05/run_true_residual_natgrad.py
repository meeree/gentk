"""Loss-matched residual Gauss--Newton rank-1/rank-3 correction.

Unlike ``run_autonomous_low_rank_natgrad.py``, this runner builds the operator
from the full 2,048-coordinate readout residual and recomputes its leading
parameter-space modes every update.  Matrix-free orthogonal iteration is run
to a recorded residual tolerance.  Damping and the SGD complement outside the
retained subspace remain explicit.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp, vjp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autonomous_low_rank_natgrad import tensor_digest  # noqa: E402
from train_original import rollout  # noqa: E402
from randomized_trajectory_spectrum import (  # noqa: E402
    randomized_svd, spectrum_rows)


CANONICAL = Path("data/paired_motifs_autonomous_ic_2d_n64_T32_seed0")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--rank", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--steps", type=int, default=240_001)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--damping", type=float, default=0.1)
    parser.add_argument("--eigensolver-tolerance", type=float, default=1e-5)
    parser.add_argument("--eigensolver-max-iterations", type=int, default=12)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--spectral-steps", type=int, nargs="*", default=[])
    parser.add_argument("--spectral-rank", type=int, default=5)
    parser.add_argument("--spectral-oversample", type=int, default=5)
    parser.add_argument("--spectral-power-iterations", type=int, default=1)
    parser.add_argument("--canonical-run", type=Path, default=CANONICAL)
    return parser.parse_args()


def split(vector, W, b):
    count = W.numel()
    return vector[:count].view_as(W), vector[count:].view_as(b)


def leading_modes(residual_function, W, b, rank, initial, tolerance, maximum):
    residual, vjp_function = vjp(residual_function, W, b)
    dimension = residual.numel()
    scale = 2.0 / dimension

    def multiply(vector):
        dW, db = split(vector, W, b)
        _, tangent = jvp(residual_function, (W, b), (dW, db))
        gW, gb = vjp_function(tangent)
        return scale * torch.cat((gW.reshape(-1), gb.reshape(-1)))

    V = torch.linalg.qr(initial, mode="reduced").Q
    residual_error = float("inf")
    eigenvalues = torch.zeros(rank, device=W.device, dtype=W.dtype)
    for iteration in range(1, maximum + 1):
        GV = torch.stack([
            multiply(V[:, index]) for index in range(V.shape[1])], 1)
        rayleigh = .5 * (V.T @ GV + GV.T @ V)
        values, rotation = torch.linalg.eigh(rayleigh)
        order = torch.argsort(values, descending=True)
        values = values[order].clamp_min(0)
        rotation = rotation[:, order]
        V = V @ rotation
        GV = GV @ rotation
        denominator = values.abs().max().clamp_min(1e-30)
        top_V = V[:, :rank]
        top_GV = GV[:, :rank]
        eigenvalues = values[:rank]
        residual_error = float(
            (top_GV - top_V * eigenvalues[None, :]).norm() / denominator)
        if residual_error <= tolerance:
            break
        V = torch.linalg.qr(GV, mode="reduced").Q
    return (
        residual, vjp_function, top_V.detach(), eigenvalues.detach(),
        V.detach(),
        iteration, residual_error)


def save_model(path, step, W, b, values, config):
    torch.save({
        "step": int(step), "W": W.detach().cpu(), "b": b.detach().cpu(),
        **{key: float(value) for key, value in values.items()},
        "config": config,
    }, path)


def main():
    args = parse_args()
    if args.damping <= 0:
        raise ValueError("damping must be positive")
    torch.manual_seed(0)
    np.random.seed(0)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    context = torch.load(
        args.canonical_run / "run_context.pt", map_location="cpu",
        weights_only=False)
    dtype = context["W_init"].dtype
    W = context["W_init"].to(device).clone()
    b = context.get(
        "b_init", torch.zeros(W.shape[0], dtype=dtype)).to(device).clone()
    h0 = context["h0"].to(device)
    target = context["target"].to(device)
    fp_mask = context["fp_mask"].to(device).bool()
    orbit_mask = context["orbit_mask"].to(device).bool()
    parameter_dimension = W.numel() + b.numel()
    generator = torch.Generator(device=device).manual_seed(10_000 + args.rank)
    search_rank = min(args.rank + 2, parameter_dimension)
    workspace = torch.randn(
        parameter_dimension, search_rank, generator=generator,
        dtype=dtype, device=device)

    config = {
        **vars(args),
        "output_dir": str(output), "canonical_run": str(args.canonical_run),
        "seed": 0, "n": int(W.shape[0]), "T": int(target.shape[1]),
        "batch_size": int(h0.shape[0]), "residual_dimension": int(
            h0.shape[0] * target.shape[1] * 2),
        "operator": "(2/M) J_residual^T J_residual",
        "metric_refresh": "every update",
        "eigensolver_search_rank": search_rank,
        "update": (
            "delta*(G_rank+delta I)^(-1) gradient; SGD gradient retained "
            "outside the leading residual-GN subspace"),
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    torch.save({**context, "true_residual_natgrad_config": config},
               output / "run_context.pt")
    fields = [
        "step", "loss", "loss_fp", "loss_orbit", "rho_W",
        "gradient_norm", "corrected_gradient_norm", "correction_norm",
        "GN_eigenvalue_1", "GN_eigenvalue_2", "GN_eigenvalue_3",
        "eigensolver_iterations", "eigensolver_residual", "elapsed_s",
    ]
    with (output / "training_log.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()
    spectrum_fields = None
    previous_spectral_left = None
    spectral_steps = set(args.spectral_steps)

    best = (float("inf"), -1, None, None)
    initial = None
    start = time.time()
    for step in range(args.steps):
        W = W.detach().requires_grad_(True)
        b = b.detach().requires_grad_(True)

        def residual_function(W_arg, b_arg):
            return (
                rollout(W_arg, h0, target.shape[1], b=b_arg)[:, :, :2]
                - target[:, :, :2]).reshape(-1)

        residual, vjp_function, modes, eigenvalues, workspace, iterations, error = (
            leading_modes(
                residual_function, W, b, args.rank, workspace,
                args.eigensolver_tolerance,
                args.eigensolver_max_iterations))
        gW, gb = vjp_function((2.0 / residual.numel()) * residual)
        gradient = torch.cat((gW.reshape(-1), gb.reshape(-1)))
        projection = modes.T @ gradient
        gain = args.damping / (eigenvalues + args.damping)
        corrected_gradient = gradient + modes @ ((gain - 1) * projection)
        delta = -args.lr * corrected_gradient
        dW, db = split(delta, W, b)

        shaped = residual.view(h0.shape[0], target.shape[1], 2)
        per = shaped.square().mean((1, 2))
        fp = per[fp_mask].mean()
        orbit = per[orbit_mask].mean()
        loss = .5 * fp + .5 * orbit
        value = float(loss)
        if step in spectral_steps:
            spectral = randomized_svd(
                residual_function, W, b, rank=args.spectral_rank,
                oversample=args.spectral_oversample,
                power_iterations=args.spectral_power_iterations,
                seed=50_000 + step)
            rows = spectrum_rows(
                spectral, step, fp_mask, orbit_mask,
                previous_left=previous_spectral_left,
                condition=f"true residual rank {args.rank}", loss=value)
            spectrum_fields = list(rows[0])
            spectrum_path = output / "randomized_trajectory_spectrum.csv"
            write_header = not spectrum_path.exists()
            with spectrum_path.open(
                    "a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=spectrum_fields)
                if write_header:
                    writer.writeheader()
                writer.writerows(rows)
            previous_spectral_left = spectral["left_vectors"]
            print(
                f"spectrum step {step}: top-5 GN eigenvalues "
                f"{[float(row['GN_eigenvalue_2_over_M']) for row in rows]}",
                flush=True)
        if initial is None:
            initial = value
        values = {"loss": value, "loss_fp": float(fp), "loss_orbit": float(orbit)}
        if value < best[0]:
            best = (value, step, W.detach().cpu().clone(), b.detach().cpu().clone())
            save_model(output / "model_best.pt", step, W, b, values, config)
        if step % args.log_interval == 0 or step == args.steps - 1:
            rho = float(torch.linalg.eigvals(W.detach().float()).abs().max().cpu())
            eig = eigenvalues.detach().cpu().numpy()
            row = {
                "step": step, **values, "rho_W": rho,
                "gradient_norm": float(gradient.norm()),
                "corrected_gradient_norm": float(corrected_gradient.norm()),
                "correction_norm": float((corrected_gradient - gradient).norm()),
                "GN_eigenvalue_1": eig[0] if len(eig) else np.nan,
                "GN_eigenvalue_2": eig[1] if len(eig) > 1 else np.nan,
                "GN_eigenvalue_3": eig[2] if len(eig) > 2 else np.nan,
                "eigensolver_iterations": iterations,
                "eigensolver_residual": error,
                "elapsed_s": time.time() - start,
            }
            with (output / "training_log.csv").open(
                    "a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=fields).writerow(row)
        if step % 1000 == 0:
            print(
                f"true GN rank {args.rank} step {step:7d} | "
                f"loss {value:.6g} | eig residual {error:.2e} "
                f"({iterations} iterations) | "
                f"{(time.time() - start) / 60:.1f}m", flush=True)
        with torch.no_grad():
            W = W + dW
            b = b + db

    save_model(output / "model_last.pt", args.steps - 1, W, b, values, config)
    torch.save({
        "step": int(best[1]), "W": best[2], "b": best[3],
        "loss": float(best[0]), "config": config,
    }, output / "model_final.pt")
    summary = {
        "rank": args.rank, "training_updates": args.steps,
        "best_step": int(best[1]), "best_loss": float(best[0]),
        "last_loss": value, "initial_loss": initial,
        "initial_W_sha256": tensor_digest(context["W_init"]),
        "initial_h0_sha256": tensor_digest(context["h0"]),
        "target_sha256": tensor_digest(context["target"]),
        "elapsed_seconds": time.time() - start,
        "metric": "full trajectory-residual Gauss-Newton",
        "metric_recomputed_every_update": True,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
