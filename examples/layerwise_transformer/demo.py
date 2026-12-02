"""Exact depth-causal Green operator on a tiny transformer-like chain."""

from __future__ import annotations

from pprint import pprint

import torch

from gentk.layerwise_green import (
    LayerwiseGreenOperator,
    LinearizedLayer,
)
from gentk.op_common import validate_operator_adjoint


def _make_layer(weight: torch.Tensor, bias: torch.Tensor):
    """Return a residual layer with causal token mixing."""

    def layer(hidden: torch.Tensor) -> torch.Tensor:
        token_prefix = torch.cumsum(hidden, dim=1)
        positions = torch.arange(
            1,
            hidden.shape[1] + 1,
            dtype=hidden.dtype,
            device=hidden.device,
        ).view(1, -1, 1)
        causal_context = token_prefix / positions
        update = torch.tanh(hidden @ weight.T + bias + 0.15 * causal_context)
        return hidden + 0.35 * update

    return layer


def run_demo(seed: int = 19) -> dict[str, float | int | tuple[int, ...]]:
    """Build and validate an exact Green operator along network depth."""

    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    batch, tokens, features, depth = 1, 4, 3, 3
    state = torch.randn(batch, tokens, features, generator=generator, dtype=dtype)

    layers = []
    for index in range(depth):
        raw_weight = torch.randn(
            features, features, generator=generator, dtype=dtype
        )
        weight = 0.25 * raw_weight / raw_weight.norm()
        bias = 0.05 * torch.randn(features, generator=generator, dtype=dtype)
        call = _make_layer(weight, bias)
        layers.append(LinearizedLayer(call, state, name=f"block_{index}"))
        state = call(state).detach()

    propagator = LayerwiseGreenOperator(layers, final_state=state)
    state_jacobian = propagator.constraint_jacobian()

    drive = torch.randn(
        propagator.shape_in.as_tuple(), generator=generator, dtype=dtype
    )
    response = propagator(drive)
    inverse_error = float(
        (state_jacobian(response) - drive).norm() / drive.norm()
    )
    adjoint_error = validate_operator_adjoint(propagator, seed=seed + 1)

    late_drive = torch.zeros_like(drive)
    late_drive[2] = torch.randn(
        batch, tokens, features, generator=generator, dtype=dtype
    )
    late_response = propagator(late_drive)
    backward_depth_leak = float(late_response[:2].abs().max())

    impulse_energy = propagator.impulse_energy(
        source_layer=0,
        source_token=0,
        nsamp=4,
        seed=seed + 2,
    )
    downstream_impulse_energy = float(impulse_energy[1:].sum())

    return {
        "operator_shape": propagator.shape_in.as_tuple(),
        "depth": depth,
        "inverse_relative_error": inverse_error,
        "adjoint_relative_error": adjoint_error,
        "backward_depth_leak": backward_depth_leak,
        "downstream_impulse_energy": downstream_impulse_energy,
    }


def main() -> None:
    pprint(run_demo(), sort_dicts=False)


if __name__ == "__main__":
    main()
