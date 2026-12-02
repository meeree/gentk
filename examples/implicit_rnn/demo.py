"""Small, deterministic tour of the implicit recurrent operator API.

Run from the repository root with::

    python -m examples.implicit_rnn.demo

The example stays deliberately small enough for a CPU.  Every derivative is
applied matrix-free; ``full_matrix`` is never used.
"""

from __future__ import annotations

from pprint import pprint

import torch

from gentk.architecture import BasicRNNCell
from gentk.op_common import validate_operator_adjoint


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    scale = expected.norm().clamp_min(torch.finfo(expected.dtype).eps)
    return float(((actual - expected).norm() / scale).detach())


def run_demo(seed: int = 7) -> dict[str, float | int | tuple[int, ...]]:
    """Construct ``D_hF``, ``P``, ``K``, and the GeNTK for a tiny RNN."""

    torch.manual_seed(seed)
    dtype = torch.float64
    batch, time, input_size, hidden_size = 2, 5, 2, 3

    cell = BasicRNNCell(
        input_size,
        hidden_size,
        bias=True,
        activation=torch.tanh,
        dt=0.8,
    ).to(dtype=dtype)
    inputs = torch.randn(batch, time, input_size, dtype=dtype)
    hidden = cell.rollout(inputs).detach()

    constraint = cell.to_implicit(
        inputs,
        h=hidden,
        jacobians="analytic",
    )
    state_jacobian = constraint.state_jac()
    propagator = constraint.greens()
    parameter_jacobian = constraint.param_jac()
    parameter_gram = parameter_jacobian.gram()
    gentk = constraint.ntk()

    generator = torch.Generator().manual_seed(seed + 1)
    drive = torch.randn(hidden.shape, generator=generator, dtype=dtype)
    response = propagator(drive)
    inverse_error = _relative_error(state_jacobian(response), drive)

    adjoint_error = validate_operator_adjoint(propagator, seed=seed + 1)

    probe = torch.randn(hidden.shape, generator=generator, dtype=dtype)
    gentk_probe = gentk(probe)
    explicit_factorization = propagator(
        parameter_gram(propagator.adjoint_call(probe))
    )
    factorization_error = _relative_error(gentk_probe, explicit_factorization)
    quadratic_form = float(torch.sum(probe * gentk_probe).detach())

    return {
        "state_shape": tuple(hidden.shape),
        "parameter_count": sum(parameter.numel() for parameter in cell.parameters()),
        "inverse_relative_error": inverse_error,
        "adjoint_relative_error": adjoint_error,
        "factorization_relative_error": factorization_error,
        "propagation_gain": float((response.norm() / drive.norm()).detach()),
        "gentk_quadratic_form": quadratic_form,
    }


def main() -> None:
    results = run_demo()
    pprint(results, sort_dicts=False)


if __name__ == "__main__":
    main()
