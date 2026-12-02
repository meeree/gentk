"""Validate the implicit GeNTK factorization against direct differentiation."""

from __future__ import annotations

from pprint import pprint

import torch
from torch.func import functional_call

from gentk.architecture import BasicRNNCell
from gentk.op_common import GeneralOperator, JacobianOperator
from gentk.pytree_shape import ShapeSpec


def _rollout_with_parameters(
    cell: BasicRNNCell,
    parameters: dict[str, torch.Tensor],
    inputs: torch.Tensor,
) -> torch.Tensor:
    hidden = torch.zeros(
        inputs.shape[0],
        cell.hidden_size,
        dtype=inputs.dtype,
        device=inputs.device,
    )
    trajectory = []
    for time_index in range(inputs.shape[1]):
        hidden = functional_call(
            cell,
            parameters,
            (hidden, inputs[:, time_index]),
        )
        trajectory.append(hidden)
    return torch.stack(trajectory, dim=1)


def _direct_hidden_jacobian(
    cell: BasicRNNCell,
    parameters: dict[str, torch.Tensor],
    inputs: torch.Tensor,
) -> JacobianOperator:
    hidden = _rollout_with_parameters(cell, parameters, inputs)
    parameter_to_hidden = GeneralOperator(
        lambda tree: _rollout_with_parameters(cell, tree[0], inputs),
        ShapeSpec.from_tree((parameters,)),
        ShapeSpec.from_tree(hidden),
    )
    return JacobianOperator(
        parameter_to_hidden,
        (parameters,),
        argnums=0,
        names=("theta", "h"),
    )


def _dense_gentk(
    cell: BasicRNNCell,
    inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    parameters = {
        name: value.detach().clone().requires_grad_(True)
        for name, value in cell.named_parameters()
    }
    hidden = _rollout_with_parameters(cell, parameters, inputs).detach()
    constraint = cell.to_implicit(
        inputs,
        h=hidden,
        theta=parameters,
        jacobians="analytic",
    )
    factorized_ntk = constraint.ntk().full_matrix()
    direct_ntk = _direct_hidden_jacobian(
        cell, parameters, inputs
    ).gram().full_matrix()
    return factorized_ntk, direct_ntk, hidden


def _target_fraction(kernel: torch.Tensor, state_shape: torch.Size) -> float:
    target = torch.zeros(state_shape, dtype=kernel.dtype)
    target[:, -1, 0] = 1.0
    target = target.reshape(-1)
    numerator = target @ kernel @ target
    denominator = torch.trace(kernel) * torch.sum(target.square())
    return float((numerator / denominator.clamp_min(1e-15)).detach())


def run_demo(seed: int = 23) -> dict[str, float | int]:
    """Check factorization and contrast generic versus memory-aligned init."""

    torch.manual_seed(seed)
    # ``full_matrix`` builds a basis in the process default dtype (float32).
    # The problem is tiny, and single precision is ample for this smoke check.
    dtype = torch.get_default_dtype()
    inputs = torch.zeros(1, 4, 2, dtype=dtype)
    inputs[:, 0, 0] = 1.0
    inputs[:, 1, 1] = -0.5

    generic = BasicRNNCell(2, 3, bias=True, activation=torch.tanh).to(dtype=dtype)
    aligned = BasicRNNCell(2, 3, bias=True, activation=torch.tanh).to(dtype=dtype)
    aligned.load_state_dict(generic.state_dict())

    with torch.no_grad():
        generic.weight_hh.mul_(0.25)
        aligned.weight_hh.zero_()
        aligned.weight_hh.diagonal().copy_(torch.tensor([0.92, 0.20, 0.20], dtype=dtype))
        aligned.weight_ih.copy_(generic.weight_ih)

    factorized, direct, hidden = _dense_gentk(generic, inputs)
    relative_error = float(
        (factorized - direct).norm() / direct.norm().clamp_min(1e-15)
    )
    cosine = float(
        torch.sum(factorized * direct)
        / (
            factorized.norm() * direct.norm()
        ).clamp_min(1e-15)
    )

    aligned_kernel, _, aligned_hidden = _dense_gentk(aligned, inputs)
    generic_fraction = _target_fraction(factorized, hidden.shape)
    aligned_fraction = _target_fraction(aligned_kernel, aligned_hidden.shape)

    return {
        "state_dimension": direct.shape[0],
        "factorization_relative_error": relative_error,
        "factorization_cosine": cosine,
        "generic_target_fraction": generic_fraction,
        "memory_aligned_target_fraction": aligned_fraction,
    }


def main() -> None:
    pprint(run_demo(), sort_dicts=False)


if __name__ == "__main__":
    main()
