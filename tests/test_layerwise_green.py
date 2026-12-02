import torch

from gentk.layerwise_green import (
    LayerwiseConstraintJacobian,
    LayerwiseGreenOperator,
    LinearizedLayer,
)
from gentk.op_common import validate_operator_adjoint


def _linear_problem(depth=3, width=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    matrices = [
        torch.randn(width, width, generator=generator) / width**0.5
        for _ in range(depth)
    ]
    primals = [torch.randn(width, generator=generator)]
    for matrix in matrices:
        primals.append(matrix @ primals[-1])
    layers = [
        LinearizedLayer(
            lambda x, matrix=matrix: matrix @ x,
            primals[index],
            name=f"A{index}",
        )
        for index, matrix in enumerate(matrices)
    ]
    return matrices, primals, layers


def _dense_constraint(matrices):
    depth = len(matrices)
    width = matrices[0].shape[0]
    dense = torch.zeros((depth + 1, width, depth + 1, width))
    identity = torch.eye(width)
    for layer in range(depth + 1):
        dense[layer, :, layer, :] = identity
    for layer, matrix in enumerate(matrices):
        dense[layer + 1, :, layer, :] = -matrix
    return dense.reshape((depth + 1) * width, (depth + 1) * width)


def test_layerwise_green_matches_dense_inverse():
    matrices, _, layers = _linear_problem()
    green = LayerwiseGreenOperator(layers)
    dense_green = torch.linalg.inv(_dense_constraint(matrices))
    drive = torch.randn(green.shape_in.as_tuple())
    expected = (dense_green @ drive.flatten()).reshape_as(drive)
    torch.testing.assert_close(green(drive), expected, rtol=2e-5, atol=2e-6)


def test_constraint_and_green_are_exact_inverses():
    _, _, layers = _linear_problem(seed=2)
    constraint = LayerwiseConstraintJacobian(layers)
    green = constraint.inverse_exact()
    drive = torch.randn(green.shape_in.as_tuple())
    tangent = torch.randn(green.shape_in.as_tuple())
    torch.testing.assert_close(
        constraint(green(drive)), drive, rtol=2e-5, atol=2e-6
    )
    torch.testing.assert_close(
        green(constraint(tangent)), tangent, rtol=2e-5, atol=2e-6
    )


def test_green_and_constraint_adjoints():
    _, _, layers = _linear_problem(seed=3)
    constraint = LayerwiseConstraintJacobian(layers)
    green = LayerwiseGreenOperator(layers)
    assert validate_operator_adjoint(constraint, seed=4) < 2e-6
    assert validate_operator_adjoint(green, seed=5) < 2e-6


def test_depth_causality():
    _, _, layers = _linear_problem(depth=4, seed=6)
    green = LayerwiseGreenOperator(layers)
    drive = torch.zeros(green.shape_in.as_tuple())
    source_layer = 3
    drive[source_layer] = torch.randn_like(drive[source_layer])
    response = green(drive)
    torch.testing.assert_close(
        response[:source_layer], torch.zeros_like(response[:source_layer])
    )
    torch.testing.assert_close(response[source_layer], drive[source_layer])


def test_impulse_energy_shape_and_upstream_zero():
    width = 5
    matrices = [torch.eye(width) * 0.5 for _ in range(3)]
    primals = [torch.zeros(1, 4, width) for _ in range(3)]
    layers = [
        LinearizedLayer(
            lambda x, matrix=matrix: x @ matrix.T,
            primals[index],
        )
        for index, matrix in enumerate(matrices)
    ]
    green = LayerwiseGreenOperator(layers)
    energy = green.impulse_energy(source_layer=2, source_token=1, nsamp=2)
    assert energy.shape == (4, 1, 4)
    torch.testing.assert_close(energy[:2], torch.zeros_like(energy[:2]))
