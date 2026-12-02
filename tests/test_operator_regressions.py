import pytest
import torch

from gentk.implicit import GlobalConstraint
from gentk.op_common import (
    JacobianOperator,
    LinearOperator,
    MatrixWrapper,
    Projector,
)
from gentk.utils.inverse_solve import neumann


def test_matrix_wrapper_batched_call_and_adjoint():
    torch.manual_seed(31)
    matrix = torch.randn(4, 3)
    operator = MatrixWrapper(matrix)
    batch = torch.randn(2, 5, 3)
    cotangent = torch.randn(2, 5, 4)

    torch.testing.assert_close(
        operator.batched_call(batch), batch @ matrix.T
    )
    torch.testing.assert_close(
        operator.batched_adjoint_call(cotangent), cotangent @ matrix
    )


def test_composed_matrix_wrapper_supports_multiple_batch_axes():
    torch.manual_seed(32)
    first = torch.randn(5, 4)
    second = torch.randn(4, 3)
    operator = MatrixWrapper(first) @ MatrixWrapper(second)
    batch = torch.randn(2, 7, 3)

    expected = (batch @ second.T) @ first.T
    torch.testing.assert_close(operator.batched_call(batch), expected)


def test_nonsymmetric_projector_composes_without_tensor_truth_error():
    torch.manual_seed(33)
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)
    operator = Projector(x, y)

    assert operator.self_adjoint is False
    combined = operator + operator
    probe = torch.randn(2, 3)
    torch.testing.assert_close(combined(probe), 2 * operator(probe))


def test_linear_operator_arithmetic_rejects_nonlinear_overloads():
    torch.manual_seed(331)
    operator = MatrixWrapper(torch.randn(3, 3))
    probe = torch.randn(3)
    cotangent = torch.randn(3)

    scaled = 2.5 * operator
    torch.testing.assert_close(scaled(probe), 2.5 * operator(probe))
    torch.testing.assert_close(
        scaled.adjoint_call(cotangent),
        2.5 * operator.adjoint_call(cotangent),
    )

    for nonlinear in (
        lambda: operator + 1,
        lambda: operator * operator,
        lambda: operator / operator,
    ):
        with pytest.raises(TypeError):
            nonlinear()


def test_flattened_pytree_jacobian_preserves_calls_and_batching():
    torch.manual_seed(34)
    params = {
        "weight": torch.randn(2, 3),
        "bias": torch.randn(2),
    }
    x = torch.randn(3)

    def call(tpl):
        active = tpl[0]
        return active["weight"] @ x + active["bias"]

    operator = JacobianOperator(call, (params,))
    flat = operator.flatten()
    direction = torch.randn(operator.shape_in.numel())
    cotangent = torch.randn(operator.shape_out.numel())

    structured = operator.shape_in.unflatten_value(direction)
    expected = operator.shape_out.flatten_value(operator(structured))
    torch.testing.assert_close(flat(direction), expected)
    torch.testing.assert_close(
        flat.adjoint_call(cotangent),
        operator.shape_in.flatten_value(operator.adjoint_call(cotangent)),
    )

    directions = torch.randn(4, operator.shape_in.numel())
    cotangents = torch.randn(4, operator.shape_out.numel())
    torch.testing.assert_close(
        flat.batched_call(directions),
        torch.stack([flat(value) for value in directions]),
    )
    torch.testing.assert_close(
        flat.batched_adjoint_call(cotangents),
        torch.stack([flat.adjoint_call(value) for value in cotangents]),
    )


def test_global_constraint_forwards_solver_kwargs_to_all_derived_operators():
    torch.manual_seed(35)
    state_matrix = torch.eye(3)
    param_matrix = torch.randn(3, 2)
    state = torch.zeros(3)
    params = torch.zeros(2)
    constraint = GlobalConstraint(
        lambda tpl: tpl[0],
        (state, params),
        jacobians={
            "state": MatrixWrapper(state_matrix),
            "param": MatrixWrapper(param_matrix),
        },
    )
    solver_kwargs = {"max_iter": 1, "tol": 0.0, "early_stop": False}

    probe_state = torch.randn(3)
    probe_param = torch.randn(2)
    torch.testing.assert_close(
        constraint.greens(**solver_kwargs)(probe_state), probe_state
    )
    torch.testing.assert_close(
        constraint.ntk(**solver_kwargs)(probe_state),
        param_matrix @ param_matrix.T @ probe_state,
    )
    torch.testing.assert_close(
        constraint.fim(**solver_kwargs)(probe_param),
        param_matrix.T @ param_matrix @ probe_param,
    )


class _IdentityWithBadBatch(LinearOperator):
    def __init__(self, size):
        super().__init__(
            (size,),
            (size,),
            self_adjoint=True,
            batch_call=lambda batch: -1000 * batch,
        )

    def _matvec(self, value):
        return value


def test_inverse_has_independent_kwargs_and_batches_the_solver():
    operator = _IdentityWithBadBatch(4)
    first = operator.inverse()
    second = operator.inverse()
    first.solver_kwargs["max_iter"] = 7
    assert "max_iter" not in second.solver_kwargs

    inverse = operator.inverse(
        solver_kwargs={"max_iter": 1, "early_stop": False}
    )
    batch = torch.randn(2, 3, 4)
    torch.testing.assert_close(inverse.batched_call(batch), batch)
    torch.testing.assert_close(inverse.batched_adjoint_call(batch), batch)


def test_neumann_warns_on_nonconvergence_and_handles_zero_iterations():
    operator = MatrixWrapper(torch.zeros(2, 2))
    rhs = torch.ones(2)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result, iterations = neumann(operator, rhs, max_iter=2)
    assert iterations == 2
    torch.testing.assert_close(result, 3 * rhs)

    with pytest.warns(RuntimeWarning, match="0 iterations"):
        result, iterations = neumann(operator, rhs, max_iter=0)
    assert iterations == 0
    torch.testing.assert_close(result, rhs)


def test_matrix_wrapper_preserves_double_dtype():
    matrix = torch.randn(4, 3, dtype=torch.float64)
    operator = MatrixWrapper(matrix)
    probe = torch.randn(3, dtype=torch.float64)

    assert operator.W.dtype == torch.float64
    assert operator(probe).dtype == torch.float64
    assert operator.full_matrix().dtype == torch.float64
    torch.testing.assert_close(operator.full_matrix(), matrix)
