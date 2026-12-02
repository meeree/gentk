import torch

from kpflow.op_common import MatrixWrapper, Projector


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
