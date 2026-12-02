import torch

from kpflow.op_common import MatrixWrapper, Projector


def test_exact_partial_trace_of_rank_one_tensor_operator():
    torch.manual_seed(7)
    m, n = 4, 5
    x = torch.randn(m, n)
    y = torch.randn(m, n)
    op = Projector(x, y)

    trace_n = op.partial_trace_exact(1).full_matrix()
    trace_m = op.partial_trace_exact(0).full_matrix()

    torch.testing.assert_close(trace_n, y @ x.T)
    torch.testing.assert_close(trace_m, y.T @ x)


def test_exact_partial_mean_and_batched_call():
    torch.manual_seed(8)
    m, n = 3, 4
    x = torch.randn(m, n)
    y = torch.randn(m, n)
    op = Projector(x, y)
    reduced = op.partial_avg_exact(1)
    q = torch.randn(6, m, 1)

    got = reduced.batched_call(q)
    expected = q.squeeze(-1) @ (y @ x.T).T / n
    torch.testing.assert_close(got.reshape(6, m), expected)


def test_legacy_partial_trace_is_all_ones_contraction():
    torch.manual_seed(9)
    m, n = 3, 4
    x = torch.randn(m, n)
    y = torch.randn(m, n)
    op = Projector(x, y)

    legacy = op.partial_trace(1).full_matrix()
    expected = y.sum(1)[:, None] @ x.sum(1)[None, :]
    exact = y @ x.T

    torch.testing.assert_close(legacy, expected)
    assert not torch.allclose(legacy, exact, atol=1e-3, rtol=1e-3)


def test_exact_partial_trace_of_dense_tensor_operator():
    torch.manual_seed(10)
    m, n = 3, 2
    dense = torch.randn(m * n, m * n)
    op = MatrixWrapper(dense).reshape((m, n), (m, n))
    got = op.partial_trace_exact(1).full_matrix()
    blocks = dense.reshape(m, n, m, n)
    expected = torch.einsum("iaja->ij", blocks)
    torch.testing.assert_close(got, expected)


def test_stochastic_partial_trace_converges_and_has_correct_adjoint():
    torch.manual_seed(11)
    m, n = 3, 4
    dense = torch.randn(m * n, m * n)
    op = MatrixWrapper(dense).reshape((m, n), (m, n))
    estimated = op.partial_trace_estimate(1, nsamp=4096, seed=12)
    exact = op.partial_trace_exact(1).full_matrix()
    got = estimated.full_matrix()
    rel = torch.linalg.norm(got - exact) / torch.linalg.norm(exact)
    assert rel < 0.08

    q = torch.randn(m, 1)
    y = torch.randn(m, 1)
    lhs = (estimated(q) * y).sum()
    rhs = (q * estimated.adjoint_call(y)).sum()
    torch.testing.assert_close(lhs, rhs, atol=5e-5, rtol=5e-5)
