import pytest
import torch

from gentk.op_common import MatrixWrapper
from gentk.trace_estimation import op_alignment, trace_hupp_op


def test_alignment_returns_scalar_or_cumulative_estimates():
    torch.manual_seed(41)
    operator = MatrixWrapper(torch.randn(5, 4))

    scalar = op_alignment(operator, operator, nsamp=20)
    cumulative = op_alignment(operator, operator, nsamp=20, full_output=True)

    assert scalar == pytest.approx(1.0, abs=1e-6)
    assert cumulative.shape == (4,)
    torch.testing.assert_close(cumulative, torch.ones_like(cumulative))


def test_hutchpp_validates_budget_and_preserves_dtype():
    operator = MatrixWrapper(
        torch.diag(torch.tensor([5.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    )
    for invalid in (2, 10):
        with pytest.raises(ValueError, match="nsamp"):
            trace_hupp_op(operator, nsamp=invalid)

    estimate = trace_hupp_op(operator, nsamp=12)
    assert estimate.dtype == torch.float64
    torch.testing.assert_close(estimate, torch.tensor(5.0, dtype=torch.float64))
