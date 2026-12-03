"""Higher-order coverage for live-parameter Jacobian operators."""

import torch
from torch import nn
from torch.func import functional_call, jacrev

from gentk import JacobianOperator


def test_differentiable_jacobian_gram_matches_dense_value_and_gradient():
    torch.manual_seed(61)
    model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 2),).to(
        torch.float64
    )
    inputs = torch.randn(2, 2, dtype=torch.float64)
    parameters = dict(model.named_parameters())

    def output(tree):
        return functional_call(model, tree, (inputs,))

    operator = JacobianOperator(
        lambda primals: output(primals[0]),
        (parameters,),
        argnums=0,
        differentiable=True,
    ).gram()
    probe = torch.randn(2, 2, dtype=torch.float64)
    actual = operator(probe)
    actual_gradient = torch.autograd.grad(
        actual.square().sum(),
        tuple(parameters.values()),
        allow_unused=True,
        retain_graph=True,
    )

    dense_tree = jacrev(output)(parameters)
    dense_jacobian = torch.cat(
        [value.reshape(actual.numel(), -1) for value in dense_tree.values()], dim=1,
    )
    expected = (dense_jacobian @ dense_jacobian.mT) @ probe.reshape(-1)
    expected_gradient = torch.autograd.grad(
        expected.square().sum(), tuple(parameters.values()), allow_unused=True
    )

    torch.testing.assert_close(actual.reshape(-1), expected)
    cached = JacobianOperator(
        lambda primals: output(primals[0]), (parameters,), argnums=0,
    ).gram()
    torch.testing.assert_close(cached(probe).reshape(-1), expected.detach())
    nonzero = 0
    for actual_value, expected_value in zip(actual_gradient, expected_gradient):
        if expected_value is None:
            assert actual_value is None
            continue
        assert actual_value is not None
        torch.testing.assert_close(actual_value, expected_value)
        nonzero += int(torch.count_nonzero(actual_value) > 0)
    assert nonzero >= 3
