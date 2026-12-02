import torch

from gentk.architecture import BasicRNN, BasicRNNCell, Model
from gentk.layerwise_green import validate_operator_adjoint


def _problem(dt=0.3):
    torch.manual_seed(21)
    cell = BasicRNNCell(2, 3, bias=True, dt=dt)
    x = torch.randn(2, 5, 2)
    h = cell.rollout(x)
    constraint = cell.to_implicit(x, h=h, jacobians="analytic")
    return cell, x, h, constraint


def test_analytic_rnn_jacobians_match_autograd_with_leak():
    cell, x, h, analytic = _problem()
    inferred = cell.to_implicit(x, h=h)
    torch.manual_seed(22)
    dh = torch.randn_like(h)
    dtheta = {name: torch.randn_like(value) for name, value in cell.named_parameters()}

    torch.testing.assert_close(
        analytic.state_jac()(dh), inferred.state_jac()(dh), rtol=2e-5, atol=2e-6
    )
    inferred_param = inferred.param_jac()(dtheta)
    analytic_param = analytic.param_jac()(dtheta)
    torch.testing.assert_close(
        analytic_param, inferred_param, rtol=2e-5, atol=2e-6
    )


def test_exact_rnn_green_is_two_sided_inverse_and_adjoint():
    _, _, h, constraint = _problem(dt=0.2)
    state_jacobian = constraint.state_jac()
    green = constraint.greens()
    torch.manual_seed(23)
    drive = torch.randn_like(h)
    tangent = torch.randn_like(h)

    torch.testing.assert_close(
        state_jacobian(green(drive)), drive, rtol=2e-5, atol=2e-6
    )
    torch.testing.assert_close(
        green(state_jacobian(tangent)), tangent, rtol=2e-5, atol=2e-6
    )
    assert validate_operator_adjoint(green, seed=24) < 2e-6


def test_global_constraint_ntk_is_psd_and_finite():
    _, _, h, constraint = _problem(dt=0.4)
    ntk = constraint.ntk()
    torch.manual_seed(25)
    probe = torch.randn_like(h)
    value = torch.sum(probe * ntk(probe))
    assert torch.isfinite(value)
    assert value >= -1e-5


def test_model_can_disable_only_recurrent_bias():
    model = Model(
        input_size=2,
        hidden_size=3,
        output_size=1,
        rnn=BasicRNN,
        bias=True,
        rnn_bias=False,
    )
    assert model.rnn.bias is False
    assert model.Wout.bias is not None


def test_equal_input_and_hidden_sizes_do_not_swap_recurrence_arguments():
    torch.manual_seed(26)
    cell = BasicRNNCell(3, 3, bias=False, dt=0.5)
    x = torch.randn(2, 4, 3)
    rollout = cell.rollout(x)

    previous = torch.zeros(2, 3)
    expected = []
    for t in range(x.shape[1]):
        previous = cell(previous, x[:, t])
        expected.append(previous)
    expected = torch.stack(expected, dim=1)

    torch.testing.assert_close(rollout, expected)


def test_time_major_rnn_builds_a_valid_canonical_implicit_constraint():
    torch.manual_seed(27)
    rnn = BasicRNN(2, 3, batch_first=False, dt=0.4)
    x = torch.randn(5, 2, 2)
    hidden, _ = rnn(x)

    constraint = rnn.to_implicit(x, h=hidden, jacobians="analytic")
    implicit_hidden, _, implicit_x = constraint.example_tuple_inp

    assert implicit_hidden.shape == (2, 5, 3)
    assert implicit_x.shape == (2, 5, 2)
    torch.testing.assert_close(implicit_hidden, hidden.swapaxes(0, 1))
    torch.testing.assert_close(implicit_x, x.swapaxes(0, 1))
    torch.testing.assert_close(
        constraint(constraint.example_tuple_inp),
        torch.zeros_like(implicit_hidden),
        rtol=1e-5,
        atol=1e-6,
    )
