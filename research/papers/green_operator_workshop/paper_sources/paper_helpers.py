"""Minimal adapters for the trained multitask RNN used in the workshop paper.

This file keeps the paper-specific recurrent dynamics local while delegating
all general operator machinery to :mod:`gentk`.  It replaces two much larger
legacy continuation scripts that were imported only for checkpoint loading and
the hidden-trajectory Green operator.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from gentk.implicit import GlobalConstraint
from gentk.op_common import LinearOperator

try:  # Support both ``python analyze_...py`` and package imports.
    from .model import LeakyRNN, activation_derivative
except ImportError:  # pragma: no cover - exercised by the paper notebook/CLI.
    from model import LeakyRNN, activation_derivative


HERE = Path(__file__).resolve().parent
RUN_NAME = "all_tasks_softplus_randortho_tfstyle_bs128_seed1"


def resolve_run_dir(path=None):
    """Return the external run directory configured for paper reproduction."""
    if path is not None:
        return Path(path).expanduser().resolve()
    configured = os.environ.get("GENTK_GREEN_RUN_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return HERE / "runs" / RUN_NAME


DEFAULT_CHECKPOINT = resolve_run_dir() / "checkpoints" / "snapshot_0680000.pt"


def infer_run_dir(checkpoint):
    path = Path(checkpoint).expanduser().resolve()
    return path.parent.parent if path.parent.name == "checkpoints" else path.parent


def make_model(hp, state, device):
    """Rebuild the exact leaky RNN architecture stored in a checkpoint."""
    model = LeakyRNN(
        hp["n_input"],
        hp["n_rnn"],
        hp["n_output"],
        hp["alpha"],
        sigma_rec=hp["sigma_rec"],
        activation=hp["activation"],
        w_rec_init=hp["w_rec_init"],
        w_rec_coeff=hp["w_rec_coeff"],
        seed=hp.get("seed", 0),
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def load_checkpoint(path, device):
    """Load a historical paper checkpoint without continuation dependencies."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Multitask checkpoint not found: {path}. Set GENTK_GREEN_RUN_DIR "
            "to the run directory documented in ../README.md."
        )
    try:
        state = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch releases before ``weights_only`` was added.
        state = torch.load(path, map_location=device)
    hp = dict(state["hp"])
    hp["rng"] = np.random.RandomState(int(hp.get("seed", 0)) + 91000)
    model = make_model(hp, state, device)
    return state, hp, model


@torch.no_grad()
def rollout_hidden(model, x_np, device):
    """Return the time-major hidden trajectory and tensor input."""
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    _, h = model(x, noise=False, return_hidden=True)
    return h.detach().cpu().numpy(), x


def _shift_down_time(x):
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


def _shift_up_time(x):
    return torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)


class LeakyRNNGreenOperator(LinearOperator):
    """Exact causal recurrence for ``(D_h F)^{-1}`` along one trajectory."""

    def __init__(self, state_jacobian):
        self.state_jacobian = state_jacobian
        super().__init__(
            state_jacobian.shape_in,
            state_jacobian.shape_out,
            dev=state_jacobian.dev,
            dtype=state_jacobian.dtype,
        )

    def _matvec(self, source):
        jac = self.state_jacobian
        batch, horizon, hidden = source.shape
        response = []
        previous = source.new_zeros((batch, hidden))
        for time in range(horizon):
            previous = (
                source[:, time]
                + (1.0 - jac.alpha) * previous
                + jac.alpha * ((previous @ jac.w_rec) * jac.slope[:, time])
            )
            response.append(previous)
        return torch.stack(response, dim=1)

    def _rmatvec(self, source):
        jac = self.state_jacobian
        batch, horizon, hidden = source.shape
        response = [None] * horizon
        following = source.new_zeros((batch, hidden))
        for time in range(horizon - 1, -1, -1):
            if time == horizon - 1:
                following = source[:, time]
            else:
                following = (
                    source[:, time]
                    + (1.0 - jac.alpha) * following
                    + jac.alpha
                    * ((following * jac.slope[:, time + 1]) @ jac.w_rec.T)
                )
            response[time] = following
        return torch.stack(response, dim=1)

    def __str__(self):
        return "Green[D_hF LeakyRNN exact]"


class LeakyRNNStateJacobian(LinearOperator):
    """Structured ``D_h F`` for the paper's batch-first trajectory residual."""

    def __init__(self, h, theta, x, alpha, activation_name):
        self.alpha = float(alpha)
        self.w_rec = theta["w_rec"]
        h_previous = _shift_down_time(h)
        preactivation = (
            x @ theta["w_in"]
            + h_previous @ theta["w_rec"]
            + theta["b_rec"]
        )
        self.slope = activation_derivative(activation_name, preactivation)
        super().__init__(h.shape, h.shape, dev=h.device, dtype=h.dtype)

    def _matvec(self, perturbation):
        previous = _shift_down_time(perturbation)
        return (
            perturbation
            - (1.0 - self.alpha) * previous
            - self.alpha * ((previous @ self.w_rec) * self.slope)
        )

    def _rmatvec(self, cotangent):
        following = _shift_up_time(cotangent)
        following_slope = _shift_up_time(self.slope)
        return (
            cotangent
            - (1.0 - self.alpha) * following
            - self.alpha * ((following * following_slope) @ self.w_rec.T)
        )

    def inverse(self, solver="neumann", solver_kwargs=None):
        # The causal recurrence is the exact finite-horizon inverse; the solver
        # arguments are accepted for compatibility with GlobalConstraint.
        return LeakyRNNGreenOperator(self)

    def __str__(self):
        return "D_hF[LeakyRNN analytic]"


def hidden_trajectory_constraint(model, h_time_batch, x_time_batch):
    """Build the paper's implicit residual using the current GeNTK core."""
    h = h_time_batch.transpose(0, 1).contiguous()
    x = x_time_batch.transpose(0, 1).contiguous()
    theta = {
        "w_in": model.w_in.detach().to(h.device).requires_grad_(True),
        "w_rec": model.w_rec.detach().to(h.device).requires_grad_(True),
        "b_rec": model.b_rec.detach().to(h.device).requires_grad_(True),
    }
    alpha = float(model.alpha)

    def residual(primals):
        h_state, parameters, x_input = primals
        h_previous = _shift_down_time(h_state)
        preactivation = (
            x_input @ parameters["w_in"]
            + h_previous @ parameters["w_rec"]
            + parameters["b_rec"]
        )
        h_next = (1.0 - alpha) * h_previous + alpha * model.act(preactivation)
        return h_state - h_next

    primals = (h, theta, x)
    state_jacobian = lambda p: LeakyRNNStateJacobian(
        p[0], p[1], p[2], alpha, model.activation_name
    )
    constraint = GlobalConstraint(
        residual,
        primals,
        state_idx=0,
        param_idx=1,
        jacobians={"state": state_jacobian},
        dev=h.device,
        dtype=h.dtype,
    )
    return constraint, primals
