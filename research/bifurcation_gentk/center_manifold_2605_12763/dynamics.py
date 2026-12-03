"""Shared finite autonomous tanh dynamics for paper-specific generators."""

from __future__ import annotations

import torch


def tanh_step(weight: torch.Tensor, state: torch.Tensor, bias: torch.Tensor):
    return torch.tanh(state) @ weight.T + bias


def tanh_rollout(
    weight: torch.Tensor, initial: torch.Tensor, steps: int, bias: torch.Tensor,
):
    state = initial
    states = []
    for _ in range(steps):
        state = tanh_step(weight, state, bias)
        states.append(state)
    return torch.stack(states, dim=1)
