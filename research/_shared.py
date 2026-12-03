"""Small, shared building blocks for the paper reproductions.

This module deliberately contains only task generation and the generic bridge
from a PyTorch recurrent cell to :class:`gentk.GlobalConstraint`.  Paper-
specific training, metrics, and plotting stay with their paper entrypoints.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping, Optional, Union

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from gentk import GlobalConstraint, RecurrentCell


@dataclass(frozen=True)
class MemoryTaskConfig:
    """Durations and sampling controls for the Memory-Pro task family."""

    stimulus_steps: int = 30
    memory_steps: int = 30
    response_steps: int = 30
    context_steps: int = 0
    noise_std: float = 2**0.5 * 0.1
    amplitude: float = 1.0

    @property
    def task_steps(self) -> int:
        return self.stimulus_steps + self.memory_steps + self.response_steps

    @property
    def total_steps(self) -> int:
        return self.context_steps + self.task_steps


def seed_all(seed: int) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch and return a CPU task generator."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.Generator(device="cpu").manual_seed(seed)


def memory_task(
    samples: int,
    config: MemoryTaskConfig,
    *,
    anti: bool = False,
    delay: bool = False,
    task_index: Optional[int] = None,
    noise: bool = True,
    generator: Optional[torch.Generator] = None,
    device: Union[torch.device, str] = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Generate one member of the Memory/Delay x Pro/Anti task family.

    The first three channels exactly follow the paper code: fixation, cosine,
    and sine.  When ``task_index`` is supplied, four one-hot context channels
    are appended without duplicating a second task implementation.
    """

    if samples < 1:
        raise ValueError("samples must be positive")
    if task_index is not None and task_index not in range(4):
        raise ValueError("task_index must be one of 0, 1, 2, 3")

    task_steps = config.task_steps
    memory_start = config.stimulus_steps
    response_start = memory_start + config.memory_steps
    inputs = torch.zeros(samples, task_steps, 3, dtype=dtype)
    targets = torch.zeros_like(inputs)

    inputs[:, :response_start, 0] = 1.0
    targets[:, :, 0] = inputs[:, :, 0]
    angles = torch.arange(samples, dtype=dtype) % 10
    angles = angles * (torch.pi / 5)
    cosine = config.amplitude * torch.cos(angles)
    sine = config.amplitude * torch.sin(angles)

    stimulus_slice = slice(None) if delay else slice(0, memory_start)
    inputs[:, stimulus_slice, 1] = cosine[:, None]
    inputs[:, stimulus_slice, 2] = sine[:, None]
    sign = -1.0 if anti else 1.0
    targets[:, response_start:, 1] = sign * cosine[:, None]
    targets[:, response_start:, 2] = sign * sine[:, None]

    if config.context_steps:
        context = torch.zeros(samples, config.context_steps, 3, dtype=dtype)
        context[:, :, 0] = 1.0
        inputs = torch.cat((context, inputs), dim=1)
        targets = torch.cat((context, targets), dim=1)

    if task_index is not None:
        task_channels = torch.zeros(samples, inputs.shape[1], 4, dtype=dtype)
        task_channels[:, : config.context_steps, task_index] = 1.0
        inputs = torch.cat((inputs, task_channels), dim=-1)

    if noise and config.noise_std:
        noisy = torch.randn(
            inputs.shape,
            generator=generator,
            dtype=dtype,
        )
        # The archived multi-task generator first noised all three task-input
        # channels, then prepended and noised the context/task channels.  Once
        # the complete seven-channel input has been assembled this is exactly
        # full-tensor iid noise; restricting the first three channels to the
        # context interval silently removes sensory noise during training.
        inputs += config.noise_std * noisy

    return inputs.to(device), targets.to(device)


def mixed_memory_tasks(
    samples: int,
    config: MemoryTaskConfig,
    *,
    noise: bool = True,
    generator: Optional[torch.Generator] = None,
    device: Union[torch.device, str] = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Generate a balanced four-task Memory/Delay x Pro/Anti batch."""

    if samples < 4:
        raise ValueError("mixed_memory_tasks requires at least four samples")
    counts = [samples // 4] * 4
    for index in range(samples % 4):
        counts[index] += 1
    flags = ((False, False), (True, False), (False, True), (True, True))
    batches = [
        memory_task(
            count,
            config,
            anti=anti,
            delay=delay,
            task_index=index,
            noise=noise,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        for index, (count, (anti, delay)) in enumerate(zip(counts, flags))
    ]
    inputs = torch.cat([batch[0] for batch in batches], dim=0)
    targets = torch.cat([batch[1] for batch in batches], dim=0)
    labels = torch.cat(
        [torch.full((count,), index, device=device) for index, count in enumerate(counts)]
    )
    return inputs, targets, labels


def _cell_step(cell: nn.Module, theta: Mapping[str, torch.Tensor], h, x):
    if isinstance(cell, RecurrentCell):
        return functional_call(cell, theta, (h, x))
    return functional_call(cell, theta, (x, h))


def rollout_cell(
    cell: nn.Module,
    inputs: torch.Tensor,
    theta: Optional[Mapping[str, torch.Tensor]] = None,
    h0: Optional[torch.Tensor] = None,
):
    """Roll out a PyTorch RNN/GRU cell or a GeNTK ``RecurrentCell``."""

    theta = dict(cell.named_parameters()) if theta is None else theta
    if h0 is None:
        if isinstance(cell, RecurrentCell):
            h = cell.initial_state(inputs)
        else:
            h = inputs.new_zeros(inputs.shape[0], cell.hidden_size)
    else:
        h = h0
    states = []
    for time in range(inputs.shape[1]):
        h = _cell_step(cell, theta, h, inputs[:, time])
        states.append(h)
    return torch.stack(states, dim=1)


def recurrent_cell(module: nn.Module) -> nn.Module:
    """Expose a one-layer recurrent module through its cell API.

    PyTorch does not provide a view from ``nn.RNN``/``nn.GRU`` to their cell
    form.  The adapter shares the original Parameters rather than copying an
    implementation or a second parameter set.  Native GeNTK recurrent modules
    already own their canonical cell and are returned directly.
    """

    if hasattr(module, "cell") and isinstance(module.cell, RecurrentCell):
        return module.cell
    if isinstance(module, RecurrentCell):
        return module
    if isinstance(module, (nn.RNN, nn.GRU)) and (
        module.num_layers != 1 or module.bidirectional
    ):
        raise ValueError("recurrent_cell supports one unidirectional layer")
    if isinstance(module, nn.RNN):
        cell = nn.RNNCell(
            module.input_size,
            module.hidden_size,
            bias=module.bias,
            nonlinearity=module.nonlinearity,
        ).to(module.weight_ih_l0)
    elif isinstance(module, nn.GRU):
        cell = nn.GRUCell(
            module.input_size,
            module.hidden_size,
            bias=module.bias,
        ).to(module.weight_ih_l0)
    else:
        raise TypeError(
            "Expected a one-layer nn.RNN, nn.GRU, or gentk RecurrentCell; "
            "got {}".format(type(module).__name__)
        )

    cell.weight_ih = module.weight_ih_l0
    cell.weight_hh = module.weight_hh_l0
    if module.bias:
        cell.bias_ih = module.bias_ih_l0
        cell.bias_hh = module.bias_hh_l0
    return cell


def recurrent_constraint(
    cell: nn.Module,
    inputs: torch.Tensor,
    *,
    state: Optional[torch.Tensor] = None,
    theta: Optional[Mapping[str, torch.Tensor]] = None,
):
    """Represent a finite recurrent rollout with the canonical implicit API."""

    theta = dict(cell.named_parameters()) if theta is None else dict(theta)
    state = rollout_cell(cell, inputs, theta).detach() if state is None else state

    # RecurrentCell owns the canonical implicit adapter and, for BasicRNNCell,
    # its exact analytic Jacobians.  Keep the generic residual below only for
    # PyTorch RNNCell/GRUCell rather than duplicating core GeNTK logic here.
    if isinstance(cell, RecurrentCell):
        return cell.to_implicit(
            inputs,
            h=state,
            theta=theta,
            jacobians="analytic",
        )

    def residual(primals):
        hidden, parameters, values = primals
        previous = torch.cat(
            (torch.zeros_like(hidden[:, :1]), hidden[:, :-1]), dim=1
        )
        predicted = [
            _cell_step(cell, parameters, previous[:, time], values[:, time])
            for time in range(values.shape[1])
        ]
        return hidden - torch.stack(predicted, dim=1)

    return GlobalConstraint(
        residual,
        (state, theta, inputs),
        state_idx=0,
        param_idx=1,
        dev=str(inputs.device),
    )
