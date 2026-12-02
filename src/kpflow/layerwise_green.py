"""Exact matrix-free Green operators for depth-causal computation graphs.

For a sequence of differentiable maps ``h[l + 1] = f_l(h[l])``, define the
stacked residual constraint

``F[0] = h[0] - input`` and ``F[l + 1] = h[l + 1] - f_l(h[l])``.

Its state Jacobian is block lower-bidiagonal. This module applies both that
Jacobian and its inverse exactly using layer JVPs/VJPs. No dense Jacobian,
fixed-point solve, or Neumann truncation is required.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from .op_common import LinearOperator


TensorFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class LinearizedLayer:
    """A differentiable layer and the trajectory point linearized around."""

    call: TensorFn
    primal: torch.Tensor
    name: str = "layer"

    def __post_init__(self):
        if not torch.is_tensor(self.primal):
            raise TypeError("LinearizedLayer.primal must be a torch.Tensor")
        self.primal = self.primal.detach()

    @torch.no_grad()
    def jvp(self, tangent: torch.Tensor) -> torch.Tensor:
        """Apply ``Df(primal)`` without materializing ``Df``."""
        _, image = torch.func.jvp(self.call, (self.primal,), (tangent,))
        return image

    @torch.no_grad()
    def vjp(self, cotangent: torch.Tensor) -> torch.Tensor:
        """Apply ``Df(primal).T`` without materializing ``Df``."""
        _, pullback = torch.func.vjp(self.call, self.primal)
        return pullback(cotangent)[0]

    @torch.no_grad()
    def output(self) -> torch.Tensor:
        return self.call(self.primal)


class _DepthCausalBase(LinearOperator):
    """Shared validation for operators on ``[depth + 1, *state_shape]``."""

    # Transformer layers can be expensive or unsupported under an outer vmap.
    _vmap = False

    def __init__(
        self,
        layers: Sequence[LinearizedLayer],
        final_state: Optional[torch.Tensor] = None,
    ):
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("At least one linearized layer is required")

        state_shape = tuple(self.layers[0].primal.shape)
        device = self.layers[0].primal.device
        dtype = self.layers[0].primal.dtype
        for index, layer in enumerate(self.layers):
            if tuple(layer.primal.shape) != state_shape:
                raise ValueError(
                    f"Layer {index} has state shape {tuple(layer.primal.shape)}, "
                    f"expected {state_shape}"
                )
            if layer.primal.device != device or layer.primal.dtype != dtype:
                raise ValueError("All layer primals must share device and dtype")

        self.state_shape = state_shape
        self.depth = len(self.layers)
        self.dtype = dtype
        self.final_state = None if final_state is None else final_state.detach()
        stacked_shape = (self.depth + 1, *state_shape)
        super().__init__(stacked_shape, stacked_shape, dev=device, self_adjoint=False)

    @property
    def device(self) -> torch.device:
        return torch.device(self.dev)


class LayerwiseConstraintJacobian(_DepthCausalBase):
    """Matrix-free ``D_h F`` for a depth-causal residual constraint."""

    def _matvec(self, tangent: torch.Tensor) -> torch.Tensor:
        rows = [tangent[0]]
        for index, layer in enumerate(self.layers):
            rows.append(tangent[index + 1] - layer.jvp(tangent[index]))
        return torch.stack(rows, dim=0)

    def _rmatvec(self, cotangent: torch.Tensor) -> torch.Tensor:
        rows = [None] * (self.depth + 1)
        rows[self.depth] = cotangent[self.depth]
        for index in range(self.depth - 1, -1, -1):
            rows[index] = (
                cotangent[index]
                - self.layers[index].vjp(cotangent[index + 1])
            )
        return torch.stack(rows, dim=0)

    def inverse_exact(self) -> "LayerwiseGreenOperator":
        return LayerwiseGreenOperator(self.layers, final_state=self.final_state)

    def __str__(self) -> str:
        return (
            f"D_hF[depth-causal; depth={self.depth}; state={self.state_shape}]"
        )


class LayerwiseGreenOperator(_DepthCausalBase):
    """Exact inverse of :class:`LayerwiseConstraintJacobian`."""

    def _matvec(self, drive: torch.Tensor) -> torch.Tensor:
        states = [drive[0]]
        for index, layer in enumerate(self.layers):
            states.append(drive[index + 1] + layer.jvp(states[index]))
        return torch.stack(states, dim=0)

    def _rmatvec(self, cotangent: torch.Tensor) -> torch.Tensor:
        states = [None] * (self.depth + 1)
        states[self.depth] = cotangent[self.depth]
        for index in range(self.depth - 1, -1, -1):
            states[index] = (
                cotangent[index]
                + self.layers[index].vjp(states[index + 1])
            )
        return torch.stack(states, dim=0)

    def constraint_jacobian(self) -> LayerwiseConstraintJacobian:
        return LayerwiseConstraintJacobian(
            self.layers, final_state=self.final_state
        )

    def impulse_energy(
        self,
        source_layer: int,
        source_token: int,
        nsamp: int = 8,
        seed: int = 0,
        remove_instantaneous: bool = True,
    ) -> torch.Tensor:
        """Estimate response-block energy from one layer/token site.

        Rademacher probes span the final feature dimension. The result has
        shape ``[target_layer, batch, target_token]``.
        """
        if len(self.state_shape) != 3:
            raise ValueError(
                "impulse_energy expects state shape [batch, token, feature]"
            )
        batch, tokens, features = self.state_shape
        if not 0 <= source_layer <= self.depth:
            raise IndexError("source_layer is outside the stacked depth axis")
        if not 0 <= source_token < tokens:
            raise IndexError("source_token is outside the token axis")
        if nsamp <= 0:
            raise ValueError("nsamp must be positive")

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        energy = torch.zeros(
            (self.depth + 1, batch, tokens),
            device=self.device,
            dtype=self.layers[0].primal.dtype,
        )
        for _ in range(nsamp):
            probe = torch.zeros(
                self.shape_in.as_tuple(), device=self.device, dtype=energy.dtype
            )
            direction = torch.empty(
                (batch, features), device=self.device, dtype=energy.dtype
            )
            direction.bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            probe[source_layer, :, source_token, :] = direction
            response = self(probe)
            if remove_instantaneous:
                response = response.clone()
                response[source_layer, :, source_token, :] -= direction
            energy += response.square().mean(dim=-1)
        return energy / float(nsamp)

    def __str__(self) -> str:
        return (
            f"P=(D_hF)^-1[depth-causal; depth={self.depth}; "
            f"state={self.state_shape}]"
        )


def validate_operator_adjoint(op: LinearOperator, seed: int = 0) -> float:
    """Return the relative inner-product error for a matrix-free operator."""
    generator = torch.Generator(device=torch.device(op.dev))
    generator.manual_seed(seed)
    dtype = getattr(op, "dtype", torch.get_default_dtype())
    x = torch.randn(
        op.shape_in.as_tuple(), generator=generator, device=op.dev, dtype=dtype
    )
    y = torch.randn(
        op.shape_out.as_tuple(), generator=generator, device=op.dev, dtype=dtype
    )
    lhs = torch.sum(op(x) * y)
    rhs = torch.sum(x * op.adjoint_call(y))
    scale = lhs.abs() + rhs.abs() + 1.0
    return float(((lhs - rhs).abs() / scale).detach().cpu())
