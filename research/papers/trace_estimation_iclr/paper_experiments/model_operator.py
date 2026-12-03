"""Canonical parameter-Jacobian construction shared by paper models."""

from __future__ import annotations

from torch.func import functional_call

from gentk import JacobianOperator


def parameter_jacobian(model, inputs, output_name):
    parameters = {
        name: value.detach().clone().requires_grad_(True)
        for name, value in model.named_parameters()
    }
    buffers = {
        name: value.detach().clone() for name, value in model.named_buffers()
    }

    def parameter_to_state(tree):
        return functional_call(model, (tree[0], buffers), (inputs,))

    operator = JacobianOperator(
        parameter_to_state,
        (parameters,),
        argnums=0,
        names=("theta", output_name),
        dev=inputs.device,
    )
    operator.dtype = inputs.dtype
    return operator, parameter_to_state((parameters,)), parameters
