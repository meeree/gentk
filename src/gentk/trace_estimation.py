"""Randomized metrics for matrix-free operators."""

from numbers import Integral

import torch

__all__ = ["op_alignment", "trace_hupp_op"]


def _probe_count(nsamp, minimum=1):
    if not isinstance(nsamp, Integral) or nsamp < minimum:
        raise ValueError(f"nsamp must be an integer >= {minimum}")
    return int(nsamp)


def _value_dtype(value):
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            return value.dtype
        return None
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (tuple, list)):
        values = value
    else:
        return None
    for item in values:
        dtype = _value_dtype(item)
        if dtype is not None:
            return dtype
    return None


def _operator_dtype(op, seen=None):
    """Find probe dtype from a small operator graph, with a safe fallback."""
    seen = set() if seen is None else seen
    if id(op) in seen:
        return torch.get_default_dtype()
    seen.add(id(op))

    dtype = getattr(op, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    for name in ("W", "active", "primals"):
        dtype = _value_dtype(getattr(op, name, None))
        if dtype is not None:
            return dtype
    for name in ("op", "op1", "op2"):
        child = getattr(op, name, None)
        if child is not None:
            return _operator_dtype(child, seen)
    return torch.get_default_dtype()


@torch.no_grad()
def trace_hupp_op(operator, nsamp=21):
    """Estimate the trace with Hutch++ using ``nsamp`` operator products.

    ``nsamp`` must be a multiple of three: one third of the budget constructs
    the range, and the other two thirds form the residual correction.
    """
    nsamp = _probe_count(nsamp, minimum=3)
    if nsamp % 3:
        raise ValueError("nsamp must be divisible by three for Hutch++")

    flat = operator.flatten()
    dimension = flat.shape_in.numel()
    if flat.shape_out.numel() != dimension:
        raise ValueError("trace_hupp_op requires a square operator")

    count = nsamp // 3
    dtype = _operator_dtype(flat)
    probes = lambda: (
        2
        * torch.randint(0, 2, (dimension, count), device=flat.dev).to(dtype)
        - 1
    )
    range_probe, residual_probe = probes(), probes()
    call = lambda columns: flat.batched_call(columns.mT).mT

    basis = torch.linalg.qr(call(range_probe), mode="reduced")[0]
    residual = residual_probe - basis @ (basis.mH @ residual_probe)
    return torch.trace(basis.mH @ call(basis)) + (
        torch.trace(residual.mH @ call(residual)) / count
    )


@torch.no_grad()
def op_alignment(operator_a, operator_b, nsamp=20, full_output=False):
    """Estimate Frobenius cosine similarity with orthogonal probes."""
    a, b = operator_a.flatten(), operator_b.flatten()
    if a.shape_in.numel() != b.shape_in.numel():
        raise ValueError("Aligned operators must have matching input sizes")
    if a.shape_out.numel() != b.shape_out.numel():
        raise ValueError("Aligned operators must have matching output sizes")

    dimension = a.shape_in.numel()
    count = min(dimension, _probe_count(nsamp))
    probes = torch.randn(
        dimension,
        count,
        device=a.dev,
        dtype=_operator_dtype(a),
    )
    basis = torch.linalg.qr(probes, mode="reduced")[0]
    scaled = (dimension / count) ** 0.5 * basis
    image_a = a.batched_call(scaled.mT).mT
    image_b = b.batched_call(scaled.mT).mT

    numerator = torch.cumsum((image_a.conj() * image_b).real.sum(0), 0)
    norm_a = torch.cumsum(image_a.abs().square().sum(0), 0)
    norm_b = torch.cumsum(image_b.abs().square().sum(0), 0)
    estimate = numerator / (norm_a * norm_b).sqrt()
    return estimate if full_output else estimate[-1].item()
