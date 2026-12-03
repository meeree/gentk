"""Estimator variants needed to interpret the paper's historical runs.

The maintained equal-thirds Hutch++ implementation is deliberately *not*
defined here.  Callers import :func:`gentk.trace_estimation.trace_hupp_op`
for that behavior.  The functions below capture experiment-specific variants
that generated older panels or the Pythia measurements in arXiv v2.
"""

from __future__ import annotations

from typing import Optional

import torch


def _rademacher(
    rows: int,
    columns: int,
    *,
    device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    return (
        2
        * torch.randint(0, 2, (rows, columns), device=device, generator=generator,).to(
            dtype
        )
        - 1
    )


def _column_call(
    flat_operator, columns: torch.Tensor, batch_size: Optional[int] = None,
) -> torch.Tensor:
    """Apply an operator to a matrix whose vectors are stored as columns."""

    rows = columns.mT
    if batch_size is None:
        return flat_operator.batched_call(rows).mT
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("operator action batch size must be a positive integer")
    return torch.cat(
        [
            flat_operator.batched_call(rows[start : start + batch_size])
            for start in range(0, rows.shape[0], batch_size)
        ],
        dim=0,
    ).mT


def _squared_image_norm(
    flat_operator,
    columns: torch.Tensor,
    batch_size: Optional[int] = None,
    accumulate64: bool = False,
) -> torch.Tensor:
    images = _column_call(flat_operator, columns, batch_size).mT
    if not accumulate64:
        return images.abs().square().sum()
    accumulation = torch.complex128 if images.is_complex() else torch.float64
    return images.to(accumulation).abs().square().sum()


def _panel_m6_counts(nsamp: int):
    sketch_count = nsamp // 6
    residual_count = (nsamp - sketch_count) // 2
    sketch_count += (nsamp - sketch_count) % 2
    return sketch_count, residual_count


def _pythia_m6_counts(nsamp: int):
    sketch_count = nsamp // 6
    return sketch_count, (nsamp - sketch_count) // 2


def _hutchpp_split(
    operator,
    sketch_count: int,
    residual_count: int,
    generator: Optional[torch.Generator],
    residual_generator: Optional[torch.Generator] = None,
    batch_size: Optional[int] = None,
    accumulate64: bool = False,
) -> torch.Tensor:
    """Shared Hutch++ engine; wrappers own the scientific budget semantics."""

    flat = operator.flatten()
    dimension = flat.shape_in.numel()
    if flat.shape_out.numel() != dimension:
        raise ValueError("Hutch++ requires a square operator")
    dtype = flat.dtype
    sketch = _rademacher(
        dimension, sketch_count, device=flat.dev, dtype=dtype, generator=generator,
    )
    residual_probe = _rademacher(
        dimension,
        residual_count,
        device=flat.dev,
        dtype=dtype,
        generator=(generator if residual_generator is None else residual_generator),
    )
    basis = torch.linalg.qr(_column_call(flat, sketch, batch_size), mode="reduced")[0]
    residual = residual_probe - basis @ (basis.mH @ residual_probe)
    basis_image = _column_call(flat, basis, batch_size)
    residual_image = _column_call(flat, residual, batch_size)
    if not accumulate64:
        return (
            torch.trace(basis.mH @ basis_image)
            + torch.trace(residual.mH @ residual_image) / residual_count
        )
    accumulation = torch.complex128 if basis.is_complex() else torch.float64
    range_trace = (basis.conj() * basis_image).to(accumulation).sum()
    residual_trace = (residual.conj() * residual_image).to(
        accumulation
    ).sum() / residual_count
    return range_trace + residual_trace


def _one_sided_qr_split(
    one_side,
    sketch_count: int,
    residual_count: int,
    generator: Optional[torch.Generator],
    residual_generator: Optional[torch.Generator] = None,
    batch_size: Optional[int] = None,
    accumulate64: bool = False,
) -> torch.Tensor:
    """Shared one-sided engine; wrappers own the scientific split."""

    flat = one_side.flatten()
    dimension = flat.shape_in.numel()
    dtype = flat.dtype
    sketch = _rademacher(
        dimension, sketch_count, device=flat.dev, dtype=dtype, generator=generator,
    )
    basis = torch.linalg.qr(sketch, mode="reduced")[0]
    residual_probe = _rademacher(
        dimension,
        residual_count,
        device=flat.dev,
        dtype=dtype,
        generator=(generator if residual_generator is None else residual_generator),
    )
    residual = residual_probe - basis @ (basis.mH @ residual_probe)
    return _squared_image_norm(flat, basis, batch_size, accumulate64) + (
        _squared_image_norm(flat, residual, batch_size, accumulate64) / residual_count
    )


@torch.no_grad()
def exact_trace(operator, chunk_size: int = 64) -> torch.Tensor:
    """Compute a small operator trace by chunked state-basis actions.

    This is a validation reference, not a scalable estimator.  Pythia v2 used
    the same state-basis identity with chunk size eight and float64 summation.
    """

    flat = operator.flatten()
    dimension = flat.shape_in.numel()
    if flat.shape_out.numel() != dimension:
        raise ValueError("exact_trace requires a square operator")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    dtype = flat.dtype
    total = torch.zeros((), dtype=torch.float64, device=flat.dev)
    for start in range(0, dimension, chunk_size):
        stop = min(start + chunk_size, dimension)
        indices = torch.arange(start, stop, device=flat.dev)
        basis = torch.zeros(stop - start, dimension, dtype=dtype, device=flat.dev,)
        basis[torch.arange(stop - start, device=flat.dev), indices] = 1
        image = flat.batched_call(basis)
        total += (
            image[torch.arange(stop - start, device=flat.dev), indices]
            .to(torch.float64)
            .sum()
        )
    return total


@torch.no_grad()
def historical_panel_m6_hutchpp(
    operator, nsamp: int, *, generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """The m/6 Hutch++ split used by the original MLP/GRU panel source.

    The old implementation chose ``q=m//6``, ``r=(m-q)//2`` and incremented
    ``q`` when needed to consume an odd leftover.  This is intentionally not
    the maintained equal-thirds
    :func:`gentk.trace_estimation.trace_hupp_op` behavior.
    """

    if not isinstance(nsamp, int) or nsamp < 6:
        raise ValueError("historical panel Hutch++ requires integer nsamp >= 6")
    sketch_count, residual_count = _panel_m6_counts(nsamp)
    return _hutchpp_split(operator, sketch_count, residual_count, generator)


@torch.no_grad()
def historical_panel_m6_one_sided(
    one_side, nsamp: int, *, generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """The QR/residual one-sided estimator used in old MLP/GRU panels.

    ``one_side`` is either the parameter Jacobian (FHutch) or its transpose
    (RHutch).  The historical code allocated ``q=m//6`` orthogonal directions
    and ``m-q`` residual directions.  Algorithm 2 in v2 instead documents an
    equal split, so this function remains explicitly historical.
    """

    if not isinstance(nsamp, int) or nsamp < 6:
        raise ValueError("historical one-sided estimator requires nsamp >= 6")
    sketch_count = nsamp // 6
    residual_count = nsamp - sketch_count
    return _one_sided_qr_split(one_side, sketch_count, residual_count, generator)


@torch.no_grad()
def algorithm2_equal_split_one_sided(
    one_side, nsamp: int, *, generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Algorithm 2 as printed in v2: equal QR and residual allocations."""

    if not isinstance(nsamp, int) or nsamp < 2 or nsamp % 2:
        raise ValueError("Algorithm 2 requires a positive even nsamp")
    count = nsamp // 2
    return _one_sided_qr_split(one_side, count, count, generator)


@torch.no_grad()
def historical_pythia_m6_hutchpp(
    operator, nsamp: int, *, generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pythia v2 split: q=floor(m/6), r=floor((m-q)/2).

    Its actual NTK-action count is ``2*q+r``, not the command-line ``m``.
    """

    if not isinstance(nsamp, int) or nsamp < 6:
        raise ValueError("Pythia Hutch++ requires integer nsamp >= 6")
    sketch_count, residual_count = _pythia_m6_counts(nsamp)
    return _hutchpp_split(operator, sketch_count, residual_count, generator)


@torch.no_grad()
def historical_pythia_plain_one_sided(
    one_side, nsamp: int, *, generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Plain independent-probe RHutch/FHutch used by the saved Pythia runs."""

    if not isinstance(nsamp, int) or nsamp < 1:
        raise ValueError("Pythia one-sided estimator requires nsamp >= 1")
    flat = one_side.flatten()
    probes = _rademacher(
        flat.shape_in.numel(),
        nsamp,
        device=flat.dev,
        dtype=flat.dtype,
        generator=generator,
    )
    return _squared_image_norm(flat, probes) / nsamp


def _seeded_generator(device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


@torch.no_grad()
def historical_helena_budget_hutchpp(
    operator, nsamp: int, *, seed: int, batch_size: int = 2,
):
    """Hutch++ allocation used by the hidden-state sequential-MNIST sweep.

    Helena's ``ntk8`` campaign used ``q=floor(m/6)`` and devoted every
    remaining action to the residual, so ``r=m-2q``.  This differs from both
    the old trace-panel and Pythia allocations and remains paper-local.
    """

    if not isinstance(nsamp, int) or nsamp < 3:
        raise ValueError("Helena Hutch++ requires integer nsamp >= 3")
    flat = operator.flatten()
    sketch_count = max(1, nsamp // 6)
    residual_count = max(1, nsamp - 2 * sketch_count)
    return _hutchpp_split(
        operator,
        sketch_count,
        residual_count,
        _seeded_generator(flat.dev, seed),
        _seeded_generator(flat.dev, seed + 1),
        batch_size,
        True,
    )


@torch.no_grad()
def historical_helena_budget_one_sided(
    one_side, nsamp: int, *, seed: int, batch_size: int = 2,
):
    """Forward one-sided allocation used for Helena's ``W_rec`` Jacobian."""

    if not isinstance(nsamp, int) or nsamp < 1:
        raise ValueError("Helena one-sided estimate requires positive nsamp")
    flat = one_side.flatten()
    sketch_count = min(flat.shape_in.numel(), nsamp // 6)
    if sketch_count == 0:
        probes = _rademacher(
            flat.shape_in.numel(),
            nsamp,
            device=flat.dev,
            dtype=flat.dtype,
            generator=_seeded_generator(flat.dev, seed),
        )
        return _squared_image_norm(flat, probes, batch_size, True) / nsamp
    residual_count = max(1, nsamp - sketch_count)
    return _one_sided_qr_split(
        one_side,
        sketch_count,
        residual_count,
        _seeded_generator(flat.dev, seed),
        _seeded_generator(flat.dev, seed + 1),
        batch_size,
        True,
    )
