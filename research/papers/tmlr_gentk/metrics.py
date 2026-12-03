"""Shared rank measurements for the TMLR paper experiments."""

from __future__ import annotations

import torch


def participation_rank_from_gram(gram: torch.Tensor) -> float:
    """Return ``tr(G)^2 / tr(G^2)``, with zero for a null Gram matrix."""

    denominator = torch.trace(gram @ gram)
    if denominator <= torch.finfo(gram.dtype).eps:
        return 0.0
    return float((torch.trace(gram).square() / denominator).detach().cpu())


def participation_rank(values: torch.Tensor) -> float:
    """Return participation rank over the final feature axis of ``values``."""

    flat = values.reshape(-1, values.shape[-1])
    return participation_rank_from_gram(flat.T @ flat)


def temporal_spatial_reductions(ntk, lineage: str, probes: int, seed: int):
    """Build the two reductions used throughout the TMLR paper lineages."""

    if lineage == "manuscript":
        temporal = ntk.partial_trace_estimate(
            2, nsamp=probes, seed=seed + 101, reduction="mean"
        )
        spatial = ntk.partial_trace_estimate(
            (0, 1), nsamp=probes, seed=seed + 102, reduction="mean"
        )
    elif lineage == "archive":
        temporal = ntk.ones_average(2)
        spatial = ntk.ones_average((0, 1))
    else:
        raise ValueError("lineage must be 'manuscript' or 'archive'")
    return temporal, spatial


def seeded_effective_ranks(ntk, temporal, spatial, probes: int, seed: int):
    """Measure temporal, spatial, and full rank with the paper's RNG offsets."""

    torch.manual_seed(seed + 10_000)
    temporal_rank = float(temporal.effrank(nsamp=probes, grammian=False))
    torch.manual_seed(seed + 20_000)
    spatial_rank = float(spatial.effrank(nsamp=probes, grammian=False))
    torch.manual_seed(seed + 30_000)
    full_rank = float(ntk.effrank(nsamp=probes, grammian=False))
    return temporal_rank, spatial_rank, full_rank
