"""Randomized trace, norm, alignment, and effective-rank measurements."""

from __future__ import annotations

from pprint import pprint

import torch

from gentk.op_common import MatrixWrapper


def run_demo(seed: int = 11, probes: int = 6) -> dict[str, float | int]:
    """Compare matrix-free randomized metrics with exact small-matrix values.

    The two-nonzero-eigenvalue example makes Hutch++'s low-rank range term
    exact while keeping the code representative of much larger operators.
    """

    if probes < 6 or probes % 3:
        raise ValueError("probes must be a multiple of three and at least six")

    spectrum = torch.tensor([5.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    matrix = torch.diag(spectrum)
    reference_matrix = torch.diag(torch.tensor([5.0, 2.0, 1.0, 0.0, 0.0, 0.0]))
    operator = MatrixWrapper(matrix)
    reference = MatrixWrapper(reference_matrix)

    torch.manual_seed(seed)
    trace_estimate = float(operator.trace(nsamp=probes))
    torch.manual_seed(seed + 1)
    frobenius_estimate = float(operator.fro_norm(nsamp=probes))
    torch.manual_seed(seed + 2)
    alignment_estimate = float(operator.alignment(reference, nsamp=probes))
    torch.manual_seed(seed + 3)
    effective_rank_estimate = float(
        operator.effrank(nsamp=probes, grammian=False)
    )

    exact_trace = float(torch.trace(matrix))
    exact_frobenius = float(torch.linalg.matrix_norm(matrix))
    exact_alignment = float(
        torch.sum(matrix * reference_matrix)
        / (
            torch.linalg.matrix_norm(matrix)
            * torch.linalg.matrix_norm(reference_matrix)
        )
    )
    exact_effective_rank = float(exact_trace**2 / torch.sum(spectrum.square()))

    return {
        "dimension": matrix.shape[0],
        "probes": probes,
        "trace_estimate": trace_estimate,
        "trace_exact": exact_trace,
        "frobenius_estimate": frobenius_estimate,
        "frobenius_exact": exact_frobenius,
        "alignment_estimate": alignment_estimate,
        "alignment_exact": exact_alignment,
        "effective_rank_estimate": effective_rank_estimate,
        "effective_rank_exact": exact_effective_rank,
    }


def main() -> None:
    pprint(run_demo(), sort_dicts=False)


if __name__ == "__main__":
    main()
