# Completed Pythia-410M effective-rank run

The default five-checkpoint experiment completed with three independent repeats
at each of two Hutch++ budgets. The primary 21-probe results are:

| Pretraining step | Effective rank (mean ± estimator SD) | `tr(K)` (mean) | Fixed-sequence NLL |
|---:|---:|---:|---:|
| 0 | 1,179.3 ± 83.4 | 1.501e10 | 10.970 |
| 1,000 | 2,366.0 ± 89.2 | 3.941e9 | 5.877 |
| 16,000 | 259.8 ± 2.9 | 5.599e9 | 4.440 |
| 64,000 | 133.5 ± 2.9 | 6.721e9 | 4.317 |
| 143,000 | 120.9 ± 6.8 | 8.659e9 | 4.268 |

The 9-probe means are 1,192.6, 2,470.6, 261.5, 131.7, and 131.7,
respectively. Thus both budgets resolve the same qualitative trajectory and
agree within repeat variability.

## Result

Effective rank first expands by about 2.0× between initialization and step
1,000, then collapses by about 19.6× between step 1,000 and the final checkpoint.
Over the latter interval, the trace instead rises by about 2.2× and the fixed-
sequence NLL changes smoothly from 5.88 to 4.27. The effective-rank trajectory
therefore contains information not supplied by either the trace or this loss
diagnostic alone.

The measured NTK has 393,216 state coordinates and 353,820,672 differentiated
parameters. A dense float32 NTK would require about 618 GB (576 GiB) before any
eigendecomposition; the matrix-free experiment stores neither it nor the vastly
larger parameter Jacobian.

The binary trajectory figure was intentionally not copied. Its exact external
path, size, and checksum are in [RESULT_DATA.md](RESULT_DATA.md).

## Narrow interpretation

This is a participation-ratio effective rank,
`tr(K)^2 / tr(K^2)`, not entropy rank, stable rank, or numerical matrix rank.
Error bars quantify randomized-estimator variability only; they do not represent
variation over prompts, model seeds, or training runs. The result is local to one
fixed 16-token sequence and to the stated residual-stream and parameter scopes.
The NLL is teacher-forced loss on that same sequence, not official Pythia
validation loss.

The paper-safe conclusion is that a non-trace spectral statistic is measurable
matrix-free at a scale where dense NTK construction is impractical, and that it
shows a pronounced non-monotone evolution across released Pythia checkpoints.
