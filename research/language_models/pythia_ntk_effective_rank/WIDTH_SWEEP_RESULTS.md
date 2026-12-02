# Pythia effective rank across model widths

This sweep compares the hidden-state NTK at initialization (`step0`) and after
pretraining (`step143000`) across the deduplicated Pythia family. It holds fixed
the 16-token sequence, all-block-output state scope, float32 implementation,
21-probe Hutch++ estimator, and three randomized repeats.

| Pythia size | State dimension | Initial effective rank | Trained effective rank |
|---:|---:|---:|---:|
| 14M | 12,288 | 427.56 ± 45.68 | 17.85 ± 0.29 |
| 31M | 24,576 | 825.25 ± 40.28 | 12.81 ± 1.03 |
| 70M | 49,152 | 1,628.63 ± 171.30 | 25.58 ± 1.87 |
| 160M | 147,456 | 1,581.17 ± 118.43 | 18.20 ± 0.41 |
| 410M | 393,216 | 1,179.31 ± 83.38 | 120.91 ± 6.84 |
| 1B | 524,288 | 3,055.24 ± 119.58 | 3.310 ± 0.018 |

The binary width figure was intentionally not copied. Its exact external path,
size, and checksum are in [RESULT_DATA.md](RESULT_DATA.md).

The companion log–log fit gives $\alpha=0.36$ with $R^2=0.74$ at
initialization. After pretraining, the fitted exponent is $\alpha=-0.07$ but
$R^2=0.01$, so a power law is not an adequate description of the trained
curve. The editable fit and rendering code is in the notebook.

## What the figure establishes

- At initialization, the raw participation-ratio effective rank is generally
  much larger and reaches about 3,055 for the 1B model.
- After training, the NTK is substantially more spectrally concentrated on
  this fixed sequence at every measured width.
- The trained curve is not monotone: 410M is much less concentrated than its
  neighbors, while the 1B endpoint is extremely concentrated (effective rank
  about 3.31). The three 1B repeats agree closely, so ordinary estimator-seed
  noise does not explain that point.

This is a prompt-local comparison, not a corpus average or a universal scaling
law. Pythia widths also change depth, hidden width, and attention layout, so the
curve should not be interpreted as varying a single architectural coordinate.
The plotted effective rank is raw rather than divided by state dimension.

## Resource cutoff

The matrix-free implementation completed both checkpoints through 1B on a
12 GiB GTX TITAN X. Before 1.4B, the runner estimated a 10.4 GiB lower bound for
float32 model weights plus one parameter-sized cotangent, versus 11.7 GiB free.
It stopped with 15% reserved for CUDA/JVP temporaries and recorded the decision
in `width_sweep/failures.csv`. This is a cutoff for the current float32
implementation and hardware, not a claim that the 1.4B NTK is intrinsically
incomputable.

The raw repeats, summarized values, exact prompt and operator scope, source
hashes, and device information are in
`data/pythia_ntk_effective_rank/width_sweep/`.
