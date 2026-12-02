# Randomized operator metrics

This example isolates the matrix-free measurements used in the trace-estimation
paper: trace, Frobenius alignment, and participation-ratio effective rank.
It compares each randomized estimate with the exact value of a tiny operator.

```bash
python -m examples.randomized_trace.demo
```

Only operator actions are used by the randomized path.  Replacing the tiny
`MatrixWrapper` with a GeNTK, Fisher operator, or layerwise Green Gram requires
no change to the metric calls.  The example fixes all random seeds, runs on a
CPU, downloads no data, and writes no files.

The full ICLR-era campaign and provenance live under
`research/papers/trace_estimation_iclr/`; this directory is the maintained API
demonstration, not a copy of that campaign.
