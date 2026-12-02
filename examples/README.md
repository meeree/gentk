# Maintained examples

Only bounded, deterministic demonstrations of the supported implicit API live
here. Each example has its own README and can be run from the repository root.

- `implicit_rnn/`: `DhF`, `DthetaF`, exact causal Green propagation, and GeNTK.
- `rnn_factorization/`: verifies the rollout-Jacobian factorization
  `J = -P DthetaF` against autodiff.
- `randomized_trace/`: trace, Frobenius norm, alignment, and effective-rank
  estimation without a dense kernel.
- `layerwise_transformer/`: exact depth-causal Green propagation on a tiny
  synthetic token mixer; no model download required.

Large campaigns and old API scripts belong under `research/`, even when they
were historically stored in `examples/`.
