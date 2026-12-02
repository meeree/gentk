# Layerwise transformer Green operator

Transformer depth is a finite causal axis.  For block maps
`h[l + 1] = f_l(h[l])`, the stacked constraint Jacobian is block
lower-bidiagonal, so its inverse and adjoint can be applied exactly with
forward and backward JVP/VJP sweeps.

This CPU example uses three tiny residual blocks with causal token mixing.  It
checks:

- `D_hF(P b) = b`;
- the adjoint inner-product identity;
- the absence of propagation from a later source depth to an earlier target;
- a matrix-free layer/token impulse-energy measurement.

```bash
python -m examples.layerwise_transformer.demo
```

It requires only PyTorch and writes no files.  The optional Hugging Face
Pythia adapter and large-model analyses are kept under `research/language_models`
so this maintained example never downloads a checkpoint.
