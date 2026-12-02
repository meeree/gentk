# Implicit RNN quickstart

This maintained example is the smallest complete GeNTK construction in the
repository.  A finite-horizon tanh RNN is written as an implicit residual

\[
F(h,\theta,x)=0.
\]

It then constructs, without materializing a Jacobian,

- the state Jacobian `D_hF`;
- its exact causal inverse `P`;
- the constraint-parameter Jacobian `D_thetaF` and Gram operator `K`;
- the state-space GeNTK `P K P*`.

The script checks the inverse identity, the adjoint identity, positive
semidefiniteness, and the explicit operator factorization.

From the repository root:

```bash
python -m examples.implicit_rnn.demo
```

The run is deterministic, CPU-only, and writes no files.  This is the public
entry point to use before the historical RNN experiments under `research/`.
