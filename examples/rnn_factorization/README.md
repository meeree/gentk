# RNN factorization and initialization bias

This example distills two central checks from the original GeNTK experiments.

First, it independently differentiates an explicit recurrent rollout and
compares its hidden-state NTK with the implicit factorization

\[
J_{\theta h}J_{\theta h}^{*}
=P(D_\theta F)(D_\theta F)^{*}P^{*}.
\]

Second, it contrasts a generic recurrent initialization with one whose slow
mode is aligned to the measured final-state direction.  The reported target
fraction is descriptive: it demonstrates how initialization changes tangent
geometry, not a universal optimization claim.

```bash
python -m examples.rnn_factorization.demo
```

The problem is intentionally tiny so that the final validation matrices can
be materialized.  The actual operators remain matrix-free, and the maintained
large-scale examples never call `full_matrix()`.
