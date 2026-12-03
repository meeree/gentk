# Post-paper Green-routing research

Status: **corrected audit and active follow-up; external paper-scale inputs**.

This directory tracks the work performed after the v1 workshop paper. The
published signed/uniform-direction lineage is now frozen separately under
[`research/papers/green_operator_workshop/`](../papers/green_operator_workshop/),
with its true source notebook and canonical figures. Do not silently mix the
two analyses.

## Corrected follow-up

Canonical external material:

- report:
  `/home/ws3/Desktop/james/send_to/kpflow_green_rnn_share/RESULTS_REPORT.md`;
- corrected notebook:
  `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/green_operator_multitask_frobenius_quickstart.ipynb`;
- packaged code/run tree:
  `/home/ws3/Desktop/james/send_to/kpflow_green_rnn_share/`;
- full historical implementation tree:
  `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/flexible_multitask_pytorch/`.

The corrected line uses Frobenius response geometry and exact or stochastic
mathematical tensor partial traces. Its conclusion is deliberately narrow:
Green geometry is mechanistically informative for continuous memory and
causal routing, while task variance is usually the stronger baseline.

## Boundary with the v1 paper

The September 2026 v1 paper uses a signed uniform-direction all-ones
projection. Historical code sometimes called that operation `partial_trace`,
but its action is `1^T P 1`; the maintained API names it
`ones_contraction()`/`ones_average()`. That historical convention is preserved
only in the frozen paper package because it is required to explain Figures 2
and 3.

Nothing from the corrected audit is vendored here yet: the primary run and
audit trees include large checkpoints, arrays, and generated figures, and the
nested flexible-multitask repository contains upstream Driscoll task code.
The proper next step for this active line is one deterministic tiny fixture
and a thin notebook importing the shared GeNTK partial-trace implementation,
not another copy of the old operator stack.
