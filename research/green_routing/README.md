# Green-operator causal routing

Status: **paper/handoff lineage indexed externally; compact fixture still
needed**.

Canonical corrected material:

- report: `/home/ws3/Desktop/james/send_to/kpflow_green_rnn_share/RESULTS_REPORT.md`
- notebook:
  `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/green_operator_multitask_frobenius_quickstart.ipynb`
- implementation/run tree:
  `/home/ws3/Desktop/james/flexible_multitask_pytorch/`

The older signed/uniform-direction analysis used the historical operation named
`partial_trace`, which was actually an all-ones contraction. The corrected
line uses Frobenius geometry and exact/stochastic mathematical partial traces.
Its conclusion is deliberately narrow: Green geometry is mechanistically
informative for continuous memory and causal routing, while task variance is
usually the stronger baseline.

Nothing is vendored yet because the notebook is about 9.4 MB, its smallest
primary checkpoint is about 29 MB, the primary run is about 2.9 GB, and the
full working tree is about 17 GB. The nested `flexible_multitask` repository is
Laura Driscoll's upstream code and must remain an external dependency, not be
copied as GeNTK source.

The proper next step is one deterministic tiny fixture plus a thin notebook
that imports the shared GeNTK partial-trace implementation. Copying the current
notebook or its helpers would add another implementation and is intentionally
deferred.
