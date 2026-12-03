# Green-operator workshop paper

This directory preserves the version-1 numerical lineage of
[*Disentangling Computation in Multi-Task Neural Networks with the Green's
Operator*](https://arxiv.org/abs/2609.40292), James Hazelden,
arXiv:2609.40292v1. The paper was submitted on 30 September 2026 and accepted
as a NeurReps 2026 poster.

The three published figures are copied byte-for-byte from the official arXiv
source into [`figures/greens_operator/`](../../../figures/greens_operator/).
They are the authoritative gallery assets: all three final layouts were
manually composed in Inkscape 1.4.2, and their editable compositor files were
not recovered. See [`FIGURE_MAP.md`](FIGURE_MAP.md) for panel-level
provenance.

## Scope and scientific convention

This is a frozen paper lineage, not the later corrected Green-routing audit.
The temporal panels use the signed uniform-direction projection

```text
1^T (P - I) 1 / (batch * neurons)
```

implemented as `P.ones_contraction((0, 2))`. It is an all-ones sandwich, not
a mathematical tensor partial trace. The v1 paper says this explicitly. The
later Frobenius-energy and exact/stochastic partial-trace controls live in
[`research/green_routing/`](../../green_routing/) and must not be substituted
for the published panels.

## Reproducing the numerical panels

The paper-scale run is intentionally external. No checkpoints, result arrays,
GIFs, or generated panel files are vendored here. Point the notebook at the
packaged historical run:

```bash
export GENTK_GREEN_RUN_DIR=/home/ws3/Desktop/james/send_to/kpflow_green_rnn_share/examples/flexible_multitask_pytorch/runs/all_tasks_softplus_randortho_tfstyle_bs128_seed1
python -m pip install -e '.[research,notebooks]'
jupyter lab research/papers/green_operator_workshop/paper_sources/green_operator_multitask_quickstart.ipynb
```

The full notebook uses 33 selected checkpoints for the training animation.
The published Figure 2 needs the converged `snapshot_0680000.pt`; Figure 3
needs `snapshot_0000000.pt` and `snapshot_0680000.pt`. The run's
`history.json` supplies the learning-curve overview.

The epoch-normalized Schmidt panels used in Figure 2 were generated with:

```bash
python research/papers/green_operator_workshop/paper_sources/analyze_green_schmidt_tasks.py \
  --checkpoint "$GENTK_GREEN_RUN_DIR/checkpoints/snapshot_0680000.pt" \
  --out-dir /tmp/green-schmidt-paper \
  --device cuda:1 \
  --rules all \
  --batch-size 16 \
  --rank 10 \
  --oversample 4 \
  --power-iters 1 \
  --basis-chunk 256 \
  --epoch-normalized \
  --points-per-epoch 3 \
  --skip-effective-rank \
  --energy-probes 6 \
  --seed 8021
```

This command reproduces the numerical source panels, not the hand-assembled
published page layout. Generated files stay outside the repository unless an
explicit ignored output directory is chosen.

## What is included

- `green_operator_multitask_quickstart.ipynb`: the true signed/uniform-
  direction notebook, with outputs stripped and only paths/imports migrated;
- `analyze_green_schmidt_tasks.py`: the original matrix-free Schmidt analysis,
  minimally migrated from `kpflow.op_common` to `gentk.op_common`;
- `model.py` and `task.py`: the exact paper architecture and 15-task
  definitions (`task.py` only drops the obsolete `six` dependency);
- `paper_helpers.py`: checkpoint loading and the exact structured recurrent
  Green recurrence extracted from unrelated continuation scripts;
- `plot_utils.py`: the original 1 kB plotting configuration used by the
  Schmidt script.

No alternative operator core, pytree implementation, training tree, or
continuation machinery is copied. General operator behavior comes exclusively
from `src/gentk/`.
