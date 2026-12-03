# The Global Empirical NTK

This directory targets the 14-figure arXiv `2605.08746v2` manuscript of *The
Global Empirical NTK: Self-Referential Bias and Dimensionality of Gradient
Descent Learning*. The linked TMLR/OpenReview record `tPjNd8S8eb` currently
serves an older anonymous six-figure draft, so it is publication provenance,
not an interchangeable reproduction target. This package separates three
things that were previously mixed together:

1. maintained numerical drivers using the implicit GeNTK API;
2. an explicit manifest of the publication settings and unresolved source
   conflicts;
3. an external provenance map for the frozen historical scripts and assets.

Nothing here vendors paper PDFs, generated arrays, checkpoints, or model
weights. The maintained modules import `gentk`; they do not copy old
`grad_op`, `parameter_op`, propagation, trace-estimator, or partial-reduction
implementations.

## What runs now

Figures 3, 5, 6, 7, 9, 11, 12, and 13 have consolidated source drivers. The
`smoke` preset runs bounded CPU structural checks. Figures 7, 12, and 13 have
complete sharded routes for manuscript-corrected reruns. Figures 6 and 11 have
the recovered grids and finalizers, but are not paper reproductions yet: the
maintained task uses rank-four projected inputs instead of the manuscript's
i.i.d. standard-normal inputs and does not preserve the historical shared-base
teacher/student coupling.

Figures 3, 5, and 9 remain useful source reconstructions, not exact manuscript
reproductions. Figure 3 lacks the exact GRU generator and a resumable training
lineage. For Figure 5, the archive lineage regenerates the two-by-three
initialization sweep and the six selected loss, temporal-rank, and relative
target-overlap trajectories. Each long training run has an atomic evaluation
checkpoint and resumes deterministically. Figure 5 nevertheless remains
blocked under the default manuscript lineage: v2 and the source disagree on
input channels and recurrent initialization, and the archived final assembly
never calls the trajectory helper. Figure 9's v2 source omits fixed-point
amplitude/horizon, and its shared PCA cannot be split into independent shards.
These are explicit paper blockers.

- `memory_pro.py`: Memory-Pro training, causal Green operator, core/GeNTK
  alignment, spectra, and modes (Figure 3);
- `student_teacher.py`: one shared RNN/operator path for input-rank and
  trainable-parameter-block controls (Figures 5, 6, and 11), plus Figure 5's
  archive-only resumable training trajectories;
- `attention.py`: one forward-AD-safe attention/MLP and weight-site definition
  for Figures 7, 12, and 13. Figure 7 emits separate input-bottleneck,
  dominant-mode, and Fourier-control panels;
- `metrics.py`: the one shared temporal/spatial reduction and effective-rank
  path used by the RNN and attention families;
- `fixed_points.py`: Equation (17), residual checks, trajectories, and shared
  PCA projection for Figure 9.

`--lineage manuscript` (the default) uses the intended v2 geometry and
mathematical partial-trace estimators, subject to the figure-specific blockers
above. `--lineage archive` exposes the recovered historical choices, including
legacy all-ones reductions. This is important: the mapped
Figure 3 generator is a BasicRNN although v2 says GRU, and the Figure 9
notebook contains a path that bypasses its gain/fixed-point arguments. Those
facts are recorded in every relevant manifest rather than hidden.

The paper-scale TMLR drivers currently construct CPU configurations. The full
width-5632 RNN and attention campaigns are therefore source routes, not
practical release commands, until the entrypoint exposes and records a device.

Figures 1, 2, and 8 are editorial. Figure 4 has missing/unreachable archived
statistics; Figure 10 has a caption/code quantity mismatch; and Figure 14
lacks the independent weight-site operator claimed by panel B. Those
selections remain explicitly blocked.

From the repository root:

```bash
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce --list
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce \
  --preset smoke --output-dir /tmp/gentk-tmlr-smoke
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce \
  --preset smoke --figure 3,7 --dry-run
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce \
  --preset paper --figure 6 --confirm-paper-scale --paper-shard 0/16 \
  --output-dir /tmp/gentk-tmlr-campaign/shard-000
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce \
  --preset paper --lineage archive --figure 5 --confirm-paper-scale \
  --paper-shard 0/6 --output-dir /tmp/gentk-tmlr-figure5/shard-000
PYTHONPATH=src python -m research.papers.tmlr_gentk.reproduce \
  --preset paper --figure 6 \
  --finalize-shards /tmp/gentk-tmlr-campaign \
  --output-dir /tmp/gentk-tmlr-final
```

`--figure` may be repeated and accepts comma lists. `--dry-run` and `--list`
never write. `--dry-run` prints the
full plan without creating a directory. A real run writes `manifest.json`
plus one subdirectory per executed family. A blocked selection writes the
manifest, prints the required next action, and exits with status 2.

Paper grids cannot run as one fragile monolith. `--paper-shard INDEX/COUNT`
is mandatory, rejects a count of one, uses zero-based deterministic modulo
partitioning, and writes raw rows into a shard-specific family directory. Use
a separate top-level output directory per worker, as in `shard-000` through
`shard-015` above. A worker never plots an incomplete grid. After every shard
finishes, `--finalize-shards CAMPAIGN_DIR` requires exactly the full index set,
compatible complete manifests, existing CSVs, the source-derived total row
count, and no duplicate rows before it renders the combined panels. Figure 7
then evaluates its three deterministic mode configurations (`n_in=1,5,100`),
writes their weighted modes to a separate CSV, and renders panels B--D.
For Figure 5 archive runs, finalization additionally requires all six training
IDs and all 401 evaluation steps per run before it renders the three trajectory
panels. Training states, checkpoints, CSVs, and PDFs stay under the requested
external output directory.
Running, blocked, failed, and complete states are written to the top-level
manifest; blocked selections never start runnable work.

## Provenance limits

The manuscript and the recovered August 2026 scripts disagree on several
material settings: architecture, teacher gain, which RNN weights are
trainable, initialization family, MemoryPro learning rate, fixed-point model
width, and even the quantity plotted in the optimizer comparison. Historical
code also used `partial_avg`, an all-ones contraction; the v2 equations require
a tensor partial trace. The lineage flag and manifests preserve both versions
without silently mixing them. Generated CSV/PDF output is written only to the
explicit output directory and is never part of this source tree.

See [`FIGURE_MAP.md`](FIGURE_MAP.md) for the complete 14-figure provenance and
the exact source candidates.

## Historical material

The frozen source remains recoverable from the `implicitform` base commit
`64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9` and from the exact external paths
in `FIGURE_MAP.md`. The former local `legacy/` copy was removed: it duplicated
98 old scripts/notebooks/assets, referenced deleted APIs, and included tracked
PDF/NPY outputs. Nothing in the original trees was modified. Historical files
should be consulted through the provenance map, not repaired or imported as a
second implementation.

Install the research extras for plots and the eventual full migrations:

```bash
python -m pip install -e '.[research]'
```
