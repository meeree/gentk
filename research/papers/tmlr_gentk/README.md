# The Global Empirical NTK (TMLR, 2026)

This directory tracks the accepted paper *The Global Empirical NTK:
Self-Referential Bias and Dimensionality of Gradient Descent Learning* (TMLR,
October 2026; [OpenReview](https://openreview.net/forum?id=tPjNd8S8eb),
[arXiv 2605.08746v2](https://arxiv.org/abs/2605.08746)). The arXiv v2 source is
the frozen visual target used here.

There are three deliberately separate layers:

1. [`../../../figures/gentk/`](../../../figures/gentk/) contains all 14 final
   figure PDFs, copied byte-for-byte from the arXiv v2 source archive. These
   files are authoritative for colors, typography, crops, panel order, and
   editorial composition.
2. [`paper_sources/`](paper_sources/) contains the smallest recovered set of
   original scripts/notebook cells that produced the numerical content. It is
   provenance material: historical `kpflow` imports are preserved, generated
   data are absent, and it is not imported by the package.
3. The maintained modules beside this README are current-API migrations and
   research reconstructions. They are useful for rerunning and extending the
   experiments, but they are **not** the source of the published visual
   assets and must not be used to overwrite them.

The two former `figures/tmlr/*_smoke.pdf` files were removed. They were useful
API checks, not paper figures, and visually diverged from the publication.

## What was preserved

- all 14 official figure PDFs (4,300,650 bytes total);
- the 119,900-byte editable SVG source for Figure 1;
- one canonical source copy per experiment family;
- the later, paper-specific August 2026 `tmlr_revision` scripts for Figures
  6, 10, and 11;
- one transformer source file for Figures 7, 12, and 13: the appendix-v2 file
  is an exact superset of the original Figure 7 driver through line 541;
- output-free, figure-only notebook extracts for Figures 9 and 14;
- exact source hashes and known gaps in [`FIGURE_MAP.md`](FIGURE_MAP.md) and
  [`paper_sources/README.md`](paper_sources/README.md).

No checkpoints, generated arrays, Hugging Face weights, PDF intermediates, or
plot caches were copied. In particular, the four historical Memory-Pro
`stats.npz` files are about 440 MiB in total and remain outside this clean
repository.

## Important reproduction gaps

The published PDFs are recoverable exactly; several numerical pipelines are
not yet exact end-to-end reruns:

- Figure 4: `interpret_stats.py` has an unconditional `continue` immediately
  before the final plotting block. In the surviving 115 MB statistics files,
  both `gd_itrs` and `rayleigh` are empty, and Rayleigh production is commented
  out in `record_stats.py`. The official PDF is preserved; no replacement
  experiment was invented. The recovered generator is also a `BasicRNN`, while
  the paper describes a GRU.
- Figure 9: the true source is the NTFP cell from `fprnn.ipynb`; a later
  `at_init_fig.py` writes an unrelated plot to the same `ntfp_adding.pdf`
  filename and is not treated as the figure source. The notebook sets
  `H = 100` while the caption says 256, and its supplied `model_dict` takes a
  branch that bypasses the gain/fixed-point insertion code. This is preserved
  as a blocker, not silently repaired.
- Figure 10: the local final PDF is the only byte-identical local match to an
  official paper asset. The code computes output/target-mode projection while
  the caption calls the quantity GeNTK-target alignment; that semantic mismatch
  is retained and documented.
- Figure 14: the notebook explicitly says that an independent explicit Pythia
  weight-site operator was not implemented. The final two-panel paper crop is
  authoritative; the source cell produced a three-panel intermediate.

See [`FIGURE_MAP.md`](FIGURE_MAP.md) for the complete per-figure lineage.

## Maintained current-API runners

The maintained drivers share the repository's small operator core; they do not
vendor historical `grad_op`, `parameter_op`, propagation, trace-estimation, or
partial-reduction implementations.

- `memory_pro.py`: Figure 3 reconstruction;
- `student_teacher.py`: Figures 5, 6, and 11;
- `attention.py`: Figures 7, 12, and 13;
- `fixed_points.py`: Figure 9 reconstruction;
- `metrics.py` and `plotting.py`: shared reductions and plotting helpers;
- `reproduce.py`: smoke/paper-scale orchestration and manifests.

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
never write. A real run writes `manifest.json` plus one subdirectory per
executed family. A blocked selection writes the manifest, prints the required
next action, and exits with status 2.

Paper grids use `--paper-shard INDEX/COUNT` with zero-based deterministic
modulo partitioning and a separate output directory per worker. A worker never
plots an incomplete grid. After every shard finishes, `--finalize-shards`
requires the full compatible shard set, existing CSVs, the source-derived row
count, and no duplicate rows before rendering combined panels. Figure 7 also
evaluates its three deterministic mode configurations (`n_in=1,5,100`). A
Figure-5 archive finalization requires all six training IDs and 401 evaluation
steps per run. Training states, checkpoints, tables, and generated PDFs remain
under the requested external output root.

`--lineage manuscript` (the default) uses the intended v2 geometry and
mathematical partial-trace estimators. `--lineage archive` exposes recovered
historical choices, including legacy all-ones reductions. Both record their
choices in the manifest; neither silently repairs a source/manuscript
conflict. Paper-scale drivers currently construct CPU configurations, so the
full width-5632 campaigns remain source routes until device selection is
exposed and recorded.

These outputs are current-API migrations/reconstructions and should never
replace the exact PDFs under `figures/gentk/` without a deliberate publication
audit. Install their plotting dependencies with:

```bash
python -m pip install -e '.[research]'
```
