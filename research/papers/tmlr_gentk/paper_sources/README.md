# Frozen original paper sources

This directory is a compact provenance bundle for the editorial/numerical panels in
arXiv `2605.08746v2`. It contains original research drivers, not a second copy
of the GeNTK core. The files are not imported by the maintained package.

Except for the two explicitly described notebook extracts, every file is a
byte-identical copy of the recovered source; renaming only makes the family
layout clear.

| Family | Figures | Files | Original SHA-256 |
|---|---:|---|---|
| Editorial schematic | 1 | `editorial/schematic_gd_flow.svg` | `1ab03fbdae7cf02648f32799354a7bea16af4253448ac8954eb699c943e0ada6` |
| Memory-Pro | 3, 4 | `memory_pro/train_cases.py`, `at_init_fig.py`, `record_stats.py`, `interpret_stats.py`, `gram_schmidt.py` | `6c47f78f…`, `37ab600f…`, `d21c0d31…`, `73dc11ad…`, `1ef10b71…` |
| RNN regimes | 5 | `rnn/rank_regimes.py` | `ec5610a6…` |
| RNN width/controls | 6, 11 | `rnn/width_rank_sweep.py`, `temporal_dimension_controls.py` | `17f059f4…`, `79d1250a…` |
| Transformer | 7, 12, 13 | `attention/transformer_validation.py` | `eba2550d…` |
| NTFPs | 9 | `fixed_points/ntfp_adding.ipynb` | original notebook `1fd976c4…`; extract `9d1b7586…` |
| Optimizers | 10 | `optimizer/memory_pro_optimizer_comparison.py`, `make_matched_lr_figure.py` | `277cc3c1…`, `6830010d…` |
| Pythia | 14 | `pythia/pythia_validation.ipynb`, `pythia_green.py` | original notebook `bad63e49…`; extract `07a89fb8…`; adapter `650a6ca6…` |

The NTFP notebook retains the original import cell, only the definitions needed
by Figure 9 from cell 1, and the unchanged figure-producing cell 9. The Pythia
notebook retains the title, configuration/import cell, and unchanged final
validation cell 29. Both have all outputs and execution counts removed.

The NTFP extract intentionally exposes two unresolved source facts: it sets
`H = 100` although the paper caption says 256, and `produce_plot` supplies a
`model_dict`, causing `construct_model` to load that state and skip the branch
that applies gain and inserts fixed points. Any repair needs scientific review;
the provenance copy is not altered to make the result look cleaner.

## Deliberate omissions

- no `stats.npz`, `.npy`, CSV, checkpoints, model weights, or generated plots;
- no copied `kpflow`/`gentk` operator core;
- no duplicate `common.py`, `architecture.py`, or identical source variants;
- no `main.py` alongside the transformer appendix-v2 source, because the
  latter is an exact superset;
- no unrelated notebook exploration cells.

The Figure-1 SVG is the one recovered editable publication source. No editable
source was found for the Figure-2 or Figure-8 schematics.

Historical scripts still import the APIs and helpers from their original
trees. That is intentional: mechanically changing those imports would blur
provenance and would not constitute a validated migration. Current-API ports
and shared helpers are maintained in the parent directory.

## Source locations

- canonical tracked families: `/home/ws3/Desktop/james/gentk/examples/`;
- late paper revisions: `/home/ws3/Desktop/james/kpflow/examples/experiments/tmlr_revision/`;
- NTFP notebook: `/home/ws3/Desktop/james/adjoint_dynamics/fprnn.ipynb`;
- Pythia notebook/adapter: `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/`.

The late revision and Pythia files were untracked in their source worktrees at
audit time, which is why preserving this small source-only bundle matters.
