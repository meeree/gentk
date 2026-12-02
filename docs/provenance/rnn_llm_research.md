# RNN and LLM research provenance

Audit date: 2026-12-02. This record covers the mature three-bit/Pythia branch
selected from `/home/ws3/Desktop/james/RNN-Learning-Theory` and the related
`/home/ws3/Desktop/james/bif_ntk` tree. The historical trees were read only.

## Migration outcome

This is a **manifest-first** migration. No historical Python runner, notebook,
checkpoint, cache, NumPy/PyTorch array, or binary figure was retained in the
clean repository by this curation pass.

The only historical source content retained is the text of two small result
narratives (with their now-broken image links replaced by local manifest
pointers):

- `research/language_models/pythia_ntk_effective_rank/RESULTS.md`
- `research/language_models/pythia_ntk_effective_rank/WIDTH_SWEEP_RESULTS.md`

Their authoritative source hashes are recorded in the project README. Compact
summary tables live under
`research/language_models/pythia_ntk_effective_rank/data/`, and the clean
employer-facing notebook is
`notebook_examples/pythia_ntk_effective_rank.ipynb`; those are distilled
integration artifacts, not copies of the 248 KB historical notebook.

The detailed source and result inventories are:

- [`../../research/language_models/pythia_ntk_effective_rank/README.md`](../../research/language_models/pythia_ntk_effective_rank/README.md)
- [`../../research/language_models/pythia_ntk_effective_rank/RESULT_DATA.md`](../../research/language_models/pythia_ntk_effective_rank/RESULT_DATA.md)
- [`../../research/bifurcation_gentk/three_bit_flipflop/README.md`](../../research/bifurcation_gentk/three_bit_flipflop/README.md)
- [`../../research/bifurcation_gentk/three_bit_flipflop/RESULT_DATA.md`](../../research/bifurcation_gentk/three_bit_flipflop/RESULT_DATA.md)

## Chronology and lineage

Filesystem modification times are clues, not a substitute for Git history:

1. The shared layerwise Green implementation in
   `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/src/kpflow/layerwise_green.py`
   is dated 2026-08-13 (8,059 bytes; SHA-256
   `1c4c43a7ae121589e7044ffc33b4595471ae2b79ca8c7a74987f95eccf8c5f6f`).
2. A Pythia adapter snapshot was staged under
   `/home/ws3/Desktop/james/send_to/kpflow_pythia_green_mvp/` on 2026-08-19.
3. The three-bit source and notebooks were developed mainly from 2026-10-14
   through 2026-10-23. The Pythia line/plane work was added to that same
   directory late in the sequence.
4. The standalone effective-rank checkpoint and width experiments, including
   their completed figures, are dated 2026-11-11 and are the cleanest
   publication-facing LLM result lineage.

The later effective-rank project imports the October-era adapter; it is not an
independent reimplementation of transformer propagation. Conversely, the
three-bit/Pythia mega-module contains its own orchestration and plot suite and
should not be treated as the canonical adapter.

## External tree sizes and selection

| External path | Bytes | Files | Decision |
|---|---:|---:|---|
| `/home/ws3/Desktop/james/RNN-Learning-Theory/pythia_ntk_effective_rank` | 378,682 | 8 | Preserve narratives; manifest runners/notebook |
| `/home/ws3/Desktop/james/RNN-Learning-Theory/data/pythia_ntk_effective_rank` | 897,099 | 15 | Manifest all files; distill compact summary tables only |
| `/home/ws3/Desktop/james/RNN-Learning-Theory/three_bit_flipflop` | 10,595,540 | 36 | Manifest top-level source; omit notebooks/bytecode |
| `/home/ws3/Desktop/james/RNN-Learning-Theory/data/three_bit_flipflop_joint_seed0_lr0005` | 131,592,303 | 829 | Manifest selected run; omit checkpoints, arrays, figures |
| `/home/ws3/Desktop/james/bif_ntk` | 1,042,964,651 | 8,433 | Hold out as a separate, mixed research archive |

The `bif_ntk` archive is not copied into this project. It includes nested Git
repositories plus large generated media, and its major subtrees are themselves
large: `pitchfork/` is 524,639,243 bytes (3,099 files), `main/` is 372,427,661
bytes (1,063 files), `lattice/` is 47,064,361 bytes (3,925 files),
`normal_forms_deep_plots/` is 36,783,793 bytes (31 files), and
`nonlinear_line_attractor/` is 14,217,063 bytes (77 files). These are related
by subject, not a source dependency of the selected Pythia result. They require
a separate paper/result-level curation pass rather than bulk migration.

## Duplicate and near-duplicate audit

- No historical Python implementation remains duplicated under the curated
  research directories. Temporary byte-for-byte source copies used for the
  audit were removed before handoff.
- The Pythia adapter exists in at least two external snapshots. The later file
  is
  `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/pythia/pythia_green.py`
  (19,956 bytes, SHA-256
  `650a6ca69d0b1dbbf90e96672a8d59dc55be3a3b5fa04c2e90691bb1e3d73a4c`).
  The earlier `send_to` snapshot is 16,764 bytes with SHA-256
  `580075aa4e495a4804352333b3fcc2d97413f7e201f3b6a2447ca82827432595`.
  They differ and must be reconciled before choosing a canonical adapter.
- `pythia_ntk_effective_rank/run.py` duplicates scale-safe trace/effective-rank
  orchestration already belonging in the operator estimator API and bundles it
  with plots and CSV handling.
- `three_bit_flipflop/run_experiment.py` defines a local
  `TrajectoryJacobian(LinearOperator)` even though the clean repository now has
  a canonical implicit RNN path.
- `three_bit_flipflop/pythia_plane_analysis.py` repeats adapter discovery,
  mutates `OperatorView._vmap`, and defines many measurement and plotting
  helpers in a single 93,159-byte module. It is a consolidation source, not a
  file to copy.
- A basename scan found no second three-bit implementation elsewhere in the
  audited RNN tree. `mutual_forgetting/run_experiment.py` shares only a generic
  filename and is a different experiment.

## API and reproducibility risks

1. **Namespace:** historical code imports `kpflow`; new code should import
   `gentk`. The compatibility namespace is not the desired research API.
2. **Checkout coupling:** runners prepend sibling checkout paths to `sys.path`
   and search machine-specific locations. Absolute paths in the new Markdown
   are intentional provenance only; no copied implementation relies on them.
3. **Private mutable state:** Pythia runners toggle `OperatorView._vmap` as a
   process-global setting. A public scoped API is needed before migration.
4. **Estimator duplication:** the old runners implement probe seeding,
   normalization, and effective-rank bookkeeping locally. This should call one
   tested core estimator.
5. **Adapter availability:** the clean repository did not have a consolidated
   Transformers/Pythia adapter when this audit began. Research runners must not
   vendor another copy.
6. **Compute and network:** full runs require optional `transformers`, Hugging
   Face assets, and CUDA memory. These cannot be smoke tests or import-time
   requirements.
7. **Result specificity:** many plotters contain fixed result-directory names.
   Future entrypoints need explicit input/output arguments and immutable
   metadata.
8. **Scientific scope:** prompt-local estimator repeats are not model-seed or
   dataset uncertainty; fixed-point searches are numerical lower bounds.

## Verification boundary

The curation is considered structurally valid when:

- every external source selected or omitted has a path, size, and decision;
- every retained historical result narrative has a recorded source hash;
- Markdown links within the clean repository resolve;
- all historical `.py` files in the two selected source directories parse with
  Python's AST parser without writing bytecode;
- `gentk` and the compatibility `kpflow` namespace import from the clean
  checkout without loading Transformers; and
- no Python file, checkpoint, cache, notebook, or binary figure from these
  historical trees appears under the curated research directories.

Passing these checks does not claim that the expensive historical experiments
run unchanged against the new implicit API. Restoring a runner requires the
consolidation gates in the project READMEs.

Verification performed on 2026-12-02:

- AST parsing passed for all 15 top-level historical Python files without
  writing bytecode.
- `gentk`, `kpflow`, `LinearOperator`, and `BasicRNNCell` imported from the
  clean checkout without importing Transformers or touching the network.
- All relative Markdown links in the curated RNN/LLM records resolved.
- The employer notebook parsed as nbformat 4 JSON.
- Both compact summary CSVs compared byte-for-byte equal to their external
  sources.
- `git diff --check` passed for the curated paths, and the artifact scan found
  no Python, bytecode, checkpoint, array, image, PDF, or notebook file in the
  two research project directories.
