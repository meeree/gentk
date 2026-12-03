# Trace-estimation paper (arXiv:2511.10796v2)

This is the source-only reproduction package for the September 30, 2026 v2 of
*Fast Generalized Neural Tangent Kernel Statistics via Trace Estimation*. It
contains no
paper PDFs, generated figures, result tables, datasets, model checkpoints, or
second operator implementation. All matrix-free operators and maintained
Hutch++ behavior come from the canonical `gentk` package.

The detailed provenance and remaining gaps are in [FIGURE_MAP.md](FIGURE_MAP.md).

## Quick start

Run these commands from the repository root:

```bash
python -m pip install -e ".[research]"
python -m research.papers.trace_estimation_iclr.reproduce --list
python -m research.papers.trace_estimation_iclr.reproduce \
  --dry-run --preset paper --figure all
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset smoke --figure 2 --gru-layout both --output-dir /tmp/gentk-trace-v2
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset smoke --figure 7 --output-dir /tmp/gentk-trace-v2
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset smoke --figure 5 --figure5-source generate \
  --output-dir /tmp/gentk-trace-v2-helena-smoke
```

`--preset smoke` is a deterministic CPU API/numerics check. `--preset paper`
selects the published dimensions, budgets, and repeat counts; it can be very
expensive. The CLI will not silently download datasets or substitute an older
experiment for missing v2 source. Generated JSON and PNG files go only to the
explicit `--output-dir`.

Paper-scale compute targets (Figures 1, 2, 4, 5/6 generation, and 7) require
both an explicit `--confirm-paper-scale` and a genuine subset of the
repeat/campaign/budget grid. A no-op bound such as
`--repeat-start 0 --repeat-stop 50` is still unsharded and is rejected. For
example, this resolves and runs one GRU grid point:

```bash
python -m research.papers.trace_estimation_iclr.reproduce \
  --dry-run --preset paper --figure 2 \
  --campaign small --repeat-start 0 --repeat-stop 1 \
  --budget-start 0 --budget-stop 1
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 2 --confirm-paper-scale \
  --campaign small --repeat-start 0 --repeat-stop 1 \
  --budget-start 0 --budget-stop 1 \
  --device cuda --output-dir /external/results/trace-v2/figure2-r000-b000
```

Use a distinct output directory for every shard. Each JSON file and
`run_manifest.json` records the resolved repeat and budget indices. A manifest
starts as `running`, is updated after each completed figure, and changes to
`failed` on an execution error or `complete` only after the entire selection
finishes. `--allow-unsharded-paper` exists as an explicit expert override for
a deliberately monolithic run. Dry runs never create the output directory and
do not require the confirmation flag.

Figures 1, 2, 4, and 7 currently emit per-run JSON only. There is no maintained
shard merger, median/IQR or timing-summary finalizer, or paper-panel renderer
for those campaigns yet. They validate the numerical route but do not by
themselves reproduce the published figures.

Figure 4 can either consume the archived checkpoint pair or regenerate it
directly from an existing raw IDX cache. Regeneration never downloads MNIST;
it writes resumable epoch state and the initial/final checkpoints only below
the requested output root:

```bash
GENTK_TRACE_MNIST_ROOT=/external/data/mnist \
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 4 --train-figure4-checkpoints \
  --confirm-paper-scale --repeat-start 0 --repeat-stop 1 \
  --budget-start 0 --budget-stop 1 \
  --device cuda --output-dir /external/results/trace-v2/figure4-r000-b000
```

The checkpoint trainer follows the source call at the configuration level:
seed 1337, a 784-256-256-10 MLP, Adam at `1e-3`, batch size 128, and five
epochs. `training_manifest.json` records every completed epoch, hashes the
portable checkpoint pair, and safely resumes from `training_state.pt`. The
old torchvision version is incompatible with the maintained Torch stack; the
clean path reads the same raw IDX bytes directly and uses a seeded
`TensorDataset` shuffle. Initial weights match the archived seed exactly, but
final checkpoint bytes are not promised identical across Torch, CUDA, and
data-loader versions. The reproduced quantity is the trained-model metric,
not a claim of bitwise SGD replay.

Figure 5 defaults to the compact frozen-aggregate renderer. Raw generation is
an explicit alternate source mode. It trains the exact 300-unit rank-initialized
CTRNN, analyzes the final hidden state on 20 balanced anchors with respect to
`W_rec`, and retains only the initial model plus the latest resumable boundary
instead of the historical 4.8 GB snapshot tree:

```bash
GENTK_TRACE_MNIST_ROOT=/external/data/mnist \
python -m research.papers.trace_estimation_iclr.reproduce \
  --dry-run --preset paper --figure 5 --figure5-source generate \
  --figure5-shard 0/8

GENTK_TRACE_MNIST_ROOT=/external/data/mnist \
python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 5 --figure5-source generate \
  --figure5-shard 0/8 --confirm-paper-scale --device cuda \
  --output-dir /external/results/trace-v2/figure5-shard-0

python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 5 \
  --finalize-figure5-shards /external/results/trace-v2 \
  --output-dir /external/results/trace-v2/figure5-final
```

Run every deterministic shard, then point finalization at their common parent.
Finalization accepts only the complete 60-job, 6,060-row paper grid and writes
the two exact aggregate schemas consumed by the existing renderer. The old
`run_job.py` accidentally used `analyze_one.py`'s default output/logit state;
the paper figure came from the later worker that explicitly selected `hidden`.
The clean campaign fixes `final_hidden` in every row and manifest. CUDA matches
the archived initialization/training lineage; CPU is useful for smoke tests
but may differ in low-rank SVD roundoff.

Figure 6 also defaults to compact frozen aggregates. Its explicit raw mode
uses 39 paired `(family, size, seed)` jobs, keeping every lambda and its CE
baseline on one backend while sharing immutable teacher sketches:

```bash
export GENTK_TRACE_FASHION_DATA_ROOT=/external/data/fashion-mnist
export GENTK_TRACE_FASHION_LOGITS_TEACHER=/external/checkpoints/teacher_selected.pt
export GENTK_TRACE_FASHION_HIDDEN_TEACHER=/external/checkpoints/teacher_depth2_best.pt

python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 6 --figure6-source generate \
  --figure6-shard 0/8 --confirm-paper-scale --device cuda \
  --output-dir /external/results/trace-v2/figure6-shard-0

python -m research.papers.trace_estimation_iclr.reproduce \
  --preset paper --figure 6 \
  --finalize-figure6-shards /external/results/trace-v2 \
  --output-dir /external/results/trace-v2/figure6-final
```

Run every shard before finalizing. The raw loader requires standard
60,000/10,000 IDX splits and never downloads. Selected depth-1/depth-2
teachers are hash-gated; replacements are a distinct research lineage, not
silent substitutes. This package does not yet contain a trainer or artifact
download for those exact teachers. Manifests bind dataset content and the
numerical backend.
Finalization accepts all 267 arms and writes the exact 33/15/324 schemas.

## What is maintained versus historical

- `gentk.trace_estimation.trace_hupp_op` is the maintained equal-thirds
  Hutch++ implementation matching Algorithm 1. It requires a sample count
  divisible by three.
- `JacobianOperator(..., differentiable=False)` keeps the cached fast path.
  Figure 6 alone opts student loss actions into `differentiable=True`, which
  rebuilds transforms per action to retain the higher-order parameter graph.
- `paper_experiments/estimators.py` contains only named paper-history
  variants: the m/6 allocation used by the old MLP/GRU panels, the printed
  equal-split one-sided Algorithm 2, and the distinct Pythia m/6/plain-probe
  implementations. The Helena wrappers preserve its separate m/6 action
  accounting while sharing the same estimator engines. They are not
  re-exported by `gentk`.
- Figure 2 has two explicit GRU modes. `corrected` uses `batch_first=True`, so
  the input is batch x time x feature. `historical` reproduces the old source,
  which passed that tensor to a default `batch_first=False` GRU and therefore
  swapped the semantic batch/time axes. Both have 48,000 state entries, so the
  bug was invisible from dimension alone.
- Correct relative error is `abs(estimate - exact) / abs(exact)`. MLP/GRU JSON
  also records the old plotting expression, which divided by `abs(estimate)`,
  under the unambiguous key `historical_plot_relative_error`.

## Package layout

```text
reproduce.py                       one CLI and experiment registry
FIGURE_MAP.md                      paper-object provenance and gaps
paper_experiments/estimators.py    paper-specific historical variants only
paper_experiments/validation.py    Figures 1, 2, and 7; dense smoke checks
paper_experiments/mnist_metrics.py Figure 4 checkpoint training + measurement
paper_experiments/idx_data.py      shared raw IDX reader; no downloads
paper_experiments/helena_campaign.py Figure 5 raw train/analyze/finalize path
paper_experiments/fashion_campaign.py Figure 6 raw paired train/finalize path
paper_experiments/campaigns.py     Figures 3, 5, 6, and 8 configs/adapters
paper_experiments/model_operator.py shared canonical Jacobian construction
paper_experiments/runtime.py       shared timing and shard-range validation
tests/test_trace_reproduction.py   bounded allocations/dense/CLI checks
tests/test_trace_aggregate_schema.py exact aggregate schema/grid/hash gates
tests/test_trace_helena_campaign.py bounded Figure 5 lineage/resume/shard checks
tests/test_trace_fashion_campaign.py Figure 6 gradient/campaign checks
```

The Helena and Fashion renderers consume compact aggregate CSVs from an
external artifact root. They do not read or copy training checkpoints. Helena
and Fashion raw regeneration are separate explicit high-compute source modes;
their finalizers feed the same frozen renderer contracts.
Before creating an output directory, the runner validates the exact CSV
columns and complete paper grid: 20 + 240 Helena rows and 33 + 15 + 324
Fashion rows. The five consumed files total 194,510 bytes. Their observed and
audited v2 SHA-256 identities are recorded in `run_manifest.json`.

Schema-compatible regenerated aggregates are accepted by default. To require
the exact frozen files used for the v2 figure, set:

```bash
GENTK_TRACE_VERIFY_AGGREGATE_HASHES=1 \
python -m research.papers.trace_estimation_iclr.reproduce \
  --figure 5 --output-dir /external/results/trace-v2/figure5
```

## External requirements

| Target | Environment variable | Required external content |
|---|---|---|
| Figure 4 | `GENTK_TRACE_MNIST_ROOT` | Existing MNIST raw IDX cache |
| Figure 4 | `GENTK_TRACE_MNIST_CHECKPOINT_DIR` | Existing `model_init_0.pt`, `model_final_0.pt`; optional with `--train-figure4-checkpoints` |
| Figure 5 frozen mode | `GENTK_TRACE_HELENA_DATA` | `first_95pct_summary.csv`, `accuracy_first_crossings_summary.csv` |
| Figure 5 generation mode | `GENTK_TRACE_MNIST_ROOT` | Standard 60,000/10,000 raw MNIST IDX train/test files |
| Figure 6 frozen mode | `GENTK_TRACE_FASHION_ROOT` | `runs/long_sweep`, `runs/hidden_sweep`, `runs/lambda04_2000` aggregates |
| Figure 6 generation mode | `GENTK_TRACE_FASHION_DATA_ROOT` | Standard 60,000/10,000 raw Fashion-MNIST IDX files |
| Figure 6 generation mode | `GENTK_TRACE_FASHION_LOGITS_TEACHER` | Exact selected depth-1 teacher checkpoint |
| Figure 6 generation mode | `GENTK_TRACE_FASHION_HIDDEN_TEACHER` | Exact selected depth-2 teacher checkpoint |
| Figures 3/8 | none accepted yet | Verified final all-block runner and saved CSVs are still missing |

The frozen aggregate identities and exact schemas are listed in
[`FIGURE_MAP.md`](FIGURE_MAP.md). Hash verification is opt-in so independently
regenerated, schema-complete summaries remain usable and are clearly marked as
not matching the frozen v2 inputs.

Use `GENTK_TRACE_DEVICE=cuda` or `--device cuda` only after checking available
memory. Figure 3 was run on an NVIDIA L40S; exact Pythia-410M evaluation took
about 8,329 seconds in the paper.

## Known source gaps and manuscript discrepancies

- The recovered August Pythia archive captures only the final hidden state. It
  is useful provenance but is not valid source for the v2 all-block state, so
  Figures 3 and 8 fail with an actionable message instead of fabricating a
  result.
- The editable Figure 1 overview schematic and final manual Inkscape edits for
  several figures were not recovered. Numeric components can still be rerun.
- Figure 4 prose says one hidden layer, while the source/checkpoint architecture
  has two 256-unit hidden layers. The code follows the source.
- Figure 4 panel A is the **squared** Frobenius norm, despite looser prose in
  the main text.
- Figure 6's actual student objective uses Fashion-MNIST labels plus tangent
  regularization. It is not output-logit distillation, despite the figure
  caption's phrase “trained on a pretrained teacher's output.” The teacher and
  student widths also differ (512 versus 128), as the appendix correctly says.

These are preserved as provenance facts, not normalized away.
