# arXiv:2511.10796v2 figure, algorithm, and table map

Paper audited: arXiv:2511.10796v2, submitted September 30, 2026. The official
source is `main_cleaned.tex`; line numbers below refer to that v2 source. The
audit workstation used `$JAMES=/home/ws3/Desktop/james` to compare the paper
with the older `gentk`, `kpflow`, and `old_ver_kpflow` trees. Those absolute
lineage paths are provenance, not runtime dependencies of this package.

## Inventory and reproduction status

| Object | Official asset / TeX lines | Topic | Clean entry point | Status |
|---|---|---|---|---|
| Figure 1 | `sample_fig_1.pdf`, 109–115 | Overview and MLP/GRU speedup | `--figure 1` | JSON-only numerical components; speedup aggregation/renderer and editable schematic missing |
| Algorithm 1 | 186–197 | Equal-thirds Hutch++ | `gentk.trace_estimation.trace_hupp_op` | Maintained |
| Algorithm 2 | 205–216 | Equal-split one-sided estimator | `algorithm2_equal_split_one_sided` | Runnable paper-local reference |
| Method table | 222–237 | Hutch++/one-sided tradeoffs | Documentation | No empirical input |
| Figure 2 | `trace_estimate_gru.pdf`, 241–246 | GRU hidden-state trace | `--figure 2` | JSON-only campaign; corrected/historical layout explicit; paper panel renderer missing |
| Figure 3 | `pythia_410m_all_blocks_16_tokens_combined_without_zoom_panel.pdf`, 269–276 | Pythia-410M | `--figure 3` | Blocked on missing final all-block source/CSVs |
| Figure 4 | `extras.pdf`, 294–299 | MNIST norm/alignment/effective rank | `--figure 4` | JSON-only campaign; paper checkpoints can be supplied or regenerated from raw IDX; metric aggregation/renderer missing |
| Figure 5 | `main_rank_accuracy_hidden_ntk.pdf`, 315–320 | Rich/lazy recurrent learning | `--figure 5` | Frozen renderer and sharded raw generation runnable |
| Fashion result table | 341–358 | Paired test-accuracy gains | Figure 6 JSON | Aggregate-derived |
| Figure 6 | `fashion_mnist_ntk_paper_summary.pdf`, 361–370 | Teacher/student NTK regularization | `--figure 6` | Frozen renderer and sharded raw generation runnable; exact teacher checkpoints are external and have no regeneration route here |
| Figure 7 | `trace_estimate_mlp.pdf`, 504–509 | Deep-MLP output trace | `--figure 7` | JSON-only campaign; paper panel renderer missing |
| Table 1 | 540–559 | Pythia dimensions | Figure 3/8 plans | Configuration-derived |
| Figure 8 | `pythia_14m_all_blocks_16_tokens_combined_without_zoom_panel.pdf`, 675–681 | Pythia-14M | `--figure 8` | Blocked on missing final all-block source/CSVs |

## Execution contract

`--dry-run` resolves the exact repeat and budget indices without loading a
model, dataset, or checkpoint and without creating an output directory. Real
paper-scale runs of Figures 1, 2, 4, 5 generation, 6 generation, and 7 require
`--confirm-paper-scale` plus a strict subset of the full work grid; the only
way to permit a monolithic run is the explicit `--allow-unsharded-paper`
override. Slice validity, blocked Pythia selections, MNIST inputs, and aggregate
CSV roots are checked before the output directory is created. Every successful
or failed started run retains a status-bearing incremental manifest.

Figures 1, 2, 4, and 7 currently stop at per-run JSON. They do not yet merge
shards, compute the published median/IQR or timing summaries, or render the
paper panels. Their entrypoints are numerical campaigns, not complete figure
reproduction commands.

## Figure 1 — paper overview

**Caption/topic.** A schematic of a state-space NTK accessed through matvecs,
plus speedup-versus-accuracy curves for the MLP and GRU. The caption reports
roughly 80x and 10,000x speedups at 99% accuracy and 50-run median/IQR curves.

**Historical source.** The numeric top-right panels came from
`$JAMES/kpflow/examples/trace_paper/main.py`: `time_to_err` at 113–128,
`plot_speedup` at 218–263, and its call/save at 477–484. The same file builds
the MLP and GRU operators at 27–72 and measures them at 337–363 and 402–470.
The final overview PDF is a manual composite; its editable schematic source was
not recovered.

**Clean source.** `reproduce.py --figure 1` runs `dense_operator_checks`, the
Figure 2 GRU bundle, and the Figure 7 MLP bundle, writing numeric components to
JSON. It explicitly reports that it cannot recreate the final schematic.

**Inputs/compute.** No dataset. Paper preset uses 50 repeats and exact
state-basis traces; the historical GRU exact evaluation was about 26 minutes.

**Canonical choice.** Rerun the numeric components with the maintained package;
do not copy the old composite or its generated curves into source control.

## Algorithm 1 — Hutch++ NTK trace estimator

**Printed algorithm.** With `m` divisible by three, draw two `n x (m/3)`
Rademacher matrices, form an orthonormal basis for the operator image of the
first, project the second into its complement, and add range plus residual
trace estimates. It uses exactly `m` operator actions (`2q+r`, `q=r=m/3`).

**Canonical implementation.** `src/gentk/trace_estimation.py`,
`trace_hupp_op`. The MLP/GRU smoke preset imports this function directly; there
is no paper-local copy.

**Historical variants kept separate.** The original MLP/GRU panels used
`q=m//6`, `r=(m-q)//2`, with an odd-leftover adjustment to `q`; this is
`historical_panel_m6_hutchpp`. Pythia used
`q=floor(m/6)`, `r=floor((m-q)/2)` without that adjustment; this is
`historical_pythia_m6_hutchpp`. They reproduce measurements but do not redefine
the public API. Figure 5 has another historically exact allocation:
`q=floor(m/6), r=m-2q` for Hutch++ and `q=floor(m/6), r=m-q` for the
forward one-sided trace. Its named Helena wrappers share the same paper-local
engines rather than copying an estimator implementation.

## Algorithm 2 — one-sided NTK trace estimators

**Printed algorithm.** Split an even `m` equally, QR the first state- or
parameter-space probe matrix, project the second into its complement, and
estimate `||G(Q)||_F^2 + (2/m)||G(B)||_F^2`, where `G` is a VJP (RHutch) or JVP
(FHutch). The paper gives the derivation at 200–220.

**Clean source.** `paper_experiments/estimators.py`,
`algorithm2_equal_split_one_sided`.

**Historical mismatch.** The old MLP/GRU source used `q=m//6` and `m-q`
residual directions (`historical_panel_m6_one_sided`). The saved Pythia runs
used plain independent probes with no QR or residual split
(`historical_pythia_plain_one_sided`; v2 lines 627–646). These variants are
named separately so a reproduction cannot silently claim Algorithm 2 while
running a different estimator.

## Method tradeoff table (unnumbered)

**Content.** Hutch++: robust `O(1/m^2)` variance but requires both AD
directions. One-sided: only forward or reverse AD, but `O(1/m)` variance.

**Source/dependencies.** TeX-only conceptual table at 222–237; no data or
script. Its claims follow Algorithms 1–2. No generated table belongs in this
repository.

## Figure 2 — GRU hidden-state NTK trace

**Caption/topic.** Trace estimate versus sample count, relative error versus
runtime, and a low-runtime zoom for a GRU hidden state over every evaluation
time. Published dimensions are `B=50`, `T=15`, input width 10, hidden width 64,
state dimension 48,000, parameter count 14,592, and 50 repeats. The exact trace
time in the caption is 1,557.72 seconds.

**Historical source.** `$JAMES/kpflow/examples/trace_paper/main.py`:
`get_operators_gru` 27–47, `timing_old` 337–363, experiment launch 435–457,
and `plot_results` 140–216. Estimators are in sibling `trace_methods.py`: exact
3–9, m/6 Hutch++ 11–29, and m/6 one-sided 31–52. The official v2 PDF is byte
identical to the earlier local `figures/trace_estimate_gru.pdf`.

**Important semantic bug.** The old model constructed `nn.GRU` with default
`batch_first=False` but supplied an input shaped `(B,T,input)`. It therefore
treated 50 as sequence length and 15 as batch size. The raw output still has
shape `(50,15,64)`, hiding the bug. The clean `TraceGRU` exposes `corrected`
and `historical` layouts and records them in distinct JSON branches.

**Clean source.** `paper_experiments/validation.py`: `TraceGRU`,
`_operator_bundle`, and `run_trace_validation`. It builds a canonical
`gentk.JacobianOperator`, its Gram operator, and runs public equal-thirds
Hutch++ in smoke mode. Paper mode uses explicitly historical panel estimators.

**Inputs/compute.** Gaussian input only; no dataset/checkpoint. CPU smoke is
small. Paper mode performs a 48,000-coordinate exact trace and is accelerator
work. The old saved exact time was 1,577.72 seconds, whereas the caption says
1,557.72, so timing should not be treated as bitwise provenance.

## Figure 3 — Pythia-410M all-block trace

**Caption/topic.** All 16 token representations at every one of 24 block
outputs, state dimension 393,216, differentiated parameter count 353,822,720;
trace/error/speedup curves show medians and IQRs over 20 repeats.

**Recovered precursor.** The strongest local source is
`$JAMES/old_ver_kpflow/kpflow/notebook_examples/send_pythia.zip`, internally
`send_pythia/examples/tbtt/kpflow_pythia_distillation_2026-08-22/`
`kpflow_pythia_distillation/examples/pythia/analysis/`. Relevant files are
`benchmark_trace_estimators.py`, `common_pythia_ntk.py`,
`plot_figure2_transformer.py`, `plot_transformer_trace_speedup.py`, and
`run_released_transformer_figures.sh`. The benchmark loads/builds operators at
193–284, computes exact trace at 310–402, randomized estimates at 404–472, and
defines prompt/budgets at 486–548. The launcher fixes models/revision at 18–21,
sequence/state at 25–29, 20 repeats at 29, exact chunks of eight at 39–44, and
base seed 20260825 at 52.

**Why it is not v2 source.** That archive's `full_hidden` selector uses only
`result.hidden_states[-1]`, yielding state dimensions 2,048/16,384. V2 requires
stacking `result.hidden_states[1:]` to obtain 12,288/393,216. No exact final
runner or result CSV was recovered, and the anonymous code snapshot likewise
contains neither Pythia source nor results. The CLI therefore refuses to
substitute the precursor.

**Exact v2 configuration.** Model `EleutherAI/pythia-410m-deduped`, revision
`step143000`; fixed prompt recorded by `--dry-run`; first 16 tokens without
special tokens; batch one; float32 actions; exclude vocabulary output head;
budgets 6/12/24/48/96; 20 repeats; base seed 20260825. Exact trace:
`2.2869e10` in 8,328.58 seconds on an NVIDIA L40S. Hutch++ actual action counts
are 4/9/18/36/72; RHutch/FHutch use `m` independent directions.

**Gap.** Figure 3 remains blocked until the exact all-block runner and saved
measurements are recovered or independently regenerated and checked against
the published state/parameter counts.

## Figure 4 — MNIST NTK norm, alignment, and effective rank

**Caption/topic.** Relative error versus percentage of exact runtime for the
post-training squared Frobenius norm, initial/final NTK alignment, and
post-training effective rank; 50 repetitions on 512 MNIST test examples.

**Historical source.** `$JAMES/kpflow/examples/trace_paper/main.py`:
`get_operators_mlp_trained` 75–86, `plot_extras` 265–325, metric definitions
328–400, and run/save block 459–470. `train_mlps.py` defines the actual model
at 25–37 and training pipeline below it. Compact source plus the only complete
66 MB data/result tree lives in `$JAMES/kpflow/examples/trace_paper`; the old
clean-repo snapshot had source/figures but omitted the data.

**Clean source.** `paper_experiments/mnist_metrics.py`: `MNISTMLP`, raw IDX
loading, `train_mnist_checkpoints`, and `run_mnist_metrics`. Smoke mode uses
synthetic inputs. Paper mode builds canonical Jacobian/Gram operators and can
either read an existing initial/final checkpoint pair or regenerate it with
`--train-figure4-checkpoints`. Regeneration follows the source call (seed
1337, five epochs, Adam `1e-3`, batch 128), commits resumable state after each
epoch, and writes only below the explicit output directory.

**Discrepancies.** The main-text setup says one 256-unit hidden layer; the
actual checkpoint model is 784-256-256-10. Panel A computes
`trace(K_f K_f^T)=||K_f||_F^2`, not the unsquared norm. The old plot divided
absolute error by the estimate; clean output uses the exact value denominator.

**Compute/dependencies.** Raw MNIST IDX cache and torch. Existing checkpoints
are optional when regeneration is selected. The clean loader removes the
historical torchvision ABI dependency and never downloads. The archived and
clean seed-1337 initial states match exactly; final checkpoint bytes may vary
with Torch/CUDA/data-loader versions even though the source configuration is
fixed. Paper state dimension is 5,120.

## Figure 5 — high-resolution rich/lazy recurrent learning

**Caption/topic.** At matched 95% test accuracy: hidden-state and hidden-NTK
alignment versus initialization rank; hidden-NTK alignment and effective rank
versus test accuracy for representative ranks. Three seeds per rank; SEM bands.

**Canonical local source.** This is **not** `send_to_j_helena`. The exact v2
lineage is `$JAMES/old_ver_kpflow/kpflow/examples/exploratory_rank_time_ntk`:

- `common.py` 21–32: 20 ranks, seeds 8021–8023, 101 checkpoints, 10,000 steps;
- `run_job.py` 27–51: 300 units, gain 1.5, `dt=tau=100 ms`, SGD 0.003,
  momentum 0.9, batch 200, gradient clip 10;
- `analyze_one.py` 43–81 and 171–276: model/arguments, fixed anchors, initial
  operator, checkpoint loop; hidden state, `W_rec`, 20 anchors, Hutch++ 24,
  three repeats, estimator seed 91021;
- `plot_results.py` 38–64 validates 60 x 101 = 6,060 rows; 417–426 writes the
  compact aggregate CSVs;
- `plot_main_figure.py` 133–227 reads matched/trajectory summaries and renders
  panels A–C. V2 uses `--trajectory-axis accuracy`.

The exact official final PDF survived as `$JAMES/main_rank_accuracy_hidden_ntk.pdf`.
It was manually adjusted in Inkscape on September 24; the script-rendered PDF
is visually equivalent but not byte-identical.

**Historical state-selection trap.** `analyze_one.py` defaults to `output`.
Consequently `run_job.py`, which omitted `--state`, generated the earlier
logit-state CSV. The paper asset is the later hidden campaign:
`hidden_worker.py` passes `--state hidden`, and `finalize_hidden.py` waits for
those rows. The clean path fixes `output_scope=final_hidden`,
`parameter_scope=W_rec`, and `trace_side=forward`; it never inherits that old
default implicitly.

**Clean source.** Frozen mode remains `campaigns.render_helena`: it reads only
`first_95pct_summary.csv` and `accuracy_first_crossings_summary.csv`, verifies
the full 20-rank/12-level grids, and emits a PNG/JSON outside the repository.
`paper_experiments/helena_campaign.py` is the consolidated raw path. It uses
the shared IDX reader, canonical `gentk.JacobianOperator` and operator algebra,
and named historical estimator wrappers. Training and analysis run at each
checkpoint boundary, so only the initial model and latest atomic training
boundary are retained. An interruption during analysis resumes that same
boundary without replaying its SGD update.

`--figure5-source generate --figure5-shard INDEX/COUNT` deterministically
partitions the seed-major/rank-minor 60-job grid; paper mode requires
`COUNT >= 2` and `--confirm-paper-scale`. After all shards finish,
`--finalize-figure5-shards CAMPAIGN_ROOT` rejects duplicate, missing,
non-paper, non-finite, wrong-state, wrong-parameter, wrong-probe, or incomplete
jobs, and campaigns mixing IDX content or numerical backends, before creating
output. It writes the exact two renderer schemas and
calls the unchanged aggregate renderer. Smoke mode uses tiny synthetic data.

**Raw requirements/compute.** Row-wise sequential MNIST; 55,000 train/5,000
validation/10,000 test; 60 training runs and 6,060 analyzed boundaries. The
original all-snapshot tree is about 4.8 GB, but the clean campaign does not
materialize it. The historical trace campaign took 18.3 hours on a GTX Titan,
so an accelerator and multiple shards are still expected. The two consumed
compact aggregates contain exactly 20 matched rows and 240 trajectory rows
(20 ranks x 12 accuracy levels) and occupy 50,984 bytes total. They remain the
cheapest figure-reconstruction input; raw IDX data, states, and aggregates are
never committed. One reviewed rendering is promoted to the root gallery.

**Port validation.** On the original CUDA environment, rank 5/seed 8021
matches the archived step-0 initialization and step-4 SGD snapshot bit for
bit. Canonical-operator step-0 trace/effective-rank values agree with the
legacy closure to transform/backend roundoff. Reaggregating all 6,060 archived
hidden rows reproduces both frozen CSVs to below `6e-14` absolute error. CPU
low-rank SVD can differ slightly from the archived CUDA initialization and is
therefore intended primarily for smoke execution.

## Fashion result table (unnumbered)

**Content.** Globally selected logits `lambda=0.7` gives test-accuracy gains
of `+0.62 +/- 0.15`, `+0.77 +/- 0.12`, and `+0.53 +/- 0.16` percentage points
for N=250/500/1000, with 5/6, 6/6, 6/6 paired wins. Hidden `lambda=0.5` gives
`+0.98 +/- 0.22`, `+0.49 +/- 0.23`, and `-0.21 +/- 0.16`, with 3/3, 3/3,
1/3 wins.

**Source.** V2 TeX 341–358. The values are recomputed by `render_fashion`
from `long_summary.csv` and `hidden_summary.csv`, rather than hard-coded as a
generated table.

## Figure 6 — Fashion-MNIST NTK regularization

**Caption/topic.** Panel A: final test-accuracy gain across logits-NTK weights
and training-set sizes. Panel B: long-horizon teacher/student alignment for CE
and `lambda=0.4` at N=500. Panel C: long-horizon paired accuracy gain at N=250
and 500. Bands are SEM.

**Canonical local source.** `$JAMES/old_ver_kpflow/kpflow/examples/`
`fashion_mnist_ntk`:

- `experiment.py` 37–75 configuration, 78–102 model, 105–145 operator,
  150–162 hidden partial trace, 178–221 teacher sketch, 229–244 alignment,
  535–705 training, and 614 objective;
- `run_sweep.py` 17–64 launch grid and 67–92 CLI;
- `analyze_long_sweep.py` 16–33 load, 36–86 arms, 89–111 paired values,
  114–147 aggregation, 150–215 trajectories, 218–233 saves;
- `$JAMES/old_ver_kpflow/kpflow/notebook_examples/`
  `build_fashion_mnist_teacher_student_ntk.py` 370–414 global logits-lambda
  selection, 422–529 hidden analysis, 540–567 result table, 574–579 focus
  campaign, and 692–813 final figure.

**Data variants and chronology.** `runs/long_sweep`: six seeds, three sizes,
11 lambdas, 200 epochs. `runs/hidden_sweep`: three seeds, five lambdas, 150
epochs. `runs/lambda04_2000`: six seeds, N=250/500, lambda 0/0.4, 2,000
epochs. The Matplotlib paper figure was created September 19 and manually
edited in Inkscape September 21. Later hidden-MSE experiments are follow-up
research and are not Figure 6.

**Clean source.** Frozen mode remains `campaigns.render_fashion`, which reads
the three compact aggregate roots, renders the panels, and derives the six-row
table. `paper_experiments/fashion_campaign.py` consolidates raw training and
aggregation without copying the old `OutputNTKOperator`: teacher and student
actions use canonical `gentk.JacobianOperator`/Gram operators. Only the
paper-specific teacher-range sketch cosine is local. Cached no-grad teacher
actions are shared across lambdas; live student actions opt into fresh
higher-order transforms and have dense value/gradient oracle coverage for
both logits and the fixed-probe hidden partial trace.

`--figure6-source generate --figure6-shard INDEX/COUNT` partitions 39 paired
family/size/seed jobs (267 lambda arms); paper mode requires at least two
shards and confirmation. Atomic state is retained only at the published
snapshot schedule. Finalization rejects missing/duplicate arms, incomplete
trajectories, mixed IDX fingerprints, mixed numerical backends, and wrong
teacher hashes before writing the exact 33/15/324 renderer schemas.

**Raw lineage gates.** Raw mode requires standard 60,000/10,000 Fashion-MNIST
IDX splits and selected checkpoints with SHA-256
`5e1f0deb2fd24caf2009e329b316b321c2c56d5e05eb9760bd6a39815e138c9b`
(depth 1) and
`b6a8df7503ef2caa7f595abb5181c4ccd6a94b0e4e390badc470dd768c9976db`
(depth 2). A newly trained teacher is a distinct lineage and is not silently
accepted as the paper-selected teacher.

**External requirements/size.** Fashion-MNIST, teacher checkpoints
(`teacher_selected.pt` about 4.9 MB and depth-2 `teacher_best.pt` about 8.1 MB)
for raw training, and a full run tree around 5.2 GB. The three aggregate CSVs
actually consumed by this renderer contain 33 logits-grid rows, 15 hidden-grid
rows, and 324 focus-trajectory rows and occupy 143,526 bytes total.

## Frozen aggregate identities

The clean preflight validates the exact CSV columns and complete Cartesian
grids before any renderer creates output. Schema-compatible regenerated files
are accepted and their hashes are recorded. Setting
`GENTK_TRACE_VERIFY_AGGREGATE_HASHES=1` additionally requires the frozen v2
identities below.

| Input | Bytes | SHA-256 |
|---|---:|---|
| Helena `first_95pct_summary.csv` | 3,309 | `fcde31fa9b092a6433d0284c6e0121f9b98577653cc3262837c2772c3906242a` |
| Helena `accuracy_first_crossings_summary.csv` | 47,675 | `0019f3e4bdd48f994c6316f6e2c60a208fb74c6baa7212b9b72c4b9e6a337946` |
| Fashion `long_summary.csv` | 28,716 | `e1ed83c0627021136cc9430503be6e285501e46a9c5dc877ba135cb791c9ddc1` |
| Fashion `hidden_summary.csv` | 13,020 | `3b4fc20c32e64052955634a7fdd6cf6c80fc3bfa1ec1831b7a59fb858ed38dcf` |
| Fashion `lambda04_trajectory_summary.csv` | 101,790 | `833dc25d5387ebcfd93efd6516a1985f775033200e00f6136e418d594cdcef9d` |

Together these five inputs occupy 194,510 bytes. No aggregate is copied into
the repository.

**Caption/manuscript mismatch.** The actual objective is label cross-entropy
plus NTK alignment; students are not trained on teacher outputs. Output-space
teacher/student widths are 512/128, not equal 512-unit networks. The appendix
has the correct architectures.

## Figure 7 — deep-MLP output NTK trace

**Caption/topic.** Trace estimate, relative error/runtime, and low-runtime zoom
for the classical output-space NTK of a 15-layer, width-64 MLP on 50 Gaussian
100-dimensional inputs. State dimension 3,200; parameter count 64,704; 50
repeats. Caption exact time: 1.96 seconds.

**Historical source.** `$JAMES/kpflow/examples/trace_paper/main.py`:
`get_operators_mlp` 49–72, experiments 411–433, estimator loop 337–363, plots
140–216. The official PDF is byte-identical to the local historical figure.

**Clean source.** `validation.py`: `DeepMLP`, `_operator_bundle`, and
`run_trace_validation`; `reproduce.py --figure 7`. The canonical current
Hutch++ path is included in smoke mode; historical panel semantics are named in
paper mode.

**Inputs/compute.** Gaussian inputs only. The saved old exact time was 2.375
seconds, not the 1.96 seconds in the caption, which reinforces that wall-clock
numbers depend on the measurement environment.

## Table 1 — Pythia experiment dimensions

**Rows.** Pythia-14M / Pythia-410M-deduped: 6/24 blocks, width 128/1,024,
4/16 attention heads, FF width 512/4,096, B/T=1/16, state dimension
12,288/393,216, differentiated parameters 7,628,800/353,822,720. The output
projection is excluded.

**Source.** V2 TeX 540–559, backed by the Pythia configuration and expected
dimension checks. `campaigns.PYTHIA_SHARED` plus plans 3/8 are the clean
machine-readable record. The final all-block runner is missing, so these
dimensions are configuration assertions, not locally regenerated results.

## Figure 8 — Pythia-14M all-block trace

**Caption/topic.** Same panels and estimator comparison as Figure 3 for all
six Pythia-14M block outputs and 16 tokens; state dimension 12,288, parameter
count 7,628,800, 20 repeats.

**Source and gap.** It shares the recovered `send_pythia.zip` precursor and the
same final-layer/all-block mismatch described under Figure 3. The final v2
plotting/source CSVs were not recovered. The exact all-block result reported at
v2 lines 662–673 is trace `1.6038e10` in 101.06 seconds; median Hutch++ errors
are 3.05% at m=24 and 0.65% at m=96, with a median 347x fastest-method speedup
at 99% accuracy.

**Clean behavior.** `--dry-run --figure 8` emits the full configuration.
Execution fails actionably until verified all-block source/results are supplied.

## Chronology and canonical-source decisions

1. The original `kpflow/examples/trace_paper` generated the MLP, GRU, and
   MNIST panels with the pre-implicit API and historical estimator splits.
2. A July source-only handoff fixed chunking/device details but vendored a
   `legacy_kpflow` operator stack; it is useful for audit only and is not copied.
3. The August 27 Pythia archive is the strongest recovered Transformer source,
   but predates the all-block v2 state and cannot be promoted unchanged.
4. Fashion aggregates/figure matured September 19–21.
5. The high-resolution hidden-NTK recurrent figure matured September 24; its
   canonical source is `exploratory_rank_time_ntk`, superseding the older
   `send_to_j_helena` subset.
6. The September 30 v2 paper is the specification for captions, dimensions,
   and results. Where source and prose conflict, this map records both and the
   clean code chooses explicit, named semantics rather than silently rewriting
   history.
