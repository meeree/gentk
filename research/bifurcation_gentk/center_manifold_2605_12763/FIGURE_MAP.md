# Figure and data provenance for arXiv:2605.12763v2

This map was made from the v2 TeX source and the local experiment trees. Paths
are absolute so that similarly named generations cannot be confused. The
source-only adapter validates these external inputs but does not vendor them.

The paper has seven numbered figures and one normal-form table. Every final
PDF reports Inkscape 1.4.2 as its creator, so none is a byte-for-byte direct
Matplotlib product. Byte-identical copies of all seven official assets are the
visual source of truth in [`figures/bifurcation/`](../../../figures/bifurcation/).
The actual historical panel scripts are preserved in
[`paper_sources/`](paper_sources/README.md). The maintained modules elsewhere
in this package are current-GeNTK API migrations and numerical audits; their
clean layouts are not replacements for the published figures.

| Paper item | Exact gallery asset (published bytes) | Canonical numerical source | Maintained API-migration status |
|---|---:|---|---|
| Figure 1 | [`figure_01_student_teacher_bifurcation.pdf`](../../../figures/bifurcation/figure_01_student_teacher_bifurcation.pdf) (2,010,867) | `bif_ntk/main/tasks/rnn_fixed_point_bifurcation_demo_nd_bias_sgd_snapshots.py` plus v7 compositor | Partial raw-v7 audit; restricted-GeNTK and editorial panels omitted; manual v8 compositor unavailable |
| Figure 2 | [`figure_02_normal_form_sensitivity.pdf`](../../../figures/bifurcation/figure_02_normal_form_sensitivity.pdf) (6,326,183) | `bif_ntk/pitchfork/bifurcation_dg_h_summary_highres.py` | Numerical API migration in `normal_forms.py`; not the Inkscape visual source |
| Table 1 | TeX lines 206--233 | Analytic normal forms | Maintained as `corrected` Figure-2 mode |
| Figure 3 | [`figure_03_dense_cmrl_validation.pdf`](../../../figures/bifurcation/figure_03_dense_cmrl_validation.pdf) (426,523) | `dense_coupled_five_spectra.py` and `dense_coupled_five_validation.py` | Numerical API migration shared with Figure 7 in `dense_validation.py` |
| Figure 4 | [`figure_04_joint_task_interference.pdf`](../../../figures/bifurcation/figure_04_joint_task_interference.pdf) (332,148) | `paired_motifs/make_behemoth_figure1.py` | Audit renderer remains blocked: panels F/G differ from the manuscript caption |
| Figure 5 | [`figure_05_low_rank_natural_gradient.pdf`](../../../figures/bifurcation/figure_05_low_rank_natural_gradient.pdf) (22,012) | paired-motif true-residual natural-gradient runner and plotter | Current-API common-horizon generator plus frozen-input audit renderer |
| Figure 6 | [`figure_06_memorypro_operator_signatures.pdf`](../../../figures/bifurcation/figure_06_memorypro_operator_signatures.pdf) (2,150,756) | flexible-multitask analysis/continuation scripts | Separate-axis paper audit plus post-paper corrected lineage; neither replaces the official composite |
| Figure 7 | [`figure_07_full_dense_validation.pdf`](../../../figures/bifurcation/figure_07_full_dense_validation.pdf) (88,983) | same dense-coupled pair as Figure 3 | Numerical API migration shared with Figure 3 in `dense_validation.py` |

## Figure 1: student--teacher pitchfork

### Source and functions

Training source:

`/home/ws3/Desktop/james/bif_ntk/main/tasks/rnn_fixed_point_bifurcation_demo_nd_bias_sgd_snapshots.py`

- 41,369 bytes; SHA-256
  `1ccb32166877a3a372a8066c76e938c6d0785f1321f99a9901fcb2468a825871`.
- `make_teacher_four_stable_nd` (line 110) embeds the teacher.
- `compute_ntk_surrogate` (line 301) forms the historical dense surrogate.
- `run_experiment` (line 489) trains the student and records diagnostics.
- `save_snapshot_checkpoint` (line 442) freezes the local dynamics.
- `run_and_save_demo` (line 929) fixes `T=25`, batch 256, seed 2, and SGD.

The exact same bytes occur at
`/home/ws3/Desktop/james/RNN-Learning-Theory/four_fp/train_original.py`.
That is a copied descendant, not an independent implementation.

Last code-generated compositor:

`/home/ws3/Desktop/james/bif_ntk/main/tasks/deep_analysis_bif/make_crisp_paper_figures_v7.py`

- 17,820 bytes; SHA-256
  `f00f1120179d431f4b4b527e101efacb291e7df5820509c61914eceb9c3090f0`.
- `build_merged_figure` is at line 464.
- `compute_restricted_ntk_curve` is at line 430.
- No `v8` source exists locally. The official v8 PDF was created in Inkscape
  on 2026-08-03.

### Run and omitted inputs

Canonical run directory:

`/home/ws3/Desktop/james/bif_ntk/main/tasks/out_zoom_dense_3/`

The run is hidden size 16, trajectory length 25, batch 256, 8,000 SGD steps,
learning rate 0.005, seed 2, float64. The dense snapshot index places the
fixed-point birth at step 2,920. The whole directory is 42,975,907 bytes; the
257-file `model_snapshots/` bundle alone is 3,789,765 bytes.

Minimal identity anchors:

| Input | Bytes | SHA-256 |
|---|---:|---|
| `model_snapshots/run_context.pt` | 859,824 | `c29390105861c3027f428709650d867053045dfba6c4300ecf4b6b0ae4ccb4ec` |
| `model_snapshots/snapshot_index.jsonl` | 96,001 | `30e1c1c1b3aa393da80195ddaad04b58c0b8b0a4da25069eda4c1c4eed1c797c` |
| `model_snapshots/snapshot_step_002860.pt` | 5,094 | `f66bce5002556df1e57adbe32f34b419edca982ee197a30d0552590ee496ba71` |
| `model_snapshots/snapshot_step_002900.pt` | 5,094 | `487333c8e2b920186dbe6b1a44b4663ff24ba9993dc8f9636a304e430fde04ca` |
| `model_snapshots/snapshot_step_002920.pt` | 6,630 | `b1317c699f2f29ecefd534e44c2b1227410f88d4024dea8b79819507aeb879dd` |
| `model_snapshots/snapshot_step_002940.pt` | 6,630 | `f0e4e85d2c5a63483f4a31342bc4bd8b55e624ac9bf3dde27952f081507ed70c` |
| `model_snapshots/snapshot_step_003000.pt` | 6,630 | `340f5e529b4ac87818f125dca4af61179ae9cccfaca68d3c2cb8951635ea1ea1` |
| `model_snapshots/snapshot_step_007999.pt` | 11,302 | `daf617c0ed6749b853c41d895ed6b967e207182b8966a67ccd21f5b567c62f37` |

The checkpoints, intermediate PNGs, and old composites are not vendored.
`figure1_training.py` is the consolidated raw generator: it preserves the
float64 task, vanilla SGD, dense historical surrogate, fixed-point search, and
the exact 8,000-step/253-snapshot paper configuration. It writes only below an
explicit output directory, records running/failed/complete status, and can
resume from an atomic state file. `external_figures.py` reads either that fresh
source tree or the frozen context, metric index, five phase snapshots, and
final snapshot above. It reconstructs loss, entropy effective rank,
teacher/student trajectories, and the five phase portraits:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 1 --verify-inputs \
  --output-dir /tmp/cmrl-figure1

python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 1 --figure1-source generate \
  --confirm-paper-scale --output-dir /scratch/cmrl-figure1-regenerated
```

This is a partial reconstruction of the last reproducible numerical lineage,
not the unavailable manual v8 composition and not a claim of pixel identity.
The v7 compositor also computed a restricted-GeNTK curve that the maintained
renderer does not currently emit; the official editorial schematic/theorem
panels are likewise absent.

## Figure 2 and Table 1: normal-form amplification

Historical source:

`/home/ws3/Desktop/james/bif_ntk/pitchfork/bifurcation_dg_h_summary_highres.py`

- 19,115 bytes; SHA-256
  `5c39fca7908a490d0d0e1e24b286459435dc0ebe50e899e3bc5c1c6fcda4a924`.
- `update_scalar` (line 51) defines the four scalar maps and sensitivities.
- `compute_scalar_landscape` (line 69) unrolls their derivatives.
- `compute_neimark_sacker_landscape` (line 111) handles the complex pair as
  two real dimensions.
- The source uses 1,536 samples on each axis, chunks of 64 rows, and 25
  timesteps. It uses Torch and also writes a Plotly surface; neither is needed
  for the paper's static numerical content.

### Frozen inconsistency

The figure generator and Table 1 are not the same model:

| Case | Figure generator (`paper-faithful`) | Table 1 (`corrected`) |
|---|---|---|
| Saddle-node | `alpha + (-mu) - alpha**2` | `alpha + mu - alpha**2` |
| Flip | `-(1+mu) alpha - alpha**3` | `-(1+mu) alpha + alpha**3` |
| Neimark--Sacker | `(1+mu) R h - ||h||**2 h` | `R((1+mu)h - ||h||**2 h)` |

The table caption says signs are chosen so new stable branches/orbits occur for
positive `mu`; that statement matches the corrected column. `normal_forms.py`
implements both choices and records the selected mode in every output. It does
not silently rewrite the published figure.

Table 1 is analytic and has no checkpoint or data file.

## Figures 3 and 7: dense-coupled validation

Final external source pair:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/xavier_scaling_bifurcation/dense_coupled_five_spectra.py`

- 13,754 bytes; SHA-256
  `859d45ebf4eef401cd835b3ee5c306ff6c32182d26247a3cce681bf34fc8d41d`.
- `coupled_linear_family` constructs the randomized stable bulk, dense
  orthogonal mixing, and critical--bulk coupling.
- `locate_event` brackets and refines the unit-circle crossing.
- `transcritical` and `saddle_node` construct the nonzero branches used in the
  schematic spectra.

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/xavier_scaling_bifurcation/dense_coupled_five_validation.py`

- 18,061 bytes; SHA-256
  `a69e4fa9a111138efc60367eed8b9f6d714227df60096d11477a7c517e956ddc`.
- `critical_bases` selects the one-dimensional real critical channel, or the
  two-dimensional real Neimark--Sacker plane.
- `nonzero_setup` constructs stable transcritical and saddle-node branches.
- `tangent_metrics` propagates the exact full-parameter tangent and CMRL
  approximation.
- `run_job` sweeps cases, seeds, and distances.

These scripts are self-contained and do not import `kpflow`; their directory
name reflects ancestry, not a runtime dependency. Fifteen overlapping scripts
remain in the historical folder. This package consolidates only the final pair
into `dense_validation.py`, making Figures 3 and 7 two views of one result
instead of copying two script generations.

### Paper setting and frozen result identity

- 32-dimensional tanh RNN.
- 1,056 trainable parameters: every entry of `W` plus `b`.
- Batch 2; last 6 states retained.
- Five independent randomized seeds.
- Fourteen distances from `1e-1` to `2e-4`.
- Coupling strength 0.05.
- The paper result checkpoints use 1,024 tangent steps. A later script default
  of 2,048 is not the frozen paper run.

Frozen result directory:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/xavier_scaling_bifurcation/results/dense_coupled_validation/five_type_validation/`

| Result | Bytes | SHA-256 |
|---|---:|---|
| `all_rows.csv` | 74,731 | `26c2523d3b13223ef444598def646fd37e91a8e469f048cfdb70a8aa68b0777c` |
| `all_rows.json` | 211,678 | `45ba0eacb03cc9ed6c3061d038da6209df164fe8987c5796cfe091c721ed413f` |
| `summary.json` | 1,997 | `c9eb3bb3c4135db06858a499268534b2783c7714bb14eb959e68353bc1251491` |

Spectrum construction summary:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/xavier_scaling_bifurcation/results/dense_coupled_validation/five_spectrum_crossings/construction_summary.json`

- 1,374 bytes; SHA-256
  `af2d54a28d073edfb556904c1abb150b2068b0a0419cd6f397eb7f2255abbd5c`.

No frozen result is copied. The package recomputes rows and writes them only
to the requested output directory. The smoke preset is deliberately smaller
and cannot be cited as the paper result.

## Figure 4: paired fixed-point/orbit motifs

Canonical compositor:

`/home/ws3/Desktop/james/RNN-Learning-Theory/paired_motifs/make_behemoth_figure1.py`

- 16,945 bytes; SHA-256
  `681670bd74665647d2990c2136624aacd18025a69566b7f2527fb7d01ebc8a7f`.
- `plot_task`, `plot_loss`, and `plot_bifurcation` build raw panels A--C.
- `plot_effective_rank`, `plot_state_rank`, and `plot_local_prediction` build
  raw panels D--F.
- `plot_dynamics_row` builds raw panel G from five checkpoints.

The official Inkscape composite reorders panels: raw G becomes paper D, while
raw D/E/F become paper E/F/G. A direct call to the script will therefore not
have the final paper's panel order.

Upstream computations include:

- `/home/ws3/Desktop/james/RNN-Learning-Theory/paired_motifs/analyze_autonomous_operator_signatures.py`
  (SHA-256 `3a7923839ceac8708a1e6ba1ce8338fbb8a202c2d03613a257cd63e46c14da28`);
- `/home/ws3/Desktop/james/RNN-Learning-Theory/paired_motifs/resolve_autonomous_fixed_point_branches_240k.py`
  (SHA-256 `c851ecd3e82b9a517ce5eb0773aa498a4d33729a6721af55f4cd7024dc61c134`).

Canonical data root:

`/home/ws3/Desktop/james/RNN-Learning-Theory/data/paired_motifs_autonomous_ic_2d_n64_T32_seed0/`

The whole root is 331,497,419 bytes. Plot-minimal context, operator tables,
branch tables, and the five selected checkpoints total 2,941,762 bytes before
including the chained training histories. The required tables are:

| Input | Bytes | SHA-256 |
|---|---:|---|
| `run_context.pt` | 552,368 | `d28773906de0bebd09e10c2f8f14d79e8ff8d8e9494451cd8aab71d64d667b7e` |
| `paper_testable_criteria/operator_checkpoint_metrics.csv` | 38,134 | `73cfecf509b03cb5911d449051df6cda1ecc7f2f9218755a42b66b78faaff459` |
| `paper_testable_criteria/large_loss_events/operator_checkpoint_metrics.csv` | 18,265 | `c161ead6fde51de64769f63dcadeb8e5ee80af51fa352be88ee1d99dd40f9e30` |
| `bifurcation_continuation_full_2m/fixed_point_branches_first_240k_resolved.csv` | 2,136,285 | `2355dba40dc47b58ca778a45a0a97155e3150258a0a9cab815adef961bb9ac0c` |

The selected checkpoints are:

| Step and path beneath the canonical data root | Bytes | SHA-256 |
|---|---:|---|
| 0: `long_100k/equal_joint/snapshots/step_0000000.pt` | 19,703 | `1c53354a8668f13e02a566a1dd072b6ee727c7599386242796bc4b9185a12579` |
| 8,800: `long_100k/equal_joint/snapshots/step_0008800.pt` | 19,703 | `7d77569bca50ce34cf75f441cc37f5dc669559be1808326d29ffab165f206a09` |
| 75,000: `long_100k/equal_joint/snapshots/step_0075000.pt` | 19,703 | `078e259b7f65ea6eece7291036762d3b15111d0716c1bb79013c3f4a95518a38` |
| 150,000: `diagnostic_replay_500k/snapshots/step_0150000.pt` | 19,895 | `dbe80da0ef8944b4bc4e300c6cf4c82197e6dddd2060a661a1cea13c9af3abeb` |
| 1,999,999: `long_2m/equal_joint_continued_from_500k/snapshots/step_1999999.pt` | 19,895 | `3d37cb220f419c6af21190537409ee769ed253c2c6580c5540f9de15e321ec4a` |

The resolution rule is also recorded in `paper_figure1/figure1_sources.json`
and `load_checkpoint_chain`.

`external_figures.py` additionally validates all three history logs and their
resume contexts before joining them, then validates the five checkpoints
above. Its layout follows the paper's final order, but two plotted quantities
do not follow the official caption: panel F uses
`field_top{1,2}_energy_fraction` rather than hidden-state variance, and panel G
uses `exact_rate_{fp,orbit}` rather than the rank-one CMRL prediction. The
historical analysis tables contain the distinct `latent_top*` and `rank1_rate_*`
fields. Until those fields are plotted or the panels are explicitly relabeled,
the command below is an audit reconstruction rather than a paper reproduction:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 4 --verify-inputs \
  --output-dir /tmp/cmrl-figure4
```

Nothing in this lineage uses the October three-bit-flip-flop experiment.

## Figure 5: true-residual low-rank natural gradient

Runner:

`/home/ws3/Desktop/james/RNN-Learning-Theory/paired_motifs/run_true_residual_natgrad.py`

- 11,579 bytes; SHA-256
  `53febf39ac716d32ba6a71dbb4d365dddb5ba8d58e0a4b719acc6e6bba0d249d`.
- `leading_modes` uses `torch.func` Jacobian-vector/vector-Jacobian products
  for a matrix-free residual Gauss--Newton correction. It does not call GeNTK
  library operators.

Plotter:

`/home/ws3/Desktop/james/RNN-Learning-Theory/paired_motifs/plot_true_residual_natgrad_one_panel.py`

- 3,890 bytes; SHA-256
  `d32401591b36689e8bdfa37ec83e47fe47867bc5e879bdc16aa060deffc9d676`.

Data root:

`/home/ws3/Desktop/james/RNN-Learning-Theory/data/paired_motifs_autonomous_ic_2d_n64_T32_seed0/low_rank_natgrad/orbit_jaggedness_diagnostics/true_residual_natgrad/`

| Input | Bytes | SHA-256 |
|---|---:|---|
| `rank_1/training_log.csv` | 496,176 | `d9a503ac2a992e63b38457eea347b3c536b2418e9d911b7680a83a7afa71210f` |
| `rank_3/training_log.csv` | 515,231 | `a18d31b1cb1ac9577f02ad56e4bec6bd9d9a9f6ef67168313b9ae8fb57e131a9` |

The rank-3 log ends at step 236,500 and has no completion summary or final
checkpoint. Rank 1 reaches step 240,000; SGD continues much farther. The
published plot intentionally truncates all curves to the common 236,500-step
horizon. This is a real but incomplete intervention result, not a clean
end-to-end reproduction target.

`figure5_training.py` consolidates the exact autonomous task, contracting
initialization, vanilla-SGD baseline, and matrix-free residual-Gauss--Newton
rank-one/rank-three updates. It omits the historical randomized-spectrum
branch, records atomic resume states, and checks the frozen paper
initialization identities before a full run:

| Quantity | SHA-256 |
|---|---|
| initial recurrent weight | `dc6b6ae13488981c218bd65afd3533fafb72a5c6090e3b66100994250c689eb0` |
| initial conditions | `7ce4d83a94b2e452eefb17c12e0799a2a936ba58a6a536c838011e9be217f5e6` |
| trajectory targets | `e88b9c369c53d44c827fa4015debe7f1be35e3570af96ecbe5f5336fee7ad9ba` |

The one renderer accepts either the generated source tree or the frozen logs:

```bash
# Bounded raw generator.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --figure 5 --figure5-source generate \
  --output-dir /tmp/cmrl-figure5-smoke

# Exact displayed horizon; this is roughly three long GPU jobs.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 5 --figure5-source generate \
  --figure5-device cuda --confirm-paper-scale \
  --output-dir /scratch/cmrl-figure5-paper

# Frozen-input reconstruction.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 5 --verify-inputs \
  --output-dir /tmp/cmrl-figure5
```

The clean run's rank-three condition is labeled as a reproduction of the
published interruption horizon, not as evidence that the missing continuation
completed.

## Figure 6: multitask LeakyRNN and MemoryPro

Historical source root:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/flexible_multitask_pytorch/`

It is 17,819,073,487 bytes; the single paper run is 3,091,992,532 bytes. It is
not suitable for vendoring.

### Panel mapping

- **A:** manually adapted task schematic. The artwork says "Trained GRU",
  while the experiment and paper text use a LeakyRNN.
- **B:** `analyze_all_tasks_context_fixation_ntk.py`, especially
  `make_context_sequence` (line 25) and `implicit_ntk_trace` called at line
  156. Source SHA-256
  `0fd0316448eba7b97b68fb5a9d293b8d27ab9038cc17b898892a652b15a77711`.
- **C/D:** `plot_memorypro_bifurcation_gentk_overlay.py`, SHA-256
  `deda0aefae840fe12a7d97fd0395187c73e4999a14da4acb30dd94e690328c01`.
- **E:** `plot_memorypro_pca_gentk_overlay.py`, SHA-256
  `dec1ac7a9f8f4213fc5e9fcb1eb735b24a8ab70b807ee13415275b6f061bf99b`.

Primary omitted inputs under the paper run:

| Input | Bytes | Identity / role |
|---|---:|---|
| `figures_fps_bifs/all_tasks_context_fixation_ntk/all_tasks_context_fixation_ntk.npz` | 12,530 | SHA-256 `049227086b9fba1f475ed5255a97b12234e2a6c0841f9c0df7644aa2b0917ef6`; panel B |
| `figures_fps_bifs/memory_context_backward_all_loopdetect/backward_branches.npz` | 14,195,984 | SHA-256 `5ac5c4cccfe84fa75c17d254cadc7952539f431672b5a9b5707ef36ac3edacca`; panel C |
| `figures_fps_bifs/memory_context_backward_all_loopdetect/backward_events.csv` | 12,798 | SHA-256 `270c15d5342ad7a5dee8b1cca4531c69df11b19aaffcc51a9b597116662a389a`; panel C annotations |
| `figures_fps_bifs/memorypro_fixation_loopdetect/fixation_loopdetect_branches.npz` | 2,463,720 | SHA-256 `5deac41a5b29e94a575ce3efb6f1712f45aa93abfa1276babdf2973e0fab3901`; post-paper corrected continuation |
| `figures_fps_bifs/memorypro_trajectory_theta_gain/memorypro_trajectory_theta_gain.npz` | 469,920,767 | SHA-256 `d8ffb3fef23f9b4de1e9ac6724f19cd5676264a822a1096edd1b4d235f1d970f`; panels D/E, expands to a 624,640,128-byte hidden-state array for PCA |

### Continuation-axis mismatch

The panel-C branch file was generated by
`continue_memory_context_final_fps_backward.py` (SHA-256
`52344ad156c06090d155388ac9a9ce4e41120c3cb42f0db3b5581f9bdd9ab369`).
Its `FastRNNTrainingInputSystem.param` at lines 42--43 interpolates every
**model parameter** between initial and final training checkpoints while
holding the Memory/Context input fixed. The overlay plot reads that parameter
as `lam`, but labels the shared axis with the `fixation_off` values from the
GeNTK archive. Those are different paths through system space.

Actual fixation-input continuation scripts,
`continue_memorypro_fixation_loopdetect.py` and
`continue_memorypro_fixation_multistart.py`, were created on 2026-08-08. The
official composite was created in Inkscape on 2026-08-05, so those corrected
results cannot be its source. A future migration must keep two explicit
lineages:

1. `paper-audit`: model-parameter continuation, retaining the published
   limitation and using its own parameter axis;
2. `corrected-fixation`: rerun continuation and GeNTK along the same
   fixation-input path before making a scientific comparison.

The GeNTK computation in `analyze_memorypro_trajectory_theta_gain.py` embeds
legacy `kpflow.op_common.LinearOperator`, `pytree_shape.ShapeSpec`, and
`kpflow.implicit.GlobalConstraint` adapters. Those are not copied here. The
correct port is a shared-library API migration plus revalidation, not another
paper-local operator implementation.

The source-only renderer therefore consumes the frozen numerical archives and
contains no copied operator stack:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 6 --figure6-lineage paper-audit \
  --output-dir /tmp/cmrl-figure6-audit
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 6 --figure6-lineage corrected-fixation \
  --output-dir /tmp/cmrl-figure6-corrected
```

The first command deliberately gives the continuation and GeNTK panels
separate horizontal axes. The second is a post-paper scientific correction,
not a reproduction of the published composite. `--include-heavy-pca` adds the
hidden-state PCA panel; it is off by default because expansion is memory-heavy.

## Chronology and exclusion boundary

The source chronology supports the lineage above:

- 2026-04-24: Figure-1 training source and v4--v7 compositors.
- 2026-06-23: Figure-2 high-resolution normal forms.
- 2026-07-31: Figure-4 paired-motif compositor.
- 2026-08-03 to 2026-08-05: Figure-6 plotting and final manual composite.
- 2026-08-07: final dense validation sources and Figure-5 plot.
- 2026-08-08: corrected fixation-input continuation scripts, after the final
  Figure-6 composite.
- 2026-08-18: v2 submission source.
- 2026-10: three-bit-flip-flop and Pythia fissure work.

The October work is later research. It is not a source for any item in this
paper and is intentionally absent from this package.
