# Figure and source map

This map targets the 14-figure arXiv `2605.08746v2` source and PDF. The linked
TMLR/OpenReview record currently serves an older anonymous six-figure draft and
is not treated as the same artifact. The map was then
matched against the repositories under `/home/ws3/Desktop/james` by filename,
source hash, output hash, timestamps, and code/content. The paper contains 14
figures and no tables. Thirteen supplied PDF assets report Inkscape as their
creator; they are final editorial composites, not raw numerical output. The
only supplied asset with an exact byte-for-byte local match is Figure 10.

Status terms:

- **smoke**: a maintained CPU path exercises the current API but does not
  claim publication-scale reproduction;
- **manuscript-corrected rerun**: the declared full grid and mapped numerical
  panels are implemented with the stated mathematical geometry, but the result
  is not a frozen regression of the published asset;
- **paper blocked**: settings or provenance must be resolved before a result
  may be called the paper figure;
- **editorial**: preserve/recreate the vector composition, not a numerical
  experiment.

## Complete manuscript map

| Fig. | TeX label; supplied asset | Topic/type | Best generating source | Required inputs/dependencies | Current status |
|---:|---|---|---|---|---|
| 1 | `fig:schem`; `schematic_gd_flow.pdf` | Backpropagation/`P K P*` schematic; editorial | `/home/ws3/Desktop/james/backup/schematic_gd_flow.svg` | Inkscape; no data | Editorial. The SVG is the only recovered editable source candidate. |
| 2 | `fig:wrapped`; `ntk_schem_a_mill.pdf` | Universal Kronecker-core schematic; editorial | No editable or programmatic source recovered | Inkscape/manual reconstruction | Editorial, source missing. |
| 3 | `fig:skree`; `fig3.pdf` | MemoryPro core/GeNTK alignment, task modes, spectra | `/home/ws3/Desktop/james/gentk/examples/mem_pro_init_example/record_stats.py:22-159`, `interpret_stats.py:1-118`; decomposition panel from `/home/ws3/Desktop/james/gentk/examples/verify_decompositions/gram_schmidt.py:43-151` and `main.py:30-285` | PyTorch, NumPy, SciPy, matplotlib; four archived `stats.npz` files are 115,339,266 bytes each but should be regenerated | Source reconstruction in `memory_pro.py`; manuscript GRU and archived BasicRNN are explicit lineages. The exact GRU generator was not recovered. |
| 4 | `fig:memproinit`; `illustration_regimes_ntk.pdf` | Two MemoryPro initializations and learning-time behavior | Same external MemoryPro lineage; intended learning-time plot in `/home/ws3/Desktop/james/gentk/examples/mem_pro_init_example/interpret_stats.py:121-153` | Same as Figure 3 plus training checkpoints/statistics | Paper blocked: line 121 is an unconditional `continue`; `gd_itrs`/`rayleigh` consumption follows it, and Rayleigh production is commented in `record_stats.py:138-142`. |
| 5 | `fig:regions`; `nearly_done_regimes_new.pdf` | Student/teacher RNN learning regimes | `/home/ws3/Desktop/james/kpflow/examples/rnn_student_teacher/three_task/main.py`: config/model/task at lines 33-263, evaluation at 264-316, training at 329-448, trajectory helper at 574-611, selected cases/final branch at 613-720, initialization sweep at 869-1007 | PyTorch, NumPy, matplotlib | The `archive` lineage is runnable and shard-finalizable in shared `student_teacher.py`: it covers the two-by-three initialization panels and six selected, resumable loss/rank/overlap trajectories. The default manuscript lineage remains paper blocked because v2 settings conflict with the source and the archived final assembly never calls the trajectory helper. |
| 6 | `fig:rnnwidth`; `rnn_width_effective_rank.pdf` | RNN temporal/spatial rank versus width | `/home/ws3/Desktop/james/kpflow/examples/experiments/tmlr_revision/rnn_width_rank_sweep.py`: task 32-124, measurements 134-185, plotting/CLI 187-304; final grid in `rnn_width_rank_21probe_final_outputs/settings.json` | PyTorch, NumPy, matplotlib; 3 seeds, 21 probes, exact widths 32/64/128/256/512/768/1024/1280/1536/1792/2048/2560/3072/3584/4096/4608/5120/5632 | Paper blocked: the maintained manuscript route uses rank-four projected inputs instead of i.i.d. standard-normal inputs; the archive route independently reinitializes the student instead of preserving the historical shared recurrent base; seed-variation shading is also absent. |
| 7 | `fig:transformer`; `transformer_modes.pdf` | Self-attention temporal input bottleneck and modes | `/home/ws3/Desktop/james/gentk/examples/transformer_validation/main.py`: model 27-283, panel B 373-431, modes panel C 433-484, Fourier panel D 486-540 | PyTorch, NumPy, matplotlib; saved `.npy` curves are disposable caches | Manuscript-corrected rerun in shared `attention.py`: numerical panels B--D are routed; editorial panel A is absent, and seeded RNG/partial-trace corrections prevent an exact asset claim. |
| 8 | `fig:reduce`; `schematic_reduction.pdf` | Tensor partial-reduction schematic; editorial | No editable source recovered | Inkscape/manual reconstruction | Editorial. Its wording must also be reconciled with exact tensor partial trace versus legacy all-ones averaging. |
| 9 | `fig:addingntfp`; `ntfp_adding.pdf` | RNN trajectories with 0/1/2 inserted fixed points | `/home/ws3/Desktop/james/adjoint_dynamics/fprnn.ipynb`, code cell 9; equation and settings in v2 Appendix A.2.1 | PyTorch, NumPy, matplotlib; no irreplaceable raw data | Equation-level smoke reconstruction in `fixed_points.py`; paper blocked because amplitude/horizon are absent and the required shared PCA is not independently shardable. |
| 10 | `fig:optimizermatched`; `memory_pro_optimizer_matched_lr.pdf` | SGD/Adam/Shampoo/Muon MemoryPro comparison | `/home/ws3/Desktop/james/kpflow/examples/experiments/tmlr_revision/memory_pro_optimizer_comparison.py:33-193`; final assembly `make_memory_pro_matched_lr_figure.py:21-69` | PyTorch, NeuroGym, optimizer implementations, CSVs; local output at `memory_pro_optimizer_matched_lr_outputs/` | Paper blocked. The local PDF hash exactly matches the manuscript asset, but code lines 87-91 and 141 plot output projection onto target mode 3, whereas the caption says GeNTK--target alignment. |
| 11 | `fig:rnnwidthcontrols`; `rnn_temporal_dimension_controls.pdf` | Controls for temporal-rank plateau | `/home/ws3/Desktop/james/kpflow/examples/experiments/tmlr_revision/rnn_temporal_dimension_controls.py`: measure 29-52, plot 55-86, sweep 89-136 | Same RNN stack as Figure 6; width 1024, 3 seeds, 21 probes | Paper blocked by the same input-distribution/shared-base ambiguity as Figure 6. |
| 12 | `fig:twodaptrans`; `panel_attn_input_2d_B10_H1.pdf` | 2-D attention input-dimension/width sweep | `/home/ws3/Desktop/james/gentk/examples/transformer_validation/main_with_multihead_appendix_v2.py`: shared model 27-283, `get_hidden_ntk_time` 546-562, rank helper 563-591, `panel_attn_input_2d` 593-673 | PyTorch, NumPy, matplotlib; input dimension 1--256, widths 8--128, batch size 10, one head | Manuscript-corrected full-grid rerun in shared `attention.py`; no frozen published-asset regression. |
| 13 | `fig:apmultihead`; `panel_multihead_input_bottleneck.pdf` | Input bottleneck versus attention head count | Same file, `panel_multihead_input_bottleneck` at lines 675-752 | Same as Figure 12; input dimension 1--512, batch sizes 5/10/15, heads 1/2/4/8 | Manuscript-corrected full-grid rerun; maintained composition differs from the historical three-panel layout. |
| 14 | `fig:pythia`; `pythia_gentk_mvp_validation.pdf` | Factorization and weight-site-core validation on Pythia 70M/160M/410M | `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/pythia_green_quickstart.ipynb`, cell 29; adapter `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/pythia/pythia_green.py:17-497` | `transformers`, Hugging Face Pythia checkpoints at step 143000, substantial RAM/VRAM, float32, 4 probes, seed 20260818 | Paper blocked. Panel A has an independent explicit-trajectory NTK. Cell 29 explicitly says no independent explicit Pythia weight-site `K=V V*` exists, so its fallback does not support panel B's caption. |

## Numerical versus editorial assets

Figures 1, 2, and 8 are editorial schematics. Figures 3--7 and 9--14 contain
numerical results, but most supplied PDFs are Inkscape composites. A
source-only rerun should therefore emit raw, clearly labeled panels and a
manifest; it should not attempt to reproduce the final composite bytes.

Figure 7's paper grid is sharded over panels B and D. Only after every shard
CSV is validated does finalization recompute the three small panel-C
configurations (`n_in=1,5,100`, `B=10`, `T=50`), extract ten temporal
eigenpairs, and write the leading four eigenvectors weighted by squared
spectral mass. Eigenvector sign is arbitrary, so the maintained runner fixes
the sign by making each mode's largest absolute entry positive. The archive
seeded one global PyTorch stream at zero; the maintained runner records an
independent seed per configuration so shards are resumable. These draws are
distribution-equivalent but not byte-identical to the deleted `.npy` caches.
The `archive` lineage retains its all-ones reduction, while `manuscript` uses
the declared tensor-partial-trace geometry.

Figure 5's archived initialization source sweeps 50 gains from 0 through 3,
16 requested ranks from 2 through 62, three seeds, and three parameter cases.
Only recurrent (`W`) and input (`Win`) cases enter the mapped two-by-three
heatmap, whose displayed gains stop at 2.5, so the maintained driver does not
compute the unused `both` block. The six selected training runs are `W` at
`(g,r)=(0.5,15),(1.5,15),(2,15)` and `Win` at
`(0.5,15),(1.5,30),(2,30)`, all seed zero, 100,000 SGD steps, and evaluation
every 250 steps. The source fixes 16 input channels, so requested rank 30 is
clipped to effective rank 16. Six historical CSVs with 401 rows each corroborate
that schedule, but generated CSVs/checkpoints are deliberately not copied.

This is an archive-source generator, not evidence for an exact manuscript
panel. The source initializes recurrence orthogonally while v2 says Xavier;
its configuration default says teacher gain 1.2 but `base_cfg()` uses 1.0; and
its three-panel training helper is never called. The executed bottom-row path
instead plots final hidden 95%-variance dimensions and then reaches an
unconditional `continue`, leaving the intended final composition unresolved.
The archived evaluator also lets stochastic operator probes advance the same
global stream used for later training batches. The maintained campaign fixes
and isolates those probe streams so a resumed/sharded run is deterministic;
its seed-zero trajectory is therefore distribution-equivalent, not byte-for-
byte identical to the historical CSV.

The source-only numerical families consolidate as follows:

| Maintained module | Paper figures | Why one module is enough |
|---|---|---|
| `memory_pro.py` | 3 | One current recurrent path owns the state Jacobian, Green operator, GeNTK, and reduction for both declared lineages. Figure 4 remains excluded because its saved metrics are missing; Figure 10 is semantically inconsistent. |
| `student_teacher.py` | 5, 6, 11 | One model/operator/measurement path serves all three figures. Figure 5 adds only its campaign configuration and resumable optimizer loop; it does not duplicate the RNN or GeNTK implementation. |
| `attention.py` | 7, 12, 13 | One forward-AD-safe attention definition supports input-width/head variants. |
| `metrics.py` | 5, 6, 7, 11, 12, 13 | The RNN and attention families share one temporal/spatial reduction and seeded effective-rank implementation. |
| `fixed_points.py` | 9 | Fixed-point insertion is a distinct dynamical construction. |

Figure 14 should eventually be a separate Pythia adapter, but adding one now
would legitimize an incomplete panel. It remains blocked until an independent
weight-site operator is defined and checked. Model weights are external and
must never be committed.

## Supersession and chronology

- The former local legacy copies were byte-identical to the corresponding
  external `gentk`/`kpflow` source candidates. They were removed from this
  branch because they are one lineage, not independent implementations.
- `gentk/examples/transformer_validation/main.py` and the `kpflow` copy have
  SHA-256 `39e2e006...`; the two `main_with_multihead_appendix_v2.py` copies
  have SHA-256 `eba2550d...`. Keep one frozen provenance copy only.
- The `tmlr_revision` scripts exist only in the dirty `kpflow` tree and date
  from August 18--19, 2026. They are later paper-specific additions, but
  their settings conflicts mean they are evidence, not an unquestioned
  canonical implementation.
- Official v2 numerical composites were mostly exported through Inkscape on
  October 23, 2026. Figure 10 is the exception: its Matplotlib PDF has
  SHA-256 `9ba99481...`, exactly matching the local August 18 output.
- The four large MemoryPro `stats.npz` files total about 440 MiB. Checkpoints,
  generated PDFs/PNGs, small `.npy` plot caches, and Hugging Face weights are
  intentionally absent from the clean source layout.

## API migration rules

All full ports construct derivatives through `GlobalConstraint`,
`BasicRNNCell.to_implicit`, `JacobianOperator`, or the maintained layerwise
operators. Use `partial_trace_exact`, `partial_avg_exact`, or the fixed-probe
`partial_trace_estimate` when the intended operation is a tensor trace, and
name `ones_average` explicitly if the
historical all-ones sandwich is scientifically intended. Randomized trace,
alignment, and effective-rank estimators belong to core `gentk`; paper modules
may configure them but must not copy them. Historical source is referenced by
external path and commit, never imported by the maintained entry point.
