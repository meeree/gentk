# Published figure and source map

Authoritative target: arXiv `2605.08746v2`, published in TMLR 10/2026. The
downloaded 42-page PDF was 3,634,255 bytes with SHA-256
`b50032521c0fe8562f6bf50cc90783b625e4a4d21ea7fee89705538e1c9c6b94`;
the source archive was 2,046,988 bytes with SHA-256
`ea48fbc47287d3498f8ed4cbbdc58e52b3fa4d1783712111776ccc0b3fe16014`.

All 14 assets below are exact copies from the source archive. Thirteen were
exported as Inkscape 1.4.2/cairo composites or crops. Figure 10 is the sole
direct Matplotlib output and the sole byte-identical final asset found in the
local research trees.

| Fig. | Repository asset (bytes; SHA-256) | Published content and layout | Canonical recovered numerical/editorial source |
|---:|---|---|---|
| 1 | `figures/gentk/figure_01_backpropagation_operator_flow.pdf` (56,935; `0944486631d933a6c0691cd89784a512447b9a246ca1dfd75dcd0738286e9a92`) | Wide operator-flow schematic | `paper_sources/editorial/schematic_gd_flow.svg`, exact copy of `/home/ws3/Desktop/james/backup/schematic_gd_flow.svg` (`1ab03fb…`) |
| 2 | `figure_02_kronecker_core_schematic.pdf` (13,494; `9912b639fce8a69495e9033b647c45fdc380b8a2b4b80c40f4b50ed39ed3e330`) | Compact wrapped Kronecker-core schematic | No editable source recovered; official PDF only |
| 3 | `figure_03_memory_pro_core_bottleneck.pdf` (254,494; `53b7c9bcc3221a8e0b21bffeb02cba3af302847515dbd73e74aabc59c46b74b0`) | Five-panel Memory-Pro composite: task, black alignment curve, blue/orange/green spectra and modes, green/red target examples | `paper_sources/memory_pro/{record_stats.py,interpret_stats.py,gram_schmidt.py}`; model/training in `at_init_fig.py` and `train_cases.py`. Recovered generator is `BasicRNN`; manuscript says GRU. |
| 4 | `figure_04_memory_pro_self_referential_bias.pdf` (2,361,484; `c7f4bdae89353339233931091c937657c26f0c20ffe78f1c03126061115a21bf`) | A–B pre/post dynamics, C state-space schematic, D–F learning statistics; publication palette is red/amber/lavender (`#ec0d00`, `#ecaf00`, purple composite) | Same Memory-Pro family; final plot block in `interpret_stats.py` is unreachable and surviving final stats lack `gd_itrs`/`rayleigh` |
| 5 | `figure_05_rnn_spatiotemporal_rank_regimes.pdf` (662,826; `412f4af87eb6efe970bda141e02ec51cbee8cfa248565f53bf3401657d6aecf2`) | Student/teacher schematic plus 2×2 selected rank heatmaps and trajectories; viridis/magma heatmaps with white contours | `paper_sources/rnn/rank_regimes.py` |
| 6 | `figure_06_rnn_width_effective_rank.pdf` (62,334; `516d23b14441309c9489c5a69696769567d7228439d06f7e264e1ebd2b22ac23`) | Two blue mean curves with translucent seed bands on a log-width axis | `paper_sources/rnn/width_rank_sweep.py` |
| 7 | `figure_07_transformer_input_bottleneck.pdf` (165,007; `cfcfc228ac848c7233b5b7e21675a3b244ac85ee76283814c9120da9b0569de6`) | Architecture plus input-rank sweep, temporal modes, and Fourier control; red/orange/green/blue mode palette | `paper_sources/attention/transformer_validation.py` (`panel_B`, `panel_C`, `panel_D`) |
| 8 | `figure_08_partial_reduction_schematic.pdf` (33,866; `6e14ea37e312ca8d4eb7f74372e3f2d084ed783cd2162798fe5ead736003469a`) | Tensor partial-reduction schematic | No editable source recovered; official PDF only |
| 9 | `figure_09_nontrivial_fixed_points.pdf` (159,629; `72058ae53180b57ed99aef817d38dcc352369206b3f7f7098c59b95a8382dd21`) | Three 3-D shared-PCA trajectory panels for 0/1/2 NTFPs, seismic trajectory coloring | `paper_sources/fixed_points/ntfp_adding.ipynb`, extracted from `adjoint_dynamics/fprnn.ipynb` cells 0, 1, 9. Source uses `H=100` (caption: 256) and passes a `model_dict` that bypasses gain/NTFP insertion. |
| 10 | `figure_10_memory_pro_optimizer_comparison.pdf` (276,491; `9ba9948180d86b080ad22202c309ad71ed653f8575c14fb656b5dafefb6c0891`) | Two panels, SGD/Adam/Shampoo/Muon in Matplotlib C0–C3 | `paper_sources/optimizer/{memory_pro_optimizer_comparison.py,make_matched_lr_figure.py}`; exact local final at `kpflow/examples/experiments/tmlr_revision/memory_pro_optimizer_matched_lr_outputs/` |
| 11 | `figure_11_rnn_temporal_dimension_controls.pdf` (74,356; `668921b9e944151479a4df506f18d0d3b8b1e104570bdf940acad6d58bdd8c9e`) | Three control panels, blue/orange/green curves and translucent bands | `paper_sources/rnn/temporal_dimension_controls.py` |
| 12 | `figure_12_attention_input_width_sweep.pdf` (76,920; `c8a5459a3183e9adc6adff9580f688a26cd146ad8916632e60034790660d8f03`) | Three side-by-side effective-rank heatmaps | `paper_sources/attention/transformer_validation.py`, `panel_attn_input_2d` |
| 13 | `figure_13_multihead_input_bottleneck.pdf` (63,090; `b87478c4d983525293274c84f0dd0f5c53a561cc6309f0cfb123c2044725a095`) | Three batch-size panels with head-count curves and dashed input rank | Same transformer source, `panel_multihead_input_bottleneck` |
| 14 | `figure_14_pythia_validation.pdf` (39,724; `e55f6d30aa1533fb1a3e0cd011b8ea6b4aaf87ab553c548cc096ae207a9e4414`) | Final two-panel crop: blue `#4c78a8` GeNTK factorization and orange `#f58518` weight-site check | `paper_sources/pythia/{pythia_validation.ipynb,pythia_green.py}`; notebook source cell originally emitted a three-panel intermediate |

## Source lineage and deduplication

- The `gentk`, `kpflow`, and `old_ver_kpflow` copies of the Memory-Pro,
  transformer, and student/teacher drivers were byte-identical. Only the
  `gentk` copy is retained here.
- `main_with_multihead_appendix_v2.py` contains the original transformer
  Figure 7 driver byte-for-byte through line 541, followed by the Figure 12/13
  routines. It is therefore the one retained transformer file.
- The Figure 6, 10, and 11 scripts live only in the untracked
  `kpflow/examples/experiments/tmlr_revision/` tree. Their recovered copies in
  `paper_sources/` are the important preservation targets.
- The Pythia notebook and adapter were also untracked in `old_ver_kpflow`.
- Core operator implementations, common helper copies, generated data, and
  cached panels are deliberately not duplicated. Historical imports show the
  original environment; maintained current-API ports live one directory up.

## Raw local assets versus final publication assets

Raw Matplotlib panels remain useful provenance, but they are not substitutes
for the publication PDFs. Examples include Figure 3's `NTK_core_align.pdf`,
`skree_V_ntk_P.pdf`, and `modes_ntk.pdf`; Figure 6's
`rnn_width_rank_21probe_final_outputs/rnn_width_effective_rank.pdf`; Figures
12/13's transformer-validation PDFs; and the three-panel Pythia intermediate.
Their numerical content and palettes match the relevant panels, while crops,
labels, typography, and composition differ. Copy the official assets for a
gallery; rerun the source only for numerical verification.

## Known blockers (do not paper over these)

- **Figure 4:** unreachable plotting code and missing final Rayleigh/iteration
  arrays. Restoring the plot requires recovering the actual statistic lineage,
  not merely deleting `continue`.
- **Figure 9:** source/caption width conflict and a control-flow path that
  bypasses the intended gain/NTFP modification.
- **Figures 5/6/11:** archived implementation and manuscript wording disagree
  about initialization, input distribution, trainable blocks, and shared-base
  coupling. The maintained module records explicit lineages rather than
  silently choosing one.
- **Figure 10:** caption/code quantity mismatch.
- **Figure 14:** no independent explicit weight-site `K = VV*` implementation
  in the recovered notebook, despite the final panel label.

The maintained modules are API migrations/reconstructions. They may be used to
resolve these issues, but their outputs are not automatically published-figure
reproductions.

## Maintained numerical routes

The compact current-API implementation keeps one module per distinct
experiment family:

| Maintained module | Figures | Shared responsibility |
|---|---:|---|
| `memory_pro.py` | 3 | State Jacobian, causal Green operator, GeNTK, spectra, modes, and reduction. Figure 4 is excluded because its final metrics are missing. |
| `student_teacher.py` | 5, 6, 11 | One RNN/operator/measurement path plus Figure 5's resumable archive campaign. |
| `attention.py` | 7, 12, 13 | One forward-AD-safe attention definition for input-width and head-count variants. |
| `metrics.py` | 5, 6, 7, 11, 12, 13 | One temporal/spatial reduction and seeded effective-rank implementation. |
| `fixed_points.py` | 9 | The distinct fixed-point insertion construction. |

Figure 7's paper grid is sharded over panels B and D. Finalization first
validates every shard CSV, then recomputes the three panel-C configurations
(`n_in=1,5,100`, `B=10`, `T=50`), extracts ten temporal eigenpairs, and writes
the leading four eigenvectors weighted by squared spectral mass. Eigenvector
signs are fixed by making the largest-magnitude entry positive. The historical
source advanced one global seeded stream; the maintained route gives each
configuration an independent recorded seed, so it is resumable and
distribution-equivalent rather than byte-identical to deleted caches.

Figure 5's archived initialization source sweeps 50 gains from 0 through 3,
16 requested ranks from 2 through 62, three seeds, and three parameter cases.
Only recurrent (`W`) and input (`Win`) cases enter the mapped two-by-three
heatmap, whose displayed gains stop at 2.5. The six selected training runs are
`W` at `(g,r)=(0.5,15),(1.5,15),(2,15)` and `Win` at
`(0.5,15),(1.5,30),(2,30)`, all seed zero, 100,000 SGD steps, evaluated every
250 steps. Six surviving 401-row CSVs corroborate that schedule. The source
fixes 16 input channels, so requested rank 30 is clipped to effective rank 16.

That archive route is not evidence for an exact manuscript panel: the source
uses orthogonal recurrence where v2 says Xavier, conflicts internally about
teacher gain, and never calls the intended three-panel trajectory helper in
its final assembly. The maintained campaign isolates randomized probe streams
so resumed shards are deterministic; its trajectories are therefore not
expected to be byte-for-byte historical.

## Chronology and API boundary

- The duplicate `gentk`, `kpflow`, and `old_ver_kpflow` source candidates were
  one lineage. Only one frozen provenance copy per experiment family is kept.
- The August 18--19, 2026 `tmlr_revision` scripts are unique late additions in
  the dirty `kpflow` tree. Their setting conflicts make them evidence, not an
  unquestioned canonical implementation.
- Most v2 numerical composites were exported through Inkscape on October 23,
  2026. Figure 10 is the exception: the direct Matplotlib output exactly
  matches the official asset.
- The four large Memory-Pro statistics files total about 440 MiB and remain
  external, as do checkpoints, cached panels, and Hugging Face weights.

Maintained ports construct derivatives through `GlobalConstraint`,
`BasicRNNCell.to_implicit`, `JacobianOperator`, or the layerwise operators.
Tensor traces use the core partial-trace utilities; a historical all-ones
sandwich is named explicitly. Core estimators and PyTree handling are never
copied into a paper runner. Frozen source files may retain their original
imports because they are provenance material and are not imported by the
maintained package.
