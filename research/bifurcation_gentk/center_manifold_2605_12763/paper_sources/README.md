# Published bifurcation-paper sources

This directory is a compact snapshot of the actual scripts behind the
numerical panels in arXiv:2605.12763v2. The Python files are byte-for-byte
copies of the final local source candidates; their scientific equations,
palettes, labels, and defaults have not been rewritten.

The scripts are retained as provenance, not as a second GeNTK implementation.
They may require the external experiment roots and legacy local modules listed
below. No generated array, CSV, checkpoint, model state, or alternate script
generation is copied here.

## Visual source of truth

The seven PDFs under `figures/bifurcation/` are byte-for-byte copies of the
assets supplied with the official v2 arXiv source. All seven report Inkscape
1.4.2 as their creator. The Python scripts generated numerical panels, after
which the paper figures were manually composed or edited; rerunning a script
is therefore not expected to reproduce the final PDF bytes, typography,
color edits, or panel layout.

| Figure | Repository gallery asset | Official asset SHA-256 | Panel source |
|---:|---|---|---|
| 1 | `figure_01_student_teacher_bifurcation.pdf` | `875e95cba7191e1e4c76dcc4d60f4bb35681efb07787125ffa2a93cadf3afdd6` | `figure_01/` |
| 2 | `figure_02_normal_form_sensitivity.pdf` | `67a97b161dd8416416608e3be2eb935c6d982490d9ac52463e751db8b0c488cd` | `figure_02/` |
| 3 | `figure_03_dense_cmrl_validation.pdf` | `005a0199c7393e7c10011f5e2b491b02e9fd3f7fecd1eebd68f05f2d08784890` | `figure_03_07/` |
| 4 | `figure_04_joint_task_interference.pdf` | `65855993e7c325f09aff6d203c7bcb3118be75a501f04865ca53ef6047c59590` | `figure_04/` |
| 5 | `figure_05_low_rank_natural_gradient.pdf` | `e774b7798e592c2ae4cbf9218e26b1c030c696cb43222463ed493c902128a7c0` | `figure_05/` |
| 6 | `figure_06_memorypro_operator_signatures.pdf` | `78c1024a9d1151cebc705221d5bac66d119700e7513c95f7f8e5b39c3a067416` | `figure_06/` |
| 7 | `figure_07_full_dense_validation.pdf` | `64e752be51ebffe721bf5dc1a522b3d3cbede74451d890359c3e776e46af0e14` | `figure_03_07/` |

## Original script identities

Path abbreviations in this table are:

- `$BIF`: `/home/ws3/Desktop/james/bif_ntk`
- `$RNN`: `/home/ws3/Desktop/james/RNN-Learning-Theory`
- `$OLD`: `/home/ws3/Desktop/james/old_ver_kpflow/kpflow`

| Figure | Copied file | Original path | Original SHA-256 |
|---:|---|---|---|
| 1 | `figure_01/rnn_fixed_point_bifurcation_demo_nd_bias_sgd_snapshots.py` | `$BIF/main/tasks/rnn_fixed_point_bifurcation_demo_nd_bias_sgd_snapshots.py` | `1ccb32166877a3a372a8066c76e938c6d0785f1321f99a9901fcb2468a825871` |
| 1 | `figure_01/make_crisp_paper_figures_v7.py` | `$BIF/main/tasks/deep_analysis_bif/make_crisp_paper_figures_v7.py` | `f00f1120179d431f4b4b527e101efacb291e7df5820509c61914eceb9c3090f0` |
| 2 | `figure_02/bifurcation_dg_h_summary_highres.py` | `$BIF/pitchfork/bifurcation_dg_h_summary_highres.py` | `5c39fca7908a490d0d0e1e24b286459435dc0ebe50e899e3bc5c1c6fcda4a924` |
| 2 | `figure_02/common.py` | `$BIF/pitchfork/common.py` | `6fae196f5d44d3b3f040db729f4ef2b7cfc5d49520c54a3ac40130566bbd1e43` |
| 3, 7 | `figure_03_07/dense_coupled_five_spectra.py` | `$OLD/examples/xavier_scaling_bifurcation/dense_coupled_five_spectra.py` | `859d45ebf4eef401cd835b3ee5c306ff6c32182d26247a3cce681bf34fc8d41d` |
| 3, 7 | `figure_03_07/dense_coupled_five_validation.py` | `$OLD/examples/xavier_scaling_bifurcation/dense_coupled_five_validation.py` | `a69e4fa9a111138efc60367eed8b9f6d714227df60096d11477a7c517e956ddc` |
| 4 | `figure_04/make_behemoth_figure1.py` | `$RNN/paired_motifs/make_behemoth_figure1.py` | `681670bd74665647d2990c2136624aacd18025a69566b7f2527fb7d01ebc8a7f` |
| 4 | `figure_04/analyze_autonomous_operator_signatures.py` | `$RNN/paired_motifs/analyze_autonomous_operator_signatures.py` | `3a7923839ceac8708a1e6ba1ce8338fbb8a202c2d03613a257cd63e46c14da28` |
| 4 | `figure_04/resolve_autonomous_fixed_point_branches_240k.py` | `$RNN/paired_motifs/resolve_autonomous_fixed_point_branches_240k.py` | `c851ecd3e82b9a517ce5eb0773aa498a4d33729a6721af55f4cd7024dc61c134` |
| 5 | `figure_05/run_true_residual_natgrad.py` | `$RNN/paired_motifs/run_true_residual_natgrad.py` | `53febf39ac716d32ba6a71dbb4d365dddb5ba8d58e0a4b719acc6e6bba0d249d` |
| 5 | `figure_05/plot_true_residual_natgrad_one_panel.py` | `$RNN/paired_motifs/plot_true_residual_natgrad_one_panel.py` | `d32401591b36689e8bdfa37ec83e47fe47867bc5e879bdc16aa060deffc9d676` |
| 6 | `figure_06/analyze_all_tasks_context_fixation_ntk.py` | `$OLD/examples/flexible_multitask_pytorch/analyze_all_tasks_context_fixation_ntk.py` | `0fd0316448eba7b97b68fb5a9d293b8d27ab9038cc17b898892a652b15a77711` |
| 6 | `figure_06/plot_memorypro_bifurcation_gentk_overlay.py` | `$OLD/examples/flexible_multitask_pytorch/plot_memorypro_bifurcation_gentk_overlay.py` | `deda0aefae840fe12a7d97fd0395187c73e4999a14da4acb30dd94e690328c01` |
| 6 | `figure_06/plot_memorypro_pca_gentk_overlay.py` | `$OLD/examples/flexible_multitask_pytorch/plot_memorypro_pca_gentk_overlay.py` | `dec1ac7a9f8f4213fc5e9fcb1eb735b24a8ab70b807ee13415275b6f061bf99b` |
| 6 | `figure_06/continue_memory_context_final_fps_backward.py` | `$OLD/examples/flexible_multitask_pytorch/continue_memory_context_final_fps_backward.py` | `52344ad156c06090d155388ac9a9ce4e41120c3cb42f0db3b5581f9bdd9ab369` |
| 6 | `figure_06/analyze_memorypro_trajectory_theta_gain.py` | `$OLD/examples/flexible_multitask_pytorch/analyze_memorypro_trajectory_theta_gain.py` | `07fd7297fceeb3351efc6bb6a0a8ef1714203179d4ce6d401f7c5f37bb34db07` |

## Exact limitations and external requirements

- **Figure 1:** the last recovered code compositor is v7. The official v8
  removes and rearranges panels, adds two editorial schematics, and uses three
  output snapshots instead of five. No v8 script or editable SVG was recovered.
  The v7 compositor requires the external `out_zoom_dense_3` run directory.
- **Figure 2:** `common.py` is copied because the true generator imports its
  plotting defaults and panel annotator. The exact gray/clipped paper asset was
  subsequently edited in Inkscape.
- **Figures 3/7:** the two scripts form one source family. They require SciPy,
  Torch, and their external result/checkpoint directory; their output paths are
  still historical relative paths.
- **Figure 4:** the compositor requires the 331 MB paired-motif run plus
  `analyze_autonomous_bifurcation_continuation.py` and
  `continue_autonomous_joint_to_500k.py` from the original tree. The analysis
  scripts have further original-tree dependencies. They are intentionally not
  copied as a second experiment framework.
- **Figure 5:** the runner imports helpers from
  `run_autonomous_low_rank_natgrad.py`, `randomized_trajectory_spectrum.py`,
  and `four_fp/train_original.py`; the plotter imports
  `continue_autonomous_joint_to_500k.py`. Those helpers and the long run logs
  remain external rather than being rewritten or duplicated here.
- **Figure 6:** the panel scripts depend on the original flexible-multitask
  model/task/continuation modules and a roughly 3.1 GB paper run. The final
  A--E composition also includes manually authored panel A. The published
  continuation/GeNTK horizontal-axis mismatch is preserved in the exact paper
  asset; later corrected-fixation scripts postdate that asset.

The maintained modules one directory above are API migrations and audit tools.
They are useful for current-GeNTK checks, but they are not the visual source of
truth for the published figures.
