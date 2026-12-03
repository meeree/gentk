# Curated figure gallery

This gallery contains 27 deliberately selected assets (18.88 MiB) and no
datasets, checkpoints, result arrays, CSVs, or intermediate panel dumps.

The 24 PDFs in `gentk/`, `bifurcation/`, and `greens_operator/` are
byte-for-byte copies of the final assets in the corresponding official arXiv
source archives. They are the visual source of truth for colors, labels,
crops, and panel composition. Many were assembled manually in Inkscape, so a
historical numerical script may regenerate a source panel without recreating
the final page layout.

| Publication | Gallery | Assets | Numerical-source map |
|---|---|---:|---|
| *The Global Empirical NTK* | [`gentk/`](gentk/) | 14 exact published PDFs | [`research/papers/tmlr_gentk/FIGURE_MAP.md`](../research/papers/tmlr_gentk/FIGURE_MAP.md) |
| *Center-Manifold Reduction of Learning at Bifurcations* | [`bifurcation/`](bifurcation/) | 7 exact published PDFs | [`research/bifurcation_gentk/center_manifold_2605_12763/FIGURE_MAP.md`](../research/bifurcation_gentk/center_manifold_2605_12763/FIGURE_MAP.md) |
| *Disentangling Computation in Multi-Task Neural Networks with the Green's Operator* | [`greens_operator/`](greens_operator/) | 3 exact published PDFs | [`research/papers/green_operator_workshop/FIGURE_MAP.md`](../research/papers/green_operator_workshop/FIGURE_MAP.md) |

Representative publication assets:

- [GeNTK Figure 3: Memory-Pro core bottleneck](gentk/figure_03_memory_pro_core_bottleneck.pdf)
- [GeNTK Figure 7: transformer input bottleneck](gentk/figure_07_transformer_input_bottleneck.pdf)
- [GeNTK Figure 14: Pythia validation](gentk/figure_14_pythia_validation.pdf)
- [Bifurcation Figure 1: student/teacher bifurcation](bifurcation/figure_01_student_teacher_bifurcation.pdf)
- [Bifurcation Figure 5: low-rank natural gradient](bifurcation/figure_05_low_rank_natural_gradient.pdf)
- [Green Figure 2: task-level computational reuse](greens_operator/figure_02_task_reuse.pdf)
- [Green Figure 3: temporal routing](greens_operator/figure_03_temporal_routing.pdf)

The remaining three assets have narrower provenance:

| Figure | Status | Source |
|---|---|---|
| [Pythia effective rank across scale](language_models/pythia_effective_rank_across_scale.pdf) | saved-results demo, not a paper asset | `notebook_examples/pythia_ntk_effective_rank.ipynb`, using `GENTK_PYTHIA_RESULTS` |
| [Trace Figure 5: rich/lazy recurrent learning](trace_estimation/figure_05_rich_lazy.png) | rendered from the hash-verified paper aggregate | `research.papers.trace_estimation_iclr.reproduce --preset paper --figure 5` |
| [Trace Figure 6: Fashion-MNIST regularization](trace_estimation/figure_06_fashion_regularization.png) | rendered from the hash-verified paper aggregate | `research.papers.trace_estimation_iclr.reproduce --preset paper --figure 6` |

All tracked assets are covered by [`SHA256SUMS`](SHA256SUMS). The exact
external-input contracts, historical source gaps, and scientific caveats are
recorded in [`research/PAPER_REPRODUCTION.md`](../research/PAPER_REPRODUCTION.md)
and the per-paper maps above.

## Inline previews

### Rich/lazy hidden-state geometry

![Trace Figure 5](trace_estimation/figure_05_rich_lazy.png)

### Fashion-MNIST NTK regularization

![Trace Figure 6](trace_estimation/figure_06_fashion_regularization.png)
