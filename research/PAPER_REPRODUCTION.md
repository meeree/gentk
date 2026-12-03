# Paper reproduction index

This branch consolidates the four GeNTK/KPFlow paper lineages without copying
their generated arrays, datasets, checkpoints, or finished figures. Each
paper package has one registry entrypoint, one complete figure map, and only
the paper-specific code that cannot sensibly live in the GeNTK core.

## Status vocabulary

- **Runnable**: source and configuration are present; the entrypoint executes
  the numerical pipeline.
- **Raw generator**: the maintained source starts from the documented dataset
  or initialization and regenerates the numerical measurements. Long paper
  grids may require explicit sharding and substantial compute.
- **Frozen-input renderer**: the maintained source validates documented
  external measurements and renders them, but the upstream measurement chain
  is not carried in this repository.
- **Smoke diagnostic**: a small deterministic run validates the maintained
  API and scientific quantity, but is not claimed to reproduce a paper-scale
  number.
- **External artifact required**: source is present but the full run needs a
  documented dataset/checkpoint or substantial compute that is not stored in
  Git.
- **Blocked by provenance**: the recovered source and the published claim or
  configuration disagree, or a final source component is missing. The
  entrypoint must stop with that discrepancy rather than guessing.
- **Editorial**: the panel is hand-authored or manually composed and has no
  numerical generator.

## Papers

| Paper | Current audited version | Package | Numerical coverage | Principal blockers |
| --- | --- | --- | --- | --- |
| *KPFlow: An Operator Perspective on Dynamic Collapse Under Gradient Descent Training of Recurrent Networks* | [arXiv:2507.06381v1](https://arxiv.org/abs/2507.06381v1) | `papers/kpflow_operator/` | 11 numerically routed figures; 4 editorial figures listed | paper-equation and archived-PyTorch lineages are explicit; paper scale requires sharded compute; manual final layouts |
| *Fast Generalized Neural Tangent Kernel Statistics via Trace Estimation* | [arXiv:2511.10796v2](https://arxiv.org/abs/2511.10796v2) | `papers/trace_estimation_iclr/` | Figures 1/2/7 have direct validation routes; Figure 4 regenerates its checkpoints and metrics from raw MNIST; Figures 5/6 have resumable raw campaigns plus frozen-aggregate renderers; all 8 are mapped | final all-block Pythia source/results are missing for Figures 3/8; Figure 1's editable overview schematic is missing; raw Figures 4--6 require documented external datasets/checkpoints or long compute |
| *Center-Manifold Reduction of Learning at Bifurcations: Interference and Rich Learning in Recurrent Neural Networks* | [arXiv:2605.12763v2](https://arxiv.org/abs/2605.12763v2) | `bifurcation_gentk/center_manifold_2605_12763/` | Figures 1/2/3/5/7 have raw numerical generators; Figures 4/6 have hash-validated frozen-input renderers; all 7 are mapped | Figure 1 regenerates the last source-complete v7 numerical lineage, not the unavailable manual v8; Figure 2/Table 1 sign mismatch; Figure 6 continuation-axis mismatch; manual composites and long campaigns |
| *The Global Empirical NTK: Self-Referential Bias and Dimensionality of Gradient Descent Learning* | [arXiv:2605.08746v2](https://arxiv.org/abs/2605.08746v2), [TMLR/OpenReview](https://openreview.net/forum?id=tPjNd8S8eb) | `papers/tmlr_gentk/` | Figures 6/7/11/12/13 have paper-scale sharded routes; Figure 5 has a resumable archive-lineage route; Figures 3/9 are structural reconstructions; all 14 are mapped | Figure 5 remains blocked as a manuscript reproduction because source and paper conflict; Figure 4 metrics are missing; Figure 10's code/caption disagree; Figure 14 panel B lacks the claimed independent operator |

## Commands

Run from the repository root after installing the research dependencies:

```bash
python -m pip install -e '.[research]'

python -m research.papers.kpflow_operator.reproduce --list
python -m research.papers.trace_estimation_iclr.reproduce --list
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce --list
python -m research.papers.tmlr_gentk.reproduce --list
```

Every entrypoint supports a no-compute plan and an explicit output directory:

```bash
python -m research.papers.kpflow_operator.reproduce \
  --preset paper --figure 2 --dry-run

python -m research.papers.kpflow_operator.reproduce \
  --preset smoke --figure 3 --output-dir /tmp/kpflow-figure-3
```

Generated material belongs below the requested output root. Repository-local
`outputs/`, `artifacts/`, and `generated/` directories under `research/` are
ignored by Git.

## Chronology and boundaries

1. The 2025 KPFlow paper is the original K/P operator and dynamic-collapse
   lineage in `adjoint_dynamics`. Its published consensus reduction is an
   all-ones contraction, now called `ones_average()` explicitly.
2. The trace-estimation line began with the November 2025 MLP/GRU/MNIST
   experiments, then added Fashion-MNIST, sequential-MNIST, and Pythia for the
   September 2026 v2 revision.
3. The bifurcation paper grew from the April 2026 `bif_ntk` student/teacher
   run, through dense center-manifold validation, into the July/August paired
   motif and flexible-multitask panels.
4. The TMLR GeNTK revision combined older RNN/attention experiments with 2026
   revision sweeps and Pythia analysis.
5. October 2026 `three_bit_flipflop` and the later Pythia fissure work postdate
   the bifurcation paper. They remain active research and are not presented as
   sources for its figures.
6. The later Green-routing study is also distinct from all four formal paper
   packages: it uses corrected Frobenius/tensor-partial-trace geometry and
   remains active research under `green_routing/` until a compact
   checkpoint-free fixture exists.

## Non-duplication rules

- `src/gentk/` is the only maintained operator implementation.
- Paper code imports `GlobalConstraint`, `LinearOperator`, and the maintained
  trace utilities; it does not vendor `op_common.py`, old K/P classes, or
  alternate pytree flatteners.
- Shared Memory-Pro/four-task generation and the generic recurrent-cell
  implicit bridge live once in `research._shared`.
- Atomic campaign writes, file hashing, state cloning, and shard parsing live
  once in `research._io`; the TMLR temporal/spatial rank reductions live once
  in that paper's `metrics.py`.
- A historical estimator or sign convention may remain paper-local only when
  it is necessary to explain a published result, and must be named
  `historical` or `paper_faithful` rather than replacing the corrected core.
- Large external inputs are described by source path, size/hash where known,
  and regeneration command. They are never silently copied into this repo.
