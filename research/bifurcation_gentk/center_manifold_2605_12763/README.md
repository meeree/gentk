# Center-Manifold Reduction of Learning at Bifurcations

Paper-source archive and current-API reproduction package for arXiv:2605.12763v2,
*Center-Manifold Reduction of Learning at Bifurcations: Interference and Rich
Learning in Recurrent Neural Networks*.

The visual source of truth is the seven byte-identical published PDFs in
[`figures/bifurcation/`](../../../figures/bifurcation/). The actual local
panel-generating scripts are preserved without scientific rewrites in
[`paper_sources/`](paper_sources/README.md), together with their original
paths, hashes, external requirements, and manual-composition boundaries.

This directory is deliberately smaller than the historical experiment trees.
It contains compact, resumable raw trainers for Figures 1 and 5, one
maintained implementation for Figure 2, and one shared dense-RNN
implementation for Figures 3 and 7. A single source-only adapter,
`external_figures.py`, renders freshly generated or frozen Figure-1/Figure-5
runs, provides an explicitly blocked audit rendering of Figure 4 from a
documented external run, and provides two explicit audit modes for Figure 6.
It validates frozen sizes and, on request, SHA-256 identities before rendering;
it never substitutes synthetic data or writes beside an input. These maintained
modules are current-GeNTK API migrations and audit tools, not replacement
plotting sources for the published colors or layouts.

No checkpoint, result table, generated data, notebook, legacy operator,
`kpflow` adapter, or October 2026 three-bit-flip-flop experiment is vendored in
this package. The root gallery contains only the seven official paper assets.
See [FIGURE_MAP.md](FIGURE_MAP.md) for the exact lineage, source paths, hashes,
inputs, omissions, and scientific caveats.

## Quick start

From the repository root, use the package entrypoint:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce --list
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --dry-run
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --output-dir /tmp/cmrl-smoke
```

The default selection is the maintained Figures 2, 3, and 7. Select figures
individually by repeating `--figure`:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --figure 2 --output-dir /tmp/cmrl-fig2
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --figure 3 --figure 7 \
  --output-dir /tmp/cmrl-dense
```

Figure 1 defaults to the size-validated frozen numerical run; pass
`--verify-inputs` to enforce the recorded SHA-256 identities. Its raw v7
lineage can instead be regenerated into the requested output directory:

```bash
# Bounded source/renderer integrity check.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --figure 1 --figure1-source generate \
  --output-dir /tmp/cmrl-fig1-smoke

# Exact 8,000-step float64 source configuration. This is a substantial run.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 1 --figure1-source generate \
  --confirm-paper-scale --output-dir /scratch/cmrl-fig1-paper

# Resume the same config after interruption.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 1 --figure1-source generate \
  --confirm-paper-scale --resume-figure1-generation \
  --output-dir /scratch/cmrl-fig1-paper
```

`figure1_training.py` owns only the historical task, SGD loop, dense surrogate,
and fixed-point search. The one Figure-1 renderer remains in
`external_figures.py`, so fresh and frozen inputs cannot drift into two plotting
implementations. A running/failed/complete generation manifest and a single
atomic resume state make the long run restartable. The final paper's manual v8
composition is still unavailable; this regenerates its v7 numerical lineage.

Figure 5 also defaults to size-validated frozen logs; `--verify-inputs` enables
the recorded hash checks. The clean generator
rebuilds the exact task and three displayed conditions without importing the
unused spectrum helper or any legacy operator stack:

```bash
# Four-update CPU integrity check for SGD, rank one, and rank three.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --figure 5 --figure5-source generate \
  --output-dir /tmp/cmrl-fig5-smoke

# Recompute the 236,500-update published common horizon (GPU recommended).
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 5 --figure5-source generate \
  --figure5-device cuda --confirm-paper-scale \
  --output-dir /scratch/cmrl-fig5-paper

# Resume each condition from its last atomic logged state.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset paper --figure 5 --figure5-source generate \
  --figure5-device cuda --confirm-paper-scale \
  --resume-figure5-generation --output-dir /scratch/cmrl-fig5-paper
```

The paper panel deliberately stopped all curves where the original rank-three
job stopped. Regenerating that common horizon does not claim that the missing
rank-three continuation or completion summary ever existed.

The data-heavy figures never assume a workstation layout. Supply each frozen
run with the corresponding CLI option below, or set
`GENTK_BIF_FIGURE1_ROOT`, `GENTK_BIF_PAIRED_ROOT`, and
`GENTK_BIF_FIGURE6_ROOT` respectively:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 1 --figure 4 --figure 5 \
  --figure1-root /path/to/out_zoom_dense_3 \
  --paired-root /path/to/paired_motifs_autonomous_ic_2d_n64_T32_seed0 \
  --verify-inputs --output-dir /tmp/cmrl-external

# Preserve the published Figure-6 mismatch as an audit, with separate axes.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 6 --figure6-lineage paper-audit \
  --figure6-root /path/to/all_tasks_softplus_randortho_tfstyle_bs128_seed1 \
  --output-dir /tmp/cmrl-fig6-audit

# Use the later continuation and GeNTK measured along one fixation-input path.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 6 --figure6-lineage corrected-fixation \
  --figure6-root /path/to/all_tasks_softplus_randortho_tfstyle_bs128_seed1 \
  --output-dir /tmp/cmrl-fig6-corrected
```

Add `--include-heavy-pca` to Figure 6 only when expanding the trajectory
archive's 624 MB hidden-state array is acceptable. A dry run reports any
unconfigured roots and checks configured paths without loading arrays or
creating output:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 1 --figure 4 --figure 5 --figure 6 --dry-run
```

Figure 2 has two explicit equation modes:

```bash
# Reproduce the equations actually used by the published figure generator.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 2 --normal-form-mode paper-faithful \
  --output-dir /tmp/cmrl-fig2-paper

# Follow the saddle-node/flip signs and Neimark--Sacker rotation in Table 1.
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --figure 2 --normal-form-mode corrected \
  --output-dir /tmp/cmrl-fig2-corrected
```

The entrypoint is module-only so every internal import has one portable path;
`PYTHONPATH` does not need to be modified after installing the repository:

```bash
python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce \
  --preset smoke --dry-run
```

Install the optional plotting dependency with
`python -m pip install -e '.[examples]'`. NumPy, SciPy, and Torch are base
project dependencies. Smoke runs and frozen renderers run on CPU; the Figure-5
raw generator accepts `--figure5-device`, and a paper-scale run is intended for
CUDA. No model download or network access is required.

## Run tiers

| Preset | Figure 1 generator | Figure 5 generator | Figure 2 | Figures 3/7 | Intended use |
|---|---|---|---|---|---|
| `smoke` | 4 hidden, 8 SGD steps, 3 snapshots | 4 hidden, 4 updates per condition | 81-by-81 grids, 25 steps | 8 hidden units, 1 seed, 3 distances, 64 tangent steps | Fast executable integrity check; not a paper result |
| `paper` | 16 hidden, 8,000 SGD steps, 253 snapshots | 64 hidden, 236,501 updates per condition | 1536-by-1536 grids, 25 steps | 32 hidden units, 5 seeds, 14 distances, 1024 tangent steps, all 1056 parameters | Recompute the numerical setting present in the frozen paper data |

The preset changes generated Figures 1/5 and Figures 2, 3, and 7. Frozen
Figures 1/5 and Figures 4/6 read the external inputs listed in
`FIGURE_MAP.md`.

The historical validation script later defaulted to 2048 tangent steps, but
the result files used by the paper are the `T1024` runs. The `paper` preset
therefore uses 1024. It is a substantial CPU computation; inspect it first
with `--dry-run`.

## Outputs

The selected output directory receives only generated artifacts:

- Figure 2 PNG/PDF plus an equation-mode summary;
- Figure 3 and/or Figure 7 PNG/PDF;
- a resumable raw source tree plus source reconstruction for generated Figure
  1, or a reconstruction from its frozen input bundle;
- a resumable raw source tree plus common-horizon panel for generated Figure
  5, or a reconstruction from the frozen logs;
- a source reconstruction for Figure 4;
- the Figure-6 all-task heatmap plus either the separate-axis paper audit or
  the corrected post-paper fixation comparison;
- the shared dense-validation rows and construction summary;
- `run_manifest.json` recording the preset, equation mode, Python version,
  selected figures, validated external inputs, lineages, and paths written.

Figures 3 and 7 share one computation when requested together. The code forms
the full finite trajectory Jacobian with respect to every recurrent-weight and
bias parameter, constructs its Gram matrix, and compares it to the CMRL
critical-subspace propagation. It does not copy or wrap the legacy GeNTK
operator stack.

The reported `ntk_entropy_effective_rank` is `exp(H(p))`, where `p` is the
normalized nonnegative GeNTK spectrum. It is intentionally named separately
from the core library's participation-ratio `effrank` statistic.

## Scientific limits

1. The published Figure 2 and Table 1 disagree. The figure source uses
   `alpha - mu - alpha**2` for saddle-node and a negative cubic for flip;
   Table 1 uses the opposite signs so stable branches/orbits appear for
   positive `mu`. The Neimark--Sacker figure source rotates only the linear
   term, whereas Table 1 rotates the complete normal form. Both choices are
   preserved explicitly.
2. The `smoke` dense run tests executable code paths only; it is not expected
   to reproduce the paper's asymptotic ranks or errors. Its hidden dimension,
   seed count, distances, and tangent horizon differ from the reported
   experiment.
3. Figure 3 is a controlled construction, not a survey of generic random RNN
   bifurcations. A Neimark--Sacker pair is a two-dimensional real critical
   subspace, not a literal real rank-one mode.
4. Figure 1's final v8 source is unavailable: the last code-generated lineage
   is v7, while v8 was edited manually in Inkscape. The maintained raw trainer
   regenerates the exact v7 numerical configuration and the renderer says so
   in its manifest; it does not claim pixel identity with v8.
5. Figure 5 is faithful to the published common horizon. Its maintained raw
   generator verifies the exact frozen initialization hashes and can reproduce
   that horizon, but the source rank-3 job itself stops at step 236,500 and has
   no completion summary. The manifest preserves that status.
6. Figure 6's published continuation panel varies **model parameters**, while
   the GeNTK panel varies fixation input. `paper-audit` keeps separate axes;
   it is not a scientifically valid shared-axis overlay. `corrected-fixation`
   uses continuation data generated after the paper and is not the published
   lineage.
7. The final paper PDFs were manually composed in Inkscape and are preserved
   byte-for-byte in the root gallery. Outputs from the maintained API-migration
   runners are numerical audits in clean layouts; they are not visual
   replacements for those published assets.
