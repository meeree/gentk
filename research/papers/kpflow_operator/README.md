# KPFlow operator paper

This is the source-only reproduction package for:

> James Hazelden, *KPFlow: An Operator Perspective on Dynamic Collapse Under
> Gradient Descent Training of Recurrent Networks*, arXiv:2507.06381v1.

The package has one entrypoint and does not vendor checkpoints, result arrays,
legacy operator implementations, or final artwork.

```bash
python -m research.papers.kpflow_operator.reproduce --list
python -m research.papers.kpflow_operator.reproduce \
  --preset smoke --figure 3 --dry-run
python -m research.papers.kpflow_operator.reproduce \
  --preset smoke --figure 3 --output-dir /tmp/kpflow-figure-3
```

Run from the repository root after installing GeNTK, for example with
`python -m pip install -e '.[research]'`. A real run requires an explicit
`--output-dir`. Omitting `--figure` is an error; use `--all` only when every
figure is genuinely intended.

## Two scientific lineages

The paper text and the archived numerical code use different vanilla-RNN
semantics, so the CLI does not merge them silently.

- `--lineage archived-pytorch` is the default for published numerical
  provenance. It uses `nn.RNN`/`nn.GRU` and multiplies PyTorch's initialized
  `weight_hh_l0` by `g`, matching the surviving notebooks and checkpoints.
- `--lineage paper-equation` uses GeNTK's `BasicRNN`: the rate/preactivation
  recurrence in Equations 8--10, recurrent bias disabled, and
  `W_ij ~ N(0, g^2/n)`. This mode is available only for RNN figures. The paper
  does not define an analogous analytic GRU initialization, so GRU figures fail
  actionably unless `archived-pytorch` is selected.

The distinction matters for `K`: the archived PyTorch cell differentiates
through its activation and includes PyTorch bias parameters, while the analytic
rate RNN gives the kernel structure displayed in Equation 10.

## Reproduction semantics

- `K = J J*`, `PPt = P P*`, and `PKPt = P K P*` use the canonical implicit
  Jacobian and Green operators. `PPt` is named explicitly so it cannot be
  mistaken for `P` itself.
- Figure 3 uses the published all-ones mean over trial and hidden axes. Figures
  2, 5, 6, and 11 average hidden units only and retain trial x time. This is the
  historical operation once called a "partial trace"; it is intentionally
  `ones_average()`, not the mathematical tensor partial trace.
- Operator variance curves square the PSD eigenvalues as the archived script
  did, then report the fractionally interpolated 95%-variance dimension. This
  is not the participation-ratio metric often called effective rank.
- Multi-task order is `[Memory-Pro, Memory-Anti, Delay-Pro, Delay-Anti]`.
  Pairs `0<->2, 1<->3` share response sign and appear under the published
  "Pro/Anti" label. Pairs `0<->1, 2<->3` share timing and appear under
  "Memory/Delay". The interference matrix is row-conditioned:
  `M_ij = cos(delta_z_ii, delta_z_ij)`.
- Paper-scale multi-task evaluation uses 40 noiseless trials, ten matched
  stimuli per task. Figure 4 accumulates objective alignment at ten-step
  cadence; Figure 15 uses the archived 100-step cadence and plots cumulative,
  not instantaneous, alignment.
- Figure 10 uses the archived cross-trial consensus fundamental matrix before
  computing the Kaplan--Yorke dimension, including its historical `/B`
  normalization.

The `smoke` preset checks code paths with tiny models and very few stimuli. Its
figures are not scientific evidence and are not expected to resemble the paper.

## Paper-scale guardrails

The full configuration exceeds 12.6 million recurrent optimizer steps and the
correct Figure 15 analysis adds thousands of implicit-operator evaluations. It
is a distributed research workload, not a reasonable single-process demo.

Paper execution therefore requires `--confirm-paper-scale`. Scale and repeat
slices are supported:

```bash
python -m research.papers.kpflow_operator.reproduce \
  --preset paper --figure 11 --scale-start 0 --scale-stop 10 \
  --confirm-paper-scale --output-dir /scratch/kpflow/gru-000-010

python -m research.papers.kpflow_operator.reproduce \
  --preset paper --figure 4 --repeat-start 0 --repeat-stop 1 \
  --confirm-paper-scale --output-dir /scratch/kpflow/multitask-repeat-00
```

Shard outputs are partial results and are labeled as such in `run_manifest.json`.
They currently contain partial plots rather than a mergeable row schema, and no
aggregation/finalization command is implemented yet. Consequently they cannot
produce a final paper figure on their own. The current complete path is an
unsharded run with the additional `--allow-unsharded-paper` acknowledgement.
The manifest is written before computation and marked `complete` or `failed`.

See [FIGURE_MAP.md](FIGURE_MAP.md) for figure-specific provenance and remaining
layout limitations.
