# LLM-analysis demo guide

## Best clean demo

Use `notebook_examples/pythia_ntk_effective_rank.ipynb` first. It is small,
CPU-only, and reconstructs two clear figures from external aggregate tables.
Set `GENTK_PYTHIA_RESULTS` to the directory containing `summary.csv` and
`width_sweep/summary.csv` (the current workstation default is documented in
the notebook):

- hidden-state NTK effective rank at initialization versus after training from
  Pythia-14M through 1B;
- Pythia-410M effective rank, trace, and fixed-sequence NLL across five released
  checkpoints.

The central technical story is concrete: the 410M analysis applies a
matrix-free kernel with 393,216 state coordinates and 353,820,672
differentiated parameters. A dense state kernel would be roughly 576 GiB in
float32. The notebook also states the interpretation limits prominently.

Follow it with `notebook_examples/layerwise_green_quickstart.ipynb` to show the
exact depth-causal Green abstraction behind the transformer work. That demo is
synthetic by design and downloads nothing.

For a publication-quality slide, use the exact published
[`GeNTK Figure 14`](../figures/gentk/figure_14_pythia_validation.pdf). It is the
two-panel Pythia factorization/weight-site validation from the TMLR paper, not
a smoke reconstruction. The across-scale plot remains the better live-demo
companion because it can be regenerated cheaply from aggregate results.

## Useful original notebooks, not copied

These remain at their original paths to avoid vendoring duplicate adapters,
large saved outputs, or stale execution state:

| Notebook | Assessment |
|---|---|
| `/home/ws3/Desktop/james/RNN-Learning-Theory/pythia_ntk_effective_rank/plot_playground.ipynb` | Best source for the effective-rank plots; 248 KB. Superseded for presentation by the clean notebook above. |
| `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/pythia_bank_sense_mvp.ipynb` | Strong optional semantic case study with clean saved output; 782 KB. Live path needs a Pythia-1B download and substantial memory/GPU. |
| `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/pythia_green_quickstart.ipynb` | Valuable Green-operator source, but saved state defaults to 410M and includes a CUDA OOM. Rewrite around 14M before presenting live. |
| `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/notebook_examples/pythia_gentk.ipynb` | Broad 2.2 MB exploration; too sprawling for a first demo. |
| `/home/ws3/Desktop/james/RNN-Learning-Theory/three_bit_flipflop/playground.ipynb` | Nine MB mixed scratchpad with an interrupted computation. Do not present directly; distill the true-checkpoint section first. |

## Best existing figures

The clean effective-rank notebook regenerates its own plots. For a slide deck,
its across-scale view and the exact published GeNTK Pythia validation are in
the [`figures/`](../figures/README.md) gallery. These original rendered figures
are the strongest additional candidates:

1. `/home/ws3/Desktop/james/RNN-Learning-Theory/data/pythia_ntk_effective_rank/final_figure/pythia_hidden_ntk_scaling_and_pretraining.pdf`
   — best two-panel overview of model width and pretraining.
2. `/home/ws3/Desktop/james/RNN-Learning-Theory/data/three_bit_flipflop_joint_seed0_lr0005/pythia_410m_true_snapshots/ridge_mechanism.pdf`
   — clearest mechanistic summary of the checkpoint ridge.
3. `/home/ws3/Desktop/james/RNN-Learning-Theory/data/three_bit_flipflop_joint_seed0_lr0005/pythia_410m_true_snapshots/ridge_layer_anatomy.pdf`
   and `ridge_green_impulses.pdf` — supporting layer/Green anatomy.
4. `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/pythia/results/state_vs_ntk_controls/state_vs_ntk_controls.pdf`
   — useful state-versus-kernel control.
5. `/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/pythia/results/bank_sense_mvp_1b/bank_sense_mvp.pdf`
   — best compact semantic example, with the resource caveat above.

These additional figures are indexed rather than copied because several exist
as PNG/PDF pairs and in multiple result variants. The original trees remain
untouched.

## Claims to keep narrow

- Effective rank here is the participation ratio `tr(K)^2 / tr(K^2)` and is
  local to a fixed prompt and operator scope.
- Estimator error bars cover randomized probes, not prompt or model-seed
  variation.
- The true-checkpoint ridge is consistent with Green amplification and
  sensitivity geometry; it is not evidence of a semantic phase transition.
- The bank-sense result is an illustrative local case study, not a general
  language-understanding benchmark.
