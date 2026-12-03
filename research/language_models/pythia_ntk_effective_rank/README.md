# Pythia hidden-state NTK effective rank

Status: completed, publication-linked research record; implementation held
externally pending API consolidation.

This experiment estimates

\[
r_{\mathrm{eff}}(K)=\frac{\operatorname{tr}(K)^2}
{\operatorname{tr}(K^2)}
\]

for the residual-stream hidden-state NTK of released Pythia checkpoints. The
410M experiment has 393,216 state coordinates
(`24 blocks × 16 tokens × 1024 hidden units`) and differentiates the input
embedding plus transformer blocks without materializing a Jacobian or dense
NTK. [`RESULTS.md`](RESULTS.md) and
[`WIDTH_SWEEP_RESULTS.md`](WIDTH_SWEEP_RESULTS.md) retain the completed numerical
story. [`RESULT_DATA.md`](RESULT_DATA.md) inventories every result file that was
intentionally left in the original tree.

For a clean, no-model demonstration on this workstation, use
[`../../../notebook_examples/pythia_ntk_effective_rank.ipynb`](../../../notebook_examples/pythia_ntk_effective_rank.ipynb).
It reads `summary.csv` and `width_sweep/summary.csv` from the external result
root above; set `GENTK_PYTHIA_RESULTS` when that root is elsewhere. It does not
import the historical adapter or download Transformers checkpoints, and no
result table is duplicated in this repository.

## Why there is no copied runner here

The two historical runners are scientifically useful but not yet clean
integration targets. They contain experiment orchestration together with a
checkout-discovery shim, a block-selection operator, a second effective-rank
estimator, CSV utilities, and plotting code. The Pythia adapter itself lives in
an older kpflow checkout. Copying those pieces would create parallel operator
and estimator implementations.

The authoritative source remains:

`/home/ws3/Desktop/james/RNN-Learning-Theory/pythia_ntk_effective_rank`

| Historical file | Bytes | SHA-256 | Migration decision |
|---|---:|---|---|
| `run.py` | 22,663 | `2a95e69a553eb9f55ee3946d0bf099fdb03200594a4aeb9f6f4e9cd3231adb7e` | Held out; mixed runner/estimator/plotting |
| `run_width_sweep.py` | 23,421 | `842bc8fa5b3fd014f358a1391c92638e73fb18b395271cbbb8bff294a20aeded` | Held out; imports helpers from `run.py` |
| `plot_playground.ipynb` | 248,453 | `53b0bc714f4f78dc6c88e1bb495779cca1a6aa353ec31dc280d55e974aae69a8` | Held out; output-bearing notebook |
| `README.md` | 5,420 | `22d066addf3305086240ca836ca20d22e650c0e0c398a3fd58d06cbada9f2f64` | Distilled into this README |
| `RESULTS.md` | 2,231 | `03ff66ec0e71a69e7f753f1393aa28e08ca62c9bdc08cb4db52b9093736ef289` | Narrative retained; broken historical image link replaced by manifest pointer |
| `WIDTH_SWEEP_RESULTS.md` | 2,722 | `8d6c755d5f2dee3599fd9ee47732bfdcf7fe344d0eb8735f53e09f02003d77cc` | Narrative retained; broken historical image link replaced by manifest pointer |

The historical adapter used by both runners is
`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/pythia/pythia_green.py`.
It is not copied here.

## Run tiers

These tiers describe the historical project, not commands supported by this
manifest directory.

- **Tier 0 — clean notebook:** run the employer-facing notebook against the two
  compact CSVs in the external result root. No PyTorch model or historical
  checkout is loaded.
- **Tier 1 — plot only:** run the original `run.py --plot-only` against the
  external `summary.csv`. This needs pandas and matplotlib but no Transformers
  download.
- **Tier 2 — one-checkpoint smoke:** the original README uses `step0`, three
  probes, and one repeat. This needs Transformers, access to Hugging Face model
  assets, substantial memory, and the historical adapter.
- **Tier 3 — paper runs:** five 410M checkpoints or the 14M–1B width sweep,
  21-probe Hutch++ estimates, and three repeats. These are GPU research jobs,
  not CI or employer-demo commands.

For a demo, use the completed figures rather than re-running a model. The best
single overview is
`data/pythia_ntk_effective_rank/final_figure/pythia_hidden_ntk_scaling_and_pretraining.pdf`
in the original RNN tree; the checkpoint-only version is
`data/pythia_ntk_effective_rank/pythia_ntk_effective_rank.pdf`.

## Scientific boundaries

- This is participation-ratio effective rank, not entropy rank, stable rank,
  or exact numerical rank.
- Error bars measure randomized-estimator variation only. They do not cover
  prompts, model seeds, corpora, or independent training runs.
- The measurement is local to one fixed 16-token sequence and a stated
  residual-stream/parameter scope.
- Teacher-forced NLL on that sequence is not official Pythia validation loss.
- Width changes depth and architecture as well as hidden size. The width curve
  is not a single-coordinate scaling law.
- Five checkpoints do not establish a sharp phase transition.

## Consolidation gate

Before restoring a runnable entrypoint here:

1. provide one shared Pythia adapter outside `research/`;
2. use the canonical `gentk` namespace and operator estimator methods;
3. replace the experiment-local block-selection operator with a reusable view;
4. separate plotting from measurement; and
5. validate a tiny CPU/mock fixture without a network download.

Until those conditions hold, the exact external inventory is safer and cleaner
than a partially migrated duplicate.
