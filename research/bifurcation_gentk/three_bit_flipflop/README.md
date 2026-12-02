# Three-bit flip-flop and Pythia sensitivity research

Status: mature active-research lineage; manifest-only until the old kpflow API
is consolidated into the canonical `gentk` core.

The lineage began as a three-bit flip-flop RNN study of fixed-point creation,
task compatibility, and global-state GeNTK rank. It later became the working
home for Pythia-410M checkpoint interpolation, trace ridges, prediction checks,
and random parameter-plane experiments. The completed findings are valuable;
the historical source is not yet a clean standalone example.

No implementation is duplicated here. The old runner defines its own RNN,
training loop, and `TrajectoryJacobian`; the analysis scripts repeat checkpoint
and plotting utilities; and `pythia_plane_analysis.py` mixes adapter discovery,
measurement, caching, and roughly a dozen plotting paths in one 93 KB module.
Those pieces should be split around shared `gentk` operators before any runner
is restored.

## Authoritative source inventory

External root:
`/home/ws3/Desktop/james/RNN-Learning-Theory/three_bit_flipflop`

The full directory occupied **10,595,540 bytes** at audit time, mostly because
of two output-bearing notebooks and bytecode caches. Top-level files are:

| File | Bytes | SHA-256 | Decision |
|---|---:|---|---|
| `README.md` | 2,534 | `7c747c4828d180bf0f993b64bed7e42ce1bd097b852bd6d434ad10a2281cdf1e` | Distilled here |
| `__init__.py` | 76 | `0031734818b63ed2fcc87a35fe73029525096302321f674c71ca5b3778a1cde2` | Not needed for manifest |
| `run_experiment.py` | 22,438 | `e933cdd71cade0b735ca76f48d31bd9010a0ac9d1159a81329fa8e4dbdd35121` | Held out; runner plus local operator/model utilities |
| `analyze_early_bifurcations.py` | 10,467 | `4a1412e109ce8e3dc46c8c69cd31fddcde72edeea4f06addf42273f0f9113d68` | Held out; checkpoint analysis |
| `analyze_early_gentk.py` | 3,873 | `488b097149b053436c20ce2c481bbaa741a32d2e67872e49b5d221c5bdfd581d` | Held out; imports old runner utilities |
| `analyze_saved_bifurcations.py` | 2,271 | `cfe7c5c2652d1f780496c4654190ff8abf14de44d7635e7e3b6130511cab26ce` | Held out; checkpoint analysis |
| `analyze_task_compatibility.py` | 22,619 | `5780ccebe658c4f4580d99cf73e4627efd2fe43cae3abcbecf7d957f0080fa69` | Held out; mixed estimator/analysis/plotting |
| `compare_learning_rates.py` | 3,203 | `7da962ee444d056f2f7a4bf31856da041be33d1d82da5a6331870bf87e5ebbf3` | Held out; result-specific plotter |
| `path_analysis.py` | 19,683 | `9e929cf9be93ae4c59c6369605a8759b60a5f88a64200e46dc042e709c14364c` | Held out; repeated notebook helpers |
| `plot_dense_early_loss.py` | 3,933 | `8b45bcf5f24e830ea026d5e09643f4cd16623394848e45de7859eb7e85f3d0c2` | Held out; result-specific plotter |
| `plot_lr0005_dense_analysis.py` | 4,512 | `66ea23106e2e5626828d8bda5709113fe6e20eba45697d30c6410f15e67775c6` | Held out; result-specific plotter |
| `replay_early_checkpoints.py` | 2,302 | `9ba398962baab89ed739e975257fd643e348d7198e110b7bd00f1e48dd530ece` | Held out; imports old runner utilities |
| `pythia_plane_analysis.py` | 93,159 | `0633aa8e1112007d7e2f8cd4f55d6c9f00ff101014ac768203b75334a160fe5b` | Held out; adapter/experiment/plot mega-module |
| `run_pythia_highres_plane.py` | 4,406 | `5c8dee9eea608ba24337f262f818c2ea3bb329665e19ee83516771a8b39102c8` | Held out; depends on mega-module and fixed paths |
| `playground.ipynb` | 9,005,564 | `9e6bd9a6aa1e5848756c12b42ddfcd930afee2c257d5163bc3749d6fe1c887ca` | Omitted; large, output-bearing research notebook |
| `two_neuron_detour.ipynb` | 998,154 | `ee06bd6ee2dc2d8cd83b0400baaab5aefbc86226e18731c56b875a1fa03163ae` | Omitted; exploratory detour |

[`RESULT_DATA.md`](RESULT_DATA.md) gives the exact result-tree sizes, file
counts, selected hashes, and figure locations.

## Run tiers

These describe the external historical source, not supported commands in this
manifest directory.

- **Tier 0 — results only:** read `FINDINGS.md`, CSV/JSON summaries, and the
  PDF figures. This is the recommended demonstration path.
- **Tier 1 — CPU smoke:** from the original RNN tree, the historical
  `run_experiment.py --smoke --device cpu --output-dir /tmp/gentk-three-bit-smoke`
  exercises the small RNN. It still depends on a compatible legacy kpflow
  checkout and is not CI for this repository.
- **Tier 2 — full RNN trajectory:** the selected `lr=0.0005` run continues for
  60,000 SGD steps with dense checkpoints and GeNTK modes. It produced 829
  files and is a long research run, not an example.
- **Tier 3 — Pythia checkpoint geometry:** requires Transformers, downloaded
  Pythia checkpoints, a CUDA GPU, and the historical adapter. The completed
  91×91 plane reused 961 pilot points, evaluated 7,320 new points, and reports
  6 h 34 min for that stage alone.

## Best presentation figures

All paths below are relative to
`/home/ws3/Desktop/james/RNN-Learning-Theory/data/three_bit_flipflop_joint_seed0_lr0005`.

- `pythia_410m_true_snapshots/random_plane/random_plane_highres_91.pdf` — best
  visual overview of the curved high-trace ridges and checkpoint chord.
- `pythia_410m_true_snapshots/ridge_mechanism.pdf` — compact mechanism figure
  contrasting trace structure and prediction/loss behavior.
- `pythia_410m_true_snapshots/true_checkpoint_event_validated.pdf` — validated
  checkpoint interpolation event.
- `pythia_410m_trace_line/words_trace_line_validated.pdf` — the exact figure
  already open in the IDE; useful but narrower than the plane figure.
- `figures/dense_aligned_analysis.pdf` — strongest overview of the RNN
  bifurcation/learning timeline rather than the LLM result.

For an employer interested specifically in LLM analysis, lead with the random
plane, then the effective-rank overview indexed under
[`../../language_models/pythia_ntk_effective_rank/`](../../language_models/pythia_ntk_effective_rank/),
and use the trace-line figure only as a detailed follow-up.

## Scientific boundaries

- The RNN staged-learning and recovery-funnel conclusions are from one seeded
  training run. Early rank collapse was not universally rank one.
- The late rank-one event is a recovery after a stochastic destabilizing
  minibatch, not the creation of new fixed points.
- Multi-start numerical root counts are lower bounds, not proofs of a complete
  fixed-point census.
- Pythia trace ridges show parameter-sensitivity/Green-amplification geometry.
  They do not by themselves establish semantic phase transitions.
- The prompt NLL surface is local to a fixed small prompt set, and the random
  two-dimensional plane captures only a tiny slice of the full parameter path.
- Common random probes make within-sweep comparisons sharper but do not supply
  independent biological/model-seed uncertainty.

## Consolidation gate

Before restoring runnable code here:

1. express the RNN state NTK through the shared implicit RNN API;
2. move task generation and checkpoint IO into small reusable helpers;
3. move the Pythia adapter to one shared language-model integration;
4. split measurement, tabular analysis, and plotting;
5. make all input/output paths explicit CLI arguments; and
6. validate tiny deterministic fixtures without checkpoint downloads.
