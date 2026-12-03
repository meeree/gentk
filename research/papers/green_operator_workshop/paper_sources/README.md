# Paper-source provenance

These files are a compact copy of the actual workshop-paper analysis, not a
new reconstruction.

## Canonical local lineage

The packaged source used here came from:

```text
/home/ws3/Desktop/james/send_to/kpflow_green_rnn_share/
```

Its notebook is the closest handoff snapshot. The scripts are byte-identical
to the chronologically earlier copies under:

```text
/home/ws3/Desktop/james/old_ver_kpflow/kpflow/
```

Original hashes before the minimal migration:

| File | Original size | Original SHA-256 |
| --- | ---: | --- |
| `notebook_examples/green_operator_multitask_quickstart.ipynb` | 17,611,635 B | `df0f15902485c9739955e01dd34b69dfbd6148a078e92697071d9da4a4eada47` |
| `analyze_green_schmidt_tasks.py` | 30,195 B | `514534d35ee4b07353ba1b885cbbb7ace79424903a72d45e1cda3513ccddf34f` |
| `model.py` | 4,118 B | `56b0828fe8fefb564c3017c3e76704b6e57b62ea8fce6f1eeae727f36a7a6223` |
| `task.py` | 45,196 B | `46b20f14183fd32e2acb59fa1da2b9c7cbc1f895185a7f862c6a15b00d10a1d1` |
| `plot_utils.py` | 1,023 B | `0feaa18397708f1e7a2cd025c4a8296f9930e21cc60e474a8a7ad851c0e233fa` |

The notebook was reduced from 17.6 MB to roughly 79 kB by removing cached
outputs and execution counts. Its scientific cells, seeds, task selections,
reductions, color maps, and labels are retained. Only repository discovery,
output paths, and `kpflow`/legacy-helper imports changed. `task.py` only
replaces `six.string_types` with Python 3's `str`.

`paper_helpers.py` contains the small relevant subset of two historical files:

- `continue_memorypro_inputs.py` (original SHA-256
  `59627fcc20e099de03d29404a525e5f13f7c06295b676e37690f0b0eb2ea8a5e`):
  checkpoint/model loading only;
- `analyze_memorypro_trajectory_theta_gain.py` (original SHA-256
  `07fd7297fceeb3351efc6bb6a0a8ef1714203179d4ce6d401f7c5f37bb34db07`):
  hidden rollout, trajectory residual, and exact causal state-Jacobian inverse
  only.

The copied adapter subclasses `gentk.op_common.LinearOperator` and uses
`gentk.implicit.GlobalConstraint`; it does not vendor the historical operator
or pytree cores.

## External data contract

No checkpoint or generated result is copied. The compact packaged run is
approximately 9.3 MB and contains 33 checkpoint snapshots of 290,269 B each.
Key inputs are:

| External file | SHA-256 |
| --- | --- |
| `config.json` | `ab08a51be625e56a31f028d5fd9d6ca33a6253eccf840c8c69ba7e8c3a035d70` |
| `checkpoint_manifest.json` | `58a1c1432b4d1b520e6266af712db5c1c0b40fe73a7a52bed8904e7369772ff4` |
| `history.json` | `c2fd9b5d3b6d9e3379c8d6b2e5feeb23327737422d3ab8b54998ddeb7f59cac5` |
| `checkpoints/snapshot_0000000.pt` | `207cd71f3d65c574e435a3f942b63a18a512844d3e1f1f66f3fd51b05d986b6f` |
| `checkpoints/snapshot_0680000.pt` | `c7ff97a484ce2996d1e70ea15d0e0318fe38cf298fe5c965580978e26609577b` |

Dependencies beyond core GeNTK are NumPy, PyTorch, Matplotlib, tqdm, IPython,
and Graphviz (Python package plus the `neato` executable for panel 2D).

The task generator is a historical flexible-multitask snapshot associated
with the Driscoll et al. task family. It is retained paper-locally for exact
stimulus/epoch semantics and is not presented as a second maintained GeNTK
implementation.
