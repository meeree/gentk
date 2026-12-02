# External result-data inventory

Audit date: 2026-12-02. Sizes are exact `du --bytes --summarize` readings at
that time; counts include regular files recursively. None of these result trees,
checkpoints, arrays, or figures was copied by this curation pass.

All roots below are under
`/home/ws3/Desktop/james/RNN-Learning-Theory/data`.

## Experiment roots

| Relative root | Bytes | Files |
|---|---:|---:|
| `_smoke_three_bit_flipflop` | 813,004 | 15 |
| `_smoke_three_bit_flipflop_fixed` | 817,965 | 15 |
| `three_bit_flipflop_early_bifurcations` | 1,409,968 | 10 |
| `three_bit_flipflop_joint_seed0` | 215,932 | 10 |
| `three_bit_flipflop_joint_seed0_dense_gentk` | 10,117,980 | 23 |
| `three_bit_flipflop_joint_seed0_fixed` | 1,143,200 | 13 |
| `three_bit_flipflop_joint_seed0_lr0005` | 131,592,303 | 829 |
| `three_bit_flipflop_joint_seed0_lr0005_bifurcations` | 590,477 | 4 |
| `three_bit_flipflop_joint_seed0_lr0005_compatibility` | 2,537,008 | 18 |
| `three_bit_flipflop_joint_seed0_lr0005_event_compatibility` | 1,255,484 | 18 |
| `three_bit_flipflop_joint_seed0_lr0005_replayed_dense` | 390,700 | 30 |
| `three_bit_flipflop_joint_seed0_lr002` | 18,508,792 | 128 |
| `three_bit_flipflop_joint_seed0_lr002_analysis` | 430,937 | 5 |
| `three_bit_flipflop_joint_seed0_lr002_compatibility` | 1,770,234 | 18 |
| `three_bit_flipflop_joint_seed0_lr002_crossing_compatibility` | 1,564,109 | 18 |
| `three_bit_flipflop_joint_seed0_lr002_replayed_dense` | 189,916 | 15 |
| `three_bit_flipflop_lr_comparison` | 562,548 | 3 |
| `three_bit_flipflop_replayed_early_checkpoints` | 349,021 | 27 |
| `three_bit_flipflop_task_compatibility` | 1,929,788 | 18 |
| `three_bit_flipflop_task_compatibility_saved_only` | 1,169,780 | 15 |

The selected scientific record is the `lr0005` family. Earlier dense, `lr002`,
and smoke roots are controls or staging runs; they remain indexed so chronology
is not lost, but they should not be presented as independent replications.

## Selected `lr0005` tree

| Child | Bytes | Files | Contents |
|---|---:|---:|---|
| `checkpoints/` | 8,022,194 | 601 | Dense PyTorch parameter snapshots |
| `gentk_modes/` | 94,108,316 | 121 | Compressed leading-mode arrays; dominant storage cost |
| `figures/` | 11,721,673 | 22 | RNN PDF/PNG renderings |
| `pythia_410m_trace_line/` | 6,523,517 | 19 | Trace line, logits, word tables, validation |
| `pythia_410m_true_snapshots/` | 6,114,048 | 52 | Checkpoint interpolation, ridge, and random-plane results |
| `pythia_trace_plane/` | 662,420 | 6 | Earlier coarse Pythia plane |
| `metrics.csv` | 1,324,821 | 1 | Dense learning metrics |
| `gentk.jsonl` | 116,929 | 1 | Matrix-free GeNTK summaries |
| `random_parameter_plane.pt` | 2,867,292 | 1 | Binary plane state |
| `validation_set.pt` | 106,245 | 1 | Fixed validation fixture |
| `model_final.pt` | 13,296 | 1 | Final RNN checkpoint |
| `FINDINGS.md` | 6,502 | 1 | Curated scientific interpretation |
| `config.json` | 685 | 1 | Run configuration |
| `summary.json` | 269 | 1 | Endpoint summary |

Key text/tabular/checkpoint identities:

| Path within `three_bit_flipflop_joint_seed0_lr0005` | Bytes | SHA-256 |
|---|---:|---|
| `FINDINGS.md` | 6,502 | `79b5cab712d854697da32982f81940315cf9f758f0ae11a670a4e4cafb565b6b` |
| `config.json` | 685 | `87eba7a910c443f87da69d1a13d1169e92ff91ec6b69ee6a0c0bc7b895ca98f3` |
| `summary.json` | 269 | `238d4535e8eb9534741f60a5762ef8afda60732fb9d675e08fd84fc32263b20f` |
| `metrics.csv` | 1,324,821 | `673dac13b83e4c52483d8faaa22b8620ff3e1804d04b5380a5e3eec00e748f79` |
| `gentk.jsonl` | 116,929 | `adf951c465955b52c15c5d0fef8648c56ec2c58198786a41a95580fb29692097` |
| `model_final.pt` | 13,296 | `3f5b511a2ee6ed8d3f3f955d15623f3a0fe131dbc03e139ff5e849a62ec6cb8a` |
| `validation_set.pt` | 106,245 | `2eb2a4e5736f132b8de4ed5265e1be2dd89936b880f446ca19ccfc1373beb49d` |

## Presentation-figure identities

Paths are within `three_bit_flipflop_joint_seed0_lr0005`.

| Figure | Bytes | SHA-256 |
|---|---:|---|
| `pythia_410m_true_snapshots/random_plane/random_plane_highres_91.pdf` | 50,517 | `0193ce65cd35bda64d6829ee492a4d134b23a5e543050cd0cda138f91b8a25b6` |
| `pythia_410m_true_snapshots/ridge_mechanism.pdf` | 62,258 | `b949462c51268a7ba359dfb87e05a299e6bb30ec6c84d0a4610b486a74a401ff` |
| `pythia_410m_true_snapshots/true_checkpoint_event_validated.pdf` | 24,952 | `e4646069e21c517dbe1c836fe8c86dab7df6b446042a794ff970dea07ee9da43` |
| `pythia_410m_trace_line/words_trace_line_validated.pdf` | 24,895 | `78e79a9525509043aca244377e4082acd022ed540800a0b774ca9380800556c3` |
| `figures/dense_aligned_analysis.pdf` | 125,035 | `7a3ba1bd3fbb5845222ae8c6c062c7376a8c4610fa440657859b2ba8ba0469f4` |

The PDF is the canonical presentation copy in each pair. Corresponding PNGs
remain beside them externally for quick preview.

## Omitted notebooks

- `/home/ws3/Desktop/james/RNN-Learning-Theory/three_bit_flipflop/playground.ipynb`:
  9,005,564 bytes, large and output-bearing.
- `/home/ws3/Desktop/james/RNN-Learning-Theory/three_bit_flipflop/two_neuron_detour.ipynb`:
  998,154 bytes, exploratory and not part of the final paper-facing story.

No Hugging Face cache is inside these trees; Pythia model assets remain in the
machine-level cache and were neither inventoried nor copied.
