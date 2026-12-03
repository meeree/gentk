# External and held-out material

The following trees were reviewed and deliberately not bulk-copied. All remain
untouched at their original paths.

| Material | Approximate size | Decision |
|---|---:|---|
| `/home/ws3/Desktop/james/bif_ntk` | 1 GB | Raw bifurcation laboratory with many superseded variants; indexed through the cleaned Xavier descendant. |
| `/home/ws3/Desktop/james/flexible_multitask_pytorch` | 17 GB | Green-routing implementation and runs; needs a tiny fixture before import. |
| `old_ver_kpflow/.../examples/fashion_mnist_ntk` | 5.2 GB | Mixed large campaign; source/aggregate subset can be revisited for the distillation line. |
| `RNN-Learning-Theory/data/paired_motifs_*` plus source | 321 MB results, ~851 KB source | Manuscript-linked but an ~80-script dependency tangle and not yet a GeNTK client. Keep external until packaged as its own workflow. |
| `RNN-Learning-Theory/three_bit_flipflop` plus run data | ~128 MB principal run | Active research; manifest and aggregate-result paths retained, checkpoints and mixed 9 MB notebook omitted. |
| Full Pythia 410M planes/checkpoints | multi-GB depending on cache | Keep external; the clean notebook reads compact summaries through `GENTK_PYTHIA_RESULTS`. |
| `modes_kl_flow` | large exploratory campaign | No completed paper boundary; held out. |
| raw `send_to` archives | 4.2 GB | Handoffs/copies, including a 3.7 GB Pythia archive; use provenance documents rather than bulk copies. |
| original `monkey`, `linear`, `sine_wave`, `sussillo_data` | inherited repository material | Belongs to the upstream RNN project, not GeNTK. |

Also excluded everywhere: Hugging Face caches, downloaded weights, W&B state,
ZIP/TAR copies, environment caches, redundant PNG/PDF variants, and full
checkpoint series not already tracked by the upstream GeNTK baseline.

The inherited TBTT checkpoint series and rendered figures were removed from
this integration branch after their provenance was recorded. They remain
recoverable from Git and the untouched upstream checkout; no generated TBTT
artifact is part of the maintained source tree.
