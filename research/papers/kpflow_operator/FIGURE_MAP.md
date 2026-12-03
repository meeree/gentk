# Figure-to-source map

Paper version: arXiv:2507.06381v1 (2025-07-09). Final PDF assets are not copied.
"Numerically routed" means the corrected metric and configuration have a clean
code path. It does not promise byte-identical manual layout, checkpoint identity,
or that a paper-scale job is feasible on one machine.

| Figure | Published asset | Historical source | Clean status |
| --- | --- | --- | --- |
| 1 | `schematic_gd_flow.pdf` | paper artwork | Editorial; listed only |
| 2 | `attractors_forming.pdf` | `scale_analysis_with_operators.ipynb` | Partial numerical reconstruction: no published smoothing/variance band and only initial/final trajectory panels |
| 3 | `compare_effrank.pdf` | same notebook | Numerically routed; 95%-variance dimension after trial+hidden consensus |
| 4 | `MultiTaskForming.pdf` | `multi_task_adjoint_analysis_lnd.ipynb` | Partial numerical reconstruction: exact row-conditioned `M_ij`; task schematic/filter panels omitted |
| 5 | `k_eigenfuns_neurips_nice.pdf` | scale notebook | Core mode reconstruction at `g=1.33`; hidden-only consensus; manual task composition omitted |
| 6 | `P_svd.pdf` | scale notebook | Core spectrum reconstruction at `g=1.33`; modes of `PP*`; manual task composition omitted |
| 7 | `cases_ntk.pdf` | paper artwork | Editorial; listed only |
| 8 | `adjoint_schematic.pdf` | paper artwork | Editorial; listed only |
| 9 | `view.pdf` | paper artwork | Editorial; listed only |
| 10 | `lyap_dim.pdf` | scale notebook | Partial numerical reconstruction: historical consensus Lyapunov statistic without published variance band |
| 11 | `dimensions_over_scales_gru.pdf` | scale notebook | Numerically routed; archived PyTorch GRU only |
| 12 | `relu_case.png` | scale notebook | Partial numerical reconstruction: six trajectory panels; dimension panels and paper annotations omitted |
| 13 | `dims_gru.pdf` | multi-scale notebook/script | Numerically routed; archived PyTorch GRU only |
| 14 | `hidden_state_multiscale.pdf` | `multi_task_adjoint_analysis_multiscale.py` | Partial numerical reconstruction: pair scores with archived ordering; published detail/filter overlays omitted |
| 15 | `delta_z_snapshots.pdf` | same script | Partial numerical reconstruction: cumulative 100-step objective history; raw/window-10 overlays omitted |

## Published configurations

- Main Memory-Pro sweep: 500 RNNs, 256 hidden units, `g` from 0 to 3,
  3,000 noisy trials, minibatch 200, Adam at 0.001, gradient clipping at
  0.0001, and convergence threshold 0.01665.
- Main multi-task experiment: 20 GRUs at `g=1`, trained for 5,000 iterations;
  objective analysis uses checkpoints every ten iterations.
- GRU appendix sweeps: 500 models with 256 units and `g` from 0 to 10.
- Single-task operator evaluation uses 30 noiseless trials. Multi-task
  alignment uses 40 noiseless trials, ten matched circle stimuli per task.

The clean preset retains the 10,000-step single-task ceiling and the
0/1,000/5,000 checkpoints. Convergence time is measured by the clean noiseless
evaluation rule; it is not claimed to be checkpoint-identical to every
exploratory training cell in the notebook.

## Provenance constraints

1. The archived checkpoints use PyTorch's uniform recurrent initialization
   scaled by `g`; the manuscript writes a Gaussian rate-RNN initialization.
   Both are exposed, never blended.
2. Consensus reduction is the historical all-ones average, not a mathematical
   tensor partial trace. Figure-specific axes are preserved.
3. Operator explained variance follows the archived squared-singular-value
   convention and fractional 95% crossing. The historical asset name says
   `effrank`, but the reported quantity is not participation-ratio effective
   rank.
4. Published multi-task display labels map to unambiguous internal groupings:
   `same_response_sign` is "Pro/Anti" and `same_timing` is "Memory/Delay".
5. Final layouts were assembled manually. The clean code regenerates numerical
   composites without embedding or pretending to reconstruct those PDFs.
6. A smoke result validates plumbing only. Paper claims require all paper-scale
   shards, stable aggregation, and suitable accelerator resources. The current
   shard outputs contain partial figures/manifests but no mergeable row format
   or finalizer, so only an explicitly acknowledged unsharded paper run can
   presently produce a complete scale/repeat result.
