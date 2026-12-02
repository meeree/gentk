# Bifurcation and kernel geometry

This area tracks the later bifurcation lineage without importing every
prototype:

```text
bif_ntk raw laboratory
  -> RNN-Learning-Theory/four_fp
  -> old_ver_kpflow/examples/xavier_scaling_bifurcation
  -> RNN-Learning-Theory/three_bit_flipflop and Pythia fissures
```

The raw `bif_ntk` tree is roughly 1 GB and has no useful repository history.
`four_fp` contains exact descendants of that tree. Neither is copied here.

`xavier_scaling_bifurcation` is the strongest paper-facing cleanup, but its 15
Python entrypoints contain several generations of overlapping continuation,
normal-form, plotting, and validation logic. To avoid creating another frozen
copy of that duplication, this repository currently records its canonical
source and result manifest under `xavier_scaling_bifurcation/` rather than
vendoring all variants.

`three_bit_flipflop/` records the active October culmination and the later
Pythia checkpoint-fissure line. It is manifest-first for the same reason.
