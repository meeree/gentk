# Research projects

`research/` separates paper reproduction and active investigations from the
stable library examples. A project here may be incomplete or expensive, but it
must state:

1. its original source path and lineage;
2. whether it is a frozen paper snapshot or active research;
3. its dependency and compute tiers;
4. which checkpoints, datasets, caches, or generated files were omitted;
5. which API generation it uses.

The migration never edits the original trees under `/home/ws3/Desktop/james`.
Source imports into this repository are copies; inherited upstream material is
moved only inside this clean integration clone.

## Current divisions

- [`PAPER_REPRODUCTION.md`](PAPER_REPRODUCTION.md): master status, chronology,
  commands, and scientific blockers for all five paper lineages.
- `papers/kpflow_operator/`: 2025 KPFlow operator/dynamic-collapse paper.
- `papers/trace_estimation_iclr/`: randomized trace-estimation paper.
- `papers/tmlr_gentk/`: Global empirical NTK / TMLR paper.
- `papers/green_operator_workshop/`: frozen Green-operator workshop paper.
- `bifurcation_gentk/center_manifold_2605_12763/`: bifurcation paper.
- `language_models/`, post-paper `green_routing/`, `credit_assignment/`, and
  `feedback_alignment/`: active or later work, kept separate from paper
  reproduction unless a paper figure map says otherwise.

No generated datasets, model checkpoints, result arrays, or rendered figures
belong in this tree. Large source artifacts remain at their documented
external locations under `/home/ws3/Desktop/james` and are never modified by
this integration branch.
