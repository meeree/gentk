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

- `papers/tmlr_gentk/`: original GeNTK paper lineage, currently legacy API.
- `papers/trace_estimation_iclr/`: randomized trace-estimation lineage.
- `language_models/`: Pythia/LLM analyses and small result indexes.
- `bifurcation_gentk/`: cleaned bifurcation descendants and active fissure work.
- `credit_assignment/`: TBTT, Duhamel, and truncated-credit experiments.

Green routing, Fashion-MNIST distillation, generative modes, and paired motifs
remain external until a compact source/fixture boundary is established.
