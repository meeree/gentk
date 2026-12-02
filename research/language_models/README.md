# Language-model research

This directory indexes mature language-model experiments that use gentk's
matrix-free operators. It is deliberately not a second home for model adapters,
trace estimators, or plotting utilities.

## Curated projects

- [`pythia_ntk_effective_rank/`](pythia_ntk_effective_rank/) records the
  publication-response experiment measuring a Pythia hidden-state NTK's
  participation-ratio effective rank across checkpoints and model widths.
- The later Pythia checkpoint-line and random-plane work is indexed with the
  three-bit project in
  [`../bifurcation_gentk/three_bit_flipflop/`](../bifurcation_gentk/three_bit_flipflop/)
  because that is where the investigation and its result tree evolved.

No model weights, Hugging Face caches, generated arrays, notebooks, or binary
figures were copied here by this curation pass. The project READMEs give exact
paths, byte sizes, and SHA-256 hashes for the external source and completed
results.

The migration boundary is **manifest-first**. Historical runners are held out
until they can import one shared Pythia adapter and the canonical `gentk`
estimator API without copying helper implementations.
