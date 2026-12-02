# GeNTK implicit migration

This repository is a clean integration copy derived from the upstream
`implicitform` branch. The migration deliberately leaves all historical
working trees untouched.

## Immutable source baseline

- Upstream: `https://github.com/meeree/gentk.git`
- Base branch: `implicitform`
- Base commit: `64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`
- Integration branch: `integration/implicit-clean`
- Cosmetic GeNTK title commit applied from upstream `main`: `f3798fc`

## Repository boundaries

- `examples/` contains small, maintained, runnable demonstrations of the
  supported API.
- `notebook_examples/` contains presentation-oriented notebooks that can run
  with modest resources or consume small checked-in aggregate results.
- `research/` contains paper reproductions and active research projects. These
  may require optional dependencies, external data, GPUs, or long campaigns.
- `docs/provenance/` records where imported material came from and what was
  intentionally omitted.

Generated checkpoints, tracker directories, downloaded datasets, model
weights, bulk sweeps, caches, and archives are not migrated. Selected aggregate
CSV/JSON/NPZ results and final figures may be retained when they make a paper
result inspectable without rerunning a large campaign.

## Migration batches

1. **Complete:** repair and validate the implicit operator core. This includes
   exact causal RNN Green operators, leaky-step analytic Jacobians, exact and
   fixed-probe tensor partial traces, layerwise causal Green operators, and
   regression coverage for batched matrix operators.
2. Import the latest tested core additions from the research tree.
3. Build four maintained examples: implicit RNN operators, RNN factorization,
   randomized trace metrics, and a layerwise transformer Green operator.
4. Curate paper-facing notebooks, including the corrected Green-routing and
   optional Pythia analyses.
5. Import paper-linked research projects with source-only manifests.
6. Port retained historical scripts away from deleted pre-implicit modules.
7. Run unit tests, example smoke tests, notebook static checks, and a final
   size/provenance audit.

This file is updated as each batch lands. It is not a claim that historical
experiments outside the manifest are obsolete; held-out work remains in its
original tree until it is deliberately reviewed.

The baseline branch accidentally collected a 10,000-by-10,000 interactive
trace benchmark as a unit test. It remains available as
`benchmark_methods()` while the bounded smoke test is collected by pytest.
