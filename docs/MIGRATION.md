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
2. **Complete, selectively:** import tested core additions only; research-only
   utilities and unsupported estimator variants stay outside the package.
3. **Complete:** build four maintained examples: implicit RNN operators, RNN factorization,
   randomized trace metrics, and a layerwise transformer Green operator.
4. **Complete for the maintained set:** curate five paper-facing notebooks,
   including a compact saved-results Pythia analysis.
5. **Complete as manifests:** index paper-linked and active research without
   bulk-copying overlapping code, checkpoints, or model caches.
6. **Deliberately bounded:** preserve old paper scripts under `legacy/` rather
   than mechanically porting every obsolete variant. Maintained replacements
   use the implicit API; a legacy experiment is ported only when promoted.
7. **Complete:** run unit tests, example smoke tests, notebook execution checks,
   and a size/provenance audit.
8. **Release gate:** run an exact and near-duplicate source audit. Maintained examples must call
   core APIs rather than carrying private operator, estimator, or model-adapter
   implementations. Any intentionally retained duplication must be confined to
   clearly labeled historical snapshots.

This file is updated as each batch lands. It is not a claim that historical
experiments outside the manifest are obsolete; held-out work remains in its
original tree until it is deliberately reviewed.

The baseline branch accidentally collected a 10,000-by-10,000 interactive
trace benchmark as a unit test. It remains available as
`benchmark_methods()` while the bounded smoke test is collected by pytest.

PyTree shapes and implicit parameter dictionaries were already supported by
`ShapeSpec`. Operator views now use that same abstraction for structured and
batched flatten/unflatten; no parallel PyTree system was introduced. Focused
tests cover nested trees, leading batch dimensions, Jacobians, adjoints, and
dense materialization of a small flattened tree operator.

## Minimal-core TODO

The no-duplicate requirement is release-blocking. The live checklist and audit
evidence are in [`STYLE_AUDIT.md`](STYLE_AUDIT.md). In particular:

- `src/gentk/` is the only implementation owner;
- `src/kpflow/` remains a compatibility facade, never a fork;
- presentation notebooks and examples call core code instead of embedding it;
- unsupported paper variants stay in labeled legacy research snapshots;
- every promotion from research starts with a shared core boundary, not a
  copied helper.
