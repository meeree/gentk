# GeNTK implicit migration

This repository is a clean integration copy derived from the upstream
`implicitform` branch. The migration deliberately leaves all historical
working trees untouched.

## Immutable source baseline

- Upstream: `https://github.com/meeree/gentk.git`
- Base branch: `implicitform`
- Base commit: `64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`
- Integration branch: `research/paper-reproduction` (branched from
  `integration/implicit-clean`)
- Cosmetic GeNTK title commit applied from upstream `main`: `f3798fc`

## Repository boundaries

- `examples/` contains small, maintained, runnable demonstrations of the
  supported API.
- `notebook_examples/` contains presentation-oriented notebooks that can run
  with modest resources. The Pythia notebook consumes an explicitly configured
  external aggregate-results directory.
- `research/` contains paper reproductions and active research projects. These
  may require optional dependencies, external data, GPUs, or long campaigns.
- `docs/provenance/` records where imported material came from and what was
  intentionally omitted.

Generated checkpoints, tracker directories, downloaded datasets, model
weights, bulk sweeps, caches, archives, aggregate result tables, and final
figure trees are not migrated into research packages. Reproduction runners
write only to an explicit output directory. The root `figures/` gallery is a
reviewed exception containing the exact final assets for the three requested
papers, two verified trace figures, and one Pythia summary, with no source
data.

## Migration batches

1. **Complete:** repair and validate the implicit operator core. This includes
   exact causal RNN Green operators, leaky-step analytic Jacobians, exact and
   fixed-probe tensor partial traces, layerwise causal Green operators, and
   regression coverage for batched matrix operators.
2. **Complete, selectively:** import tested core additions only; research-only
   utilities and unsupported estimator variants stay outside the package.
3. **Complete:** build four maintained examples: implicit RNN operators, RNN factorization,
   randomized trace metrics, and a layerwise transformer Green operator.
4. **Complete for the maintained set:** curate four self-contained notebooks
   plus one external-results Pythia analysis.
5. **Complete for recoverable source:** consolidate five paper lineages into
   maintained runners or compact provenance bundles with complete figure maps,
   paper-scale guardrails, and explicit blockers. Direct raw generation covers
   trace Figures 4--6, bifurcation Figures 1/2/3/5/7, TMLR Figures 6/7/11/12/13,
   and the TMLR Figure-5 archive lineage in addition to the KPFlow numerical
   routes. Missing or contradictory historical source is labeled blocked
   rather than reconstructed by guesswork.
6. **Complete:** remove copied legacy trees and generated artifacts after
   recording their external/Git provenance. A historical experiment is ported
   only when promoted into a tested maintained runner.
7. **Complete:** the final tree passes 109 tests, all four registry-based
   paper dry-run checks, validation of the frozen Green-paper sources,
   representative numerical smoke runs, five notebook executions from
   a fresh wheel target, wheel-content inspection, and artifact/size audits.
8. **Complete:** exact-file, AST-body, and notebook-cell scans found no
   unexplained maintained algorithm clone. Maintained examples and paper
   runners call shared APIs rather than carrying private operator, estimator,
   model-adapter, campaign-I/O, or rank-reduction implementations.

This file is updated as each batch lands. It is not a claim that every paper
figure is reproducible: each figure map distinguishes a raw generator, a
frozen-input renderer, a structural smoke reconstruction, an editorial asset,
or a provenance blocker. Historical experiments outside the manifest remain
in their original tree until deliberately reviewed.

The baseline branch accidentally collected a 10,000-by-10,000 interactive
trace benchmark as a unit test. It remains available as
`benchmark_methods()` while the bounded smoke test is collected by pytest.

PyTree shapes and implicit parameter dictionaries were already supported by
`ShapeSpec`. Operator views now use that same abstraction for structured and
batched flatten/unflatten; no parallel PyTree system was introduced. Focused
tests cover nested trees, leading batch dimensions, Jacobians, adjoints, and
dense materialization of a small flattened tree operator.

## Minimal-core release gate

The no-duplicate requirement is release-blocking. The live checklist and audit
evidence are in [`STYLE_AUDIT.md`](STYLE_AUDIT.md). In particular:

- `src/gentk/` is the only implementation owner;
- `src/kpflow/` remains a compatibility facade, never a fork;
- presentation notebooks and examples call core code instead of embedding it;
- unsupported paper variants remain in external provenance, not copied trees;
- every promotion from research starts with a shared core boundary, not a
  copied helper.
