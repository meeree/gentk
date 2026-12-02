# Minimal-core and duplication audit

This document is a release gate, not a style suggestion. The cleaned GeNTK
repository must have one maintained implementation of each concept, a small
public API, and no experiment-specific machinery hidden in the core package.
Release is blocked until every item in the final checklist passes.

## Policy

The maintained tree follows these rules:

- `src/gentk/` owns the canonical implementation. `kpflow` may remain only as
  a compatibility namespace that resolves to the same objects; it must not
  contain a second implementation.
- Core code contains supported operators and algorithms only. Unused analysis
  utilities, paper variants, benchmark harnesses, model adapters, and
  prototypes belong under `research/`.
- `examples/` are small deterministic clients of public `gentk` APIs. They do
  not carry private operators, estimators, implicit-factorization code, or
  model adapters.
- `notebook_examples/` are presentation layers. They call maintained examples
  or read compact saved results instead of copying library implementations.
- Similar forward/adjoint or constraint/Green methods are allowed when they
  encode different mathematical maps. Convenience wrappers and tiny CLI entry
  points are not grounds for introducing a shared abstraction.
- Exact or near-duplicate maintained implementations are release blockers.
  A duplicate is acceptable only in a clearly frozen historical snapshot and
  must not be imported by the package or fast test suite.

## Audit scope and findings

The audit covered all Python and notebook source in `src/`, `examples/`,
`notebook_examples/`, `tests/`, and `research/`. Binary figures, checkpoints,
and model artifacts were excluded. Checks included whole-file hashes,
normalized notebook code-cell hashes, AST-level function/class bodies,
near-duplicate token structure, import/path hacks, and static caller searches.

At the audit point:

- no two `.py` or `.ipynb` files were byte-for-byte duplicates;
- no maintained notebook code cells were exact duplicates;
- no duplicate definitions occurred in one Python scope;
- maintained examples contained no copied trace estimator, Green operator,
  Pythia adapter, or implicit-factorization implementation;
- the substantial near-duplicate source was concentrated in explicitly
  historical paper snapshots;
- the main core problems were excess compatibility surface, research-only
  utilities in the package, unsupported trace variants, nonlinear operations
  presented as linear operators, and dead benchmark/manual-test code.

The independent explicit RNN rollout in the factorization example is retained
deliberately: it is an external oracle for the implicit factorization, not a
second implementation of that factorization.

## Cleanup completed in this integration tree

- **Analysis utilities moved out of core.** Checkpoint loading, plotting, and
  dense analysis helpers now live with the frozen TMLR material at
  `research/papers/tmlr_gentk/legacy/analysis_utils.py`. Core tensor conversion
  uses direct PyTorch operations and no longer imports the optional `tqdm`
  dependency through an analysis module.
- **The trace API was reduced to supported operations.** The maintained API is
  `trace_hupp_op` and `op_alignment`, with explicit exports. Dense NumPy
  helpers and undocumented adjoint-only/experimental variants are no longer
  part of the core API.
- **Nonlinear operator overloads were removed.** Operator sums/differences and
  scalar scaling now use linear `SumOperator` and `ScaledOperator` wrappers.
  Operator products/divisions and affine shifts are not presented as linear
  maps with fictitious adjoints.
- **Weight-based output code moved to research.** The unvalidated
  `WeightBasedOutputModel` family and its weight-site operator are retained as
  `research/feedback_alignment/weight_based_output_prototype.py`, not exported
  as supported core API.
- **Canonical `gentk` ownership is complete.** Implementation modules live
  under `src/gentk/`; `src/kpflow/` contains one alias-only `__init__.py`.
  Runtime checks prove both names resolve to identical module and class
  objects. Files were moved, never copied.
- **Dead benchmarks and manual tests moved out of the test gate.** The large
  trace benchmark is under
  `research/papers/trace_estimation_iclr/legacy/benchmark_trace_estimation.py`,
  and the uncollected RNN manual test is under the frozen TMLR validation
  material. Bounded regression tests remain in `tests/`.

## Intentional frozen duplication

`research/**/legacy/` and `research/credit_assignment/legacy_tbtt/` preserve
scientific history. These trees contain expected near-duplicates: successive
transformer appendix scripts, related student/teacher campaigns, copied paper
helpers, old trace estimators, and scripts with historical relative-import
hacks. They are not the maintained API and are not refactored in place.

Frozen duplication is acceptable only while all of the following remain true:

- the directory is unambiguously labeled `legacy` or `legacy_*`;
- package imports and the fast test suite do not depend on it;
- provenance documentation identifies its paper or experiment lineage;
- a revived experiment is ported into a new maintained module that calls core
  APIs, rather than copying another legacy implementation;
- duplicate scans report frozen findings separately from maintained findings.

## Release checklist

- [x] **Finish namespace ownership.** `gentk.*` loads from `src/gentk/`, and
  every supported `kpflow.*` import resolves to the identical module, class,
  or function through one compatibility file.
- [x] **Complete PyTree coverage.** Tests cover nested dict/list/tuple parameter
  trees, flatten/unflatten round trips, leading batch dimensions, shape
  mismatches, dtype/device preservation, Jacobians, operator views, batching,
  adjoints, and small dense materialization.
- [x] **Recheck notebook thinness.** Every maintained notebook executes from a
  fresh kernel and either calls a maintained demo or reads compact aggregate
  results. None embeds a core estimator, operator, implicit helper, or Pythia
  adapter.
- [x] **Repeat the duplicate scan after namespace migration.** The maintained
  result has zero unexplained implementation clones. Frozen legacy findings
  remain separately labeled.
- [x] **Remove maintained import hacks and generated files.** Maintained code
  has no `sys.path` mutation, and no cache or build artifact is tracked or
  enters the wheel.
- [x] **Build and inspect the wheel.** It contains canonical `gentk`, the one
  `kpflow/__init__.py` compatibility file, and package metadata only.
- [x] **Validate a clean installation.** The wheel was installed into a fresh
  target and tested from outside the checkout with source imports disabled;
  all 37 tests passed. The four examples and five notebooks also execute.

## Final evidence

- 31 maintained Python/notebook files: zero exact duplicate files.
- 321 normalized function/class definitions: no duplicated algorithms. The
  only repeated bodies are three tiny CLI `main()` wrappers and the identity
  operator's necessarily identical forward/adjoint returns.
- 11 maintained notebook code cells: zero exact duplicate cells.
- Zero maintained `sys.path` mutations; zero tracked/generated cache files.
- 37 tests pass both from the source tree and against the freshly installed
  wheel.
- All five notebooks pass nbformat validation and execute on Python 3.8 and
  Python 3.11. The randomized-trace notebook was rerun after the final trace
  module consolidation.
- The final wheel has one trace implementation at
  `gentk/trace_estimation.py`; the obsolete `utils` location is absent.

These checks apply to maintained code. Frozen `research/**/legacy` snapshots
remain intentionally redundant historical evidence and are never imported by
the package or fast test suite.
