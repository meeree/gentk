# Minimal-core and duplication audit

This is a release gate. GeNTK keeps one maintained implementation of each
operator or estimator, a small public namespace, and paper code that consumes
the core instead of vendoring it.

## Ownership rules

- `src/gentk/` owns supported operators, implicit constraints, Green solves,
  PyTree shapes, and randomized trace statistics.
- `src/kpflow/__init__.py` is an alias-only compatibility facade. It contains
  no implementation.
- `examples/` are small deterministic clients. `notebook_examples/` execute
  those clients or read explicitly configured external aggregates.
- `research/_shared.py` owns genuinely cross-paper task generation and the
  single stock-PyTorch recurrent-cell bridge. `research/_io.py` owns the tiny
  shared atomic-save, hashing, state-clone, and shard-parsing primitives.
  Paper-specific equations and configurations stay with the paper.
- A historical formula in a maintained runner may remain paper-local only when
  it explains a published result. Its name must say `historical` or
  `paper_faithful`, and it must call a shared engine rather than copy one.
  Frozen files under `paper_sources/` are non-imported provenance snapshots;
  they retain original names/imports but contain no copied operator core.
- Generated data, checkpoints, tables, caches, and bulk rendered outputs are
  not source. Paper runners require an explicit output directory; only the
  reviewed root `figures/` gallery of exact publication assets and selected
  verified results is intentionally tracked.

## Cleanup in this branch

- Removed the callerless `Model.analysis_mode` and duplicate stock-cell copy
  helper from the core.
- Removed the untested `WeightBasedOutputModel` prototype. It duplicated
  `GlobalConstraint` override/adjoint plumbing and had no maintained caller.
- Made `BaseOperator.dtype` an invariant and propagated it through operator
  wrappers without adding a public metadata helper.
- Kept PyTree handling in `ShapeSpec`; no second flatten/unflatten system was
  introduced.
- Consolidated trace-paper runtime helpers and estimator engines. Named
  m/6/one-sided historical wrappers now differ only in allocation policy.
- Consolidated Memory-Pro generation and the recurrent implicit bridge once in
  `research._shared`; paper packages do not carry alternate K/P/operator
  stacks.
- Consolidated resumable-campaign I/O and shard parsing in `research._io`, and
  the TMLR paper's common temporal/spatial rank measurement in its one
  `metrics.py`; experiment modules now contain only their distinct models and
  campaigns.
- Removed 250 tracked copied/artifact files (30.13 MiB) from the integration
  branch: TBTT checkpoint/figure series, TMLR legacy scripts/assets, trace
  legacy scripts/PDFs, checked-in Pythia aggregate CSVs, and three inherited
  rendered poster assets. All remain recoverable from Git or the untouched
  external source trees.
- Disambiguated spectral statistics: core participation-ratio `effrank`,
  KPFlow 95%-variance dimension, and bifurcation entropy effective rank have
  distinct result names and documented definitions.

## What is not duplication

- The explicit rollout Jacobian in the factorization example is an independent
  autodiff oracle for the implicit factorization.
- The bifurcation dense tangent construction is an equation-level CMRL oracle,
  not another GeNTK library.
- Corrected and paper-faithful normal-form signs are both retained because the
  published Figure 2 and Table 1 disagree.
- Trace estimators with different published probe allocations keep distinct
  public paper-local names while sharing private numerical engines.

## Final release gate

The final tree passes every release item:

- [x] all 109 root and bounded paper tests pass;
- [x] all four registry-based paper CLIs pass `--list` and no-write dry runs;
- [x] representative numerical smoke runs pass for each runnable lineage;
- [x] all five notebooks validate and execute with `gentk` imported from a
  fresh wheel target (the Pythia notebook uses `GENTK_PYTHIA_RESULTS`);
- [x] maintained-code exact-file, AST-body, and notebook-cell scans across 74
  Python files and 11 notebook code cells find no unexplained algorithm clone;
- [x] a full-tree exact-file scan across 108 Python files and 34 notebook code
  cells finds no whole-file duplicate; expected equation-level overlap is
  confined to the documented frozen `paper_sources/` provenance bundles;
- [x] no maintained `sys.path` mutation or runtime workstation path exists,
  and no generated data/checkpoint artifact or uncurated figure tree is
  tracked;
- [x] the 24,573-byte wheel has 14 entries: `gentk`, the one-file `kpflow`
  facade, and package metadata only;
- [x] `git diff --check` is clean.

The only repeated AST bodies are three tiny example `main()` print wrappers
and two semantically separate duration properties; neither contains an
algorithm. Exact whole-file and notebook-cell duplicate counts are zero. All
evidence above was collected from the final working tree on 2026-12-02.
