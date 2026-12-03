# Inherited repository reorganization

Source base: upstream `implicitform` commit
`64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`.

The initial organization pass moved inherited material to the paths below so
its lineage could be audited:

- TMLR-era example directories -> `research/papers/tmlr_gentk/legacy/`
- `trace_paper` -> `research/papers/trace_estimation_iclr/legacy/`
- `tbtt` -> `research/credit_assignment/legacy_tbtt/`
- old comparison/pruning notebooks ->
  `research/papers/tmlr_gentk/legacy/legacy_notebooks/`

After that audit, these copied legacy trees and their generated artifacts were
removed from the integration branch. They remain recoverable from Git history
and the untouched source checkouts. Maintained paper packages now contain only
consolidated source plus figure/provenance maps.
