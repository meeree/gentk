# Inherited repository reorganization

Source base: upstream `implicitform` commit
`64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`.

No inherited file was deleted in the initial organization pass. Paths changed
inside this new clone as follows:

- TMLR-era example directories -> `research/papers/tmlr_gentk/legacy/`
- `trace_paper` -> `research/papers/trace_estimation_iclr/legacy/`
- `tbtt` -> `research/credit_assignment/legacy_tbtt/`
- old comparison/pruning notebooks ->
  `research/papers/tmlr_gentk/legacy/legacy_notebooks/`

The old directories remain recoverable both from Git history and from every
untouched source checkout. This move separates scientific provenance from the
supported example surface without rewriting historical results.
