# TMLR GeNTK paper lineage

Status: **paper-linked, preserved legacy source**.

The `legacy/` tree is the material already tracked in the upstream GeNTK
repository at the `implicitform` base commit. It was moved intact from the old
public `examples/` and `notebook_examples/` locations so those roots can mean
"maintained and runnable."

Included lineages:

- main experiment and initialization/memory-pro tasks;
- `K/P/Theta` decomposition checks;
- simplicity and representation bottlenecks;
- Green-function analyses;
- RNN student/teacher and transformer validation;
- feedback alignment;
- old comparison and pruning notebooks.

Many scripts import modules deleted during the implicit-form transition
(`grad_op`, `parameter_op`, and `propagation_op`). The notebooks also include a
saved shape error. They are retained for provenance and result inspection, not
used as installation or CI tests. Maintained equivalents are distilled into
the root examples rather than bulk-edited in place.

Original upstream location: `examples/` and `notebook_examples/` at commit
`64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`.
