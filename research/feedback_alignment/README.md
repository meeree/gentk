# Feedback-alignment prototypes

The untested weight/output block abstraction formerly exported from
`implicit.py` now lives in `weight_based_output_prototype.py`. It has no
maintained example or equation-level test and conflicts by class name with a
different legacy feedback-alignment implementation under the TMLR snapshot.

It is retained here as research source, not public API. Promote it only after
choosing one formulation, adding a deterministic example, and verifying its
adjoint update against autodiff.
