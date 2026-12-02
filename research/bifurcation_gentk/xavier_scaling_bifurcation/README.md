# Xavier-scaling bifurcation validation

Status: **canonical external research source; consolidation required before
import**.

Source:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/examples/xavier_scaling_bifurcation/`

This is the cleaned descendant to use—not `/home/ws3/Desktop/james/bif_ntk` or
the copied `four_fp` experiments. It contains full-parameter audits of
saddle-node, transcritical, pitchfork, flip, and Neimark-Sacker events plus
dense-coupled and long-horizon controls.

The preferred scientific paths in the source README are:

- `dense_coupled_validation.py` for the paper-facing dense coupled experiment;
- `validate_ntk_full_parameter.py` for the full 1,056-parameter audit;
- `validate_ntk_isolated.py` for the controlled critical-block reference;
- `results/dense_coupled_validation/deep_horizon/` for final long-horizon
  figures and convergence checks.

Why source is not copied yet: the directory has 15 related scripts and many
successive variants. Importing them verbatim would violate the one-
implementation rule. A later port should extract one shared model/continuation
module, one validation driver, and one plotting module, then test those against
the frozen source outputs. Until then, the external tree remains untouched and
recoverable at the path above.

Interpretation limit: the Neimark-Sacker critical mode is a two-dimensional
real invariant plane. A literal real rank-one claim is not appropriate without
restricting the perturbation channel or working over a complex state space.
