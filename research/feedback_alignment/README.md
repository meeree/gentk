# Feedback-alignment holdout

The former `WeightBasedOutputModel` prototype is deliberately not part of the
maintained tree. It had no caller, equation-level test, or paper reproduction,
and duplicated override/adjoint plumbing already owned by `GlobalConstraint`.

Its history remains recoverable from Git and from the untouched source repo.
Reintroduce a formulation only with a concrete paper/example, an autodiff
comparison, and a design expressed through the canonical implicit API.
