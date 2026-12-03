# Pre-implicit to implicit API map

Maintained examples and paper runners use the implicit constraint API.
Historical scripts remain recoverable from Git and the untouched source
checkouts; they are not vendored into this source-only branch.

```python
F = model.to_implicit(x, h=hidden, jacobians="analytic")
DhF = F.state_jac()
DthetaF = F.param_jac()
P = F.greens()
J_rollout = -(P @ DthetaF)
K = J_rollout.gram()       # equivalent to F.ntk()
```

| Historical object/pattern | Current form |
|---|---|
| `FrechetOperator(cell, x, h)` | `F.state_jac()` |
| `PropagationOperator_LinearForm(...)` | `F.greens(...)` |
| `JThetaOperator(...)` | `F.param_jac()` |
| `ParameterOperator(...)` | `F.param_jac().gram()` |
| `FullJThetaOperator(...)` | `-(F.greens() @ F.param_jac())` |
| `HiddenNTKOperator(...)` | `F.ntk()` |
| custom `Operator` subclass | `LinearOperator` subclass |
| `A.T()` | `A.T` |
| historical `partial_trace(...)` | `ones_contraction(...)` for exact reproduction |
| mathematical tensor partial trace | `partial_trace_exact(...)` or `partial_trace_estimate(...)` |
| root trace-estimator calls | operator `.trace()`, `.fro_norm()`, `.alignment()`, `.effrank()` |
| `torch.randn(op.shape_in)` | `torch.randn(op.shape_in.as_tuple())` for tensor shapes |

Nested parameter dictionaries, tuples, and lists remain PyTrees throughout
Jacobian calls. Flatten only at an explicit numerical boundary:

```python
DthetaF = F.param_jac()      # structured parameter input
flat_DthetaF = DthetaF.flatten()
direction = torch.randn(DthetaF.shape_in.numel())
response = flat_DthetaF(direction)
```

`flatten()` is an `OperatorView` over the same operator; it does not create a
second Jacobian implementation or copy parameters.

`DthetaF` differentiates the residual `h - f(h, theta, x)`, so it is the
negative local transition Jacobian. The sign matters for explicit Jacobian
actions and parameter updates; it cancels in Gram matrices and the GeNTK.

The removed direct propagation prototype computed a finite nonlinear forced
response despite presenting itself as linear. It has no automatic implicit
replacement: use `greens()` for the linearized response and keep any nonlinear
forced-response experiment explicitly named and research-local.

Do not silently replace stock `torch.nn.RNN` or `torch.nn.GRU` checkpoints with
`BasicRNN`; their transition equations differ. The paper runners share the
single stock-cell bridge in `research._shared`, which defines one
`GlobalConstraint` around `functional_call`. Notebooks must not copy it.
