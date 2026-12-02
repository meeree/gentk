"""Research prototype for block-structured weight/output constraints."""

from gentk.implicit import GlobalConstraint
from gentk.op_common import GeneralOperator, JacobianOperator, LinearOperator
from gentk.pytree_shape import ShapeSpec


class WeightSiteOperator(LinearOperator):
    def __init__(self, site, weight_shape):
        self.site = site
        super().__init__(
            weight_shape,
            (*site.shape[:-1], weight_shape[0]),
            dev=site.device,
        )

    def _matvec(self, weight):
        return self.site @ weight.T

    def _rmatvec(self, cotangent):
        return cotangent.flatten(0, -2).T @ self.site.flatten(0, -2)


def _jacobian(call, primal, names):
    output = call(primal)
    operator = GeneralOperator(
        lambda tree: call(tree[0]),
        ShapeSpec.from_tree((primal,)),
        ShapeSpec.from_tree(output),
    )
    return JacobianOperator(operator, (primal,), argnums=0, names=names)


def _resolve(overrides, name, primals, default):
    operator = overrides.get(name)
    if operator is None:
        return default()
    is_operator = any(
        hasattr(operator, attr)
        for attr in ("adjoint_call", "rmatvec", "solve", "rsolve")
    )
    return operator(primals) if callable(operator) and not is_operator else operator


def _adjoint(operator, value):
    if hasattr(operator, "adjoint_call"):
        return operator.adjoint_call(value)
    return operator.rmatvec(value)


def _solve_adjoint(operator, value, solver, solver_kwargs):
    if hasattr(operator, "rsolve"):
        return operator.rsolve(value)
    kwargs = dict(solver_kwargs)
    kwargs.setdefault("max_iter", value.shape[1] + 1 if value.ndim >= 2 else 1000)
    return operator.T.solve(value, solver=solver, **kwargs)


class WeightBasedOutputGradient:
    def __init__(self, operators, solver="neumann", **solver_kwargs):
        self.operators = operators
        self.solver = solver
        self.solver_kwargs = solver_kwargs

    def __call__(self, error):
        operators = self.operators
        adjoint = _solve_adjoint(
            operators["S"],
            _adjoint(operators["O"], error),
            self.solver,
            self.solver_kwargs,
        )
        weight = _adjoint(
            operators["weight"], _adjoint(operators["B"], adjoint)
        )
        output_weight = -_adjoint(operators["output_weight"], error)
        return weight, output_weight


class WeightBasedOutputModel:
    def __init__(
        self,
        constraint,
        output,
        example,
        weight_site=None,
        output_site=None,
        jacobians=None,
    ):
        self.constraint_call = constraint
        self.output = output
        self.example = example
        self.weight_site = (lambda state, inputs: state) if weight_site is None else weight_site
        self.output_site = (lambda state: state) if output_site is None else output_site
        self.jacobians = {} if jacobians is None else dict(jacobians)

    def __call__(self, tree):
        (state, preactivation, prediction), (weight, output_weight), inputs = tree
        return (
            self.constraint_call(state, preactivation, inputs),
            preactivation - self.weight_site(state, inputs) @ weight.T,
            prediction - self.output(self.output_site(state) @ output_weight.T),
        )

    def constraint(self):
        return GlobalConstraint(self, self.example, state_idx=0, param_idx=1)

    def operators(self, primals):
        (state, preactivation, _), (weight, output_weight), inputs = primals
        site = self.weight_site(state, inputs)
        output_site = self.output_site(state)
        override = lambda name, default: _resolve(
            self.jacobians, name, primals, default
        )

        state_jacobian = override(
            "A",
            lambda: _jacobian(
                lambda value: self.constraint_call(value, preactivation, inputs),
                state,
                ("h", "G"),
            ),
        )
        preactivation_jacobian = override(
            "B",
            lambda: _jacobian(
                lambda value: self.constraint_call(state, value, inputs),
                preactivation,
                ("a", "G"),
            ),
        )
        site_jacobian = override(
            "T",
            lambda: _jacobian(
                lambda value: self.weight_site(value, inputs) @ weight.T,
                state,
                ("h", "a"),
            ),
        )
        output_jacobian = override(
            "O",
            lambda: _jacobian(
                lambda value: self.output(self.output_site(value) @ output_weight.T),
                state,
                ("h", "y"),
            ),
        )
        operators = {
            "A": state_jacobian,
            "B": preactivation_jacobian,
            "T": site_jacobian,
            "O": output_jacobian,
            "S": override(
                "S", lambda: state_jacobian + preactivation_jacobian @ site_jacobian
            ),
            "weight": override(
                "weight", lambda: WeightSiteOperator(site, weight.shape)
            ),
            "output_weight": override(
                "output_weight",
                lambda: _jacobian(
                    lambda value: self.output(output_site @ value.T),
                    output_weight,
                    ("W_o", "y"),
                ),
            ),
        }
        return operators

    def output_gradient(self, primals, solver="neumann", **solver_kwargs):
        return WeightBasedOutputGradient(
            self.operators(primals), solver=solver, **solver_kwargs
        )
