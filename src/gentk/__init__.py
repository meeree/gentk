"""Matrix-free operators for global empirical neural tangent kernels."""

from .architecture import BasicRNN, BasicRNNCell, Model, RecurrentCell
from .implicit import GlobalConstraint
from .layerwise_green import (
    LayerwiseConstraintJacobian,
    LayerwiseGreenOperator,
    LinearizedLayer,
)
from .op_common import (
    GeneralOperator,
    IdentityOperator,
    JacobianOperator,
    LinearOperator,
    MatrixWrapper,
    validate_operator_adjoint,
)
from .pytree_shape import ShapeSpec

__version__ = "0.2.0"

__all__ = [
    "BasicRNN",
    "BasicRNNCell",
    "GeneralOperator",
    "GlobalConstraint",
    "IdentityOperator",
    "JacobianOperator",
    "LayerwiseConstraintJacobian",
    "LayerwiseGreenOperator",
    "LinearOperator",
    "LinearizedLayer",
    "MatrixWrapper",
    "Model",
    "RecurrentCell",
    "ShapeSpec",
    "validate_operator_adjoint",
]
