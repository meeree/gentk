"""Matrix-free operators for the Global empirical Neural Tangent Kernel.

The historical import namespace remains ``kpflow`` during the implicit-form
migration. Maintained public objects are re-exported here; internal research
code should import concrete submodules when it needs experimental APIs.
"""

from .implicit import GlobalConstraint, WeightBasedOutputModel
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
)

__all__ = [
    "GeneralOperator",
    "GlobalConstraint",
    "IdentityOperator",
    "JacobianOperator",
    "LayerwiseConstraintJacobian",
    "LayerwiseGreenOperator",
    "LinearOperator",
    "LinearizedLayer",
    "MatrixWrapper",
    "WeightBasedOutputModel",
]
