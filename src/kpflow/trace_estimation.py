"""Compatibility imports for the historical trace-estimation module.

New code should prefer methods on :class:`kpflow.op_common.LinearOperator`
(``trace``, ``alignment``, ``fro_norm``, and ``effrank``) or import low-level
estimators from :mod:`kpflow.utils.trace_estimation`.
"""

from .utils.trace_estimation import *  # noqa: F401,F403
