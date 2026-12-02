"""Compatibility imports for projects written against the old ``kpflow`` name.

All implementations live in :mod:`gentk`. This module contains aliases only.
"""

import importlib
import sys

import gentk as _gentk
from gentk import *  # noqa: F401,F403

__version__ = _gentk.__version__
__all__ = list(_gentk.__all__)

_SUBMODULES = (
    "architecture",
    "implicit",
    "layerwise_green",
    "op_common",
    "pytree_shape",
    "trace_estimation",
    "utils",
    "utils.inverse_solve",
)

for _name in _SUBMODULES:
    _module = importlib.import_module(f"gentk.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    if "." not in _name:
        globals()[_name] = _module

del _module, _name
