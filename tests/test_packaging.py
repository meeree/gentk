import importlib


def test_public_namespaces_and_submodules_import():
    gentk = importlib.import_module("gentk")
    kpflow = importlib.import_module("kpflow")

    assert gentk.GlobalConstraint is kpflow.GlobalConstraint
    assert gentk.__version__ == "0.2.0"

    canonical = importlib.import_module("gentk.op_common")
    compatibility = importlib.import_module("kpflow.op_common")
    assert canonical.__name__ == "gentk.op_common"
    assert canonical is compatibility
    assert canonical.LinearOperator is kpflow.LinearOperator

    for name in (
        "gentk.architecture",
        "gentk.implicit",
        "gentk.layerwise_green",
        "gentk.op_common",
        "gentk.pytree_shape",
        "gentk.trace_estimation",
        "gentk.utils.inverse_solve",
    ):
        importlib.import_module(name)
