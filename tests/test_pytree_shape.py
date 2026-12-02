import pytest
import torch
from torch.utils import _pytree as pytree

from gentk import LinearOperator
from gentk.pytree_shape import ShapeSpec


def _assert_tree_close(actual, expected):
    actual_leaves, actual_spec = pytree.tree_flatten(actual)
    expected_leaves, expected_spec = pytree.tree_flatten(expected)
    assert actual_spec == expected_spec
    assert len(actual_leaves) == len(expected_leaves)
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves):
        torch.testing.assert_close(actual_leaf, expected_leaf)


def _nested_tree():
    return {
        "encoder": [
            torch.arange(6.0).reshape(2, 3),
            (torch.arange(4.0).reshape(2, 2),),
        ],
        "head": (
            torch.arange(3.0),
            {"offset": torch.tensor(7.0)},
        ),
    }


def test_nested_pytree_flatten_unflatten_roundtrip():
    tree = _nested_tree()
    shape = ShapeSpec.from_tree(tree)

    flat = shape.flatten_value(tree)
    rebuilt = shape.unflatten_value(flat)

    assert flat.shape == (shape.numel(),)
    assert shape.numel() == 14
    _assert_tree_close(rebuilt, tree)


def test_nested_pytree_roundtrip_preserves_leading_batch_dimensions():
    tree = _nested_tree()
    shape = ShapeSpec.from_tree(tree)
    batched_tree = pytree.tree_map(
        lambda leaf: torch.randn(2, 5, *leaf.shape), tree
    )

    flat = shape.flatten_value(batched_tree)
    rebuilt = shape.unflatten_value(flat)

    assert flat.shape == (2, 5, shape.numel())
    _assert_tree_close(rebuilt, batched_tree)


class _TreeScale(LinearOperator):
    def __init__(self, example, scale):
        self.scale = scale
        shape = ShapeSpec.from_tree(example)
        self.dtype = pytree.tree_flatten(example)[0][0].dtype
        super().__init__(shape, shape, self_adjoint=True)

    def _matvec(self, tree):
        return pytree.tree_map(lambda leaf: self.scale * leaf, tree)


def test_operator_view_flattens_pytree_call_adjoint_and_batches():
    tree = _nested_tree()
    operator = _TreeScale(tree, scale=2.5)
    flat_operator = operator.flatten()
    probe = operator.shape_in.flatten_value(tree)

    _assert_tree_close(
        operator(tree),
        pytree.tree_map(lambda leaf: 2.5 * leaf, tree),
    )
    _assert_tree_close(
        operator.adjoint_call(tree),
        pytree.tree_map(lambda leaf: 2.5 * leaf, tree),
    )
    torch.testing.assert_close(flat_operator(probe), 2.5 * probe)
    torch.testing.assert_close(
        flat_operator.adjoint_call(probe), 2.5 * probe
    )

    batched_probe = torch.randn(2, 3, operator.shape_in.numel())
    torch.testing.assert_close(
        flat_operator.batched_call(batched_probe), 2.5 * batched_probe
    )
    torch.testing.assert_close(
        flat_operator.batched_adjoint_call(batched_probe),
        2.5 * batched_probe,
    )
    torch.testing.assert_close(
        flat_operator.full_matrix(),
        2.5 * torch.eye(operator.shape_in.numel()),
    )


def test_pytree_shape_rejects_structure_and_batch_mismatches():
    tree = _nested_tree()
    shape = ShapeSpec.from_tree(tree)

    with pytest.raises(ValueError, match="Tree mismatch"):
        shape.flatten_value({"different": torch.zeros(shape.numel())})

    inconsistent = pytree.tree_map(
        lambda leaf: torch.randn(2, *leaf.shape), tree
    )
    inconsistent["head"][1]["offset"] = torch.randn(3)
    with pytest.raises(ValueError, match="leading batch shape"):
        shape.flatten_value(inconsistent)


def test_pytree_flatten_preserves_dtype_and_device():
    tree = pytree.tree_map(lambda leaf: leaf.to(torch.float64), _nested_tree())
    shape = ShapeSpec.from_tree(tree)
    flat = shape.flatten_value(tree)
    rebuilt = shape.unflatten_value(flat)

    assert flat.dtype == torch.float64
    assert flat.device.type == "cpu"
    for leaf in pytree.tree_flatten(rebuilt)[0]:
        assert leaf.dtype == torch.float64
        assert leaf.device == flat.device
