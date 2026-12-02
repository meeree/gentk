from math import prod

import torch
from torch.utils import _pytree as pytree


def _safe_reshape(x, shape):
    return x.reshape(shape)


class ShapeSpec:
    def __init__(self, spec):
        # Idempotent: ShapeSpec(ShapeSpec(...)) should preserve metadata.
        if isinstance(spec, ShapeSpec):
            self.spec = spec.spec
            self.is_tensor = spec.is_tensor
            self.tree_spec = spec.tree_spec
            self.leaf_shapes = spec.leaf_shapes
            return

        # int means single tensor shape (int,)
        if isinstance(spec, int):
            spec = (spec,)

        # tuple of ints means one tensor shape
        if self._is_tensor_shape(spec):
            self.spec = tuple(spec)
            self.is_tensor = True
            self.tree_spec = None
            self.leaf_shapes = [self.spec]
            return

        # otherwise: pytree of tensor shapes
        leaves, tree_spec = pytree.tree_flatten(
            spec,
            is_leaf=self._is_tensor_shape,
        )

        self.spec = spec
        self.is_tensor = False
        self.tree_spec = tree_spec
        self.leaf_shapes = [
            tuple((leaf,) if isinstance(leaf, int) else leaf)
            for leaf in leaves
        ]

    def numel(self):
        n = 0
        for shape in self.leaf_shapes:
            leaf_n = 1
            for d in shape:
                leaf_n *= d
            n += leaf_n
        return n

    def flatten_value(self, x):
        """Flatten a shaped tensor or PyTree into its final dimension.

        Any dimensions leading the shapes described by this spec are treated
        as batch dimensions and must agree across all PyTree leaves.
        """
        if self.is_tensor:
            leaves = [x]
        else:
            leaves, tree_spec = pytree.tree_flatten(x)
            if tree_spec != self.tree_spec:
                raise ValueError(
                    f"Tree mismatch: {tree_spec} != {self.tree_spec}"
                )

        flat_leaves = []
        batch_shape = None
        for leaf, shape in zip(leaves, self.leaf_shapes):
            if not torch.is_tensor(leaf):
                raise TypeError("ShapeSpec values must contain only tensors")
            core_ndim = len(shape)
            if leaf.ndim < core_ndim:
                raise ValueError(
                    f"Tensor with shape {tuple(leaf.shape)} cannot match {shape}"
                )
            leaf_core = tuple(leaf.shape[-core_ndim:]) if core_ndim else ()
            if leaf_core != shape:
                raise ValueError(
                    f"Tensor has trailing shape {leaf_core}, expected {shape}"
                )
            leaf_batch = (
                tuple(leaf.shape[:-core_ndim])
                if core_ndim
                else tuple(leaf.shape)
            )
            if batch_shape is None:
                batch_shape = leaf_batch
            elif leaf_batch != batch_shape:
                raise ValueError(
                    "All PyTree leaves must have the same leading batch shape"
                )
            flat_leaves.append(leaf.reshape((*leaf_batch, -1)))

        if not flat_leaves:
            raise ValueError("Cannot flatten an empty ShapeSpec")
        return torch.cat(flat_leaves, dim=-1)

    def unflatten_value(self, x):
        """Inverse of :meth:`flatten_value`, preserving leading dimensions."""
        if not torch.is_tensor(x):
            raise TypeError("A flattened ShapeSpec value must be a tensor")
        if x.ndim == 0 or x.shape[-1] != self.numel():
            observed = tuple(x.shape) if x.ndim else ()
            raise ValueError(
                f"Flattened value has shape {observed}; expected final "
                f"dimension {self.numel()}"
            )

        batch_shape = tuple(x.shape[:-1])
        sizes = [prod(shape) for shape in self.leaf_shapes]
        flat_leaves = torch.split(x, sizes, dim=-1)
        leaves = [
            leaf.reshape((*batch_shape, *shape))
            for leaf, shape in zip(flat_leaves, self.leaf_shapes)
        ]
        if self.is_tensor:
            return leaves[0]
        return pytree.tree_unflatten(leaves, self.tree_spec)

    @staticmethod
    def _is_tensor_shape(x):
        return isinstance(x, tuple) and all(isinstance(v, int) for v in x)

    def as_tuple(self):
        assert self.is_tensor, (
            "ShapeSpec.as_tuple() only works for single tensor shapes, "
            "not pytree shapes."
        )
        return self.spec

    @classmethod
    def from_tree(cls, x):
        """
        Infer ShapeSpec from an actual tensor pytree.

        Stores the tree structure of the tensor pytree, not the tree
        structure of the shape tuples.
        """
        if torch.is_tensor(x):
            return cls(tuple(x.shape))

        leaves, tree_spec = pytree.tree_flatten(x)

        obj = cls.__new__(cls)
        obj.spec = pytree.tree_map(lambda t: tuple(t.shape), x)
        obj.is_tensor = False
        obj.tree_spec = tree_spec
        obj.leaf_shapes = [tuple(leaf.shape) for leaf in leaves]
        return obj

    def reshape(self, x):
        if self.is_tensor:
            return _safe_reshape(x, self.spec)

        leaves, tree_spec = pytree.tree_flatten(x)
        assert tree_spec == self.tree_spec, (
            f"Tree mismatch: {tree_spec} != {self.tree_spec}"
        )

        leaves = [
            _safe_reshape(leaf, shape)
            for leaf, shape in zip(leaves, self.leaf_shapes)
        ]
        return pytree.tree_unflatten(leaves, self.tree_spec)

    def batched_reshape(self, x):
        if self.is_tensor:
            batch_shape = x.shape[: x.ndim - len(self.spec)]
            return _safe_reshape(x, (*batch_shape, *self.spec))

        leaves, tree_spec = pytree.tree_flatten(x)
        assert tree_spec == self.tree_spec, (
            f"Tree mismatch: {tree_spec} != {self.tree_spec}"
        )

        reshaped = []
        for leaf, shape in zip(leaves, self.leaf_shapes):
            batch_shape = leaf.shape[: leaf.ndim - len(shape)]
            reshaped.append(_safe_reshape(leaf, (*batch_shape, *shape)))

        return pytree.tree_unflatten(reshaped, self.tree_spec)

    def flat_batch(self, x):
        if self.is_tensor:
            batch_shape = x.shape[: x.ndim - len(self.spec)]
            return _safe_reshape(x, (-1, *self.spec)), batch_shape

        leaves, tree_spec = pytree.tree_flatten(x)
        assert tree_spec == self.tree_spec, (
            f"Tree mismatch: {tree_spec} != {self.tree_spec}"
        )

        batch_shape = leaves[0].shape[: leaves[0].ndim - len(self.leaf_shapes[0])]
        flat_leaves = [
            _safe_reshape(leaf, (-1, *shape))
            for leaf, shape in zip(leaves, self.leaf_shapes)
        ]
        return pytree.tree_unflatten(flat_leaves, self.tree_spec), batch_shape

    def unflat_batch(self, x, batch_shape):
        if self.is_tensor:
            return _safe_reshape(x, (*batch_shape, *self.spec))

        leaves, tree_spec = pytree.tree_flatten(x)
        assert tree_spec == self.tree_spec, (
            f"Tree mismatch: {tree_spec} != {self.tree_spec}"
        )

        leaves = [
            _safe_reshape(leaf, (*batch_shape, *shape))
            for leaf, shape in zip(leaves, self.leaf_shapes)
        ]
        return pytree.tree_unflatten(leaves, self.tree_spec)

    def __iter__(self):
        return iter(self.spec)

    def __len__(self):
        return len(self.spec)

    def __getitem__(self, idx):
        return self.spec[idx]

    def __eq__(self, other):
        other = ShapeSpec(other)
        return self.spec == other.spec

    def __repr__(self):
        return repr(self.spec)
