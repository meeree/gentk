# Defining what an operator is in general. 
from abc import ABC, abstractmethod
from itertools import product
from math import prod

import numpy as np
import torch
from torch.utils import _pytree as pytree

from .pytree_shape import ShapeSpec


def _safe_shape(x):
    if isinstance(x, torch.Tensor):
        return x.shape
    if isinstance(x, (tuple, list, dict)):
        from torch.utils import _pytree
        return _pytree.tree_map(lambda v: v.shape if isinstance(v, torch.Tensor) else None, x)
    return None


def _value_dtype(value):
    """Return the promoted floating/complex dtype in a tensor pytree."""
    if value is None:
        return None
    leaves, _ = pytree.tree_flatten(value)
    dtypes = [
        leaf.dtype
        for leaf in leaves
        if torch.is_tensor(leaf)
        and (leaf.is_floating_point() or leaf.is_complex())
    ]
    if not dtypes:
        return None
    dtype = dtypes[0]
    for other in dtypes[1:]:
        dtype = torch.promote_types(dtype, other)
    return dtype


def _matching_operator_dtype(*operators):
    dtypes = tuple(op.dtype for op in operators)
    if any(dtype != dtypes[0] for dtype in dtypes[1:]):
        raise ValueError(
            "Operator arithmetic requires matching dtypes, got {}".format(
                dtypes
            )
        )
    return dtypes[0]


def _random_value(shape, generator, device, dtype):
    leaves = [
        torch.randn(spec, generator=generator, device=device, dtype=dtype)
        for spec in shape.leaf_shapes
    ]
    if shape.is_tensor:
        return leaves[0]
    return pytree.tree_unflatten(leaves, shape.tree_spec)


def _tree_inner(left, right):
    left_leaves, left_spec = pytree.tree_flatten(left)
    right_leaves, right_spec = pytree.tree_flatten(right)
    if left_spec != right_spec:
        raise ValueError("Inner-product trees must have the same structure")
    terms = [
        torch.vdot(a.reshape(-1), b.reshape(-1))
        for a, b in zip(left_leaves, right_leaves)
    ]
    return sum(terms[1:], start=terms[0])


@torch.no_grad()
def validate_operator_adjoint(op, seed=0):
    """Return the relative inner-product error for a linear operator."""
    device = torch.device(op.dev)
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = op.dtype
    x = _random_value(op.shape_in, generator, device, dtype)
    y = _random_value(op.shape_out, generator, device, dtype)
    lhs = _tree_inner(op(x), y)
    rhs = _tree_inner(x, op.adjoint_call(y))
    scale = lhs.abs() + rhs.abs() + 1.0
    return float(((lhs - rhs).abs() / scale).cpu())

class BaseOperator(ABC):
    _vmap = True

    def __init__(self, shape_in, shape_out, dev = 'cpu', batch_first = True,
                 force_shape = True, batch_call = None, dtype = None):
        self.shape_in = ShapeSpec(shape_in)
        self.shape_out = ShapeSpec(shape_out)
        self.dev = dev
        self.batch_first = batch_first
        self.shapes = (self.shape_in, self.shape_out)
        self.force_shape = force_shape
        self._batch_call = batch_call
        if dtype is None:
            dtype = getattr(self, "dtype", torch.get_default_dtype())
        if not isinstance(dtype, torch.dtype):
            raise TypeError("operator dtype must be a torch.dtype")
        self.dtype = dtype

    # DEFINED BY BASES CLASS #####

    @abstractmethod
    def _apply(self, q):
        raise Exception('_apply is not defined')

    ##############################

    def _debug(self, *args):
        pass

    def _call_with_shapes(self, fn, q, shape_in, shape_out):
        if not self.force_shape:
            return fn(q)
        q = shape_in.reshape(q)
        return shape_out.reshape(fn(q))

    def _batched_call_with_shapes(self, fn, q_batch, shape_in, shape_out, batch_call=None, randomness="different"):
        if not self.force_shape:
            if batch_call is not None:
                return batch_call(q_batch)
            if self._vmap:
                return torch.vmap(fn, in_dims=0, out_dims=0, randomness=randomness)(q_batch)
            return torch.stack([fn(qi) for qi in q_batch], 0)

        q_nice, batch_dims = shape_in.flat_batch(q_batch)

        if batch_call is not None:
            res = batch_call(q_nice)
        elif self._vmap:
            res = torch.vmap(fn, in_dims=0, out_dims=0, randomness=randomness)(q_nice)
        else:
            res = torch.stack([fn(qi) for qi in q_nice], 0)

        return shape_out.unflat_batch(res, batch_dims)

    # shape_in -> shape_out
#    @torch.no_grad
    def __call__(self, q):
        # For convenience, I don't enforce exact shaping (e.g. (500, 10) is same as (50, 10, 10)). 
        # This makes things like tensor products and contractions way less of a pain in the ass.
        self._debug('call, input shape = ', _safe_shape(q), 'operator shape = ', self.shape_in, '->', self.shape_out) # nop unless debug set (so no slowdown at all)
        return self._call_with_shapes(self._apply, q, self.shape_in, self.shape_out)

    # [..., *shape_in] -> [..., *shape_out] if batch_first
    # [*shape_in, ...] -> [*shape_out, ...] otherwise for tensor shapes only
    def batched_call(self, q_batch, randomness = 'different'):
        self._debug('batched_call, input shape = ', _safe_shape(q_batch), 'operator shape = ', self.shape_in, '->', self.shape_out, '; vmap = ', self._vmap) # nop unless debug set (so no slowdown at all)
        return self._batched_call_with_shapes(self._apply, q_batch, self.shape_in, self.shape_out, self._batch_call, randomness)

class GeneralOperator(BaseOperator):
    def __init__(self, call, shape_in, shape_out, dev = 'cpu', batch_call = None,
                 batch_first = True, force_shape = True, dtype = None):
        self.my_call = call
        super().__init__(shape_in, shape_out, dev = dev, batch_first = batch_first,
                         force_shape = force_shape, batch_call = batch_call,
                         dtype = dtype)

    def _apply(self, q):
        return self.my_call(q)

class LinearOperator(BaseOperator):
    def __init__(self, shape_in, shape_out, dev = 'cpu', self_adjoint = False,
                 batch_first = True, force_shape = True, batch_call = None,
                 batch_adjoint_call = None, dtype = None):
        super().__init__(shape_in, shape_out, dev = dev, batch_first = batch_first,
                         force_shape = force_shape, batch_call = batch_call,
                         dtype = dtype)
        self.self_adjoint = self_adjoint
        self._batch_adjoint_call = batch_adjoint_call

    # DEFINED BY BASES CLASS #####

    def _apply(self, q):
        return self._matvec(q)

    @abstractmethod
    def _matvec(self, q):
        raise Exception('_matvec is not defined')

    def _rmatvec(self, q): # If not self adjoint, need to set this by hand.
        if self.self_adjoint:
            return self._matvec(q)
        raise Exception('_rmatvec is not defined')

    ##############################

    # shape_out -> shape_in
    def adjoint_call(self, q):
        self._debug('rmatvec, input shape = ', _safe_shape(q), 'operator.T shape = ', self.shape_out, '->', self.shape_in) # nop unless debug set (so no slowdown at all)
        return self._call_with_shapes(self._rmatvec, q, self.shape_out, self.shape_in)

    # [..., *shape_out] -> [..., *shape_in] if batch_first
    # [*shape_out, ...] -> [*shape_in, ...] otherwise for tensor shapes only
    def batched_adjoint_call(self, q_batch, randomness = 'different'):
        self._debug('batched_adjoint_call, input shape = ', _safe_shape(q_batch), 'operator.T shape = ', self.shape_out, '->', self.shape_in, '; vmap = ', self._vmap) # nop unless debug set (so no slowdown at all)
        return self._batched_call_with_shapes(self._rmatvec, q_batch, self.shape_out, self.shape_in, self._batch_adjoint_call, randomness)

    @property
    def T(self):
        return TransposedOperator(self)

    # Get a version of the operator where shape_in, shape_out are flattened.
    def flatten(self):
        shape_in_flat, shape_out_flat = self.shape_in.numel(), self.shape_out.numel()
        return self.reshape(shape_in_flat, shape_out_flat)

    def to_numpy(self):
        return NumpyWrapper(self)

    def rayleigh_coef(self, q):
        Kq = self(q) # [..., B, T, H]
        return (Kq * q).sum() / (q * q).sum()

    def to_scipy(self, dtype = float):
        # Convert to a scipy LinearOperator. Shape should be the shape of a typical input to __call__.
        # Note the original operator works in pytorch, allowing for cuda, while the new one will be in numpy.
        from scipy.sparse.linalg import LinearOperator as LO
        op_np_flat = self.flatten().to_numpy()
        matmat = lambda q_vec : np.moveaxis(op_np_flat.batched_call(np.moveaxis(q_vec, -1, 0)), 0, -1) # scipy expects columns for batching, while my batching uses first dim.
        rmatmat = lambda q_vec : np.moveaxis(op_np_flat.batched_adjoint_call(np.moveaxis(q_vec, -1, 0)), 0, -1) 
        return LO(
            (op_np_flat.shape_out[0], op_np_flat.shape_in[0]),
            matvec = op_np_flat, rmatvec = op_np_flat.adjoint_call, 
            matmat = matmat, rmatmat = rmatmat,
            dtype = dtype
        )

    def eigsh(self, ncomps, compute_vecs = False, tol = 1e-8):
        from scipy.sparse.linalg import eigsh
        op_sp = self.to_scipy()
        if compute_vecs:
            evals, evecs = eigsh(op_sp, k = ncomps, return_eigenvectors = True, tol = tol)
            return evals[::-1], evecs[:, ::-1].T.reshape((-1, *self.shape_in.as_tuple()))
        return eigsh(op_sp, k = ncomps, return_eigenvectors = False, tol = tol)[::-1]

    def trace(self, nsamp = 21):
        from .trace_estimation import trace_hupp_op
        return trace_hupp_op(self, nsamp = nsamp)

    def fro_norm(self, nsamp = 21):
        squared = self.gram().trace(nsamp = nsamp)
        squared = max(0., squared) # Clamp if negative. If we're getting small negative values (e.g. -1e-6) this indicates the norm is zero, it's just random variance. 
        return squared**0.5

    def alignment(self, op, nsamp = 21):
        from .trace_estimation import op_alignment
        return op_alignment(self, op, nsamp = nsamp)

    def solve(self, b, solver="neumann", max_iter=1000, **kwargs):
        from .utils.inverse_solve import neumann
        solver_lookup = {"neumann": neumann}
        fn = solver_lookup[solver]
        return fn(self, b, max_iter=max_iter, **kwargs)[0]

    def inverse(self, solver="neumann", solver_kwargs=None):
        return InverseOperator(
            self, solver=solver, solver_kwargs=solver_kwargs
        )

    def svd(self, ncomps, keep_dims = None, compute_vecs = False, tol = 1e-8,
            grammian = True, partial_trace_nsamp = 16, partial_trace_seed = 0,
            exact_partial_trace = False):
        # 1. Form grammian G = W W^*
        # 2. Form G_avg = partial_average(G, keep_dims) if keep_dims not None
        # 3. Use U Sigma^2 U^T = eigsh(G_avg)
        # 4. Return diag(Sigma) or U, diag(Sigma) depending on compute_vecs
        G = self.gram() if grammian else self # For a matrix like A A^T, why form grammian?
        G_avg = G
        if keep_dims is not None:
            keep_dims = (keep_dims,) if isinstance(keep_dims, int) else keep_dims
            trace_dims = tuple([dim for dim in range(len(self.shape_in)) if not (dim in keep_dims or (dim == len(self.shape_in)-1 and -1 in keep_dims))])
            if exact_partial_trace:
                G_avg = G.partial_avg_exact(trace_dims)
            else:
                G_avg = G.partial_trace_estimate(
                    trace_dims,
                    nsamp=partial_trace_nsamp,
                    seed=partial_trace_seed,
                    reduction='mean',
                )
    
        rescale = (lambda x : x**0.5) if grammian else (lambda x : x) 
        ret = G_avg.eigsh(ncomps, compute_vecs = compute_vecs, tol = tol)
        if compute_vecs:
            ret = (np.where(ret[0] < tol, 0, ret[0]), ret[1])
            return rescale(ret[0]), ret[1]
        ret = np.where(ret < tol, 0, ret)
        return rescale(ret)

    def op_norm(self, grammian = True, keep_dims = None, tol = 1e-8):
        return self.svd(1, grammian = grammian, keep_dims = keep_dims, compute_vecs = False, tol = tol)[0]

    def effdim(self, keep_dims=None, nsamp = 21, ratio = False, grammian = True,
               partial_trace_nsamp = 16, partial_trace_seed = 0,
               exact_partial_trace = False):
        # Use some trickery: 
        # assuming P is (m, n) and we partial average n,
        # effdim_{m}(P) = m * cos_similarity(P @ P.T, Identity)
        from .trace_estimation import op_alignment
        if keep_dims is None:
            keep_dims = (i for i in range(len(self.shape_in)))
        keep_dims = (keep_dims,) if isinstance(keep_dims, int) else keep_dims
        trace_dims = tuple([dim for dim in range(len(self.shape_in)) if not (dim in keep_dims or (dim == len(self.shape_in)-1 and -1 in keep_dims))])

        G = self.gram() if grammian else self # For some PSD matrices X X^T, why form (X X^T)^2?
        if exact_partial_trace:
            G_avg = G.partial_trace_exact(trace_dims)
        else:
            G_avg = G.partial_trace_estimate(
                trace_dims,
                nsamp=partial_trace_nsamp,
                seed=partial_trace_seed,
            )

        m = G_avg.shape_in.numel()
        Id = IdentityOperator(
            G_avg.shape_in, dev=G_avg.dev, dtype=G_avg.dtype
        )
        cos = op_alignment(G_avg, Id, nsamp = nsamp)**2
        return cos if ratio else m * cos

    def effdims(self, keep_dims_list = None, **effdim_kwargs):
        # Return partial effective dimension of operator over all possible dims.
        # OR: Pass a list of keep_dims and return effdim for all those, i.e. run it multiple times for convenience.
        dims = []
        keep_dims_iter = range(len(self.shape_in)) if keep_dims_list is None else keep_dims_list 
        for keep_dim in keep_dims_iter:
            dims.append(self.effdim(keep_dim, **effdim_kwargs))
        return tuple(dims)

    # Alisases.
    effrank = effdim 
    effranks = effdims

    def gram(self):
        return GramOperator(self) # self @ self.T

    def symm_part(self):
        return SymmetricPartOperator(self) # (self + self.T) / 2

    def reshape(self, new_shape_in, new_shape_out=None):
        if new_shape_out is None:
            return OperatorView(self, new_shape_in, new_shape_in) 
        return OperatorView(self, new_shape_in, new_shape_out) 

    def like(self, op): # Reshape to be same shape as a new operator
        return OperatorView(self, op.shape_in, op.shape_out)

    def tprod_like(self, op, op_match_shape): # A convenient way to make tensor products and make shapes match :)
        return self.tprod(op).like(op_match_shape)

    def partial_avg(self, trace_dims):
        """Contract traced axes against all-ones vectors and average.

        This is retained for backward compatibility. It is *not* the
        mathematical tensor partial trace; use ``partial_trace_exact`` when
        diagonal input/output indices must be paired.
        """
        if trace_dims == (): # Do nothing
            return self
        return PartialTrace(self, trace_dims, reduction = 'mean')

    def ones_average(self, trace_dims):
        """Explicitly named alias for the legacy all-ones average."""
        return self.partial_avg(trace_dims)

    def partial_trace(self, trace_dims):
        """Contract traced axes against all-ones vectors and sum.

        Historically this operation was called ``partial_trace`` in KPFlow,
        but its action is 1^T A 1 on each traced axis. The name is retained
        for compatibility. Use ``partial_trace_exact`` for tr_axis(A).
        """
        if trace_dims == (): # Do nothing
            return self
        return PartialTrace(self, trace_dims, reduction = 'sum')

    def ones_contraction(self, trace_dims):
        """Return the all-ones sandwich over selected tensor axes."""
        return self.partial_trace(trace_dims)

    def partial_trace_exact(self, trace_dims, reduction = 'sum'):
        """Return the mathematical tensor partial trace over ``trace_dims``.

        For every traced tensor axis this pairs the corresponding input and
        output index and sums only diagonal blocks. The implementation is
        matrix-free, but costs the product of the traced dimensions operator
        applications, so it is intended for genuinely small axes or exact
        validation. Use ``partial_trace_estimate`` for very large axes.
        """
        if trace_dims == ():
            return self
        return ExactPartialTrace(self, trace_dims, reduction=reduction)

    def partial_avg_exact(self, trace_dims):
        """Exact tensor partial trace divided by traced-axis dimension."""
        return self.partial_trace_exact(trace_dims, reduction='mean')

    def partial_trace_estimate(self, trace_dims, nsamp=16, seed=0,
                               reduction='sum'):
        """Return a fixed-probe Hutchinson tensor-partial-trace estimate.

        Probes are sampled once when the returned operator is created, so its
        matvec and adjoint remain a consistent linear pair. Cost is ``nsamp``
        applications rather than the full traced dimension.
        """
        if trace_dims == ():
            return self
        return StochasticPartialTrace(
            self,
            trace_dims,
            nsamp=nsamp,
            seed=seed,
            reduction=reduction,
        )

    def full_matrix(self):
        # Note this functions should only be used when the operator is small enough to compute!
        flat = self.flatten()
        dtype = flat.dtype
        mat = flat.batched_call(
            torch.eye(flat.shape_in[0], device=self.dev, dtype=dtype)
        )
        return mat.reshape(flat.shape_in[0], flat.shape_out[0]).T

    def compare(self, op2, nsamp = 21, method = 'rel', atol = 1e-8):
        nm = (self - op2).fro_norm(nsamp = nsamp)
        if method == 'abs':
            return nm

        # Roll back to atol if both operators are close to zero.
        nm1, nm2 = self.fro_norm(nsamp = nsamp), op2.fro_norm(nsamp = nsamp)
        return nm / max(atol, nm1, nm2)

    def set_debug(self, val = True):
        if val:
            setattr(LinearOperator, '_debug', lambda self, *args: print("DEBUG :", self.__class__.__name__, *args))
        else:
            setattr(LinearOperator, '_debug', lambda self, *args: None)

    @classmethod
    def toggle_vmap(cls, val = None):
        val = val if val is not None else (not cls._vmap)
        setattr(LinearOperator, '_vmap', val)

    # BASIC OPERATIONS:

    # Compose the two operators in sequence
    def __matmul__(self, other):
        return ComposedOperator(self, other)

    # Tensor/Kronecker product with another operator. This is NOT the same as op1 @ op2 above!
    def tprod(self, op2):
        return TensorProduct(self, op2, dev = self.dev)

    def __add__(self, other):
        if not isinstance(other, LinearOperator):
            return NotImplemented
        return SumOperator(self, other)

    def __sub__(self, other):
        if not isinstance(other, LinearOperator):
            return NotImplemented
        return SumOperator(self, other, sign=-1)

    def __neg__(self):
        return ScaledOperator(self, -1)

    def __truediv__(self, scale):
        if isinstance(scale, LinearOperator):
            return NotImplemented
        return ScaledOperator(self, 1 / torch.as_tensor(scale))

    def __mul__(self, scale):
        if isinstance(scale, LinearOperator):
            return NotImplemented
        return ScaledOperator(self, scale)

    __rmul__ = __mul__

    # Output of op is shape [n1, n2, ..., nk], now it shape [nk, ..., n2, n1]
    def reverse_output(self):
        return ReversedOutputOperator(self)

class JacobianOperator(LinearOperator):
    """Matrix-free derivative with optional higher-order graph tracking.

    The default caches linearized transforms for repeated fast actions.
    ``differentiable=True`` rebuilds JVP/VJP transforms on every action so
    losses involving the Jacobian remain connected to live primals.
    """

    def __init__(
        self,
        f,
        primals,
        argnums=0,
        names=None,
        differentiable=False,
        **kwargs,
    ):
        self.f = f
        self.primals = primals
        self.argnums = argnums
        self.differentiable = bool(differentiable)
        if self.differentiable:
            # Nested higher-order transforms are safer as explicit fresh
            # actions than under a vmap over transform construction.
            self._vmap = False

        active = primals[argnums]

        def partial_f(active_):
            args = list(primals)
            args[argnums] = active_
            return f(tuple(args))

        self.partial_f = partial_f

        shape_in = ShapeSpec.from_tree(active)
        shape_out = ShapeSpec.from_tree(partial_f(active))

        self.active = active
        self.pushforward, self.pullback = None, None # Lazy init.

        if names is None:
            names = (f"arg{argnums}", "f")
        self.names = names

        kwargs.setdefault("dtype", _value_dtype(active))
        super().__init__(shape_in, shape_out, **kwargs)

    def _matvec(self, v):
        if self.differentiable:
            return torch.func.jvp(
                self.partial_f, (self.active,), (v,)
            )[1]
        if self.pushforward is None:
            _, self.pushforward = torch.func.linearize(self.partial_f, self.active)
        return self.pushforward(v)

    def _rmatvec(self, w):
        if self.differentiable:
            _, pullback = torch.func.vjp(self.partial_f, self.active)
            return pullback(w)[0]
        if self.pullback is None:
            _, self.pullback = torch.func.vjp(self.partial_f, self.active)
        return self.pullback(w)[0]

    def batched_call(self, q_batch, randomness="different"):
        if self.differentiable:
            return super().batched_call(q_batch, randomness=randomness)
        # Initializing transforms inside vmap mutates this operator mid-call.
        # Build the cached transform once before entering the mapped region.
        if self.pushforward is None:
            _, self.pushforward = torch.func.linearize(
                self.partial_f, self.active
            )
        return super().batched_call(q_batch, randomness=randomness)

    def batched_adjoint_call(self, q_batch, randomness="different"):
        if self.differentiable:
            return super().batched_adjoint_call(
                q_batch, randomness=randomness
            )
        if self.pullback is None:
            _, self.pullback = torch.func.vjp(self.partial_f, self.active)
        return super().batched_adjoint_call(q_batch, randomness=randomness)

    def __str__(self):
        return f"D_{self.names[0]}{self.names[1]}[x]"

class InverseOperator(LinearOperator):
    def __init__(self, op, solver="neumann", solver_kwargs=None):
        super().__init__(
            op.shape_out,
            op.shape_in,
            dev=op.dev,
            batch_first=op.batch_first,
            force_shape=op.force_shape,
            dtype=op.dtype,
        )
        self.op = op
        self.rop = op.T
        self.solver = solver
        self.solver_kwargs = dict(solver_kwargs or {})
        self._vmap = False

    def _matvec(self, b):
        # Solve A x = b for x.
        return self.op.solve(b, solver = self.solver, **self.solver_kwargs)

    def _rmatvec(self, b):
        # Solve A.T x = b for x.
        return self.rop.solve(b, solver = self.solver, **self.solver_kwargs)

    def __str__(self):
        return f"inv({self.op})"

class IdentityOperator(LinearOperator):
    def __init__(self, shape, dev = 'cpu', dtype = None):
        super().__init__(shape, shape, dev, self_adjoint = True, dtype=dtype)
    def _matvec(self, q):
        return q
    def _rmatvec(self, q):
        return q

    def __str__(self):
        return f"I_{self.shape_in}"

class TensorProduct(LinearOperator):
    def __init__(self, op1, op2, dev = 'cpu'):
        shape_in = (*op1.shape_in, *op2.shape_in)
        shape_out = (*op1.shape_out, *op2.shape_out)
        super().__init__(
            shape_in,
            shape_out,
            dev,
            self_adjoint=(op1.self_adjoint and op2.self_adjoint),
            dtype=_matching_operator_dtype(op1, op2),
        )
        self.op1, self.op2 = op1, op2
        self.op1_flat, self.op2_flat = self.op1.flatten(), self.op2.flatten()

    def _matvec(self, q):
        # simplest approach is to flatten and use vec(kron(A,B) vec(C)) = vec(B C A^T)
        # Key: op1_flat, op2_flat are shape (min, mout), (nin, nout)
        mat_q = q.reshape((self.op1_flat.shape_in[0], self.op2_flat.shape_in[0])) # shape (min, nin)
        q1 = self.op2_flat.batched_call(mat_q) # (min, nout)
        q2 = self.op1_flat.batched_call(q1.T).T # (mout, nout)
        return q2.reshape(self.shape_out.as_tuple()) # Unflatten

    def _rmatvec(self, q):
        # q should be shape (op1.shape_out, op2.shape_out)
        # Key: op1_flat, op2_flat are shape (min, mout), (nin, nout)
        mat_q = q.reshape((self.op1_flat.shape_out[0], self.op2_flat.shape_out[0])) # shape (mout, nout)
        q1 = self.op2_flat.batched_adjoint_call(mat_q) # (mout, nin)
        q2 = self.op1_flat.batched_adjoint_call(q1.T).T # (min, nin)
        return q2.reshape(self.shape_in.as_tuple()) # Unflatten

    def __str__(self):
        return f"({self.op1} \u2297 {self.op2})"

class SumOperator(LinearOperator):
    def __init__(self, op1, op2, sign=1):
        if op1.shapes != op2.shapes:
            raise ValueError(f"Operator shapes differ: {op1.shapes} != {op2.shapes}")
        if sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1")
        super().__init__(
            op1.shape_in,
            op1.shape_out,
            op1.dev,
            self_adjoint=op1.self_adjoint and op2.self_adjoint,
            dtype=_matching_operator_dtype(op1, op2),
        )
        self.op1, self.op2, self.sign = op1, op2, sign

    def _matvec(self, q):
        return self.op1(q) + self.sign * self.op2(q)

    def _rmatvec(self, q):
        return self.op1.adjoint_call(q) + self.sign * self.op2.adjoint_call(q)

    def __str__(self):
        symbol = "+" if self.sign == 1 else "-"
        return f"({self.op1} {symbol} {self.op2})"

class MatrixWrapper(LinearOperator): # Just a normal matrix
    def __init__(self, W, left_mul = True, dev = 'cpu'):
        self.W = torch.as_tensor(W).to(dev)
        shape_in, shape_out = self.W.T.shape if left_mul else self.W.shape
        super().__init__(
            shape_in, shape_out, dev, self_adjoint=False, dtype=self.W.dtype
        )
        self.mul_fn = (lambda W, x : W @ x) if left_mul else (lambda W, x : x @ W)
        self.batched_mul_fn = (lambda W, x: (W @ x.swapaxes(0,1)).swapaxes(0,1)) if left_mul else (lambda W, x: x @ W) # note batching always is in dim 0, so need to swap for batching then swap back
        
    def _matvec(self, q):
        return self.mul_fn(self.W, q.reshape(self.shape_in.as_tuple())).reshape(self.shape_out.as_tuple())

    def _rmatvec(self, q):
        return self.mul_fn(self.W.T, q.reshape(self.shape_out.as_tuple())).reshape(self.shape_in.as_tuple())

    def batched_call(self, q_batch):
        q_nice, batch_dims = self.shape_in.flat_batch(q_batch)
        result = self.batched_mul_fn(self.W, q_nice)
        return self.shape_out.unflat_batch(result, batch_dims)

    def batched_adjoint_call(self, q_batch):
        q_nice, batch_dims = self.shape_out.flat_batch(q_batch)
        result = self.batched_mul_fn(self.W.T, q_nice)
        return self.shape_in.unflat_batch(result, batch_dims)

    def __str__(self):
        return f"mat({tuple(self.W.shape)})" 

class OperatorView(LinearOperator):
    def __init__(self, op, new_shape_in, new_shape_out):
        new_shape_in = ShapeSpec(new_shape_in)
        new_shape_out = ShapeSpec(new_shape_out)
        if new_shape_in.numel() != op.shape_in.numel():
            raise ValueError(
                f"Input view has {new_shape_in.numel()} elements, expected "
                f"{op.shape_in.numel()}"
            )
        if new_shape_out.numel() != op.shape_out.numel():
            raise ValueError(
                f"Output view has {new_shape_out.numel()} elements, expected "
                f"{op.shape_out.numel()}"
            )
        super().__init__(
            new_shape_in,
            new_shape_out,
            op.dev,
            op.self_adjoint,
            force_shape=op.force_shape,
            batch_call=self._batched_matvec,
            batch_adjoint_call=self._batched_rmatvec,
            dtype=op.dtype,
        )
        self.op = op

    @staticmethod
    def _convert(q, source, target):
        return target.unflatten_value(source.flatten_value(q))

    def _matvec(self, q):
        # [new_shape_in] -> [op.shape_in] -> op -> [op.shape_out] -> [new_shape_out]
        q = self._convert(q, self.shape_in, self.op.shape_in)
        return self._convert(self.op(q), self.op.shape_out, self.shape_out)

    def _rmatvec(self, q):
        # [new_shape_out] -> [op.shape_out] -> op^* -> [op.shape_in] -> [new_shape_in]
        q = self._convert(q, self.shape_out, self.op.shape_out)
        return self._convert(
            self.op.adjoint_call(q), self.op.shape_in, self.shape_in
        )

    def _batched_matvec(self, q):
        q = self._convert(q, self.shape_in, self.op.shape_in)
        return self._convert(
            self.op.batched_call(q), self.op.shape_out, self.shape_out
        )

    def _batched_rmatvec(self, q):
        q = self._convert(q, self.shape_out, self.op.shape_out)
        return self._convert(
            self.op.batched_adjoint_call(q), self.op.shape_in, self.shape_in
        )

    def __str__(self):
        return f"{self.op}.view({self.shape_in}, {self.shape_out})"

# Takes inputs in numpy and puts them into torch, then back into torch after calls.
class NumpyWrapper(LinearOperator):
    def __init__(self, op):
        super().__init__(
            op.shape_in,
            op.shape_out,
            'cpu',
            op.self_adjoint,
            dtype=op.dtype,
        )
        self.op = op

    def _matvec(self, q):
        with torch.no_grad(): # Using numpy so why use grads.
            torch_res = self.op(
                torch.from_numpy(q).to(
                    device=self.op.dev, dtype=self.op.dtype
                )
            )
            return torch_res.cpu().numpy()

    def _rmatvec(self, q):
        with torch.no_grad(): # Using numpy so why use grads.
            torch_res = self.op.adjoint_call(
                torch.from_numpy(q).to(
                    device=self.op.dev, dtype=self.op.dtype
                )
            )
            return torch_res.cpu().numpy()

    def __str__(self):
        return f"{self.op}.np()"

# Take partial trace or average over certain dimensions of tensor operator.
class PartialTrace(LinearOperator):
    """Legacy all-ones contraction over selected tensor axes.

    This maps q -> reduce_axes(A(expand_axes(q))), hence computes 1^T A 1,
    not a mathematical partial trace. Prefer ``ExactPartialTrace`` when the
    distinction matters.
    """
    def __init__(self, op, trace_dims, reduction = 'sum'):
        # Create an operator that takes in inputs that are identical along one or multiple axes. 
        assert (op.shape_in == op.shape_out) # For now I'm not sure how it applies if this is not true.
        if isinstance(trace_dims, int):
            trace_dims = [trace_dims]
        avg_shape = [1 if idx in trace_dims else op.shape_in[idx] for idx in range(len(op.shape_in))] # e.g. if trace_dims = (1,), op.shape_in = (10, 20, 30), avg_shape = (10, 1, 30).
        if -1 in trace_dims: # special case.
            avg_shape[-1] = 1
        avg_shape = tuple(avg_shape)
        super().__init__(
            avg_shape, avg_shape, op.dev, op.self_adjoint,
            dtype=op.dtype,
        )
        self.op = op
        self.trace_dims = trace_dims
        self.unreduced_shape = op.shape_in
        self.reduction_type = reduction
        self.reduction = lambda x: x.sum(self.trace_dims) if reduction =='sum' else x.mean(self.trace_dims)

    def _matvec(self, q):
        nice_q = q.expand(self.op.shape_in.as_tuple()) 
        unreduced_out = self.op(nice_q)
        return self.reduction(unreduced_out).reshape(self.shape_in.as_tuple())

    def _rmatvec(self, q):
        nice_q = q.expand(self.op.shape_in.as_tuple()) 
        unreduced_out = self.op.adjoint_call(nice_q)
        return self.reduction(unreduced_out).reshape(self.shape_in.as_tuple())

    def __str__(self):
        if self.reduction_type == 'mean':
            return f"ones_mean_{self.trace_dims}({self.op})"
        return f"ones_sum_{self.trace_dims}({self.op})"


class ExactPartialTrace(LinearOperator):
    """Matrix-free mathematical partial trace of a tensor-shaped operator."""

    def __init__(self, op, trace_dims, reduction='sum'):
        assert op.shape_in == op.shape_out, "partial trace requires a square operator"
        assert op.shape_in.is_tensor, "exact partial trace currently requires tensor shapes"
        if isinstance(trace_dims, int):
            trace_dims = (trace_dims,)
        ndim = len(op.shape_in)
        trace_dims = tuple(sorted({d % ndim for d in trace_dims}))
        assert trace_dims, "at least one trace dimension is required"
        assert reduction in ('sum', 'mean')

        full_shape = op.shape_in.as_tuple()
        reduced_shape = tuple(
            1 if d in trace_dims else n for d, n in enumerate(full_shape)
        )
        super().__init__(
            reduced_shape, reduced_shape, op.dev, op.self_adjoint,
            dtype=op.dtype,
        )
        self.op = op
        self.trace_dims = trace_dims
        self.full_shape = full_shape
        self.reduction_type = reduction
        self.normalizer = (
            prod(full_shape[d] for d in trace_dims) if reduction == 'mean' else 1
        )
        self.trace_indices = tuple(
            product(*(range(full_shape[d]) for d in trace_dims))
        )

    def _paired_contraction(self, q, apply):
        q_full = q.expand(self.full_shape)
        result = torch.zeros(
            self.shape_out.as_tuple(), device=q.device, dtype=q.dtype
        )
        for values in self.trace_indices:
            selector = [slice(None)] * len(self.full_shape)
            mask = torch.ones(self.full_shape, device=q.device, dtype=torch.bool)
            for dim, value in zip(self.trace_dims, values):
                selector[dim] = value
                axis_mask = (
                    torch.arange(self.full_shape[dim], device=q.device) == value
                )
                view = [1] * len(self.full_shape)
                view[dim] = self.full_shape[dim]
                mask = mask & axis_mask.reshape(view)
            block = apply(q_full * mask)[tuple(selector)]
            result = result + block.reshape(self.shape_out.as_tuple())
        return result / self.normalizer

    def _matvec(self, q):
        return self._paired_contraction(q, self.op)

    def _rmatvec(self, q):
        return self._paired_contraction(q, self.op.adjoint_call)

    def __str__(self):
        prefix = (
            'partial_mean' if self.reduction_type == 'mean' else 'partial_trace'
        )
        return f"{prefix}_{self.trace_dims}({self.op})"


class StochasticPartialTrace(LinearOperator):
    """Fixed-probe Hutchinson estimator for a tensor partial trace."""

    def __init__(self, op, trace_dims, nsamp=16, seed=0, reduction='sum'):
        assert op.shape_in == op.shape_out, "partial trace requires a square operator"
        assert op.shape_in.is_tensor, "stochastic partial trace currently requires tensor shapes"
        if isinstance(trace_dims, int):
            trace_dims = (trace_dims,)
        ndim = len(op.shape_in)
        trace_dims = tuple(sorted({d % ndim for d in trace_dims}))
        assert trace_dims and nsamp > 0
        assert reduction in ('sum', 'mean')
        full_shape = op.shape_in.as_tuple()
        reduced_shape = tuple(
            1 if d in trace_dims else n for d, n in enumerate(full_shape)
        )
        super().__init__(
            reduced_shape, reduced_shape, op.dev, op.self_adjoint,
            dtype=op.dtype,
        )
        self.op = op
        self.trace_dims = trace_dims
        self.full_shape = full_shape
        self.reduction_type = reduction
        self.normalizer = (
            prod(full_shape[d] for d in trace_dims) if reduction == 'mean' else 1
        )
        probe_shape = (int(nsamp),) + tuple(
            full_shape[d] if d in trace_dims else 1 for d in range(ndim)
        )
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(seed))
        self.probes = (
            torch.randint(0, 2, probe_shape, generator=generator, dtype=torch.float32)
            * 2
            - 1
        ).to(op.dev)

    def _estimate(self, q, apply):
        total = torch.zeros(
            self.shape_out.as_tuple(), device=q.device, dtype=q.dtype
        )
        q_full = q.expand(self.full_shape)
        dims = self.trace_dims
        for probe in self.probes:
            z = probe.to(dtype=q.dtype).expand(self.full_shape)
            y = apply(q_full * z)
            total = total + (y * z).sum(dims, keepdim=True)
        return total / (len(self.probes) * self.normalizer)

    def _matvec(self, q):
        return self._estimate(q, self.op)

    def _rmatvec(self, q):
        return self._estimate(q, self.op.adjoint_call)

    def __str__(self):
        prefix = (
            'partial_mean_est'
            if self.reduction_type == 'mean'
            else 'partial_trace_est'
        )
        return f"{prefix}_{self.trace_dims}[{len(self.probes)}]({self.op})"

class ScaledOperator(LinearOperator):
    def __init__(self, op, scale):
        scale = torch.as_tensor(scale, device=op.dev)
        if scale.numel() != 1:
            raise ValueError("An operator scale must be scalar")
        self_adjoint = op.self_adjoint and not scale.is_complex()
        super().__init__(
            op.shape_in, op.shape_out, op.dev, self_adjoint,
            dtype=op.dtype,
        )
        self.op = op
        self.scale = scale

    def _matvec(self, q):
        return self.scale * self.op(q)

    def _rmatvec(self, q):
        return self.scale.conj() * self.op.adjoint_call(q)

    def __str__(self):
        return f"{self.scale.item()} * {self.op}"

class ComposedOperator(LinearOperator):
    def __init__(self, op1, op2):
        assert (op1.shape_in == op2.shape_out), f"Shapes do not compose: op1.shape_in {op1.shape_in} != op2.shape_out {op2.shape_out}"
        super().__init__(
            op2.shape_in, op1.shape_out, op2.dev, False,
            dtype=_matching_operator_dtype(op1, op2),
        )

        # Define operator op1 * op2.
        self.op1 = op1
        self.op2 = op2

    def _matvec(self, q):
        return self.op1(self.op2(q))

    def _rmatvec(self, q):
        return self.op2.adjoint_call(self.op1.adjoint_call(q))

    def batched_call(self, q):
        return self.op1.batched_call(self.op2.batched_call(q))

    def batched_adjoint_call(self, q):
        return self.op2.batched_adjoint_call(self.op1.batched_adjoint_call(q))

    def __str__(self):
        return f"({self.op1} \u2218 {self.op2})"

class GramOperator(LinearOperator): # op @ op.T. Made this it's own class just to have pretty printing.
    def __init__(self, op):
        super().__init__(
            op.shape_out, op.shape_out, dev=op.dev, self_adjoint=True,
            dtype=op.dtype,
        )
        self.op = op

    def _matvec(self, q):
        return self.op(self.op.adjoint_call(q))

    def batched_call(self, q):
        return self.op.batched_call(self.op.batched_adjoint_call(q))

    def __str__(self):
        return f"{self.op}.grammian()"

    def effdim(self, keep_dims, nsamp = 21):
        return super().effdim(keep_dims, nsamp, grammian = False) # So effdim(GramOperator(op)) = effdim(op). This is stylistic mostly. 

class SymmetricPartOperator(LinearOperator): # op + op.T
    def __init__(self, op):
        assert(op.shape_in == op.shape_out)
        super().__init__(
            op.shape_in, op.shape_in, dev=op.dev, self_adjoint=True,
            dtype=op.dtype,
        )
        self.op = op

    def _matvec(self, q):
        return (self.op(q) + self.op.adjoint_call(q)) * 0.5

    def __str__(self):
        return f"SymPart({self.op})"

class TransposedOperator(LinearOperator):
    def __init__(self, op):
        super().__init__(
            op.shape_out, op.shape_in, op.dev, op.self_adjoint,
            force_shape=op.force_shape, dtype=op.dtype,
        )
        self.op = op

    def _matvec(self, q):
        return self.op.adjoint_call(q)

    def _rmatvec(self, q):
        return self.op(q)

    @property
    def T(self):
        return self.op # Replaced TransposedOperator(TransposedOperator(op)) with op

    def __str__(self):
        return f"{self.op}.T"


class ReversedOutputOperator(LinearOperator):
    def __init__(self, op):
        new_shape_out = op.shape_out[::-1]
        super().__init__(
            op.shape_in, new_shape_out, op.dev, force_shape=op.force_shape,
            dtype=op.dtype,
        )
        self.op = op

    def _matvec(self, q):
        y = self.op(q)
        return y.permute(*range(y.ndim - 1, -1, -1)).contiguous()

    def _rmatvec(self, q):
        q = q.permute(*range(q.ndim - 1, -1, -1)).contiguous()
        return self.op.adjoint_call(q)

    def __str__(self):
        return f"rev_out({self.op})"

# Given x, y tensors, defines the map q |-> <q, x>_F * y
# This basically generalizes the outer product xy^T for vectors (1-tensors) x and y.
# In bra-ket notation it is |y><x|
class Projector(LinearOperator):
    def __init__(self, x, y = None):
        if y is None:
            self_adjoint = True
            y = x # x x^T grammian default if no y provided.
        else:
            self_adjoint = torch.equal(x, y)

        super().__init__(
            x.shape, y.shape, dev=x.device, self_adjoint=self_adjoint,
            dtype=x.dtype,
        )
        self.x, self.y = x, y

    def _matvec(self, q):
        inr = (self.x * q).sum()
        return inr * self.y

    def _rmatvec(self, q):
        inr = (self.y * q).sum()
        return inr * self.x

    def __str__(self):
        if self.self_adjoint:
            return "x x^T"
        return "x y^T"
