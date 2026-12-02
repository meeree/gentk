import warnings

def neumann(A, b, max_iter=1000, tol=1e-8, relative=True, early_stop=True):
    """
    A^{-1} b = sum_k (I - A)^k b.
    """

    x = b.clone()
    term = b.clone()

    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")

    converged = False
    iterations = 0
    for _ in range(max_iter):
        term = term - A(term)   # B term = (I - A) term
        x = x + term
        iterations += 1

        threshold = tol * x.norm() if relative else tol
        if early_stop and term.norm() <= threshold:
            converged = True
            break

    if early_stop and not converged:
        warnings.warn(
            f"Neumann solve did not converge in {max_iter} iterations; "
            "the iteration matrix may not contract, or max_iter may be too small.",
            RuntimeWarning,
            stacklevel=2,
        )
    return x, iterations
