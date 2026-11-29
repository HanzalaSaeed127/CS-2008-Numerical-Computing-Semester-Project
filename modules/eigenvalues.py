"""Power, shifted inverse-power, and direct eigenvalue calculations."""
from __future__ import annotations
import numpy as np


def power_iteration(A, x0=None, tol=1e-8, max_iter=500):
    """Estimate the dominant-magnitude eigenpair by repeated matrix-vector products."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]: raise ValueError("A must be square.")
    if A.shape[0] == 0 or not np.all(np.isfinite(A)):
        raise ValueError("A must be a non-empty finite square matrix.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1 or tol <= 0:
        raise ValueError("Tolerance and iteration limit must be positive.")
    x = np.ones(A.shape[0]) if x0 is None else np.asarray(x0, dtype=float)
    if x.shape != (A.shape[0],) or not np.all(np.isfinite(x)):
        raise ValueError("The initial vector must contain one finite value per row.")
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError("The initial vector must be nonzero.")
    x /= norm
    history = []
    for i in range(1, max_iter + 1):
        y = A @ x
        y_norm = np.linalg.norm(y)
        if y_norm == 0:
            history.append({"iteration": i, "matrix-vector product": y, "normalization factor": y_norm,
                            "eigenvalue": 0.0, "error": 0.0})
            return 0.0, x, history, True
        next_x = y / y_norm
        eigenvalue = float(next_x @ A @ next_x)
        # Eigenvectors v and -v are equivalent, so compare both orientations.
        error = min(np.linalg.norm(next_x - x), np.linalg.norm(next_x + x))
        history.append({
            "iteration": i,
            "matrix-vector product": y,
            "normalization factor": y_norm,
            "normalized eigenvector": next_x,
            "eigenvalue": eigenvalue,
            "error": error,
        })
        if error <= tol: return eigenvalue, next_x, history, True
        x = next_x
    return eigenvalue, x, history, False


def eig(A):
    """Return all eigenvalues and eigenvectors from NumPy's direct solver."""
    return np.linalg.eig(np.asarray(A, dtype=float))


def inverse_power_iteration(A, x0=None, shift=0.0, tol=1e-8, max_iter=500):
    """Solve shifted systems to target eigenvalues near shift without forming an inverse."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    if A.shape[0] == 0 or not np.all(np.isfinite(A)):
        raise ValueError("A must be a non-empty finite square matrix.")
    if not np.isfinite(shift) or tol <= 0 or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("Shift, tolerance, and iteration limit must be valid.")
    shifted = A - shift * np.eye(A.shape[0])
    x = np.ones(A.shape[0]) if x0 is None else np.asarray(x0, dtype=float)
    if x.shape != (A.shape[0],) or not np.all(np.isfinite(x)):
        raise ValueError("The initial vector must contain one finite value per row.")
    if np.linalg.norm(x) == 0:
        raise ValueError("The initial vector must be nonzero.")
    x /= np.linalg.norm(x)
    history = []
    for i in range(1, max_iter + 1):
        try:
            y = np.linalg.solve(shifted, x)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Shifted matrix is singular.") from exc
        next_x = y / np.linalg.norm(y)
        eigenvalue = float(next_x @ A @ next_x)
        error = np.linalg.norm(next_x - x)
        history.append({"iteration": i, "eigenvalue": eigenvalue, "error": error})
        if error <= tol:
            return eigenvalue, next_x, history, True
        x = next_x
    return eigenvalue, x, history, False
