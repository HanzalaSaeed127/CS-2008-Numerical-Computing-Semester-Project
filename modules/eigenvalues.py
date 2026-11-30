"""Direct eigenvalue calculations."""
from __future__ import annotations
import numpy as np


def eig(A):
    """Return all eigenvalues and eigenvectors from NumPy's direct solver."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("Eigenvalues require a non-empty square matrix.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Eigenvalue matrix entries must be finite.")
    try:
        values, vectors = np.linalg.eig(A)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Direct eigenvalue computation did not converge: {exc}") from exc
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(vectors)):
        raise ValueError("The eigensolver produced non-finite eigenvalues or eigenvectors.")
    return values, vectors
