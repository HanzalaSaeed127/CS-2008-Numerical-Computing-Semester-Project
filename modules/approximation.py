"""Least-squares coefficients and matrix factorizations used for approximation."""
import numpy as np


def least_squares(A, b):
    """Solve the over/underdetermined least-squares problem with NumPy's stable solver."""
    try:
        A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("A and b must contain numeric matrix and vector values.") from exc
    if A.ndim != 2 or b.shape != (A.shape[0],):
        raise ValueError("A must be a matrix and b must contain one value per row of A.")
    if not A.shape[0] or not A.shape[1] or not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must contain only finite numbers.")
    x, residuals, rank, singular = np.linalg.lstsq(A, b, rcond=None)
    return x, residuals, rank, singular


def solve_least_squares(A, b, method="Least squares"):
    """Solve Ax≈b by the selected approach and return coefficients, rank, and factors."""
    try:
        A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("A and b must contain numeric matrix and vector values.") from exc
    if A.ndim != 2 or b.shape != (A.shape[0],):
        raise ValueError("A must be a matrix and b must contain one value per row of A.")
    if not A.shape[0] or not A.shape[1]:
        raise ValueError("Enter a matrix with at least one row and one column.")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must contain only finite numbers.")

    if method == "Least squares":
        x, _, rank, _ = least_squares(A, b)
        return x, int(rank), {}
    if method == "QR":
        q, r = qr(A)
        x = np.linalg.lstsq(r, q.T @ b, rcond=None)[0]
        return x, int(np.linalg.matrix_rank(A)), {"Q": q, "R": r}
    if method == "Gram–Schmidt":
        if A.shape[0] < A.shape[1]:
            raise ValueError("Gram–Schmidt requires at least as many rows as columns.")
        q, r = gram_schmidt(A)
        x = np.linalg.lstsq(r, q.T @ b, rcond=None)[0]
        return x, int(np.linalg.matrix_rank(A)), {"Q": q, "R": r}
    if method == "SVD":
        u, singular_values, vh = svd(A)
        # Ignore singular values at floating-point scale when forming the pseudoinverse.
        tolerance = (
            max(A.shape) * np.finfo(float).eps * singular_values[0]
            if singular_values.size else 0.0
        )
        inverse_values = np.divide(
            1.0,
            singular_values,
            out=np.zeros_like(singular_values),
            where=singular_values > tolerance,
        )
        x = vh.T @ (inverse_values * (u.T @ b))
        rank = int(np.count_nonzero(singular_values > tolerance))
        return x, rank, {"U": u, "Singular values": singular_values, "Vᵀ": vh}
    raise ValueError("Choose Least squares, QR, Gram–Schmidt, or SVD.")


def gram_schmidt(A):
    """Build an orthonormal column basis and upper-triangular R by classical projection."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or not A.shape[0] or not A.shape[1] or not np.all(np.isfinite(A)):
        raise ValueError("Gram–Schmidt requires a non-empty finite matrix.")
    Q = np.zeros_like(A); R = np.zeros((A.shape[1], A.shape[1]))
    for j in range(A.shape[1]):
        v = A[:, j].copy()
        for i in range(j): R[i, j] = Q[:, i] @ v; v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        threshold = np.finfo(float).eps * max(A.shape) * np.linalg.norm(A[:, j])
        if R[j, j] <= threshold: raise ValueError(f"Column {j + 1} is linearly dependent on earlier columns.")
        Q[:, j] = v / R[j, j]
    return Q, R


def qr(A):
    """Return reduced QR factors, preserving dimensions for rectangular matrices."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or not A.shape[0] or not A.shape[1] or not np.all(np.isfinite(A)):
        raise ValueError("QR factorization requires a non-empty finite matrix.")
    return np.linalg.qr(A, mode="reduced")


def svd(A):
    """Return compact SVD factors U, singular values, and V-transpose."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or not A.shape[0] or not A.shape[1] or not np.all(np.isfinite(A)):
        raise ValueError("SVD requires a non-empty finite matrix.")
    try:
        return np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"SVD did not converge for the entered matrix: {exc}") from exc

