"""Linear-system parsing, direct factorizations, substitution, and stationary iteration."""
from __future__ import annotations
import re
import sympy as sp
import numpy as np

from .expression_parser import parse_expression


_EQUATION_FUNCTIONS = {
    "sin", "cos", "tan", "asin", "acos", "atan", "exp", "log", "sqrt",
    "abs", "ln", "pi", "e", "E",
}


def validate_system(A, b):
    """Convert Ax=b inputs to finite arrays and enforce square-system dimensions."""
    try:
        A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("A and b must contain numeric matrix and vector values.") from exc
    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],): raise ValueError("A must be square and b must match its rows.")
    if A.shape[0] == 0 or not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must contain only finite numbers.")
    return A, b


def parse_linear_system(equations: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Convert one linear equation per line into coefficient matrix A and vector b."""
    """Convert a line-separated linear system into its matrix, RHS, and variable names."""
    lines = [line.strip() for line in equations.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Enter at least one equation.")
    if any(line.count("=") != 1 for line in lines):
        raise ValueError("Each equation must contain exactly one '=' sign.")

    variable_names = []
    for line in lines:
        for name in re.findall(r"[A-Za-z_]\w*", line):
            if name not in _EQUATION_FUNCTIONS and name not in variable_names:
                variable_names.append(name)
    if not variable_names:
        raise ValueError("Equations must contain unknown variables such as x and y.")
    if len(lines) != len(variable_names):
        raise ValueError(
            f"Enter a square system: found {len(lines)} equations and "
            f"{len(variable_names)} unknowns ({', '.join(variable_names)})."
        )

    symbols = tuple(sp.Symbol(name, real=True) for name in variable_names)
    coefficients = np.zeros((len(lines), len(symbols)), dtype=float)
    right_hand_side = np.zeros(len(lines), dtype=float)

    for row, line in enumerate(lines):
        left, right = (part.strip() for part in line.split("="))
        if not left or not right:
            raise ValueError(f"Equation {row + 1} needs an expression on both sides of '='.")
        try:
            expression = (
                parse_expression(left, tuple(variable_names))
                - parse_expression(right, tuple(variable_names))
            )
            polynomial = sp.Poly(expression, *symbols)
        except (ValueError, sp.PolynomialError, TypeError) as exc:
            raise ValueError(
                f"Equation {row + 1} must be a valid linear equation."
            ) from exc
        if any(sum(monomial) > 1 for monomial, _ in polynomial.terms()):
            raise ValueError(f"Equation {row + 1} is not linear.")

        for column, symbol in enumerate(symbols):
            coefficients[row, column] = float(polynomial.coeff_monomial(symbol))
        right_hand_side[row] = -float(polynomial.coeff_monomial(1))

    return coefficients, right_hand_side, tuple(variable_names)


def condition_number(A, norm=None):
    """Return cond(A) in the requested norm; None selects the spectral 2-norm."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must contain only finite numbers.")
    return float(np.linalg.cond(A, p=norm))


def gaussian_elimination(A, b, pivot=True):
    """Solve Ax=b and return the solution with the final augmented upper system."""
    solution, matrix, _, _ = gaussian_elimination_detailed(A, b, pivot)
    return solution, matrix


def gaussian_elimination_detailed(A, b, pivot=True, variables=None):
    """Solve Ax=b and return the elimination and back-substitution work."""
    report = gaussian_elimination_report(A, b, pivot, variables)
    return (
        report["solution"],
        report["matrix"],
        report["operations"],
        report["back_substitution"],
    )


def gaussian_elimination_report(A, b, pivot=True, variables=None):
    """Solve Ax=b and retain pivot choices, permutations, and intermediate matrices."""
    A, b = validate_system(A, b)
    M = np.column_stack((A.copy(), b.copy()))
    n = len(b)
    variables = variables or tuple(f"x{i + 1}" for i in range(n))
    if len(variables) != n:
        raise ValueError("The number of variable names must match the system size.")
    if pivot is False or pivot == "No Pivoting":
        pivot_name = "No Pivoting"
    elif pivot is True or pivot == "Partial Pivoting":
        pivot_name = "Partial Pivoting"
    elif pivot == "Complete Pivoting":
        pivot_name = "Complete Pivoting"
    else:
        raise ValueError("Pivoting strategy must be No Pivoting, Partial Pivoting, or Complete Pivoting.")
    variable_order = list(variables)
    column_order = list(range(n))
    operations = []
    row_interchanges = []
    column_interchanges = []
    selected_pivots = []
    elimination_multipliers = []
    intermediate_matrices = []
    pivot_tolerance = (
        10 * np.finfo(float).eps * n
        * max(float(np.linalg.norm(A, ord=np.inf)), np.finfo(float).tiny)
    )
    for k in range(n):
        selected_row, selected_column = k, k
        if pivot_name == "Partial Pivoting":
            # Move the largest available pivot into the current diagonal position.
            row = k + np.argmax(abs(M[k:, k])); M[[k, row]] = M[[row, k]]
            selected_row = row
            if row != k:
                operation = f"Swap R{k + 1} and R{row + 1}."
                operations.append(operation)
                row_interchanges.append(operation)
        elif pivot_name == "Complete Pivoting":
            submatrix = np.abs(M[k:, k:n])
            local_row, local_column = np.unravel_index(np.argmax(submatrix), submatrix.shape)
            row, column = k + local_row, k + local_column
            selected_row, selected_column = row, column
            if row != k:
                M[[k, row]] = M[[row, k]]
                operation = f"Swap R{k + 1} and R{row + 1}."
                operations.append(operation)
                row_interchanges.append(operation)
            if column != k:
                M[:, [k, column]] = M[:, [column, k]]
                column_order[k], column_order[column] = column_order[column], column_order[k]
                variable_order[k], variable_order[column] = variable_order[column], variable_order[k]
                operation = f"Swap C{k + 1} and C{column + 1}; this exchanges unknown variables."
                operations.append(operation)
                column_interchanges.append(operation)
        pivot_value = float(M[k, k])
        selected_pivots.append({
            "value": pivot_value,
            "position": (selected_row + 1, selected_column + 1),
            "active_position": (k + 1, k + 1),
            "variable_order": tuple(variable_order),
        })
        if not np.isfinite(pivot_value) or abs(pivot_value) <= pivot_tolerance:
            if pivot_name == "No Pivoting":
                raise ValueError(
                    f"No Pivoting cannot continue: pivot A[{k + 1},{k + 1}] is zero or numerically too small. "
                    "Choose Partial Pivoting or Complete Pivoting."
                )
            raise ValueError("Matrix is singular or nearly singular; no sufficiently large pivot exists.")
        for i in range(k + 1, n):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    factor = M[i, k] / M[k, k]
                    M[i, k:] -= factor * M[k, k:]
            except FloatingPointError as exc:
                raise ValueError(f"Elimination produced a non-finite value while using pivot {k + 1}.") from exc
            elimination_multipliers.append((k + 1, i + 1, factor))
            operations.append(f"R{i + 1} <- R{i + 1} - ({factor:.8g}) R{k + 1}")
        intermediate_matrices.append(M.copy())
    z = np.zeros(n, dtype=float)
    back_substitution = []
    for i in range(n - 1, -1, -1):
        if abs(M[i, i]) <= pivot_tolerance:
            raise ValueError("Matrix is singular or nearly singular during back substitution.")
        known_terms = M[i, i + 1:-1] @ z[i + 1:]
        z[i] = (M[i, -1] - known_terms) / M[i, i]
        known_expression = " + ".join(
            f"({M[i, j]:.8g})(z{j + 1}={z[j]:.8g})"
            for j in range(i + 1, n)
            if M[i, j] != 0
        ) or "0"
        label = variables[i] if pivot_name != "Complete Pivoting" else f"z{i + 1} ({variable_order[i]})"
        back_substitution.append(
            f"{label} = ({M[i, -1]:.8g} - [{known_expression}]) "
            f"/ {M[i, i]:.8g} = {z[i]:.8g}"
        )
    solution = np.zeros(n, dtype=float)
    for permuted_index, original_index in enumerate(column_order):
        solution[original_index] = z[permuted_index]
    if not np.all(np.isfinite(solution)):
        raise ValueError("Elimination produced a non-finite solution.")
    return {
        "solution": solution,
        "matrix": M,
        "operations": operations,
        "back_substitution": back_substitution,
        "pivot_strategy": pivot_name,
        "pivots": selected_pivots,
        "row_interchanges": row_interchanges,
        "column_interchanges": column_interchanges,
        "variable_order": tuple(variable_order),
        "multipliers": elimination_multipliers,
        "intermediate_matrices": intermediate_matrices,
    }


def _factor_lu(A, pivot):
    """Factor A as P A=L U; row swaps also update completed columns of L."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix entries must contain only finite numbers.")
    n = A.shape[0]
    U, P, L = A.copy(), np.eye(n), np.eye(n)
    tolerance = (
        10 * np.finfo(float).eps * n
        * max(float(np.linalg.norm(A, ord=np.inf)), np.finfo(float).tiny)
    )
    for k in range(n):
        if pivot:
            row = k + np.argmax(np.abs(U[k:, k]))
            if row != k:
                U[[k, row]] = U[[row, k]]
                P[[k, row]] = P[[row, k]]
                if k:
                    # Previously computed multipliers follow their row during a pivot.
                    L[[k, row], :k] = L[[row, k], :k]
        if abs(U[k, k]) <= tolerance:
            if not pivot:
                raise ValueError(
                    f"No Pivoting cannot continue: pivot A[{k + 1},{k + 1}] is zero or numerically too small. "
                    "Choose Partial Pivoting or Complete Pivoting."
                )
            raise ValueError("Matrix is singular or nearly singular; no sufficiently large pivot exists.")
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return P, L, U


def lu_factor_complete(A):
    """Factor PAQ=LU and return P, L, U, Q."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix entries must contain only finite numbers.")
    n = A.shape[0]
    U, P, Q, L = A.copy(), np.eye(n), np.eye(n), np.eye(n)
    tolerance = (
        10 * np.finfo(float).eps * n
        * max(float(np.linalg.norm(A, ord=np.inf)), np.finfo(float).tiny)
    )
    for k in range(n):
        submatrix = np.abs(U[k:, k:])
        local_row, local_column = np.unravel_index(np.argmax(submatrix), submatrix.shape)
        row, column = k + local_row, k + local_column
        if row != k:
            U[[k, row]] = U[[row, k]]
            P[[k, row]] = P[[row, k]]
            if k:
                L[[k, row], :k] = L[[row, k], :k]
        if column != k:
            U[:, [k, column]] = U[:, [column, k]]
            Q[:, [k, column]] = Q[:, [column, k]]
        if abs(U[k, k]) <= tolerance:
            raise ValueError("Matrix is singular or nearly singular; no sufficiently large pivot exists.")
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return P, L, U, Q


def solve_lu_complete(P, L, U, Q, b):
    """Solve PAQ=LU for original variable ordering: Ly=Pb, Uz= y, x=Qz."""
    P, L, U, Q, b = (np.asarray(value, dtype=float) for value in (P, L, U, Q, b))
    if P.shape != L.shape or L.shape != U.shape or U.shape != Q.shape or b.shape != (P.shape[0],):
        raise ValueError("P, L, U, Q, and b dimensions do not match.")
    permuted_b = P @ b
    y = forward_substitution(L, permuted_b)
    z = back_substitution(U, y)
    solution = Q @ z
    return permuted_b, y, z, solution


def lu_factor(A):
    """Factor without row pivoting, returning L and U."""
    _, L, U = _factor_lu(A, pivot=False)
    return L, U


def lu_factor_pivoted(A, pivot=True):
    """Return P,L,U with the convention P@A=L@U."""
    if pivot is False or pivot == "No Pivoting":
        return _factor_lu(A, False)
    if pivot is True or pivot == "Partial Pivoting":
        return _factor_lu(A, True)
    if pivot == "Complete Pivoting":
        raise ValueError("Complete Pivoting returns P, L, U, and Q; use lu_factor_complete.")
    raise ValueError("Pivoting strategy must be No Pivoting, Partial Pivoting, or Complete Pivoting.")


def _lu(A):
    """Backward-compatible unpivoted LU alias."""
    return lu_factor(A)


def cholesky(A):
    """Return the lower factor L such that A=L@L.T for SPD input."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("Cholesky requires a non-empty square matrix.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Cholesky matrix entries must be finite.")
    if not np.allclose(A, A.T): raise ValueError("Cholesky requires a symmetric matrix.")
    try: return np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc: raise ValueError("Matrix is not positive definite.") from exc


def _validate_triangular_system(matrix, rhs, lower):
    """Validate dimensions, finiteness, triangular structure, and nonzero diagonal."""
    try:
        matrix, rhs = np.asarray(matrix, dtype=float), np.asarray(rhs, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Triangular matrix and right-hand side must contain numeric values.") from exc
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
        or rhs.shape != (matrix.shape[0],)
    ):
        raise ValueError("Triangular matrix and right-hand side dimensions do not match.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("Triangular systems must contain only finite numbers.")
    triangular = np.tril(matrix) if lower else np.triu(matrix)
    if not np.allclose(matrix, triangular, rtol=0, atol=1e-14):
        direction = "lower" if lower else "upper"
        raise ValueError(f"Matrix must be {direction} triangular.")
    diagonal_tolerance = (
        10 * np.finfo(float).eps * matrix.shape[0]
        * max(float(np.linalg.norm(matrix, ord=np.inf)), np.finfo(float).tiny)
    )
    if np.any(np.abs(np.diag(matrix)) <= diagonal_tolerance):
        raise ValueError("Triangular matrix is singular or has a numerically zero diagonal entry.")
    return matrix, rhs


def forward_substitution(lower, rhs):
    """Solve a lower-triangular system from its first row to its last."""
    lower, rhs = _validate_triangular_system(lower, rhs, lower=True)
    solution = np.zeros_like(rhs)
    for row in range(len(rhs)):
        solution[row] = (rhs[row] - lower[row, :row] @ solution[:row]) / lower[row, row]
    return solution


def back_substitution(upper, rhs):
    """Solve an upper-triangular system from its last row to its first."""
    upper, rhs = _validate_triangular_system(upper, rhs, lower=False)
    solution = np.zeros_like(rhs)
    for row in range(len(rhs) - 1, -1, -1):
        solution[row] = (rhs[row] - upper[row, row + 1:] @ solution[row + 1:]) / upper[row, row]
    return solution


def solve_lu_factors(P, L, U, b):
    """Apply Pb, then solve Ly=Pb and Ux=y for the P@A=L@U convention."""
    P, L, U, b = (
        np.asarray(value, dtype=float) for value in (P, L, U, b)
    )
    if (
        P.ndim != 2
        or P.shape[0] != P.shape[1]
        or L.shape != P.shape
        or U.shape != P.shape
        or b.shape != (P.shape[0],)
    ):
        raise ValueError("P, L, U, and b dimensions do not match.")
    if any(not np.all(np.isfinite(value)) for value in (P, L, U, b)):
        raise ValueError("Factorization and right-hand-side values must be finite.")
    permuted_b = P @ b
    intermediate = forward_substitution(L, permuted_b)
    solution = back_substitution(U, intermediate)
    return permuted_b, intermediate, solution


def solve_cholesky_factors(L, b):
    """Solve Ly=b followed by L.T x=y using a Cholesky factor."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    if (
        L.ndim != 2
        or L.shape[0] != L.shape[1]
        or L.shape[0] == 0
        or b.shape != (L.shape[0],)
    ):
        raise ValueError("Triangular matrix and right-hand side dimensions do not match.")
    if not np.all(np.isfinite(L)) or not np.all(np.isfinite(b)):
        raise ValueError("Cholesky factors and right-hand side must contain finite numbers.")
    intermediate = forward_substitution(L, b)
    solution = back_substitution(L.T, intermediate)
    return intermediate, solution


def iterative_solve(A, b, method="Jacobi", tol=1e-8, max_iter=500):
    """Run Jacobi or Gauss-Seidel from zero and stop when ||Ax-b||₂ meets tol."""
    A, b = validate_system(A, b)
    if (
        not np.isfinite(tol)
        or tol <= 0
        or not isinstance(max_iter, (int, np.integer))
        or isinstance(max_iter, (bool, np.bool_))
        or max_iter < 1
    ):
        raise ValueError("Tolerance and iteration limit must be positive.")
    if method not in {"Jacobi", "Gauss-Seidel"}:
        raise ValueError("Unknown iterative method.")
    diagonal_tolerance = np.finfo(float).eps * max(A.shape) * max(
        float(np.linalg.norm(A, ord=np.inf)), np.finfo(float).tiny
    )
    if np.any(abs(np.diag(A)) <= diagonal_tolerance):
        raise ValueError("Jacobi and Gauss-Seidel require nonzero, numerically usable diagonal entries.")
    x = np.zeros_like(b); history = []
    for i in range(1, max_iter + 1):
        if method == "Jacobi": new = (b - (A - np.diag(np.diag(A))) @ x) / np.diag(A)
        elif method == "Gauss-Seidel":
            new = x.copy()
            # Components before j come from this iteration; later components stay old.
            for j in range(len(b)): new[j] = (b[j] - A[j, :j] @ new[:j] - A[j, j+1:] @ x[j+1:]) / A[j, j]
        else: raise ValueError("Unknown iterative method.")
        if not np.all(np.isfinite(new)):
            raise ValueError(f"{method} iteration produced non-finite values at iteration {i}.")
        residual = np.linalg.norm(A @ new - b)
        if not np.isfinite(residual):
            raise ValueError(f"{method} residual became non-finite at iteration {i}.")
        history.append({"iteration": i, "residual": residual})
        if residual <= tol: return new, history, True
        x = new
    return x, history, False
