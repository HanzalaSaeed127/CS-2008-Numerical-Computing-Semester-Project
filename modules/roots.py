"""Root solvers return an estimate, residual, convergence flag, and iteration history."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
from .sampling import evaluate_function_samples, vertical_asymptote_edges


@dataclass
class RootResult:
    """Common result shape shared by all iterative root-finding methods."""

    root: float
    value: float
    iterations: list[dict]
    converged: bool
    message: str


def _result(root, fn, history, converged, message):
    """Evaluate the residual once and build the public result object."""
    root = float(root)
    residual = float(fn(root))
    if not np.isfinite([root, residual]).all():
        raise ValueError("Root iteration produced a non-finite approximation or residual.")
    return RootResult(root, residual, history, converged, message)


def bisection(fn: Callable, a: float, b: float, tol=1e-8, max_iter=100) -> RootResult:
    """Halve a sign-changing bracket until its bound or function residual meets tol."""
    a, b = float(a), float(b)
    if (
        not np.isfinite([a, b, tol]).all()
        or not isinstance(max_iter, (int, np.integer))
        or isinstance(max_iter, (bool, np.bool_))
        or tol <= 0
        or max_iter < 1
        or a >= b
    ):
        raise ValueError("Require a < b, positive tolerance, and a positive iteration limit.")
    fa, fb = fn(a), fn(b)
    if not np.isfinite([fa, fb]).all():
        raise ValueError("Bisection endpoints produced non-finite function values.")
    if fa == 0: return _result(a, fn, [], True, "Exact endpoint root.")
    if fb == 0: return _result(b, fn, [], True, "Exact endpoint root.")
    bracket_points = np.linspace(a, b, 257)
    bracket_values, invalid_count = evaluate_function_samples(fn, bracket_points)
    if invalid_count:
        index = int(np.flatnonzero(~np.isfinite(bracket_values))[0])
        raise ValueError(
            f"Bisection interval contains an undefined function value near x={bracket_points[index]:.8g}; "
            "choose a continuous interval."
        )
    asymptote_edges = vertical_asymptote_edges(bracket_values)
    if asymptote_edges:
        index = asymptote_edges[0]
        location = (bracket_points[index] + bracket_points[index + 1]) / 2
        raise ValueError(
            f"Bisection interval has a likely discontinuity or vertical asymptote near x={location:.8g}; "
            "the sign change does not establish a root."
        )
    if np.signbit(fa) == np.signbit(fb):
        raise ValueError("The interval must bracket a sign change.")
    history = []
    for i in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = fn(c)
        history.append({"iteration": i, "a": a, "b": b, "x": c, "f(x)": fc, "error": abs(b - a) / 2})
        if abs(fc) <= tol:
            return _result(c, fn, history, True, "Converged.")
        if fa * fc < 0: b, fb = c, fc
        else: a, fa = c, fc
    return _result(c, fn, history, False, "Maximum iterations reached.")


def newton(fn, x0, tol=1e-8, max_iter=100, derivative_fn=None) -> RootResult:
    """Apply Newton's tangent-line update, using a centered derivative if none is given."""
    x0, tol = float(x0), float(tol)
    if not np.isfinite([x0, tol]).all() or tol <= 0 or not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)) or max_iter < 1:
        raise ValueError("Tolerance and iteration limit must be positive.")
    derivative_fn = derivative_fn or (lambda x: (fn(x + 1e-6) - fn(x - 1e-6)) / 2e-6)
    history = []
    x = float(x0)
    for i in range(1, max_iter + 1):
        fx, dfx = fn(x), derivative_fn(x)
        if not np.isfinite([fx, dfx]).all():
            raise ValueError("Newton iteration produced a non-finite function value or derivative.")
        if abs(dfx) < 1e-14: raise ValueError("Derivative is too close to zero.")
        next_x = x - fx / dfx
        if not np.isfinite(next_x):
            raise ValueError("Newton iteration produced a non-finite approximation.")
        history.append({"iteration": i, "x": x, "f(x)": fx, "derivative": dfx, "error": abs(next_x - x)})
        if abs(fn(next_x)) <= tol:
            return _result(next_x, fn, history, True, "Converged.")
        x = next_x
    return _result(x, fn, history, False, "Maximum iterations reached or non-finite iterate.")


def secant(fn, x0, x1, tol=1e-8, max_iter=100) -> RootResult:
    """Approximate the derivative from the latest two points and iterate the secant update."""
    x0, x1, tol = float(x0), float(x1), float(tol)
    if not np.isfinite([x0, x1, tol]).all() or tol <= 0 or not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)) or max_iter < 1:
        raise ValueError("Tolerance and iteration limit must be positive.")
    history, f0, f1 = [], fn(x0), fn(x1)
    if not np.isfinite([f0, f1]).all():
        raise ValueError("Secant starting values produced non-finite function results.")
    for i in range(1, max_iter + 1):
        if abs(f1 - f0) < 1e-14: raise ValueError("Secant denominator is too close to zero.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if not np.isfinite(x2):
            raise ValueError("Secant iteration produced a non-finite approximation.")
        f2 = fn(x2)
        if not np.isfinite(f2):
            raise ValueError("Secant iteration produced a non-finite function value.")
        history.append({"iteration": i, "x0": x0, "x1": x1, "x": x2, "f(x)": f2, "error": abs(x2 - x1)})
        if abs(f2) <= tol:
            return _result(x2, fn, history, True, "Converged.")
        x0, f0, x1, f1 = x1, f1, x2, f2
    return _result(x1, fn, history, False, "Maximum iterations reached.")


def fixed_point(g, x0, tol=1e-8, max_iter=100, fn=None) -> RootResult:
    """Iterate x_next=g(x); fn optionally supplies the original equation's residual."""
    x0, tol = float(x0), float(tol)
    if not np.isfinite([x0, tol]).all() or tol <= 0 or not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)) or max_iter < 1:
        raise ValueError("Tolerance and iteration limit must be positive.")
    fn = fn or (lambda x: g(x) - x)
    history, x = [], float(x0)
    for i in range(1, max_iter + 1):
        nxt = g(x)
        history.append({"iteration": i, "x": x, "g(x)": nxt, "error": abs(nxt - x)})
        if not np.isfinite(nxt): break
        residual = fn(nxt)
        if not np.isfinite(residual):
            raise ValueError("Fixed-point iteration produced a non-finite equation residual.")
        if abs(residual) <= tol:
            return _result(nxt, fn, history, True, "Converged.")
        x = nxt
    return _result(x, fn, history, False, "Maximum iterations reached or iteration diverged.")

