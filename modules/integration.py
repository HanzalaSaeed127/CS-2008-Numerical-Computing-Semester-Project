"""Composite Newton-Cotes and Gaussian quadrature rules for definite integrals."""
from __future__ import annotations
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import newton_cotes as scipy_newton_cotes

from .sampling import evaluate_function_samples, vertical_asymptote_edges


def _validate_integrand(fn, a, b):
    """Reject sampled undefined values and likely vertical asymptotes in the interval."""
    samples = np.linspace(a, b, 1001)
    values, invalid_count = evaluate_function_samples(fn, samples)
    if invalid_count:
        index = int(np.flatnonzero(~np.isfinite(values))[0])
        raise ValueError(
            f"Integrand is undefined or non-finite near x={samples[index]:.8g}; "
            "the integral cannot be evaluated with this rule."
        )
    edges = vertical_asymptote_edges(values)
    if edges:
        location = (samples[edges[0]] + samples[edges[0] + 1]) / 2
        raise ValueError(
            f"A likely vertical asymptote was detected near x={location:.8g}; "
            "the ordinary definite integral is undefined or requires an improper-integral method."
        )


def _evaluate(fn, points, method):
    """Evaluate quadrature nodes and identify a specific invalid sample when possible."""
    values, invalid_count = evaluate_function_samples(fn, points)
    if invalid_count:
        index = int(np.flatnonzero(~np.isfinite(values))[0])
        raise ValueError(
            f"Integrand is undefined or non-finite at required {method} node "
            f"x={np.asarray(points)[index]:.8g}."
        )
    return values


def _grid(a, b, n):
    """Build the equally spaced nodes shared by composite rules."""
    a, b = float(a), float(b)
    if (
        not np.isfinite([a, b]).all()
        or not isinstance(n, (int, np.integer))
        or isinstance(n, (bool, np.bool_))
        or b <= a
        or n < 1
    ):
        raise ValueError("Require b > a and a positive number of subintervals.")
    return np.linspace(a, b, n + 1)


def midpoint(fn, a, b, n=1):
    """Sum rectangle areas using each subinterval's midpoint value."""
    edges = _grid(a, b, n); mids = (edges[:-1] + edges[1:]) / 2
    _validate_integrand(fn, float(a), float(b))
    return float(np.sum(_evaluate(fn, mids, "midpoint") * np.diff(edges))), mids


def trapezoidal(fn, a, b, n=1):
    """Approximate the integral by joining consecutive endpoint values linearly."""
    x = _grid(a, b, n)
    _validate_integrand(fn, float(a), float(b))
    values = _evaluate(fn, x, "trapezoidal")
    return float(np.trapezoid(values, x) if hasattr(np, "trapezoid") else np.trapz(values, x)), x


def simpson(fn, a, b, n=2):
    """Apply composite Simpson 1/3; its number of subintervals must be even."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise ValueError("Simpson's rule requires an integer number of subintervals.")
    if n % 2: raise ValueError("Simpson's rule requires an even number of subintervals.")
    x = _grid(a, b, n); h = (b - a) / n
    _validate_integrand(fn, float(a), float(b))
    values = _evaluate(fn, x, "Simpson")
    return float(h / 3 * (values[0] + values[-1] + 4 * np.sum(values[1:-1:2]) + 2 * np.sum(values[2:-2:2]))), x


def simpson_three_eighths(fn, a, b, n=3):
    """Apply composite Simpson 3/8 with a number of intervals divisible by three."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise ValueError("Simpson's 3/8 rule requires an integer number of subintervals.")
    if n < 3 or n % 3:
        raise ValueError("Simpson's 3/8 rule requires a positive number of subintervals divisible by 3.")
    x = _grid(a, b, n); h = (b - a) / n
    _validate_integrand(fn, float(a), float(b))
    values = _evaluate(fn, x, "Simpson 3/8")
    interior = values[1:-1]
    weights = np.where(np.arange(1, n) % 3 == 0, 2, 3)
    return float(3 * h / 8 * (values[0] + values[-1] + np.dot(weights, interior))), x


def gaussian(fn, a, b, points=5):
    """Map Gauss-Legendre nodes from [-1,1] onto the requested integration interval."""
    a, b = float(a), float(b)
    if (
        not np.isfinite([a, b]).all()
        or b <= a
        or not isinstance(points, (int, np.integer))
        or isinstance(points, (bool, np.bool_))
        or points < 1
    ):
        raise ValueError("Require b > a and at least one quadrature point.")
    nodes, weights = leggauss(points); mapped = (a + b) / 2 + (b - a) / 2 * nodes
    _validate_integrand(fn, a, b)
    return float((b - a) / 2 * np.dot(weights, _evaluate(fn, mapped, "Gaussian quadrature"))), mapped


def newton_cotes(fn, a, b, n=4):
    """Apply the closed Newton-Cotes rule over n equal panels."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1:
        raise ValueError("Newton-Cotes requires a positive integer panel count.")
    if not np.isfinite([a, b]).all() or b <= a:
        raise ValueError("Require b > a and a positive panel count.")
    nodes = np.linspace(a, b, n + 1)
    weights, error = scipy_newton_cotes(n, equal=1)
    _validate_integrand(fn, float(a), float(b))
    return float((b - a) / n * np.dot(weights, _evaluate(fn, nodes, "Newton-Cotes"))), nodes, float(error)
