"""Interpolation and polynomial approximation for tabulated data."""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline


def _validate(x, y):
    """Convert point arrays to float and reject malformed or duplicate nodes."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must be one-dimensional arrays with at least two matching points.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Interpolation data must contain only finite numbers.")
    if len(np.unique(x)) != len(x): raise ValueError("Interpolation nodes must be distinct.")
    return x, y


def _validate_points(points):
    """Require finite scalar or one-dimensional evaluation points."""
    points = np.asarray(points, dtype=float)
    if points.ndim > 1 or not np.all(np.isfinite(points)):
        raise ValueError("Evaluation points must be finite scalar values or a one-dimensional list.")
    return points


def lagrange(x, y, points):
    """Evaluate the Lagrange basis polynomial at one or more points."""
    x, y = _validate(x, y); points = _validate_points(points)
    values = np.zeros_like(points, dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i in range(len(x)):
                basis = np.ones_like(points, dtype=float)
                for j in range(len(x)):
                    if i != j: basis *= (points - x[j]) / (x[i] - x[j])
                values += y[i] * basis
    except FloatingPointError as exc:
        raise ValueError("Lagrange interpolation overflowed; check the node and evaluation ranges.") from exc
    return values


def newton_divided_difference(x, y, points):
    """Evaluate Newton's interpolant and return its divided-difference coefficients."""
    x, y = _validate(x, y); coeff = y.copy()
    points = _validate_points(points)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for j in range(1, len(x)):
                coeff[j:] = (coeff[j:] - coeff[j - 1:-1]) / (x[j:] - x[:len(x) - j])
            values = np.full_like(points, coeff[-1], dtype=float)
            for j in range(len(coeff) - 2, -1, -1):
                values = coeff[j] + (points - x[j]) * values
    except FloatingPointError as exc:
        raise ValueError("Newton interpolation overflowed; check the node and evaluation ranges.") from exc
    return values, coeff


def cubic_spline(x, y, points, boundary_condition="not-a-knot"):
    """Evaluate a cubic spline after sorting nodes into increasing x order."""
    x, y = _validate(x, y)
    order = np.argsort(x)
    if boundary_condition not in {"natural", "not-a-knot", "clamped"}:
        raise ValueError("Spline boundary condition must be natural, not-a-knot, or clamped.")
    kwargs = {"bc_type": boundary_condition}
    spline = CubicSpline(x[order], y[order], **kwargs)
    points = _validate_points(points)
    values = spline(points)
    if not np.all(np.isfinite(values)):
        raise ValueError("Spline evaluation produced a non-finite result; check the requested point.")
    return values


def cubic_spline_details(x, y, boundary_condition="not-a-knot"):
    """Return spline coefficients and interval metadata alongside the SciPy spline."""
    x, y = _validate(x, y)
    if boundary_condition not in {"natural", "not-a-knot", "clamped"}:
        raise ValueError("Spline boundary condition must be natural, not-a-knot, or clamped.")
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    spline = CubicSpline(xs, ys, bc_type=boundary_condition)
    return {
        "x": xs,
        "y": ys,
        "boundary_condition": boundary_condition,
        "coefficients": spline.c,
        "interval_left": xs[:-1],
        "interval_right": xs[1:],
        "spline": spline,
    }


def polynomial_fit(x, y, degree, points=None):
    """Fit a degree-limited polynomial; NumPy returns coefficients in descending powers."""
    x, y = _validate(x, y)
    if (
        not isinstance(degree, (int, np.integer))
        or isinstance(degree, (bool, np.bool_))
        or degree < 0
        or degree >= len(x)
    ):
        raise ValueError("Degree must be a non-negative integer less than number of points.")
    evaluation_points = x if points is None else _validate_points(points)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            coeff = np.polyfit(x, y, degree)
            values = np.polyval(coeff, evaluation_points)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("Polynomial fitting failed because the data scale is numerically unstable.") from exc
    if not np.all(np.isfinite(coeff)) or not np.all(np.isfinite(values)):
        raise ValueError("Polynomial fitting produced non-finite coefficients or values.")
    return coeff, values

