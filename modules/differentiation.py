"""Finite-difference estimates for first and second derivatives."""
import numpy as np


def finite_difference(fn, x, h, scheme="forward"):
    """Evaluate either the forward first derivative or central second derivative."""
    x, h = float(x), float(h)
    if not np.isfinite([x, h]).all() or h <= 0:
        raise ValueError("Point and step size must be finite and step size positive.")
    if scheme in {"forward", "Forward Difference"}: return (fn(x + h) - fn(x)) / h
    if scheme in {"second", "Central Second Derivative"}:
        return (fn(x + h) - 2 * fn(x) + fn(x - h)) / h**2
    raise ValueError("Unknown finite-difference scheme.")

