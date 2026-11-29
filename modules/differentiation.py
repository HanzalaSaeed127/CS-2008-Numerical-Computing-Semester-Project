"""Finite-difference estimates for first and second derivatives."""
import numpy as np


def finite_difference(fn, x, h, scheme="central"):
    """Evaluate the explicitly selected stencil without substituting another scheme."""
    x, h = float(x), float(h)
    if not np.isfinite([x, h]).all() or h <= 0:
        raise ValueError("Point and step size must be finite and step size positive.")
    if scheme == "forward": return (fn(x + h) - fn(x)) / h
    if scheme == "backward": return (fn(x) - fn(x - h)) / h
    if scheme in {"3-point forward", "three-point forward"}:
        return (-3 * fn(x) + 4 * fn(x + h) - fn(x + 2 * h)) / (2 * h)
    if scheme in {"3-point backward", "three-point backward"}:
        return (3 * fn(x) - 4 * fn(x - h) + fn(x - 2 * h)) / (2 * h)
    if scheme in {"5-point central", "five-point central"}:
        return (fn(x - 2*h) - 8*fn(x-h) + 8*fn(x+h) - fn(x+2*h)) / (12*h)
    if scheme == "second": return (fn(x + h) - 2 * fn(x) + fn(x - h)) / h**2
    if scheme == "central": return (fn(x + h) - fn(x - h)) / (2 * h)
    raise ValueError("Unknown finite-difference scheme.")

