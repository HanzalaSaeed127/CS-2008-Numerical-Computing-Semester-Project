"""Thin, clearly named wrappers around SciPy's bounded and multivariable optimizers."""
from scipy.optimize import minimize, minimize_scalar
import numpy as np


def bounded_minimize(fn, a, b, tol=1e-8):
    """Minimize a scalar objective on [a,b] with SciPy's bounded algorithm."""
    a, b, tol = float(a), float(b), float(tol)
    if not np.isfinite([a, b, tol]).all() or tol <= 0 or b <= a:
        raise ValueError("Upper bound must exceed lower bound and parameters must be finite and positive.")
    return minimize_scalar(fn, bounds=(a, b), method="bounded", options={"xatol": tol})


def multivariable_minimize(fn, initial, method="BFGS", tol=1e-8):
    """Run SciPy's selected multivariable optimizer from the supplied initial vector."""
    return minimize(fn, initial, method=method, tol=tol)


def make_multivariable_function(expression):
    """Parse an objective expression as a callable of x and y."""
    from .expression_parser import make_function
    return make_function(expression, ("x", "y"))
