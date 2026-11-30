"""Fit and evaluate linear, exponential, logarithmic, and power curve models."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
import warnings


# Each model uses parameters (a,b), with the equation interpreted below.
_MODELS = {
    "Linear": lambda x, a, b: a * x + b,
    "Exponential": lambda x, a, b: a * np.exp(b * x),
    "Logarithmic": lambda x, a, b: a * np.log(x) + b,
    "Power": lambda x, a, b: a * np.power(x, b),
}


def evaluate_curve(model, x, parameters):
    """Evaluate one supported model using its two fitted parameters."""
    if model not in _MODELS:
        raise ValueError(f"Unknown curve model: {model}.")
    x = np.asarray(x, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(parameters)):
        raise ValueError("Curve-fitting inputs and parameters must contain finite numbers.")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = np.asarray(_MODELS[model](x, *parameters), dtype=float)
    except FloatingPointError as exc:
        raise ValueError(f"{model} curve evaluation overflowed or left its real-valued domain.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{model} curve evaluation produced non-finite values.")
    return result


def fit_curve(x, y, model):
    """Fit model parameters on the original data scale and report residual diagnostics."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 3:
        raise ValueError("Curve fitting requires at least three matching one-dimensional data points.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Curve-fitting data must contain only finite numbers.")
    if len(np.unique(x)) < 3:
        raise ValueError("Curve fitting requires at least three distinct x values.")
    if model not in _MODELS:
        raise ValueError(f"Unknown curve model: {model}.")

    if model == "Exponential":
        if np.any(y <= 0):
            raise ValueError("Exponential fitting requires positive y values.")
        slope, intercept = np.polyfit(x, np.log(y), 1)
        initial = (np.exp(intercept), slope)
    elif model == "Logarithmic":
        if np.any(x <= 0):
            raise ValueError("Logarithmic fitting requires positive x values.")
        initial = np.polyfit(np.log(x), y, 1)
    elif model == "Power":
        if np.any(x <= 0) or np.any(y <= 0):
            raise ValueError("Power fitting requires positive x and y values.")
        exponent, log_scale = np.polyfit(np.log(x), np.log(y), 1)
        initial = (np.exp(log_scale), exponent)
    else:
        initial = np.polyfit(x, y, 1)

    # Transformed least squares gives curve_fit a useful initial parameter estimate.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            parameters, _ = curve_fit(_MODELS[model], x, y, p0=initial, maxfev=20000)
    except (RuntimeError, ValueError, RuntimeWarning, FloatingPointError) as exc:
        raise ValueError(f"{model} curve fitting failed: {exc}") from exc

    fitted = evaluate_curve(model, x, parameters)
    residuals = y - fitted
    total_variation = np.sum((y - np.mean(y)) ** 2)
    r_squared = None if total_variation == 0 else float(1 - np.sum(residuals**2) / total_variation)
    return {
        "parameters": parameters,
        "fitted": fitted,
        "residuals": residuals,
        "r_squared": r_squared,
    }

