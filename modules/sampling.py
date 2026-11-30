"""Numerical sampling helpers for plots and interval validation."""
from __future__ import annotations

import numpy as np


def evaluate_function_samples(function, points):
    """Evaluate scalar samples independently so invalid regions can become visible gaps."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 1 or not np.all(np.isfinite(points)):
        raise ValueError("Sample points must be a finite one-dimensional array.")

    values = np.full(points.shape, np.nan, dtype=float)
    for index, point in enumerate(points):
        try:
            with np.errstate(all="raise"):
                value = np.asarray(function(float(point)), dtype=float)
            if value.ndim == 0 and np.isfinite(value):
                values[index] = float(value)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, FloatingPointError):
            continue
    return values, int(np.count_nonzero(~np.isfinite(values)))


def vertical_asymptote_edges(values):
    """Find likely vertical-asymptote crossings without flagging ordinary zero crossings."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(values) < 3 or finite.size < 3:
        return []

    typical_magnitude = float(np.median(np.abs(finite)))
    threshold = max(8 * typical_magnitude, np.finfo(float).tiny)
    edges = []
    for index, (left, right) in enumerate(zip(values[:-1], values[1:])):
        if not np.isfinite(left) or not np.isfinite(right):
            continue
        if np.signbit(left) != np.signbit(right) and min(abs(left), abs(right)) > threshold:
            edges.append(index)

    spike_threshold = max(50 * typical_magnitude, np.finfo(float).tiny)
    for index in range(1, len(values) - 1):
        left, value, right = values[index - 1:index + 2]
        if not np.all(np.isfinite([left, value, right])):
            continue
        if abs(value) > spike_threshold and abs(value) > 20 * max(abs(left), abs(right), np.finfo(float).tiny):
            edges.extend((index - 1, index))
    return sorted(set(edges))
