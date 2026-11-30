"""Hermite interpolation using repeated-node Newton divided differences."""
from __future__ import annotations

import numpy as np


def hermite_interpolation(x, y, derivatives, points):
    """Construct and evaluate the Hermite polynomial."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    derivatives = np.asarray(derivatives, dtype=float)
    points = np.asarray(points, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or derivatives.ndim != 1:
        raise ValueError("x, f(x), and f'(x) must be one-dimensional arrays.")
    if len(x) != len(y) or len(x) != len(derivatives):
        raise ValueError("x, f(x), and f'(x) must contain the same number of values.")
    if len(x) < 1:
        raise ValueError("Enter at least one Hermite data point.")
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(derivatives))
        and np.all(np.isfinite(points))
    ):
        raise ValueError("Hermite data points and evaluation values must be finite.")
    if len(np.unique(x)) != len(x):
        raise ValueError("Hermite independent nodes x_i must be distinct.")
    if points.ndim > 1:
        raise ValueError("Evaluation points must be a one-dimensional list or scalar.")

    nodes = np.repeat(x, 2)
    repeated_values = np.repeat(y, 2)
    table = np.full((len(nodes), len(nodes)), np.nan)
    table[:, 0] = repeated_values

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i in range(len(nodes)):
                if i > 0 and nodes[i] == nodes[i - 1]:
                    table[i, 1] = derivatives[i // 2]
                elif i > 0:
                    table[i, 1] = (table[i, 0] - table[i - 1, 0]) / (nodes[i] - nodes[i - 1])

            for column in range(2, len(nodes)):
                for i in range(column, len(nodes)):
                    denominator = nodes[i] - nodes[i - column]
                    if denominator == 0:
                        raise ValueError("Repeated-node divided differences cannot continue at duplicate nodes.")
                    table[i, column] = (table[i, column - 1] - table[i - 1, column - 1]) / denominator
    except FloatingPointError as exc:
        raise ValueError("Hermite divided differences overflowed; check the input data scale.") from exc

    coefficients = np.array([table[i, i] for i in range(len(nodes))])

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            evaluation = np.zeros_like(points, dtype=float)
            for i in range(len(coefficients) - 1, -1, -1):
                evaluation = coefficients[i] + (points - nodes[i]) * evaluation
    except FloatingPointError as exc:
        raise ValueError("Hermite evaluation overflowed; check the node and evaluation ranges.") from exc
    if evaluation.ndim == 0:
        evaluation = np.asarray([float(evaluation)])
    if not np.all(np.isfinite(evaluation)):
        raise ValueError("Hermite evaluation produced a non-finite result.")
    polynomial = np.zeros(1)
    basis = np.array([1.0])
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i, coefficient in enumerate(coefficients):
                polynomial = np.polynomial.polynomial.polyadd(
                    polynomial,
                    coefficient * basis,
                )
                if i + 1 < len(nodes):
                    basis = np.polynomial.polynomial.polymul(
                        basis,
                        np.array([-nodes[i], 1.0]),
                    )
    except FloatingPointError as exc:
        raise ValueError("Hermite polynomial coefficients overflowed; check the input data scale.") from exc
    polynomial_coefficients = polynomial[::-1]
    if not np.all(np.isfinite(polynomial_coefficients)):
        raise ValueError("Hermite polynomial coefficients are non-finite; check the input data scale.")
    return {
        "nodes": nodes,
        "table": table[:, :len(nodes) + 1],
        "coefficients": coefficients,
        "values": evaluation,
        "derivatives": derivatives,
        "x": x,
        "y": y,
        "polynomial_coefficients": polynomial_coefficients,
    }
