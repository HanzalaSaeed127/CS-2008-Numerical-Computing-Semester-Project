"""Gauss forward interpolation using a central finite-difference table."""
from __future__ import annotations

from math import factorial

import numpy as np


def gauss_forward(x, y, points):
    """Evaluate the Gauss forward central-difference interpolant and return its work."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("Gauss forward interpolation needs at least two matching x nodes and f(x) values.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Gauss forward data must contain only finite numbers.")

    points = np.asarray(points, dtype=float)
    if points.ndim > 1 or not np.all(np.isfinite(points)):
        raise ValueError("Evaluation points must be finite scalar values or a one-dimensional list.")
    points = np.atleast_1d(points)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            spacing = np.diff(x)
            if not np.all(np.isfinite(spacing)):
                raise ValueError("Gauss forward node spacing must be finite.")
            h = float(spacing[0])
            if h == 0 or not (np.all(spacing > 0) or np.all(spacing < 0)):
                raise ValueError("Gauss forward nodes must be distinct and in strictly increasing or decreasing order.")
            spacing_tolerance = 1e-12 * max(1.0, abs(h))
            if not np.allclose(spacing, h, rtol=1e-9, atol=spacing_tolerance):
                raise ValueError("Gauss forward interpolation requires equally spaced x nodes.")

            differences = [y.copy()]
            while differences[-1].size > 1:
                differences.append(np.diff(differences[-1]))

            center = (x.size - 1) // 2
            x0 = float(x[center])
            u = (points - x0) / h
            values = np.full(points.shape, y[center], dtype=float)
            terms = [[] for _ in points]

            for order in range(1, x.size):
                difference_index = center - order // 2
                factor = u.copy()
                factor_text = "u"
                for position in range(1, order):
                    offset = -((position + 1) // 2) if position % 2 else position // 2
                    factor *= u + offset
                    factor_text += f"(u {'-' if offset < 0 else '+'} {abs(offset)})"

                coefficient = factor / factorial(order)
                difference = differences[order][difference_index]
                contribution = coefficient * difference
                values += contribution
                for point_index in range(points.size):
                    terms[point_index].append({
                        "order": order,
                        "factor": factor_text,
                        "difference": float(difference),
                        "difference_x": float(x[difference_index]),
                        "coefficient": float(coefficient[point_index]),
                        "contribution": float(contribution[point_index]),
                    })

            table = np.full((x.size, x.size), np.nan, dtype=float)
            for order, column in enumerate(differences):
                table[:column.size, order] = column
    except FloatingPointError as exc:
        raise ValueError("Gauss forward interpolation overflowed; check the data and evaluation ranges.") from exc

    if not np.all(np.isfinite(values)):
        raise ValueError("Gauss forward interpolation produced a non-finite result.")
    return {
        "values": values,
        "h": h,
        "x0": x0,
        "center_index": center,
        "u": u,
        "difference_table": table,
        "terms": terms,
    }
