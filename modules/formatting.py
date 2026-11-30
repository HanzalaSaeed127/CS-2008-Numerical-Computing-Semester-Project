"""Consistent display formatting for numerical results."""
from __future__ import annotations

import numpy as np
import pandas as pd


def format_number(value, precision=8, scientific=False):
    """Format display text only; the numeric value used in calculations is unchanged."""
    if isinstance(value, (float, np.floating, int, np.integer)):
        value = float(value)
        if not np.isfinite(value):
            return str(value)
        if scientific:
            return f"{value:.{precision}e}"
        if value != 0 and (abs(value) >= 10**precision or abs(value) < 10**-4):
            return f"{value:.{precision}e}"
        return f"{value:.{precision}f}".rstrip("0").rstrip(".")
    return str(value)


def format_dataframe(frame, precision=8, scientific=False):
    """Copy a result table and format numeric cells for readable display."""
    result = frame.copy()
    for column in result.columns:
        if pd.api.types.is_numeric_dtype(result[column]):
            result[column] = result[column].map(lambda value: format_number(value, precision, scientific))
    return result


def matrix_latex(matrix, precision=8):
    """Render a numeric vector or matrix as a LaTeX bmatrix."""
    rows = [
        " & ".join(format_number(value, precision) for value in row)
        for row in np.asarray(matrix)
    ]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def final_answer_latex(quantity, value, precision=8, scientific=False):
    """Build a compact approximate-equality statement for Streamlit's LaTeX renderer."""
    formatted = format_number(value, precision, scientific)
    return rf"{quantity} \approx {formatted}"


def polynomial_latex(coefficients, variable="x", precision=8):
    """Render NumPy's descending-power coefficients as a human-readable polynomial."""
    coeffs = np.asarray(coefficients, dtype=float).ravel()
    terms = []
    degree = len(coeffs) - 1
    for index, coefficient in enumerate(coeffs):
        power = degree - index
        if abs(coefficient) < 10 ** (-precision):
            continue
        magnitude = format_number(abs(coefficient), precision)
        sign = "-" if coefficient < 0 else "+"
        if power == 0:
            term = magnitude
        elif power == 1:
            term = f"{'' if abs(coefficient) == 1 else magnitude}{variable}"
        else:
            term = f"{'' if abs(coefficient) == 1 else magnitude}{variable}^{{{power}}}"
        if not terms:
            terms.append(("-" if coefficient < 0 else "") + term)
        else:
            terms.append(f" {sign} {term}")
    return "P(" + variable + ") = " + ("".join(terms) if terms else "0")
