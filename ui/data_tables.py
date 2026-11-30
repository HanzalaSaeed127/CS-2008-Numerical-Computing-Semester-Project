"""Reusable Streamlit editors for numeric point sets, matrices, and vectors."""
from __future__ import annotations

import pandas as pd
import numpy as np
import streamlit as st


def points_editor(
    key="points",
    default=None,
    x_label="x",
    y_label="y",
    caption="Enter data points: x is the input/independent value and y is its measured or known output.",
):
    """Edit paired x/y data and return its columns as two numeric NumPy arrays."""
    if default is None:
        default = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 2.0, 5.0, 10.0]})
    st.caption(caption)
    value = st.data_editor(
        default, num_rows="dynamic", width="stretch", key=key,
        column_config={"x": st.column_config.NumberColumn(x_label, required=True),
                       "y": st.column_config.NumberColumn(y_label, required=True)},
    )
    if value.isna().any().any():
        raise ValueError("Complete every x and y cell before calculating.")
    if len(value) < 2:
        raise ValueError("Enter at least two data points.")
    try:
        points = value[["x", "y"]].to_numpy(dtype=float).T
    except (TypeError, ValueError) as exc:
        raise ValueError("Data-point x and y entries must be numeric.") from exc
    if not points.size or not np.isfinite(points).all():
        raise ValueError("Data-point x and y entries must be finite numbers.")
    return points


def matrix_editor(key="matrix", default=None):
    """Edit a numeric matrix and reject empty, incomplete, or nonnumeric cells."""
    if default is None:
        default = pd.DataFrame([[4.0, 1.0], [2.0, 3.0]], columns=["Column 1", "Column 2"])
    st.caption("Enter numeric matrix entries. Each row is a matrix row and each column is a matrix column.")
    value = st.data_editor(default, num_rows="dynamic", width="stretch", key=key)
    if value.empty or value.isna().any().any():
        raise ValueError("Complete every matrix cell before calculating.")
    try:
        matrix = value.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Matrix cells must be numeric.") from exc
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("A matrix must contain at least one row and one column.")
    if not np.isfinite(matrix).all():
        raise ValueError("Matrix entries must be finite numbers.")
    return matrix


def vector_editor(key="vector", default=None):
    """Edit one numeric column and return it as a one-dimensional array."""
    if default is None:
        default = pd.DataFrame({"b": [1.0, 2.0]})
    st.caption("Enter one numeric value per row; the values must align with the rows of the corresponding matrix.")
    value = st.data_editor(default, num_rows="dynamic", width="stretch", key=key)
    if value.empty or value.isna().any().any():
        raise ValueError("Complete every vector cell before calculating.")
    try:
        vector = value.iloc[:, 0].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Vector entries must be numeric.") from exc
    if not np.isfinite(vector).all():
        raise ValueError("Vector entries must be finite numbers.")
    return vector
