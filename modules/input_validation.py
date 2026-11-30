"""Reusable parsers for comma-separated numeric input."""
from __future__ import annotations

import numpy as np


def parse_numbers(text, name="values"):
    """Parse comma/semicolon-separated finite values and reject missing entries."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Enter at least one value for {name}.")
    tokens = [value.strip() for value in text.replace(";", ",").split(",")]
    if any(not token for token in tokens):
        raise ValueError(f"{name} contains an empty value; enter one number per separator.")
    try:
        values = np.asarray([float(value) for value in tokens], dtype=float)
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers.") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite numerical values, not NaN or infinity.")
    return values


def parse_matrix(text):
    """Parse a finite matrix with comma-separated entries and one row per line."""
    if not isinstance(text, str):
        raise ValueError("Matrix input must be text with one comma-separated row per line.")
    lines = [row for row in text.splitlines() if row.strip()]
    if not lines:
        raise ValueError("Enter at least one matrix row.")
    rows = []
    for row_number, line in enumerate(lines, start=1):
        entries = [value.strip() for value in line.split(",")]
        if any(not entry for entry in entries):
            raise ValueError(f"Matrix row {row_number} contains a missing entry.")
        try:
            rows.append([float(entry) for entry in entries])
        except ValueError as exc:
            raise ValueError(f"Matrix row {row_number} contains a nonnumeric entry.") from exc
    if len({len(row) for row in rows}) != 1:
        raise ValueError("Matrix rows must have equal length; every row needs the same number of entries.")
    matrix = np.asarray(rows, dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix entries must be finite numbers, not NaN or infinity.")
    return matrix
