"""Shared plotting helpers for safely sampling functions and styling Plotly figures."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .sampling import evaluate_function_samples, vertical_asymptote_edges


PLOT_BACKGROUND = "#0C112A"
PAPER_BACKGROUND = "#151E37"
PLOT_TEXT = "#EAF0FF"
PRIMARY_CURVE = "#5DE5CB"
SECONDARY_CURVE = "#FFB86B"
GRID_COLOR = "rgba(151,168,230,.16)"


def apply_plot_theme(figure, xlabel=None, ylabel=None, x_range=None, y_range=None):
    """Apply the shared dark theme, axis visibility, grid, and optional fixed ranges."""
    figure.update_layout(
        paper_bgcolor=PAPER_BACKGROUND,
        plot_bgcolor=PLOT_BACKGROUND,
        font={"color": PLOT_TEXT},
        legend={"font": {"color": PLOT_TEXT}},
    )
    axis_style = {
        "gridcolor": GRID_COLOR,
        "zerolinecolor": "#91A8FF",
        "zerolinewidth": 2,
        "showline": True,
        "linecolor": "rgba(151,168,230,.5)",
        "tickfont": {"color": PLOT_TEXT},
    }
    figure.update_xaxes(title_text=xlabel, **axis_style)
    figure.update_yaxes(title_text=ylabel, **axis_style)
    if x_range is not None:
        figure.update_xaxes(range=x_range)
    if y_range is not None:
        figure.update_yaxes(range=y_range)
    return figure


def break_discontinuities(values):
    """Return a copy with likely-asymptote neighborhoods masked and their count."""
    result = np.asarray(values, dtype=float).copy()
    masked = set()
    for edge in vertical_asymptote_edges(result):
        masked.update((edge, edge + 1))
    if masked:
        result[list(masked)] = np.nan
    return result, len(masked)


def themed_plot(
    x,
    y,
    title,
    xlabel="x",
    ylabel="y",
    scatter=None,
    marker_labels=None,
    x_range=None,
    y_range=None,
    animation_duration_ms=1000,
):
    """Build a styled, immediately visible Plotly graph with a repeatable Draw animation."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size == 0:
        raise ValueError("Graph x and y values must be non-empty one-dimensional arrays of equal length.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Graph x values must be finite.")
    y, _ = break_discontinuities(y)
    if not np.any(np.isfinite(y)):
        raise ValueError("No finite function values are available to graph.")

    if scatter is not None:
        scatter_x, scatter_y = (np.asarray(values, dtype=float) for values in scatter)
        if scatter_x.ndim != 1 or scatter_y.ndim != 1 or scatter_x.shape != scatter_y.shape:
            raise ValueError("Graph data-point x and y values must have matching one-dimensional shapes.")
        if not np.all(np.isfinite(scatter_x)) or not np.all(np.isfinite(scatter_y)):
            raise ValueError("Graph data points must contain only finite numbers.")
        scatter = (scatter_x, scatter_y)

    if x_range is None:
        x_range = (float(np.min(x)), float(np.max(x)))
        if x_range[0] == x_range[1]:
            x_range = (x_range[0] - 1, x_range[1] + 1)
    if y_range is None:
        finite_y = y[np.isfinite(y)]
        y_min, y_max = float(np.min(finite_y)), float(np.max(finite_y))
        padding = 0.05 * (y_max - y_min) if y_max > y_min else max(abs(y_min) * 0.05, 1.0)
        y_range = (y_min - padding, y_max + padding)

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name="Computed",
        connectgaps=False, line={"color": PRIMARY_CURVE, "width": 3},
    ))
    if scatter is not None:
        figure.add_trace(go.Scatter(
            x=scatter[0], y=scatter[1],
            mode="markers+text" if marker_labels else "markers",
            text=marker_labels, textposition="top center",
            name="Roots" if marker_labels else "Data",
            marker={"color": SECONDARY_CURVE, "size": 10},
        ))

    frame_indices = np.unique(np.linspace(1, len(x), min(31, len(x)), dtype=int))
    frame_indices = [int(index) for index in frame_indices if index > 0]
    figure.frames = [
        go.Frame(
            data=[
                go.Scatter(
                    x=x[:index], y=y[:index], mode="lines", connectgaps=False,
                    line={"color": PRIMARY_CURVE, "width": 3},
                ),
                *(
                    [go.Scatter(
                        x=scatter[0], y=scatter[1],
                        mode="markers+text" if marker_labels else "markers",
                        text=marker_labels, textposition="top center",
                        marker={"color": SECONDARY_CURVE, "size": 10},
                    )]
                    if scatter is not None else []
                ),
            ],
            traces=list(range(2 if scatter is not None else 1)),
            name=str(index),
        )
        for index in frame_indices
    ]
    figure.update_layout(
        title=title,
        hovermode="x unified",
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.01,
            "xanchor": "left",
            "y": 1.16,
            "buttons": [{
                "label": "▶ Draw",
                "method": "animate",
                "args": [None, {
                    "frame": {
                        "duration": animation_duration_ms / max(1, len(frame_indices)),
                        "redraw": True,
                        "easing": "linear",
                    },
                    "transition": {"duration": 0},
                    "fromcurrent": True,
                }],
            }],
        }],
    )
    return apply_plot_theme(figure, xlabel, ylabel, x_range, y_range)
