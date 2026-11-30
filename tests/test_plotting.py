"""Tests for safe function plotting and persistent Plotly animation styling."""
import numpy as np
import pytest

from modules.expression_parser import make_function
from modules.plotting import (
    PLOT_BACKGROUND,
    PAPER_BACKGROUND,
    break_discontinuities,
    evaluate_function_samples,
    themed_plot,
)


@pytest.mark.parametrize(
    ("expression", "lower", "upper", "expected_invalid"),
    [
        ("sin(x)", -3.0, 3.0, False),
        ("x^2", -3.0, 3.0, False),
        ("exp(-x)", -3.0, 3.0, False),
        ("1/x", -2.0, 2.0, True),
        ("ln(x)", -2.0, 2.0, True),
        ("sqrt(x)", -2.0, 2.0, True),
    ],
)
def test_function_samples_mask_only_undefined_regions(expression, lower, upper, expected_invalid):
    """Keep valid samples while marking real-domain failures as visible gaps."""
    points = np.linspace(lower, upper, 401)
    values, invalid_count = evaluate_function_samples(make_function(expression), points)
    assert (invalid_count > 0) is expected_invalid
    assert np.isfinite(values).any()
    if expected_invalid:
        assert np.isnan(values).any()


def test_tangent_poles_and_off_grid_reciprocal_poles_are_broken():
    """Avoid joining a graph through asymptotes even when no sample equals the pole."""
    tangent_x = np.linspace(-2.0, 2.0, 401)
    tangent_y, invalid = evaluate_function_samples(make_function("tan(x)"), tangent_x)
    tangent_gaps, masked = break_discontinuities(tangent_y)
    assert invalid == 0
    assert masked > 0
    assert np.isnan(tangent_gaps).any()

    reciprocal_x = np.linspace(-1.0, 1.0, 400)
    reciprocal_y, invalid = evaluate_function_samples(make_function("1/(x-0.1234)"), reciprocal_x)
    reciprocal_gaps, masked = break_discontinuities(reciprocal_y)
    assert invalid == 0
    assert masked > 0
    assert np.isnan(reciprocal_gaps).any()


def test_themed_figure_is_visible_before_draw_and_animation_ends_on_full_curve():
    """Check graph colors, fixed axes, visible markers, and complete final frame."""
    x = np.linspace(-2.0, 2.0, 101)
    y = x**2
    scatter = (np.array([-1.0, 1.0]), np.array([1.0, 1.0]))
    figure = themed_plot(x, y, "Polynomial", scatter=scatter)

    assert len(figure.data[0].x) == len(x)
    assert len(figure.data[0].y) == len(y)
    assert len(figure.data) == 2
    assert figure.data[1].mode == "markers"
    assert figure.layout.plot_bgcolor == PLOT_BACKGROUND
    assert figure.layout.paper_bgcolor == PAPER_BACKGROUND
    assert tuple(figure.layout.xaxis.range) == pytest.approx((-2.0, 2.0))
    assert figure.layout.yaxis.range[0] < np.min(y)
    assert figure.layout.yaxis.range[1] > np.max(y)

    assert figure.frames
    final_frame = figure.frames[-1]
    assert len(final_frame.data[0].x) == len(x)
    assert len(final_frame.data[0].y) == len(y)
    assert len(final_frame.data[1].x) == len(scatter[0])
    assert final_frame.data[1].marker.size == figure.data[1].marker.size
    draw = figure.layout.updatemenus[0].buttons[0]
    assert draw.method == "animate"
    assert draw.args[0] is None
    assert draw.args[1]["fromcurrent"] is True
    assert draw.args[1]["frame"]["redraw"] is True


def test_graph_rejects_an_interval_with_no_finite_values():
    """Avoid returning an empty success-shaped graph for wholly undefined inputs."""
    with pytest.raises(ValueError, match="No finite function values"):
        themed_plot([0.0, 1.0], [np.nan, np.nan], "Undefined")
