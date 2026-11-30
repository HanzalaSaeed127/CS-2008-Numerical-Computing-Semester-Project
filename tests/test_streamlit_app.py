"""Smoke tests for retained Streamlit calculator routes and graph rendering."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

_APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


_PAGE_CASES = [
    ("Bisection", "Root finding", None),
    ("Newton–Raphson", "Root finding", None),
    ("Secant", "Root finding", None),
    ("Fixed-point", "Root finding", None),
    ("Interpolation", "Interpolation & fitting", None),
    ("Hermite interpolation", "Interpolation & fitting", None),
    ("Polynomial fit", "Interpolation & fitting", None),
    ("Curve fitting", "Interpolation & fitting", None),
    ("Numerical integration", "Integration", "Midpoint"),
    ("Numerical integration", "Integration", "Trapezoidal"),
    ("Numerical integration", "Integration", "Simpson 1/3"),
    ("Numerical integration", "Integration", "Simpson 3/8"),
    ("Numerical integration", "Integration", "Newton–Cotes"),
    ("Numerical integration", "Integration", "Gauss–Legendre"),
    ("Finite differences", "Differentiation & ODE", None),
    ("ODE solvers", "Differentiation & ODE", None),
    ("Linear systems", "Linear algebra", None),
    ("Factorizations", "Linear algebra", None),
    ("Iterative solvers", "Linear algebra", None),
    ("Condition number", "Linear algebra", None),
    ("Least squares", "Approximation", None),
    ("QR / Gram–Schmidt / SVD", "Approximation", None),
    ("Eigenvalues", "Eigenvalues", None),
    ("Computer arithmetic", "Arithmetic", None),
    ("Error analysis", "Arithmetic", None),
    ("Rounding & truncation", "Arithmetic", None),
    ("IEEE 754", "Arithmetic", None),
    ("Graph Setting", "Root finding", None),
    ("Method comparison", "Root finding", None),
    ("Integration comparison", "Integration", "Midpoint"),
    ("ODE comparison", "Differentiation & ODE", None),
]

_BUTTON_KEYS = {
    "Hermite interpolation": "hermite_run",
    "Finite differences": "difference_run",
    "Linear systems": "linear_system_solve",
    "Least squares": "Least squares_run",
    "QR / Gram–Schmidt / SVD": "QR / Gram–Schmidt / SVD_run",
    "Graph Setting": "graphing_plot",
    "Method comparison": "compare_methods",
}
_BUTTON_LABELS = {
    "Interpolation": "Run method",
    "Polynomial fit": "Run method",
    "Curve fitting": "Fit curve",
    "ODE solvers": "Run method",
    "Factorizations": "Factor",
    "Iterative solvers": "Solve",
    "Condition number": "Analyze conditioning",
    "Eigenvalues": "Compute",
    "Computer arithmetic": "Compute",
    "Error analysis": "Analyze",
    "Rounding & truncation": "Compare",
    "IEEE 754": "Inspect",
}


def test_every_retained_streamlit_route_runs_without_uncaught_errors():
    """Run each retained method page using its default valid inputs."""
    for page, section, integration_method in _PAGE_CASES:
        app = AppTest.from_file(_APP_PATH, default_timeout=20)
        app.session_state["selected_page"] = page
        app.session_state["selected_section"] = section
        if integration_method:
            app.session_state["integration_method"] = integration_method
        app.run()
        assert not app.exception, f"{page} raised: {[item.message for item in app.exception]}"
        if page in {"Integration comparison", "ODE comparison"}:
            continue
        if page in {"Bisection", "Newton–Raphson", "Secant", "Fixed-point"}:
            button = next(item for item in app.button if item.key == f"{page}_run")
        elif page == "Numerical integration":
            button = next(item for item in app.button if item.key == "integration_run")
        elif page in _BUTTON_KEYS:
            button = next(item for item in app.button if item.key == _BUTTON_KEYS[page])
        elif page in _BUTTON_LABELS:
            button = next(item for item in app.button if item.label == _BUTTON_LABELS[page])
        else:
            continue
        button.click().run()
        assert not app.exception, f"{page} calculation raised: {[item.message for item in app.exception]}"


def test_graph_page_uses_configured_theme_and_displays_invalid_regions_as_gaps():
    """Verify the configured chart theme, immediate Plotly output, and invalid-sample warning."""
    app = AppTest.from_file(_APP_PATH, default_timeout=20)
    app.session_state["selected_page"] = "Graph Setting"
    app.session_state["selected_section"] = "Root finding"
    app.run()
    app.text_input(key="graphing_f_value").set_value("1/x")
    app.button(key="graphing_plot").click().run()

    assert not app.exception
    charts = app.get("plotly_chart")
    assert len(charts) == 1
    assert charts[0].proto.theme == "streamlit"
    warnings = [item.value for item in app.warning]
    assert any("masked sample" in warning for warning in warnings)
    spec = json.loads(charts[0].proto.spec)
    assert spec["layout"]["plot_bgcolor"] == "#0C112A"
    assert spec["layout"]["paper_bgcolor"] == "#151E37"
    assert len(spec["frames"]) > 0


def test_hermite_page_uses_the_required_default_table_and_displays_expected_polynomial():
    """Verify the editable default data, expected value, and expanded final polynomial."""
    app = AppTest.from_file(_APP_PATH, default_timeout=20)
    app.session_state["selected_page"] = "Hermite interpolation"
    app.session_state["selected_section"] = "Interpolation & fitting"
    app.run()
    table = next(item for item in app.get("dataframe") if item.key == "hermite_table")
    assert table.value.to_dict("list") == {
        "x": [0.0, 1.0],
        "f(x)": [1.0, 2.0],
        "f'(x)": [0.0, 3.0],
    }

    app.button(key="hermite_run").click().run()
    assert not app.exception
    formulas = [item.value for item in app.latex]
    assert any("H(0.5)" in formula and "1.125" in formula for formula in formulas)
    assert any("H(x) = x^{3} + 1" in formula for formula in formulas)


def test_gauss_forward_interpolation_shows_work_answer_and_graph():
    """Verify labeled inputs, the interpolation result, calculations, and plotted curve."""
    app = AppTest.from_file(_APP_PATH, default_timeout=20)
    app.session_state["selected_page"] = "Interpolation"
    app.session_state["selected_section"] = "Interpolation & fitting"
    app.run()
    app.selectbox(key="interpolation_method").set_value("Gauss Forward Interpolation").run()

    data = next(item for item in app.get("dataframe") if item.key == "gauss_forward_points")
    assert list(data.value.columns) == ["x", "y"]
    assert app.selectbox(key="interpolation_method").options == [
        "Lagrange", "Newton divided difference", "Cubic spline", "Gauss Forward Interpolation",
    ]

    app.text_input(key="interpolation_points").set_value("1.5").run()
    app.button(key="interpolation_run").click().run()
    assert not app.exception
    assert any("P(1.5)" in formula and "3.25" in formula for formula in [item.value for item in app.latex])
    assert any(item.label == "Step size h" and item.value == "1" for item in app.metric)
    assert len(app.get("plotly_chart")) == 1
    assert any("Complete finite-difference table" in item.value for item in app.markdown)


def test_differentiation_menu_contains_only_the_two_retained_methods():
    """Keep retired stencils and their comparison controls out of the interface."""
    app = AppTest.from_file(_APP_PATH, default_timeout=20)
    app.session_state["selected_page"] = "Finite differences"
    app.session_state["selected_section"] = "Differentiation & ODE"
    app.run()
    assert app.selectbox(key="difference_scheme").options == [
        "Forward Difference", "Central Second Derivative",
    ]
    assert not any(item.label == "Compare two methods" for item in app.button)


def test_navigation_contains_only_the_retained_ode_and_eigenvalue_choices():
    """Lock the user-facing method menus to the retained method set."""
    app = AppTest.from_file(_APP_PATH, default_timeout=20)
    app.run()
    selectors = {item.key: item.options for item in app.selectbox}
    assert "method_Optimization" not in selectors
    assert selectors["method_Differentiation & ODE"] == [
        "Choose method...", "Finite differences", "ODE solvers",
    ]
    assert selectors["method_Eigenvalues"] == ["Choose method...", "Eigenvalues"]

    app.session_state["selected_page"] = "ODE solvers"
    app.session_state["selected_section"] = "Differentiation & ODE"
    app.run()
    assert next(item for item in app.selectbox if item.key == "ode_method").options == ["RK2 Midpoint"]

    app.session_state["selected_page"] = "Eigenvalues"
    app.session_state["selected_section"] = "Eigenvalues"
    app.run()
    assert next(item for item in app.selectbox if item.key == "eigenvalue_method").options == [
        "Direct eigenvalue and eigenvector computation",
    ]
