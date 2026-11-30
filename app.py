"""Numerica's Streamlit interface: shared widgets, page routing, and result views."""
from __future__ import annotations

import sys

if __name__ == "__main__" and "streamlit" not in sys.modules:
    import hashlib
    import subprocess
    from pathlib import Path

    project_root = Path(__file__).resolve().parent
    venv_dir = project_root / ".venv"
    venv_python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    requirements = project_root / "requirements.txt"
    requirements_marker = venv_dir / ".requirements.sha256"

    if not venv_python.exists():
        print("Creating the project virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    requirements_hash = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not requirements_marker.exists() or requirements_marker.read_text().strip() != requirements_hash:
        print("Installing project dependencies...")
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "-r", str(requirements)],
            check=True,
        )
        requirements_marker.write_text(requirements_hash)

    print("Starting Numerica in your browser...")
    raise SystemExit(
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
            ],
            cwd=project_root,
        ).returncode
    )

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import sympy as sp

from modules.expression_parser import ExpressionError, make_function, derivative
from modules.roots import bisection, fixed_point, newton, secant
from modules.interpolation import lagrange, newton_divided_difference, cubic_spline, polynomial_fit
from modules.hermite import hermite_interpolation
from modules.gauss_forward import gauss_forward
from modules.input_validation import parse_matrix, parse_numbers
from modules.curve_fitting import fit_curve, evaluate_curve
from modules.integration import midpoint, trapezoidal, simpson, simpson_three_eighths, gaussian, newton_cotes
from modules.differentiation import finite_difference
from modules.ode_solvers import solve_ode
from modules.linear_algebra import (
    cholesky, condition_number, gaussian_elimination_report,
    iterative_solve, lu_factor_pivoted, parse_linear_system,
    solve_cholesky_factors, solve_lu_factors, lu_factor_complete, solve_lu_complete,
)
from modules.approximation import solve_least_squares
from modules.eigenvalues import eig
from modules.arithmetic_errors import (
    error_metrics,
    floating_point_operation,
    ieee754,
    machine_info,
    rounding_demo,
    round_significant_digits,
)
from modules.formatting import (
    format_number,
    format_dataframe,
    matrix_latex,
    final_answer_latex,
    polynomial_latex,
)
from modules.plotting import apply_plot_theme, break_discontinuities, evaluate_function_samples, themed_plot
from ui.equation_editor import equation_editor
from ui.data_tables import points_editor, matrix_editor, vector_editor


st.set_page_config(page_title="Numerica", page_icon="∑", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
/* Keep the navy-and-turquoise theme readable while reducing motion when requested. */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
@keyframes ambient-glow { 0%, 100% { opacity:.55; transform:scale(1); } 50% { opacity:.8; transform:scale(1.08); } }
@keyframes reveal-on-scroll { from { opacity:0; transform:translateY(16px) scale(.985); } to { opacity:1; transform:translateY(0) scale(1); } }
@keyframes page-drop { 0% { opacity:0; transform:translateY(-28px) scale(.985); filter:blur(3px); } 65% { opacity:1; transform:translateY(4px) scale(1.002); filter:blur(0); } 100% { opacity:1; transform:translateY(0) scale(1); } }
html, body, [class*="css"] { font-family: Inter, sans-serif; }
[data-testid="stAppViewContainer"] { background: radial-gradient(circle at 78% 8%, rgba(86,76,210,.28), transparent 28rem), radial-gradient(circle at 18% 82%, rgba(34,190,187,.12), transparent 24rem), #080b1c; color:#eef3ff; }
[data-testid="stHeader"] { background:rgba(8,11,28,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,rgba(13,20,48,.96),rgba(8,12,30,.98)); border-right:1px solid rgba(135,154,255,.16); }
[data-testid="stSidebar"] * { color:#e7edff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:10px; transition:background .2s ease, transform .2s ease; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(91,224,205,.12); transform:translateX(4px); }
.main .block-container { padding-top:1rem; padding-bottom:1rem; animation:page-drop .55s cubic-bezier(.22,.8,.24,1) both; transform-origin:top center; }
[data-testid="stVerticalBlock"] { gap:.55rem; }
[data-testid="stHorizontalBlock"] { gap:.75rem; }
.hero { position:relative; overflow:hidden; background:linear-gradient(120deg,rgba(20,33,78,.92),rgba(54,48,143,.78)); border:1px solid rgba(136,161,255,.35); box-shadow:0 12px 40px rgba(34,27,105,.34), inset 0 1px rgba(255,255,255,.12); color:white; padding:1rem 1.8rem; border-radius:16px; margin-bottom:.7rem; animation:reveal-on-scroll .7s ease both; }
.hero::after { content:""; position:absolute; width:15rem; height:15rem; right:-5rem; top:-9rem; border-radius:50%; background:rgba(102,238,218,.22); filter:blur(20px); animation:ambient-glow 6s ease-in-out infinite; }
.hero h1 { position:relative; z-index:1; margin:0; font-size:2rem; letter-spacing:.02em; } .hero p { position:relative; z-index:1; color:#cbd8ff; margin:.25rem 0 0; }
.main h1, .main h2, .main h3 { margin-top:.35rem; margin-bottom:.2rem; }
.main [data-testid="stCaptionContainer"] { margin-bottom:.1rem; }
.main [data-testid="stWidgetLabel"] { margin-bottom:.1rem; }
.main [data-testid="stMarkdownContainer"], .main [data-testid="stDataFrame"], .main [data-testid="stMetric"] { animation:reveal-on-scroll .55s ease both; animation-timeline:view(); animation-range:entry 0% cover 18%; }
.card, div[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(26,35,75,.78),rgba(17,21,52,.78)); border:1px solid rgba(136,161,255,.22); border-radius:14px; padding:1rem 1.2rem; box-shadow:0 8px 26px rgba(2,5,20,.22), inset 0 1px rgba(255,255,255,.06); }
.input-panel, .result-panel { background:rgba(15,21,51,.58); border:1px solid rgba(136,161,255,.2); border-radius:14px; padding:.45rem .7rem .2rem; }
.result-panel { background:linear-gradient(145deg,rgba(26,35,75,.72),rgba(17,21,52,.62)); }
div[data-testid="stMetric"] { padding:12px; transition:transform .25s ease, box-shadow .25s ease, border-color .25s ease; }
div[data-testid="stMetric"]:hover { transform:translateY(-4px) scale(1.02); border-color:rgba(94,235,211,.62); box-shadow:0 12px 30px rgba(19,174,166,.18); }
.muted { color:#aab8df; font-size:.9rem; }
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div { background:rgba(30,34,65,.82) !important; border-color:rgba(142,157,221,.26) !important; color:#f0f4ff !important; transition:transform .2s ease, border-color .2s ease, box-shadow .2s ease; }
input:focus, textarea:focus, [data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within { border-color:#62e8d1 !important; box-shadow:0 0 0 1px #62e8d1, 0 0 18px rgba(98,232,209,.16) !important; }
input:hover, textarea:hover, [data-baseweb="select"] > div:hover, [data-baseweb="input"] > div:hover { transform:scale(1.008); }
button[kind="primary"] { background:linear-gradient(110deg,#16aa9d,#5de5cb); border:0; color:#071827; font-weight:700; box-shadow:0 5px 18px rgba(53,220,195,.2); transition:transform .2s ease, box-shadow .2s ease; }
button[kind="primary"]:hover { transform:translateY(-2px) scale(1.025); box-shadow:0 9px 24px rgba(53,220,195,.35); }
button:not([kind="primary"]) { transition:transform .2s ease, border-color .2s ease; }
button:not([kind="primary"]):hover { transform:translateY(-1px); border-color:#62e8d1 !important; }
[data-testid="stExpander"] { background:rgba(20,27,60,.58); border:1px solid rgba(136,161,255,.2); border-radius:12px; }
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
}
</style>""", unsafe_allow_html=True)

DISPLAY_PRECISION = {"4 decimals": 4, "6 decimals": 6, "8 decimals": 8, "10 decimals": 10, "Scientific": 8}
precision_mode = st.sidebar.selectbox("Display precision", list(DISPLAY_PRECISION), index=2)
DISPLAY_DIGITS = DISPLAY_PRECISION[precision_mode]

def system_variable_names(size):
    """Give matrix columns readable variable names for displayed linear systems."""
    common_names = ("x", "y", "z")
    return tuple(
        common_names[index] if index < len(common_names) else f"x{index + 1}"
        for index in range(size)
    )


def linear_system_input(page, default_matrix, default_rhs, default_equations, include_rhs=True):
    """Offer equation or matrix entry and return A, b, and the unknown names."""
    input_mode = st.radio(
        "How would you like to enter the system?",
        ["Equations", "Matrices"],
        index=1,
        horizontal=True,
        key=f"{page}_input_mode",
    )
    if input_mode == "Equations":
        equation_text = st.text_area(
            "Linear equations (one per line)",
            value=default_equations,
            help="Use one linear equation per line, such as 2x + y = 5. Variables are detected automatically.",
            key=f"{page}_equations",
        )
        A, b, variables = parse_linear_system(equation_text)
        st.markdown("#### Converted system: A x = b")
        st.caption(
            "A = coefficient matrix, x = unknown values, and b = right-hand-side values."
        )
        matrix_col, unknown_col, rhs_col = st.columns(3)
        matrix_col.markdown("**A — coefficients**")
        matrix_col.dataframe(
            pd.DataFrame(A, columns=variables, index=[f"Equation {i + 1}" for i in range(len(b))]),
            hide_index=False,
            width="stretch",
        )
        unknown_col.markdown("**x — unknowns**")
        unknown_col.dataframe(
            pd.DataFrame({"Unknown": variables}),
            hide_index=True,
            width="stretch",
        )
        rhs_col.markdown("**b — right-hand side**")
        rhs_col.dataframe(
            pd.DataFrame({"b": b}, index=[f"Equation {i + 1}" for i in range(len(b))]),
            hide_index=False,
            width="stretch",
        )
        if not include_rhs:
            st.info("Condition number depends only on A; b is shown for completeness and is not used.")
    else:
        st.subheader("Coefficient matrix A")
        st.caption("Each row is one equation and each column is a variable coefficient. Enter one matching b value per equation.")
        A = matrix_editor(key=f"{page}_matrix", default=default_matrix)
        variables = system_variable_names(A.shape[1])
        b = None
        if include_rhs:
            st.subheader("Right-hand-side vector b")
            st.caption("The values on the right side of the system A x = b.")
            b = vector_editor(key=f"{page}_vector", default=default_rhs)
    if include_rhs and b is not None and len(b) != A.shape[0]:
        raise ValueError(
            f"Dimension mismatch: matrix A has {A.shape[0]} equation row(s), "
            f"but vector b has {len(b)} value(s). Enter one b value per row."
        )
    return A, b, variables


def show_error(exc):
    """Present expected input/calculation errors without a success-shaped fallback."""
    message = str(exc)
    st.error(f"Error: {message}")
    st.caption(f"Cause: The calculation cannot continue because {message[0].lower() + message[1:]}")
    st.info("How to correct it: Update the named expression, value, or method setting above, then run the calculation again. Your other inputs are preserved.")

def plot_xy(x, y, title, xlabel="x", ylabel="y", scatter=None):
    """Render a shared interactive plot, optionally overlaying input or comparison points."""
    x, y = np.asarray(x), np.asarray(y)
    figure = themed_plot(x, y, title, xlabel, ylabel, scatter)
    st.plotly_chart(figure, width="stretch", theme="streamlit", config={"displaylogo": False})

def root_convergence_plot(histories):
    """Compare iteration histories while retaining each method's own error metric."""
    figure = go.Figure()
    colors = ["#5de5cb", "#ffb86b"]
    for index, (method, history) in enumerate(histories):
        iterations = [row["iteration"] for row in history]
        errors = [max(abs(row["error"]), 1e-16) for row in history]
        figure.add_trace(go.Scatter(
            x=iterations, y=errors, mode="lines+markers", name=method,
            line={"color": colors[index % len(colors)], "width": 3},
        ))
    figure.update_layout(
        title="Error by iteration",
        yaxis_type="log",
        hovermode="x unified",
        margin={"l": 55, "r": 20, "t": 55, "b": 45},
        legend={"title": {"text": "Method"}},
    )
    return apply_plot_theme(figure, "Iteration", "Error")

def result_table(rows):
    """Show a precision-formatted table and let the reader download the same rows as CSV."""
    frame = pd.DataFrame(rows)
    display = format_dataframe(frame, DISPLAY_DIGITS, precision_mode == "Scientific")
    st.dataframe(display, width="stretch", height=min(260, 38 + len(display) * 35), hide_index=True)
    st.download_button("Download CSV", display.to_csv(index=False), "numerica-results.csv", "text/csv")

def explanation(title, body):
    """Place method background information in a collapsible panel."""
    with st.expander(f"About {title}"):
        st.markdown(body)

def comparison_button(key):
    """Keep a comparison panel open or closed across Streamlit reruns."""
    state_key = f"show_{key}_comparison"
    if state_key not in st.session_state:
        st.session_state[state_key] = False
    if not st.session_state[state_key]:
        if st.button("Compare two methods", key=f"{key}_show_comparison"):
            st.session_state[state_key] = True
            st.rerun()
        return False
    if st.button("Hide comparison", key=f"{key}_hide_comparison"):
        st.session_state[state_key] = False
        st.rerun()
    return True

def solve_root_method(method_name, fn, expression, lo, hi, tolerance, max_iter, fixed_expression=None):
    """Run one root solver using shared comparison settings and explicit fixed-point g(x)."""
    if method_name == "Bisection":
        return bisection(fn, lo, hi, tolerance, max_iter)
    if method_name == "Newton–Raphson":
        return newton(fn, (lo + hi) / 2, tolerance, max_iter, derivative(expression))
    if method_name == "Secant":
        return secant(fn, lo, hi, tolerance, max_iter)
    if fixed_expression is None:
        fixed_expression = "(x + 2)^(1/3)"
    fixed_fn = make_function(fixed_expression)
    return fixed_point(fixed_fn, (lo + hi) / 2, tolerance, max_iter, fn)

def render_root_comparison():
    """Render the inline root-method comparison controls and their computed results."""
    if "show_root_comparison" not in st.session_state:
        st.session_state.show_root_comparison = False
    if not st.session_state.show_root_comparison:
        if st.button("Compare two methods", type="secondary", key="show_comparison_button"):
            st.session_state.show_root_comparison = True
            st.rerun()
        return

    with st.container(border=True):
        st.markdown("## Compare two methods")
        close_left, close_right = st.columns([6, 1])
        close_right.button("Hide comparison", key="hide_comparison_button",
                           on_click=lambda: st.session_state.update(show_root_comparison=False))
        st.info("Choose two methods in the upper panels. The single lower panel compares their results.")
        method_left, method_right = st.columns(2)
        available_methods = ["Bisection", "Newton–Raphson", "Secant", "Fixed-point"]
        method_a = method_left.selectbox("Method 1", available_methods, key="inline_method_a")
        method_b = method_right.selectbox("Method 2", available_methods, index=1, key="inline_method_b")
        st.divider()
        st.markdown("### Shared equation and settings")
        expression, parsed = equation_editor(
            "Comparison f(x)", "x^3 - x - 2", key="inline_comparison_f",
            examples=["x^3 - x - 2", "cos(x) - x", "x^2 - 2"],
        )
        setting_left, setting_mid, setting_right = st.columns(3)
        lo = setting_left.number_input("Left endpoint", value=1.0, key="inline_comparison_lo")
        hi = setting_mid.number_input("Right endpoint", value=2.0, key="inline_comparison_hi")
        reference = setting_right.number_input("Reference root", value=1.5213797068, format="%.10f", key="inline_comparison_reference")
        tolerance = st.number_input("Convergence tolerance — ε", min_value=1e-14, value=1e-8, format="%.1e", key="inline_comparison_tol")
        max_iter = st.number_input("Maximum number of iterations — N", min_value=1, value=100, key="inline_comparison_iter")
        fixed_expression, fixed_parsed = equation_editor(
            "Fixed-point function — g(x)",
            "(x + 2)^(1/3)",
            key="inline_comparison_g",
            examples=["(x + 2)^(1/3)", "cos(x)", "(x + 2)/3"],
        )
        st.caption("Use a fixed-point function appropriate for the equation. For convergence near a fixed point, |g′(x)| < 1 is the usual local condition.")
        if st.button("Compare both methods", type="primary", key="inline_compare_button"):
            if parsed is None or fixed_parsed is None:
                st.stop()
            if method_a == method_b:
                raise ValueError("Choose two different methods to compare.")
            if lo >= hi:
                raise ValueError("Left endpoint must be smaller than right endpoint.")
            fn = make_function(expression)
            results = []
            histories = []
            for method_name in (method_a, method_b):
                outcome = solve_root_method(method_name, fn, expression, lo, hi, tolerance, int(max_iter), fixed_expression)
                histories.append((method_name, outcome.iterations))
                absolute_error = abs(outcome.root - reference)
                relative_error = absolute_error / abs(reference) if reference else None
                results.append({
                    "method": method_name, "root": outcome.root, "iterations": len(outcome.iterations),
                    "absolute error": absolute_error,
                    "relative error (%)": None if relative_error is None else relative_error * 100,
                    "status": "Converged" if outcome.converged else "Not converged",
                })
            st.divider()
            st.markdown("### Comparison results")
            result_table(results)
            st.plotly_chart(
                root_convergence_plot(histories),
                width="stretch", theme="streamlit", config={"displaylogo": False},
            )
            st.caption("Each line shows how the method's error changes over its iterations. Lower values indicate a closer approximation.")

# Each sidebar section maps a display label to a calculator page or selectable variant.
st.sidebar.markdown("## NUMERICA")
sections = {
    "Root finding": ["Bisection", "Newton–Raphson", "Secant", "Fixed-point"],
    "Interpolation & fitting": ["Interpolation", "Hermite interpolation", "Polynomial fit", "Curve fitting"],
    "Integration": ["Midpoint", "Trapezoidal", "Simpson 1/3", "Simpson 3/8", "Newton–Cotes", "Gauss–Legendre"],
    "Differentiation & ODE": ["Finite differences", "ODE solvers"],
    "Linear algebra": ["Linear systems", "Factorizations", "Iterative solvers", "Condition number"],
    "Approximation": ["Least squares", "QR / Gram–Schmidt / SVD"],
    "Eigenvalues": ["Eigenvalues"],
    "Arithmetic": ["Computer arithmetic", "Error analysis", "Rounding & truncation", "IEEE 754"],
}
section_pages = {"Integration": "Numerical integration"}
def sync_integration_method():
    """Keep the integration selector and its parent category in sync."""
    st.session_state.method_Integration = st.session_state.integration_method

def select_section_method(section):
    """Update the active page and category when a sidebar method is selected."""
    selected = st.session_state[f"method_{section}"]
    if selected == "Choose method...":
        return
    st.session_state.selected_section = section
    st.session_state.selected_page = section_pages.get(section, selected)
    if section == "Integration":
        st.session_state.integration_method = selected
    st.session_state.pop("page_override", None)

st.sidebar.markdown("### Select Method")
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Bisection"
if "selected_section" not in st.session_state:
    st.session_state.selected_section = "Root finding"
if "integration_method" not in st.session_state:
    st.session_state.integration_method = "Midpoint"
for section, methods in sections.items():
    st.sidebar.markdown(f"**{section}**")
    active_method = (
        st.session_state.integration_method
        if section == "Integration"
        and st.session_state.integration_method in methods
        and st.session_state.selected_page == "Numerical integration"
        and st.session_state.selected_section == "Integration"
        else (
            st.session_state.selected_page
            if st.session_state.selected_section == section
            and st.session_state.selected_page in methods
            else None
        )
    )
    options = ["Choose method...", *methods]
    active_index = options.index(active_method) if active_method in options else 0
    st.session_state[f"method_{section}"] = options[active_index]
    st.sidebar.selectbox(
        f"{section} method", options,
        key=f"method_{section}", on_change=select_section_method, args=(section,),
    )
if st.sidebar.button("Reset all inputs", type="secondary", key="reset_all_inputs"):
    st.session_state.clear()
    st.rerun()
if st.sidebar.button("Graph Setting", type="secondary", key="graph_settings_button"):
    st.session_state.page_override = "Graph Setting"
    st.rerun()
page = st.session_state.get("page_override", st.session_state.selected_page)
st.sidebar.markdown("---")

st.markdown('<div class="hero"><h1>Numerica</h1></div>', unsafe_allow_html=True)

try:
    # Every branch below renders one calculator page; numerical work stays in modules/.
    if page == "Graph Setting":
        # This page plots only after explicit user action so expression errors stay visible.
        st.header("Graph Setting")
        st.caption("Configure the graph view, then press Plot. The complete curve is shown immediately; use Draw to animate it.")
        expression, parsed = equation_editor("f(x)", "sin(x) * exp(-x/4)", key="graphing_f",
                                              examples=["sin(x) * exp(-x/4)", "x^2 - 2x", "exp(-x^2)"])
        left, right = st.columns(2)
        lo = left.number_input("Start x", value=-10.0, key="graphing_lo")
        hi = right.number_input("End x", value=10.0, key="graphing_hi")
        y_left, y_right = st.columns(2)
        auto_y = st.checkbox("Automatic y-axis range", value=True, key="graphing_auto_y")
        y_min = y_left.number_input("Minimum y", value=-10.0, disabled=auto_y, key="graphing_y_min")
        y_max = y_right.number_input("Maximum y", value=10.0, disabled=auto_y, key="graphing_y_max")
        points = st.slider("Plot resolution", min_value=100, max_value=1000, value=400, step=50)
        if st.button("Plot", type="primary", key="graphing_plot"):
            if parsed is None:
                st.stop()
            if lo >= hi:
                raise ValueError("Start x must be smaller than end x.")
            if not auto_y and y_min >= y_max:
                raise ValueError("Minimum y must be smaller than maximum y.")
            grid = np.linspace(lo, hi, points)
            values, invalid_count = evaluate_function_samples(make_function(expression), grid)
            values, discontinuity_count = break_discontinuities(values)
            if not np.any(np.isfinite(values)):
                st.warning("No finite values were found in this plotting interval. Choose a domain where the function is defined.")
            else:
                st.plotly_chart(themed_plot(
                    grid, values, "Function plot",
                    x_range=(lo, hi), y_range=None if auto_y else (y_min, y_max),
                    animation_duration_ms=1000,
                ), width="stretch", theme="streamlit", config={"displaylogo": False})
                skipped = invalid_count + discontinuity_count
                if skipped:
                    st.warning(
                        f"The graph contains {skipped} masked sample(s) near undefined values or a likely vertical asymptote; "
                        "the curve is broken there rather than connected across the gap."
                    )
            st.caption("Use the left-aligned ▶ Draw control above the chart to animate the curve.")
        explanation("Graph Setting", "Set a wider x range or choose a manual y range to avoid excessive zoom. Plotly's interactive zoom remains available after drawing.")

    elif page == "Method comparison":
        # Shared settings let users compare different root algorithms on one equation.
        st.header("Method comparison")
        st.caption("Choose two methods to compare for the same equation.")
        expression, parsed = equation_editor("f(x)", "x^3 - x - 2", key="comparison_f",
                                              examples=["x^3 - x - 2", "cos(x) - x", "x^2 - 2"])
        available_methods = ["Bisection", "Newton–Raphson", "Secant", "Fixed-point"]
        method_left, method_right = st.columns(2)
        method_a = method_left.selectbox("Method 1", available_methods, key="comparison_method_a")
        method_b = method_right.selectbox("Method 2", available_methods, index=1, key="comparison_method_b")
        c1, c2, c3 = st.columns(3)
        lo = c1.number_input("Left endpoint", value=1.0, key="comparison_lo")
        hi = c2.number_input("Right endpoint", value=2.0, key="comparison_hi")
        reference = c3.number_input("Reference root", value=1.5213797068, format="%.10f")
        tolerance = st.number_input("Tolerance", min_value=1e-14, value=1e-8, format="%.1e", key="comparison_tol")
        max_iter = st.number_input("Maximum iterations", min_value=1, value=100, key="comparison_iter")
        if st.button("Compare methods", type="primary", key="compare_methods"):
            if parsed is None:
                st.stop()
            if method_a == method_b:
                raise ValueError("Choose two different methods to compare.")
            fn = make_function(expression)
            results = []
            histories = []
            for method_name in (method_a, method_b):
                if method_name == "Bisection":
                    outcome = bisection(fn, lo, hi, tolerance, int(max_iter))
                elif method_name == "Newton–Raphson":
                    outcome = newton(fn, (lo + hi) / 2, tolerance, int(max_iter), derivative(expression))
                elif method_name == "Secant":
                    outcome = secant(fn, lo, hi, tolerance, int(max_iter))
                else:
                    fixed_function = lambda x: x - fn(x)
                    outcome = fixed_point(fixed_function, (lo + hi) / 2, tolerance, int(max_iter), fn)
                histories.append((method_name, outcome.iterations))
                absolute_error = abs(outcome.root - reference)
                relative_error = absolute_error / abs(reference) if reference else None
                results.append({
                    "method": method_name, "root": outcome.root, "iterations": len(outcome.iterations),
                    "absolute error": absolute_error,
                    "relative error (%)": None if relative_error is None else relative_error * 100,
                    "status": "Converged" if outcome.converged else "Not converged",
                })
            result_table(results)
            st.info("Relative error is measured against the reference root you entered.")
            st.plotly_chart(root_convergence_plot(histories),
                            width="stretch", theme="streamlit", config={"displaylogo": False})
            st.caption("Each line shows how the method's error changes over its iterations. Lower values indicate a closer approximation.")
        explanation("Method comparison", "Use the same equation and interval for both methods. Enter a known root if you want to compare the errors.")

    elif page in {"Bisection", "Newton–Raphson", "Secant", "Fixed-point"}:
        # Root methods share the equation and tolerance controls but keep method-specific starts.
        st.header(page); st.caption("Enter an equation, set the parameters, and run the method.")
        input_col, result_col = st.columns([1, 1.35], gap="large")
        with input_col:
            with st.container(border=True):
                expression, parsed = equation_editor("f(x)", "x^3 - x - 2", key=f"{page}_f", examples=["x^3 - x - 2", "sin(x) - x/2", "2x + 3"])
                tol = st.number_input("Convergence tolerance — ε", min_value=1e-14, value=1e-8, format="%.1e", key=f"{page}_tol")
                max_iter = st.number_input("Maximum number of iterations — N", min_value=1, value=100, key=f"{page}_max_iter")
                if parsed is None:
                    st.stop()
                fn = make_function(expression)
                if page == "Bisection":
                    a, b = st.columns(2); lo, hi = a.number_input("Lower interval endpoint — a", value=1.0), b.number_input("Upper interval endpoint — b", value=2.0)
                    run_method = st.button("Run method", type="primary", key=f"{page}_run")
                    if run_method: result = bisection(fn, lo, hi, tol, max_iter)
                elif page == "Newton–Raphson":
                    x0 = st.number_input("Initial approximation — x₀", value=1.5)
                    run_method = st.button("Run method", type="primary", key=f"{page}_run")
                    if run_method: result = newton(fn, x0, tol, max_iter, derivative(expression))
                elif page == "Secant":
                    x0, x1 = st.columns(2); a, b = x0.number_input("First initial approximation — x₀", value=1.0), x1.number_input("Second initial approximation — x₁", value=2.0)
                    run_method = st.button("Run method", type="primary", key=f"{page}_run")
                    if run_method: result = secant(fn, a, b, tol, max_iter)
                else:
                    g, g_parsed = equation_editor("g(x)", "(x + 2)^(1/3)", key="fixed_point_g", examples=["(x + 2)^(1/3)", "cos(x)"])
                    if g_parsed is None:
                        st.stop()
                    x0 = st.number_input("Initial approximation — x₀", value=1.0)
                    run_method = st.button("Run method", type="primary", key=f"{page}_run")
                    if run_method: result = fixed_point(make_function(g), x0, tol, max_iter, fn)
        with result_col:
            with st.container(border=True):
                st.subheader("Final Answer")
                if "result" in locals():
                    m1, m2, m3 = st.columns(3)
                    m1.latex(final_answer_latex(r"x", result.root, DISPLAY_DIGITS, precision_mode == "Scientific"))
                    m2.metric("|f(x)|", format_number(abs(result.value), DISPLAY_DIGITS, precision_mode == "Scientific"))
                    m3.metric("Iterations", len(result.iterations))
                    if result.converged:
                        st.success(result.message)
                    else:
                        st.warning(result.message)
                    result_table(result.iterations)
                    if result.iterations:
                        plot_xy([r["iteration"] for r in result.iterations], [r["error"] for r in result.iterations], "Convergence history", "Iteration", "Error")
                else:
                    st.info("Enter the parameters and run the method to see the result here.")
        explanation(page, "Iterative root-finding methods seek an x for which **f(x) = 0**. Convergence is reported only when the requested tolerance is met.")
        render_root_comparison()

    elif page in {"Interpolation", "Hermite interpolation", "Polynomial fit"}:
        # Interpolation evaluates through supplied nodes; polynomial fitting minimizes residuals.
        st.header(page)
        if page == "Hermite interpolation":
            x, y = np.array([0.0, 1.0]), np.array([1.0, 2.0])
        elif page == "Interpolation":
            method = st.selectbox(
                "Interpolation method",
                ["Lagrange", "Newton divided difference", "Cubic spline", "Gauss Forward Interpolation"],
                key="interpolation_method",
            )
            if method == "Gauss Forward Interpolation":
                x, y = points_editor(
                    key="gauss_forward_points",
                    x_label="x node",
                    y_label="f(x)",
                    caption="Enter equally spaced x nodes and their known function values f(x).",
                )
            else:
                x, y = points_editor(key=f"{page}_points")
        else:
            x, y = points_editor(key=f"{page}_points")
        if page == "Hermite interpolation":
            derivative_frame = st.data_editor(
                pd.DataFrame({"x": x, "f(x)": y, "f'(x)": [0.0, 3.0]}),
                num_rows="dynamic",
                width="stretch",
                key="hermite_table",
                column_config={
                    "x": st.column_config.NumberColumn("x", required=True),
                    "f(x)": st.column_config.NumberColumn("f(x)", required=True),
                    "f'(x)": st.column_config.NumberColumn("f'(x)", required=True),
                },
            )
            if derivative_frame.isna().any().any():
                raise ValueError("Missing Hermite derivative value: complete every f'(x) cell.")
            try:
                hx = derivative_frame["x"].to_numpy(dtype=float)
                hy = derivative_frame["f(x)"].to_numpy(dtype=float)
                hprime = derivative_frame["f'(x)"].to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Hermite table entries must be numeric.") from exc
            points_text = st.text_input("Evaluation point or points — x*", "0.5")
            if st.button("Run Hermite interpolation", type="primary", key="hermite_run"):
                evaluation_points = parse_numbers(points_text, "Hermite evaluation points")
                result = hermite_interpolation(hx, hy, hprime, evaluation_points)
                st.subheader("Final Answer")
                for point, value in zip(evaluation_points, result["values"]):
                    st.latex(final_answer_latex(f"H({format_number(point, DISPLAY_DIGITS)})", value, DISPLAY_DIGITS, precision_mode == "Scientific"))
                with st.expander("Show Hermite interpolation work", expanded=True):
                    st.markdown("**Original data points**")
                    st.dataframe(pd.DataFrame({"x": hx, "f(x)": hy, "f'(x)": hprime}), hide_index=True)
                    st.markdown("**Repeated-node sequence**")
                    st.write(result["nodes"])
                    st.markdown("**Hermite divided-difference table**")
                    table = result["table"]
                    labels = ["z"] + [f"Order {i}" for i in range(len(hx) * 2)]
                    st.dataframe(pd.DataFrame(table[:, :], columns=labels[:table.shape[1]]), hide_index=True)
                    st.markdown("**Hermite coefficients**")
                    st.write(result["coefficients"])
                    st.markdown("**Newton-form polynomial**")
                    terms = []
                    for i, coefficient in enumerate(result["coefficients"]):
                        prefix = "H(x) = " if i == 0 else " + "
                        product = "".join(f"(x - {node:.8g})" for node in result["nodes"][:i])
                        terms.append(f"{prefix}{coefficient:.8g}{product}")
                    st.latex("".join(terms))
                    st.markdown("**Expanded Hermite polynomial**")
                    st.latex(
                        polynomial_latex(result["polynomial_coefficients"], "x", DISPLAY_DIGITS)
                        .replace("P(x)", "H(x)", 1)
                    )
                    st.markdown("**Evaluation at requested points**")
                    result_table([{"x": point, "H(x)": value} for point, value in zip(evaluation_points, result["values"])])
                grid = np.linspace(min(hx), max(hx), 300)
                grid_values = hermite_interpolation(hx, hy, hprime, grid)["values"]
                plot_xy(grid, grid_values, "Hermite interpolation polynomial", scatter=(hx, hy))
            explanation("Hermite interpolation", "Hermite interpolation uses both function values and first derivatives. Repeated nodes represent derivative information in the Newton divided-difference table.")
        elif page == "Interpolation":
            spline_boundary = None
            if method == "Cubic spline":
                spline_boundary = st.selectbox(
                    "Spline boundary condition",
                    ["not-a-knot", "natural", "clamped"],
                    key="spline_boundary",
                )
            points = st.text_input(
                "Evaluation points — x*",
                "0, 0.5, 1, 1.5, 2, 2.5, 3",
                key="interpolation_points",
            )
            st.caption("Enter one or more values; interpolation uses the original data points as nodes.")
            if st.button("Run method", type="primary", key="interpolation_run"):
                q = parse_numbers(points, "evaluation points")
                if method == "Lagrange": values = lagrange(x, y, q)
                elif method == "Cubic spline": values = cubic_spline(x, y, q, spline_boundary)
                elif method == "Gauss Forward Interpolation":
                    gauss_result = gauss_forward(x, y, q)
                    values = gauss_result["values"]
                else: values, coeff = newton_divided_difference(x, y, q)
                st.subheader("Final Answer")
                for point, value in zip(q, values):
                    st.latex(final_answer_latex(f"P({format_number(point, DISPLAY_DIGITS)})", value, DISPLAY_DIGITS, precision_mode == "Scientific"))
                result_table([{"x": a, "y": b} for a, b in zip(q, values)])
                if method == "Gauss Forward Interpolation":
                    st.metric("Step size h", format_number(gauss_result["h"], DISPLAY_DIGITS))
                    with st.expander("Gauss forward interpolation calculations", expanded=True):
                        difference_columns = ["f(x)"] + [f"Δ^{order} f" for order in range(1, len(x))]
                        difference_frame = pd.DataFrame(
                            gauss_result["difference_table"],
                            columns=difference_columns,
                        )
                        difference_frame.insert(0, "x node", x)
                        st.markdown("**Complete finite-difference table**")
                        st.dataframe(difference_frame, hide_index=True)
                        st.latex(
                            r"P(x)=f_0+u\Delta f_0+\frac{u(u-1)}{2!}\Delta^2 f_{-1}"
                            r"+\frac{u(u-1)(u+1)}{3!}\Delta^3 f_{-1}+\cdots"
                        )
                        for point, parameter, terms in zip(q, gauss_result["u"], gauss_result["terms"]):
                            st.markdown(f"**At x = {format_number(point, DISPLAY_DIGITS)}**")
                            st.latex(
                                rf"u=\frac{{x-x_0}}{{h}}="
                                rf"\frac{{{format_number(point, DISPLAY_DIGITS)}-"
                                rf"{format_number(gauss_result['x0'], DISPLAY_DIGITS)}}}"
                                rf"{{{format_number(gauss_result['h'], DISPLAY_DIGITS)}}}"
                                rf"={format_number(parameter, DISPLAY_DIGITS)}"
                            )
                            st.dataframe(pd.DataFrame([
                                {
                                    "Order": term["order"],
                                    "Gauss factor": f"{term['factor']}/{term['order']}!",
                                    "Difference at x": term["difference_x"],
                                    "Difference value": term["difference"],
                                    "Coefficient": term["coefficient"],
                                    "Term contribution": term["contribution"],
                                }
                                for term in terms
                            ]), hide_index=True)
                    grid = np.linspace(min(x), max(x), 300)
                    curve = gauss_forward(x, y, grid)["values"]
                    plot_xy(
                        grid,
                        curve,
                        method,
                        scatter=(np.concatenate((x, q)), np.concatenate((y, values))),
                    )
                else:
                    plot_xy(q, values, method, scatter=(x, y))
            explanation("Interpolation", "Interpolation methods estimate values between known data points.")
            if comparison_button("interpolation"):
                st.subheader("Compare interpolation methods")
                compare_a, compare_b = st.columns(2)
                interpolation_methods = [
                    "Lagrange", "Newton divided difference", "Cubic spline",
                    "Gauss Forward Interpolation",
                ]
                method_a = compare_a.selectbox("Method 1", interpolation_methods, key="interpolation_compare_a")
                method_b = compare_b.selectbox("Method 2", interpolation_methods, index=1, key="interpolation_compare_b")
                if st.button("Compare interpolation results", type="primary", key="interpolation_compare_run"):
                    if method_a == method_b:
                        raise ValueError("Choose two different interpolation methods.")
                    q_compare = parse_numbers(points, "evaluation points")
                    outputs = []
                    for candidate in (method_a, method_b):
                        if candidate == "Lagrange":
                            candidate_values = lagrange(x, y, q_compare)
                        elif candidate == "Cubic spline":
                            candidate_values = cubic_spline(x, y, q_compare)
                        elif candidate == "Gauss Forward Interpolation":
                            candidate_values = gauss_forward(x, y, q_compare)["values"]
                        else:
                            candidate_values = newton_divided_difference(x, y, q_compare)[0]
                        outputs.append(candidate_values)
                    result_table([
                        {"x": point, method_a: value_a, method_b: value_b,
                         "absolute difference": abs(value_a - value_b)}
                        for point, value_a, value_b in zip(q_compare, outputs[0], outputs[1])
                    ])
                    plot_xy(q_compare, outputs[0], f"{method_a} vs {method_b}", scatter=(q_compare, outputs[1]))
        else:
            degree = st.number_input("Polynomial degree", min_value=0, max_value=max(0, len(x)-1), value=min(2, len(x)-1))
            if st.button("Run method", type="primary"):
                coeff, values = polynomial_fit(x, y, int(degree)); grid = np.linspace(min(x), max(x), 200)
                st.subheader("Final Answer")
                st.latex(polynomial_latex(coeff, "x", DISPLAY_DIGITS))
                st.metric("Residual norm", f"{np.linalg.norm(values-y):.4g}"); st.code(np.array2string(coeff, precision=6))
                plot_xy(grid, np.polyval(coeff, grid), "Polynomial approximation", scatter=(x, y))
            explanation("Polynomial fit", "Polynomial fitting methods are compared by their approximation residuals.")

    elif page == "Curve fitting":
        # Fit each selected model to measured data and show the equation plus residual metrics.
        st.header(page)
        default_points = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 3.0, 5.0, 8.0]})
        x, y = points_editor(key="curve_fitting_points", default=default_points)
        model = st.selectbox("Curve model", ["Linear", "Exponential", "Logarithmic", "Power"], key="curve_fitting_model")
        if st.button("Fit curve", type="primary"):
            result = fit_curve(x, y, model)
            grid = np.linspace(min(x), max(x), 200)
            a, b = result["parameters"]
            st.subheader("Final Answer")
            if model == "Linear":
                st.latex(rf"\hat{{y}} = {format_number(a, DISPLAY_DIGITS)}x + {format_number(b, DISPLAY_DIGITS)}")
            elif model == "Exponential":
                st.latex(rf"\hat{{y}} = {format_number(a, DISPLAY_DIGITS)}e^{{{format_number(b, DISPLAY_DIGITS)}x}}")
            elif model == "Logarithmic":
                st.latex(rf"\hat{{y}} = {format_number(a, DISPLAY_DIGITS)}\ln(x) + {format_number(b, DISPLAY_DIGITS)}")
            else:
                st.latex(rf"\hat{{y}} = {format_number(a, DISPLAY_DIGITS)}x^{{{format_number(b, DISPLAY_DIGITS)}}}")
            st.write("Parameters (a, b)", result["parameters"])
            st.metric("Residual norm", f"{np.linalg.norm(result['residuals']):.6g}")
            st.metric("R²", "undefined for constant y data" if result["r_squared"] is None else f"{result['r_squared']:.6g}")
            plot_xy(grid, evaluate_curve(model, grid, result["parameters"]), f"{model} curve fit", scatter=(x, y))
        explanation(
            "Curve fitting",
            "Fit linear, exponential, logarithmic, or power models to measured data. "
            "Unlike interpolation, a fitted curve does not need to pass through every data point.",
        )

    elif page in {"Numerical integration", "Integration comparison"}:
        # The selected rule determines whether n means panels or Gauss-Legendre points.
        st.header(page)
        input_col, result_col = st.columns([1, 1.35], gap="large")
        with input_col:
            with st.container(border=True):
                expression, parsed = equation_editor("f(x)", "x^2", key=f"{page}_integrand", examples=["x^2", "sin(x)", "exp(-x^2)"])
                a, b = st.columns(2); lo, hi = a.number_input("Lower integration limit — a", value=0.0), b.number_input("Upper integration limit — b", value=1.0)
                method = st.selectbox(
                    "Integration method",
                    ["Midpoint", "Trapezoidal", "Simpson 1/3", "Simpson 3/8", "Newton–Cotes", "Gauss–Legendre"],
                    key="integration_method",
                    on_change=sync_integration_method,
                )
                n_label = "Number of quadrature points" if method == "Gauss–Legendre" else "Number of subintervals — n"
                n = st.number_input(n_label, min_value=1, value=6)
                run_integration = st.button("Run method", type="primary", key="integration_run")
        if parsed is None:
            st.stop()
        fn = make_function(expression)
        with result_col:
            with st.container(border=True):
                st.subheader("Result")
                if run_integration:
                    n = int(n)
                    if method == "Midpoint": value, nodes = midpoint(fn, lo, hi, n)
                    elif method == "Trapezoidal": value, nodes = trapezoidal(fn, lo, hi, n)
                    elif method == "Simpson 1/3": value, nodes = simpson(fn, lo, hi, n)
                    elif method == "Simpson 3/8": value, nodes = simpson_three_eighths(fn, lo, hi, n)
                    elif method == "Newton–Cotes": value, nodes, _ = newton_cotes(fn, lo, hi, n)
                    else: value, nodes = gaussian(fn, lo, hi, n)
                    st.subheader("Final Answer")
                    st.latex(rf"\int_{{{format_number(lo, DISPLAY_DIGITS)}}}^{{{format_number(hi, DISPLAY_DIGITS)}}} {sp.latex(parsed)}\,dx \approx {format_number(value, DISPLAY_DIGITS, precision_mode == 'Scientific')}")
                    st.metric("Approximate integral", f"{value:.12g}")
                    graph_x = np.linspace(lo, hi, 300)
                    graph_y, invalid_count = evaluate_function_samples(fn, graph_x)
                    graph_y, discontinuity_count = break_discontinuities(graph_y)
                    plot_xy(graph_x, graph_y, "Integrand", scatter=(nodes, fn(nodes)))
                    if invalid_count or discontinuity_count:
                        st.warning("Some integrand samples could not be displayed; undefined regions are shown as gaps.")
                else:
                    st.info("Choose an integration method and run it to see the result here.")
            if page == "Integration comparison":
                rows = []
                for label, compute in [
                    ("Midpoint", midpoint),
                    ("Trapezoidal", trapezoidal),
                    ("Simpson 1/3", simpson),
                    ("Simpson 3/8", simpson_three_eighths),
                    ("Newton–Cotes", newton_cotes),
                    ("Gauss–Legendre", gaussian),
                ]:
                    try:
                        output = compute(fn, lo, hi, int(n))[0]
                        rows.append({"method": label, "estimate": output})
                    except ValueError as exc:
                        rows.append({"method": label, "estimate": str(exc)})
                result_table(rows)
        explanation(method, "Composite rules approximate the area by evaluating the integrand at structured nodes. Simpson's 1/3 rule requires an even number of subintervals; Simpson's 3/8 rule requires a multiple of three.")
        if comparison_button("integration"):
            st.subheader("Compare integration methods")
            compare_a, compare_b = st.columns(2)
            integration_methods = ["Midpoint", "Trapezoidal", "Simpson 1/3", "Simpson 3/8", "Newton–Cotes", "Gauss–Legendre"]
            method_a = compare_a.selectbox("Method 1", integration_methods, key="integration_compare_a")
            method_b = compare_b.selectbox("Method 2", integration_methods, index=1, key="integration_compare_b")
            if st.button("Compare integration results", type="primary", key="integration_compare_run"):
                if method_a == method_b:
                    raise ValueError("Choose two different integration methods.")
                fn_compare = make_function(expression)
                comparison_rows = []
                estimates = []
                for candidate in (method_a, method_b):
                    try:
                        if candidate == "Midpoint": estimate = midpoint(fn_compare, lo, hi, int(n))[0]
                        elif candidate == "Trapezoidal": estimate = trapezoidal(fn_compare, lo, hi, int(n))[0]
                        elif candidate == "Simpson 1/3": estimate = simpson(fn_compare, lo, hi, int(n))[0]
                        elif candidate == "Simpson 3/8": estimate = simpson_three_eighths(fn_compare, lo, hi, int(n))[0]
                        elif candidate == "Newton–Cotes": estimate = newton_cotes(fn_compare, lo, hi, int(n))[0]
                        else: estimate = gaussian(fn_compare, lo, hi, int(n))[0]
                        estimates.append((candidate, estimate))
                        comparison_rows.append({"method": candidate, "estimate": estimate, "status": "Computed"})
                    except ValueError as exc:
                        comparison_rows.append({"method": candidate, "estimate": None, "status": str(exc)})
                result_table(comparison_rows)
                if len(estimates) == 2:
                    difference = abs(estimates[0][1] - estimates[1][1])
                    st.metric("Absolute difference", f"{difference:.6g}")
                    st.metric(
                        "Relative difference (%)",
                        "undefined when both estimates are zero"
                        if max(abs(estimates[0][1]), abs(estimates[1][1])) == 0
                        else f"{difference / max(abs(estimates[0][1]), abs(estimates[1][1])) * 100:.6g}",
                    )

    elif page == "Finite differences":
        st.header(page)
        input_col, result_col = st.columns([1, 1.35], gap="large")
        with input_col:
            with st.container(border=True):
                expression, parsed = equation_editor("f(x)", "sin(x)", key="difference_f", examples=["sin(x)", "x^2", "exp(x)"])
                x, h = st.columns(2); point = x.number_input("Evaluation point — x*", value=1.0); step = h.number_input("Step size — h", value=1e-4, min_value=1e-12, format="%.1e")
                scheme = st.selectbox(
                    "Finite-difference scheme",
                    ["Forward Difference", "Central Second Derivative"],
                    key="difference_scheme",
                )
                run_difference = st.button("Run method", type="primary", key="difference_run")
        if parsed is None:
            st.stop()
        with result_col:
            with st.container(border=True):
                st.subheader("Result")
                if run_difference:
                    scheme_key = "forward" if scheme == "Forward Difference" else "second"
                    value = finite_difference(make_function(expression), point, step, scheme_key)
                    st.subheader("Final Answer")
                    derivative_label = r"f''" if scheme_key == "second" else r"f'"
                    st.latex(rf"{derivative_label}({format_number(point, DISPLAY_DIGITS)}) \approx {format_number(value, DISPLAY_DIGITS, precision_mode == 'Scientific')}")
                else:
                    st.info("Run the method to see the derivative here.")
    elif page in {"ODE solvers", "ODE comparison"}:
        # Fixed-step and adaptive solvers share the initial-value problem and output grid.
        st.header(page); expression, parsed = equation_editor("f(x, y)", "y - x^2 + 1", variables=("x", "y"), key=f"{page}_ode", examples=["y - x^2 + 1", "x + y", "y"])
        if parsed is None:
            st.stop()
        c1, c2 = st.columns(2)
        x0, y0 = c1.number_input("Initial independent variable — x₀", value=0.0), c2.number_input("Initial dependent variable — y₀", value=0.5); xend = c1.number_input("Final independent variable — xₙ", value=2.0); steps = c2.number_input("Number of fixed steps — n", min_value=1, value=20)
        method = st.selectbox("ODE method", ["RK2 Midpoint"], key="ode_method")
        if st.button("Run method", type="primary"):
            fn = make_function(expression, ("x", "y"))
            x, y = solve_ode(fn, x0, y0, xend, int(steps), "RK2")
            st.subheader("Final Answer")
            st.latex(rf"y({format_number(x[-1], DISPLAY_DIGITS)}) \approx {format_number(y[-1], DISPLAY_DIGITS, precision_mode == 'Scientific')}")
            result_table([{"x": a, "y": b} for a, b in zip(x, y)]); plot_xy(x, y, f"{method} solution")
            if page == "ODE comparison":
                st.info("Only RK2 Midpoint remains as a fixed-step ODE method.")
        if comparison_button("ode"):
            st.info("ODE method comparison is unavailable because RK2 Midpoint is the only retained ODE solver.")
    elif page in {"Linear systems", "Factorizations", "Iterative solvers", "Condition number"}:
        # These pages reuse the same equation/matrix input and then apply distinct solvers.
        st.header(page)
        if page == "Linear systems":
            input_mode = st.radio(
                "How would you like to enter the system?",
                ["Equations", "Matrices"],
                horizontal=True,
                key="linear_system_input_mode",
            )
            if input_mode == "Equations":
                equation_text = st.text_area(
                    "Linear equations (one per line)",
                    value="4x + y = 6\nx + 3y = 7",
                    help="Use one linear equation per line, such as 2x + y = 5. Variables are detected automatically.",
                    key="linear_system_equations",
                )
                A, b, variables = parse_linear_system(equation_text)
            else:
                st.caption(
                    "A contains the coefficients of the unknowns; b contains the values "
                    "on the right side of the equations."
                )
                A = matrix_editor(
                    key=f"{page}_matrix",
                    default=pd.DataFrame([[4.0, 1.0], [1.0, 3.0]], columns=["x", "y"]),
                )
                b = vector_editor(
                    key=f"{page}_vector",
                    default=pd.DataFrame({"b": [6.0, 7.0]}),
                )
                variables = system_variable_names(A.shape[1])

            if A.shape[0] != A.shape[1]:
                raise ValueError(
                    f"Linear systems require a square coefficient matrix; A has "
                    f"{A.shape[0]} rows and {A.shape[1]} columns."
                )
            if len(b) != A.shape[0]:
                raise ValueError(
                    f"Dimension mismatch: matrix A has {A.shape[0]} equation row(s), "
                    f"but vector b has {len(b)} value(s). Enter one b value per row."
                )
            st.markdown("#### Converted system: A x = b")
            st.caption(
                "A = coefficient matrix, x = unknown values, and b = right-hand-side values."
            )
            matrix_col, unknown_col, rhs_col = st.columns(3)
            matrix_col.markdown("**A — coefficients**")
            matrix_col.dataframe(
                pd.DataFrame(A, columns=variables, index=[f"Equation {i + 1}" for i in range(len(b))]),
                hide_index=False,
                width="stretch",
            )
            unknown_col.markdown("**x — unknowns**")
            unknown_col.dataframe(
                pd.DataFrame({"Unknown": variables}),
                hide_index=True,
                width="stretch",
            )
            rhs_col.markdown("**b — right-hand side**")
            rhs_col.dataframe(
                pd.DataFrame({"b": b}, index=[f"Equation {i + 1}" for i in range(len(b))]),
                hide_index=False,
                width="stretch",
            )

            pivot_strategy = st.selectbox(
                "Pivoting Strategy",
                ["No Pivoting", "Partial Pivoting", "Complete Pivoting"],
                index=1,
                key="linear_system_pivot",
            )
            if st.button("Solve system", type="primary", key="linear_system_solve"):
                report = gaussian_elimination_report(
                    A, b, pivot_strategy, variables
                )
                solution = report["solution"]
                st.subheader("Final Answer")
                st.latex(r"\mathbf{x} = " + matrix_latex(solution.reshape(-1, 1), precision=DISPLAY_DIGITS))
                st.dataframe(
                    pd.DataFrame({"Unknown": variables, "Value": solution}),
                    hide_index=True,
                    width="stretch",
                )
                st.metric("Residual norm ||Ax - b||₂", f"{np.linalg.norm(A @ solution - b):.3e}")
                with st.expander("Show elimination and back-substitution steps", expanded=True):
                    st.markdown("**Selected pivots**")
                    st.dataframe(pd.DataFrame([
                        {
                            "Pivot value": pivot["value"],
                            "Selected position": pivot["position"],
                            "Active pivot position": pivot["active_position"],
                            "Variable order": ", ".join(pivot["variable_order"]),
                        }
                        for pivot in report["pivots"]
                    ]), hide_index=True)
                    st.markdown("**Row and column interchanges, then elimination multipliers**")
                    if report["operations"]:
                        for operation in report["operations"]:
                            st.write(operation)
                    else:
                        st.write("No row operations were needed.")
                    st.write("Final variable ordering:", report["variable_order"])
                    st.write("Elimination multipliers:", report["multipliers"])
                    for step_number, matrix in enumerate(report["intermediate_matrices"], start=1):
                        variable_order = report["pivots"][step_number - 1]["variable_order"]
                        st.markdown(f"**Updated augmented matrix after pivot {step_number}**")
                        st.dataframe(
                            pd.DataFrame(
                                matrix,
                                columns=[*variable_order, "b"],
                                index=[f"Row {i + 1}" for i in range(len(matrix))],
                            ),
                            width="stretch",
                        )
                    st.markdown("**Final upper-triangular augmented matrix [U | c]**")
                    st.dataframe(
                        pd.DataFrame(
                            report["matrix"],
                            columns=[*report["variable_order"], "b"],
                            index=[f"Row {i + 1}" for i in range(len(report["matrix"]))],
                        ),
                        width="stretch",
                    )
                    st.markdown("**Back substitution**")
                    for step in report["back_substitution"]:
                        st.write(step)
                    st.markdown("**Check in the original equations**")
                    for i, row in enumerate(A):
                        products = [
                            coefficient * value
                            for coefficient, value in zip(row, solution)
                            if coefficient != 0
                        ]
                        substituted = " + ".join(
                            f"({coefficient:.6g})({value:.6g})"
                            for coefficient, value in zip(row, solution)
                            if coefficient != 0
                        ) or "0"
                        evaluated = " + ".join(f"{product:.6g}" for product in products) or "0"
                        st.write(
                            f"{substituted} = {b[i]:.6g}; "
                            f"{evaluated} = {sum(products):.6g}"
                        )
        elif page == "Condition number":
            A, _, _ = linear_system_input(
                page,
                pd.DataFrame([[4.0, 1.0], [2.0, 3.0]], columns=["x", "y"]),
                pd.DataFrame({"b": [1.0, 2.0]}),
                "4x + y = 1\n2x + 3y = 2",
                include_rhs=False,
            )
            st.caption("Condition number of the square matrix A.")
            norm = st.selectbox("Norm", ["2", "1", "inf"], key="condition_norm")
            if st.button("Analyze conditioning", type="primary"):
                norm_value = {"2": None, "1": 1, "inf": np.inf}[norm]
                value = condition_number(A, norm_value)
                st.metric("Condition number", f"{value:.6g}")
                st.info("Large condition numbers indicate that small input perturbations may cause large changes in the solution.")
        elif page == "Factorizations":
            st.caption("LU and Cholesky factor A; Cholesky requires a symmetric positive-definite matrix.")
            A, b, variables = linear_system_input(
                page,
                pd.DataFrame([[2.0, 1.0], [1.0, 3.0]], columns=["x", "y"]),
                pd.DataFrame({"b": [5.0, 6.0]}),
                "2x + y = 5\nx + 3y = 6",
            )
            method = st.selectbox("Factorization", ["LU", "Cholesky"], key="factorization_method")
            pivot_strategy = (
                st.selectbox(
                    "Pivoting Strategy",
                    ["No Pivoting", "Partial Pivoting", "Complete Pivoting"],
                    index=1,
                    key="lu_pivot_strategy",
                )
                if method == "LU"
                else None
            )
            if st.button("Factor", type="primary"):
                if method == "LU":
                    if pivot_strategy == "Complete Pivoting":
                        P, L, U, Q = lu_factor_complete(A)
                        st.write("P", P); st.write("L", L); st.write("U", U); st.write("Q", Q)
                        st.caption("Complete-pivot convention: P A Q = L U, with original solution x = Q z.")
                        permuted_b, intermediate, z, solution = solve_lu_complete(P, L, U, Q, b)
                        reconstruction_error = np.linalg.norm(P @ A @ Q - L @ U)
                        st.metric("Factorization reconstruction error ||PAQ-LU||₂", f"{reconstruction_error:.3e}")
                        st.write("Forward substitution: Ly = Pb =", intermediate)
                        st.write("Back substitution: Uz =", z)
                    else:
                        P, L, U = lu_factor_pivoted(A, pivot_strategy)
                        st.write("P", P); st.write("L", L); st.write("U", U)
                        st.caption("Row-pivot convention: P A = L U.")
                        permuted_b, intermediate, solution = solve_lu_factors(P, L, U, b)
                        reconstruction_error = np.linalg.norm(P @ A - L @ U)
                        st.metric("Factorization reconstruction error ||PA-LU||₂", f"{reconstruction_error:.3e}")
                else:
                    L = cholesky(A)
                    st.write("L", L)
                    st.caption("A = L Lᵀ.")
                    intermediate, solution = solve_cholesky_factors(L, b)

                residual = A @ solution - b
                residual_norm = np.linalg.norm(residual, ord=2)
                residual_tolerance = 1e-10 * max(
                    1.0,
                    np.linalg.norm(A, ord=2) * np.linalg.norm(solution, ord=2)
                    + np.linalg.norm(b, ord=2),
                )
                st.divider()
                st.subheader("Final Answer")
                st.latex(r"A\mathbf{x}=\mathbf{b}")
                st.dataframe(
                    pd.DataFrame({"Unknown": variables, "Value": solution}),
                    hide_index=True,
                    width="stretch",
                )
                st.write("Residual vector r = A x - b:", residual)
                st.metric("Residual norm ||Ax - b||₂", f"{residual_norm:.3e}")
                if residual_norm <= residual_tolerance:
                    st.success(
                        f"Solution verified: residual norm is within tolerance "
                        f"({residual_tolerance:.2e})."
                    )
                else:
                    st.warning(
                        f"Residual norm {residual_norm:.3e} exceeds the numerical "
                        f"tolerance {residual_tolerance:.2e}."
                    )
                with st.expander("Show substitution steps", expanded=True):
                    if method == "LU":
                        st.write("Permutation step: P b =", permuted_b)
                    st.write("Forward substitution result: Y =", intermediate)
                    st.write("Backward substitution result: X =", solution)
        else:
            A, b, variables = linear_system_input(
                page,
                pd.DataFrame([[4.0, 1.0], [2.0, 3.0]], columns=["x", "y"]),
                pd.DataFrame({"b": [1.0, 2.0]}),
                "4x + y = 1\n2x + 3y = 2",
            )
            method = st.selectbox("Iterative method", ["Jacobi", "Gauss-Seidel"], key="iterative_method"); tol = st.number_input("Tolerance", value=1e-8, format="%.1e")
            if st.button("Solve", type="primary"):
                solution, history, converged = iterative_solve(A, b, method, tol)
                st.subheader("Final Answer")
                st.latex(r"\mathbf{x}^{(\mathrm{approx})} = " + matrix_latex(solution.reshape(-1, 1), precision=DISPLAY_DIGITS))
                st.dataframe(
                    pd.DataFrame({"Unknown": variables, "Value": solution}),
                    hide_index=True,
                    width="stretch",
                )
                if converged:
                    st.success("Converged")
                else:
                    st.warning("Not converged")
                result_table(history)
    elif page in {"Least squares", "QR / Gram–Schmidt / SVD"}:
        # Factorization variants expose their factors as well as the fitted coefficients.
        st.header(page)
        st.caption("Approximate b ≈ Ax by finding coefficient values x that minimize ||Ax - b||₂.")
        st.markdown("Rows of A are observations; columns are model terms/features; b contains the observed outputs.")
        st.subheader("Design matrix A")
        A = matrix_editor(
            key=f"{page}_matrix",
            default=pd.DataFrame(
                [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
                columns=["Intercept", "x"],
            ),
        )
        st.subheader("Observed values b")
        b = vector_editor(key=f"{page}_vector", default=pd.DataFrame({"b": [1.0, 2.0, 2.0]}))
        if page == "Least squares":
            method = "Least squares"
        else:
            method = st.selectbox(
                "Approximation method",
                ["QR", "Gram–Schmidt", "SVD"],
                key="approximation_method",
            )
        if st.button("Solve approximation", type="primary", key=f"{page}_run"):
            x, rank, factors = solve_least_squares(A, b, method)
            approximated = A @ x
            residual = b - approximated
            st.subheader("Final Answer")
            st.latex(r"\mathbf{x} \approx " + matrix_latex(x.reshape(-1, 1), precision=DISPLAY_DIGITS))
            st.dataframe(
                pd.DataFrame({
                    "Coefficient": [f"x{i + 1}" for i in range(len(x))],
                    "Value": x,
                }),
                hide_index=True,
                width="stretch",
            )
            metric_col, residual_col = st.columns(2)
            metric_col.metric("Rank of A", rank)
            residual_col.metric("Residual norm ||Ax - b||₂", f"{np.linalg.norm(residual):.3e}")
            st.markdown("#### Observed vs. approximated values")
            result_table([
                {
                    "Observation": i + 1,
                    "Observed b": b[i],
                    "Approximated Ax": approximated[i],
                    "Residual b - Ax": residual[i],
                }
                for i in range(len(b))
            ])
            for name, factor in factors.items():
                st.markdown(f"**{name}**")
                if np.ndim(factor) == 1:
                    factor_frame = pd.DataFrame(
                        {name: factor},
                        index=[f"Component {i + 1}" for i in range(len(factor))],
                    )
                else:
                    factor_frame = pd.DataFrame(
                        factor,
                        index=[f"Row {i + 1}" for i in range(factor.shape[0])],
                        columns=[f"Column {i + 1}" for i in range(factor.shape[1])],
                    )
                st.dataframe(factor_frame, width="stretch")
    elif page == "Eigenvalues":
        # Retained eigenvalue implementation is the direct NumPy eigensolver.
        st.header(page)
        st.caption("Enter a square numeric matrix A. Rows and columns represent the same vector components.")
        A = matrix_editor(
            key="eigen_matrix",
            default=pd.DataFrame(
                [[2.0, 1.0], [1.0, 2.0]],
                columns=["Component 1", "Component 2"],
            ),
        )
        method = st.selectbox("Eigenvalue method", ["Direct eigenvalue and eigenvector computation"], key="eigenvalue_method")
        if st.button("Compute", type="primary"):
            values, vectors = eig(A)
            st.subheader("Final Answer")
            for i, (value, vector) in enumerate(zip(values, vectors.T), start=1):
                st.latex(rf"\lambda_{i} = {value}, \quad v_{i} = " + matrix_latex(vector.reshape(-1, 1), precision=DISPLAY_DIGITS))
            st.write("Eigenvalues", values)
            st.write("Eigenvectors", vectors)
    elif page == "Computer arithmetic":
        # Decimal arithmetic acts as the reference for the selected binary float precision.
        st.header(page)
        left, right = st.columns(2)
        operand_a = left.number_input("First operand — a", value=0.1, format="%.10g")
        operand_b = right.number_input("Second operand — b", value=0.2, format="%.10g")
        operator = st.selectbox("Operation", ["+", "-", "*", "/"], key="arithmetic_operator")
        precision = st.selectbox("Floating-point precision", ["single", "double"], key="arithmetic_precision")
        if st.button("Compute", type="primary"):
            result = floating_point_operation(operand_a, operator, operand_b, precision)
            st.subheader("Final Answer")
            st.latex(rf"{format_number(operand_a, DISPLAY_DIGITS)} {operator} {format_number(operand_b, DISPLAY_DIGITS)} \approx {format_number(result['approximate'], DISPLAY_DIGITS, precision_mode == 'Scientific')}")
            st.write("High-precision decimal result", result["exact"])
            st.metric(f"{precision.title()}-precision result", format_number(result["approximate"], DISPLAY_DIGITS))
            st.metric("Absolute error", "overflow" if result["absolute_error"] is None else f"{result['absolute_error']:.6g}")
            st.metric("Relative error", "undefined" if result["relative_error"] is None else f"{result['relative_error']:.6g}")
            st.json(ieee754(result["approximate"], precision))
        explanation(
            "Computer arithmetic",
            "Compare a decimal reference result with the result rounded to IEEE-754 single or double precision. "
            "Finite-precision arithmetic can introduce rounding error.",
        )
    elif page == "Error analysis":
        # Relative and percentage errors are explicitly undefined when the true value is zero.
        st.header(page); exact = st.number_input("Exact or true value", value=1.0); approx = st.number_input("Approximate value", value=.99)
        if st.button("Analyze", type="primary"):
            metrics = error_metrics(exact, approx)
            st.subheader("Final Answer")
            st.latex(rf"|T-A| = {format_number(metrics['absolute'], DISPLAY_DIGITS)}")
            st.metric("Absolute error", f"{metrics['absolute']:.4g}")
            st.metric("Relative error", "undefined (exact value is zero)" if metrics["relative"] is None else f"{metrics['relative']:.4g}")
            st.metric("Percentage error", "undefined (exact value is zero)" if metrics["percentage"] is None else f"{metrics['percentage']:.4g}%")
        st.write(machine_info())
        explanation(
            "Numerical error analysis",
            "Absolute error measures the magnitude of the difference from an exact value. "
            "Relative and percentage errors scale that difference by the magnitude of the exact value.",
        )
    elif page == "Rounding & truncation":
        # Decimal-place results are compared with truncation toward zero.
        st.header(page); value = st.number_input("Original decimal value", value=3.1415926535, format="%.10f"); digits = st.number_input("Decimal places", min_value=0, max_value=12, value=3)
        if st.button("Compare", type="primary"):
            data = rounding_demo(value, digits)
            sig_digits = st.number_input("Significant digits", min_value=1, max_value=15, value=4)
            data["rounded to significant digits"] = round_significant_digits(value, int(sig_digits))
            st.subheader("Final Answer")
            st.latex(rf"\operatorname{{round}}(x) = {format_number(data['rounded'], int(digits))}, \quad \operatorname{{trunc}}(x) = {format_number(data['truncated'], int(digits))}")
            result_table([data])
            st.info("Rounding chooses the nearest representable decimal; truncation discards digits toward zero.")
    else:
        # The remaining arithmetic page displays the selected IEEE-754 fields.
        st.header(page); value = st.number_input("Decimal value", value=1.0); precision = st.selectbox("Floating-point precision", ["single", "double"], key="ieee_precision")
        if st.button("Inspect", type="primary"):
            data = ieee754(value, precision); st.json(data)
except (ValueError, TypeError, OverflowError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
    # Expected invalid input and numerical domain errors are shown in the page UI.
    show_error(exc)
