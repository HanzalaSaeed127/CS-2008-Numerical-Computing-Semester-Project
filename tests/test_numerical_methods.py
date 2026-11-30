"""Regression tests for numerical accuracy, input validation, and result formatting."""
import numpy as np
import pytest

from modules.expression_parser import make_function
from modules.roots import bisection, newton, secant, fixed_point
from modules.interpolation import lagrange, newton_divided_difference, cubic_spline, cubic_spline_details
from modules.integration import midpoint, trapezoidal, simpson, simpson_three_eighths, gaussian, newton_cotes
from modules.differentiation import finite_difference
from modules.ode_solvers import solve_ode
from modules.linear_algebra import (
    _lu, cholesky, gaussian_elimination, gaussian_elimination_detailed,
    gaussian_elimination_report, iterative_solve, lu_factor_pivoted, parse_linear_system,
    solve_cholesky_factors, solve_lu_factors,
)
from modules.approximation import gram_schmidt, qr, solve_least_squares, svd
from modules.eigenvalues import eig
from modules.hermite import hermite_interpolation
from modules.gauss_forward import gauss_forward
from modules.linear_algebra import lu_factor_complete, solve_lu_complete
from modules.curve_fitting import fit_curve, evaluate_curve
from modules.arithmetic_errors import (
    error_metrics, floating_point_operation, ieee754, rounding_demo, round_significant_digits,
)
from modules.formatting import format_number, polynomial_latex
from modules.input_validation import parse_matrix, parse_numbers


def test_roots():
    """Check all four root solvers against the same cubic equation."""
    f = make_function("x**3-x-2")
    expected = 1.5213797
    assert bisection(f, 1, 2).root == pytest.approx(expected, abs=1e-6)
    assert newton(f, 1.5).root == pytest.approx(expected, abs=1e-6)
    assert secant(f, 1, 2).root == pytest.approx(expected, abs=1e-6)
    assert fixed_point(make_function("(x+2)**(1/3)"), 1.5, max_iter=500).root == pytest.approx(expected, abs=1e-5)


def test_interpolation_and_integration():
    """Check polynomial interpolation and representative composite/quadrature rules."""
    x, y = np.array([0, 1, 2]), np.array([0, 1, 4])
    assert lagrange(x, y, [1.5])[0] == pytest.approx(2.25)
    assert newton_divided_difference(x, y, [1.5])[0][0] == pytest.approx(2.25)
    assert cubic_spline(x, y, [1])[0] == pytest.approx(1)
    f = make_function("x**2")
    assert midpoint(f, 0, 1, 100)[0] == pytest.approx(1/3, rel=1e-4)
    assert trapezoidal(f, 0, 1, 100)[0] == pytest.approx(1/3, rel=1e-4)
    assert simpson(f, 0, 1, 100)[0] == pytest.approx(1/3, rel=1e-10)
    assert simpson_three_eighths(f, 0, 1, 6)[0] == pytest.approx(1/3, rel=1e-10)
    assert gaussian(f, 0, 1, 5)[0] == pytest.approx(1/3)


def test_gauss_forward_interpolation_matches_independent_cubic_values():
    """Check the central-difference result against direct evaluation of a cubic."""
    x = np.arange(5, dtype=float)
    y = x**3
    result = gauss_forward(x, y, [1.5, 2.5])
    assert result["values"] == pytest.approx([1.5**3, 2.5**3])
    assert result["h"] == pytest.approx(1)
    assert result["x0"] == pytest.approx(2)
    assert result["u"] == pytest.approx([-0.5, 0.5])


def test_gauss_forward_table_and_intermediate_terms():
    """Verify the complete difference table and hand-calculated Gauss terms."""
    result = gauss_forward(np.arange(5), np.arange(5) ** 3, [1.5])
    assert result["difference_table"][:, 0] == pytest.approx([0, 1, 8, 27, 64])
    assert result["difference_table"][:4, 1] == pytest.approx([1, 7, 19, 37])
    assert result["difference_table"][:3, 2] == pytest.approx([6, 12, 18])
    assert result["difference_table"][:2, 3] == pytest.approx([6, 6])
    assert result["difference_table"][0, 4] == pytest.approx(0)
    assert [term["contribution"] for term in result["terms"][0]] == pytest.approx(
        [-9.5, 4.5, 0.375, 0]
    )
    assert 8 + sum(term["contribution"] for term in result["terms"][0]) == pytest.approx(3.375)


def test_gauss_forward_requires_equally_spaced_ordered_finite_nodes():
    """Reject spacing and shape errors rather than silently using an invalid table."""
    with pytest.raises(ValueError, match="equally spaced"):
        gauss_forward([0, 1, 2.1], [0, 1, 4], [1])
    with pytest.raises(ValueError, match="strictly increasing or decreasing"):
        gauss_forward([0, 2, 1], [0, 4, 1], [1])
    with pytest.raises(ValueError, match="finite"):
        gauss_forward([0, 1], [0, np.inf], [0.5])


def test_differentiation_and_ode():
    """Verify a finite-difference derivative and an RK2 initial-value solution."""
    f = make_function("x**2")
    assert finite_difference(f, 2, 1e-5) == pytest.approx(4, rel=1e-5)
    x, y = solve_ode(make_function("y", ("x", "y")), 0, 1, 1, 20, "RK2")
    assert y[-1] == pytest.approx(np.e, rel=1e-3)
    cubic = make_function("x^3")
    assert finite_difference(cubic, 2, 0.1, "forward") == pytest.approx(12.61)
    assert finite_difference(cubic, 2, 0.1, "second") == pytest.approx(12.0)
    with pytest.raises(ValueError, match="Unknown finite-difference scheme"):
        finite_difference(cubic, 2, 0.1, "unsupported")


def test_linear_algebra_and_factorizations():
    """Check direct solves, LU/Cholesky reconstructions, and iterative convergence."""
    A, b = np.array([[3., 2], [1, 2]]), np.array([5., 5])
    x, _ = gaussian_elimination(A, b)
    assert A @ x == pytest.approx(b)
    L, U = _lu(A)
    assert L @ U == pytest.approx(A)
    P, L, U = lu_factor_pivoted(A, "No Pivoting")
    assert P @ A == pytest.approx(L @ U)
    P, L, U = lu_factor_pivoted(np.array([[0., 2.], [1., 3.]]))
    assert P @ np.array([[0., 2.], [1., 3.]]) == pytest.approx(L @ U)
    with pytest.raises(ValueError):
        lu_factor_pivoted(np.array([[0., 2.], [1., 3.]]), pivot=False)
    assert cholesky(np.array([[4., 1], [1, 3]])) @ cholesky(np.array([[4., 1], [1, 3]])).T == pytest.approx(np.array([[4., 1], [1, 3]]))
    x, _, converged = iterative_solve(np.array([[4., 1], [2, 3]]), np.array([1., 2]), "Jacobi")
    assert converged


def test_linear_equation_system_conversion():
    """Ensure equation entry produces correct coefficients and rejects nonlinear systems."""
    A, b, variables = parse_linear_system("4x + y = 6\nx + 3y = 7")
    assert variables == ("x", "y")
    assert A == pytest.approx(np.array([[4, 1], [1, 3]]))
    assert b == pytest.approx([6, 7])

    A, b, variables = parse_linear_system("2p + q = 7\np - q = 2")
    assert variables == ("p", "q")
    assert A == pytest.approx(np.array([[2, 1], [1, -1]]))
    assert b == pytest.approx([7, 2])

    for equations in ("", "x + y = 2", "x^2 + y = 2\nx - y = 0", "x + y =\nx - y = 0"):
        with pytest.raises(ValueError):
            parse_linear_system(equations)


def test_detailed_gaussian_elimination_reports_solution_work():
    """Confirm pivoting, elimination records, and back-substitution agree with the solve."""
    A = np.array([[0., 2.], [1., 3.]])
    b = np.array([4., 7.])
    solution, upper, row_operations, back_substitution = gaussian_elimination_detailed(
        A, b, variables=("x", "y")
    )
    assert solution == pytest.approx([1, 2])
    assert upper[:, :-1] == pytest.approx(np.array([[1, 3], [0, 2]]))
    assert row_operations[0] == "Swap R1 and R2."
    assert back_substitution[0].startswith("y =")
    assert back_substitution[1].startswith("x =")
    old_solution, old_matrix = gaussian_elimination(A, b)
    assert old_solution == pytest.approx(solution)
    assert old_matrix == pytest.approx(upper)


def test_lu_and_cholesky_solve_original_system():
    """Solve the original Ax=b system through both factorization paths."""
    A = np.array([[2., 1.], [1., 3.]])
    b = np.array([5., 6.])
    expected = np.array([1.8, 1.4])

    P, L, U = lu_factor_pivoted(A, pivot=True)
    permuted_b, y, lu_solution = solve_lu_factors(P, L, U, b)
    assert permuted_b == pytest.approx(P @ b)
    assert np.allclose(L @ y, P @ b)
    assert np.allclose(U @ lu_solution, y)
    assert lu_solution == pytest.approx(expected)
    assert np.linalg.norm(A @ lu_solution - b) == pytest.approx(0, abs=1e-12)

    L = cholesky(A)
    y, cholesky_solution = solve_cholesky_factors(L, b)
    assert np.allclose(L @ y, b)
    assert np.allclose(L.T @ cholesky_solution, y)
    assert cholesky_solution == pytest.approx(expected)
    assert np.linalg.norm(A @ cholesky_solution - b) == pytest.approx(0, abs=1e-12)


def test_factorization_solutions_support_pivoting_and_larger_systems():
    """Exercise row permutations, larger factors, and Cholesky input validation."""
    pivoted_A = np.array([[0., 2.], [1., 3.]])
    pivoted_b = np.array([4., 7.])
    P, L, U = lu_factor_pivoted(pivoted_A, pivot=True)
    permuted_b, _, solution = solve_lu_factors(P, L, U, pivoted_b)
    assert permuted_b == pytest.approx([7, 4])
    assert solution == pytest.approx([1, 2])

    A = np.array([[6., 2., 1.], [2., 5., 2.], [1., 2., 4.]])
    expected = np.array([1., -2., 3.])
    b = A @ expected
    P, L, U = lu_factor_pivoted(A, pivot=True)
    assert solve_lu_factors(P, L, U, b)[2] == pytest.approx(expected)
    L = cholesky(A)
    assert solve_cholesky_factors(L, b)[1] == pytest.approx(expected)

    with pytest.raises(ValueError, match="symmetric"):
        cholesky(np.array([[2., 1.], [0., 2.]]))
    with pytest.raises(ValueError, match="positive definite"):
        cholesky(np.array([[1., 2.], [2., 1.]]))


@pytest.mark.parametrize(
    ("model", "parameters"),
    [
        ("Linear", [2, 1]),
        ("Exponential", [2, 0.5]),
        ("Logarithmic", [2, 1]),
        ("Power", [2, 1.5]),
    ],
)
def test_curve_fitting_models(model, parameters):
    """Recover known parameters for each supported two-parameter curve model."""
    x = np.linspace(1, 5, 9)
    y = evaluate_curve(model, x, parameters)
    result = fit_curve(x, y, model)
    assert result["parameters"] == pytest.approx(parameters, rel=1e-5)
    assert evaluate_curve(model, x, result["parameters"]) == pytest.approx(y)
    assert result["r_squared"] == pytest.approx(1)


def test_curve_fitting_validation():
    """Reject model data that violate the power curve's positive domain."""
    with pytest.raises(ValueError, match="positive x and y"):
        fit_curve([-1, 1, 2], [1, 2, 4], "Power")


def test_floating_point_arithmetic():
    """Compare single/double arithmetic and guard division by zero."""
    single = floating_point_operation(0.1, "+", 0.2, "single")
    double = floating_point_operation(0.1, "+", 0.2, "double")
    assert single["exact"] == "0.3"
    assert single["approximate"] == pytest.approx(np.float32(0.1) + np.float32(0.2))
    assert double["absolute_error"] is not None
    assert single["relative_error"] > 0
    with pytest.raises(ValueError, match="Division by zero"):
        floating_point_operation(1, "/", 0)
    with pytest.raises(ValueError, match="finite"):
        error_metrics(float("nan"), 1)
    assert ieee754(float("inf"), "single")["classification"] == "infinity"
    assert ieee754(float("nan"), "double")["classification"] == "NaN"
    assert rounding_demo(1e308, 15)["truncated"] == 1e308
    with pytest.raises(ValueError, match="integer"):
        rounding_demo(1.25, 2.5)


def test_approximation_and_eigen():
    """Check QR-family factorizations and a dominant eigenpair."""
    A = np.array([[1., 0], [0, 1], [1, 1]])
    q, r = qr(A); assert q.T @ q == pytest.approx(np.eye(2)); assert q @ r == pytest.approx(A)
    q, r = gram_schmidt(A); assert q.T @ q == pytest.approx(np.eye(2))
    u, s, vh = svd(A); assert u @ np.diag(s) @ vh == pytest.approx(A)
    values, vectors = eig(np.array([[2., 0], [0, 1]]))
    assert values == pytest.approx([2, 1])
    assert vectors.shape == (2, 2)


@pytest.mark.parametrize("method", ["Least squares", "QR", "Gram–Schmidt", "SVD"])
def test_approximation_methods_return_coefficients_and_residuals(method):
    """Compare each least-squares approach with NumPy's reference solution."""
    A = np.array([[1., 0], [1., 1], [1., 2]])
    b = np.array([1., 2., 2.])
    expected = np.linalg.lstsq(A, b, rcond=None)[0]

    solution, rank, factors = solve_least_squares(A, b, method)

    assert solution == pytest.approx(expected)
    assert rank == 2
    assert np.linalg.norm(A @ solution - b) == pytest.approx(
        np.linalg.norm(A @ expected - b)
    )
    if method == "Least squares":
        assert factors == {}
    else:
        assert factors


def test_svd_approximation_supports_rank_deficient_and_underdetermined_inputs():
    """Verify the SVD pseudoinverse for rank-deficient and wide matrices."""
    cases = [
        (np.array([[1., 1.], [2., 2.]]), np.array([1., 2.])),
        (np.array([[1., 0., 1.], [0., 1., 1.]]), np.array([1., 2.])),
    ]
    for A, b in cases:
        solution, rank, factors = solve_least_squares(A, b, "SVD")
        expected = np.linalg.lstsq(A, b, rcond=None)[0]
        assert solution == pytest.approx(expected)
        assert rank == np.linalg.matrix_rank(A)
        assert np.isfinite(solution).all()
        assert "Singular values" in factors


def test_qr_approximation_supports_underdetermined_inputs():
    """Check the minimum-residual QR solution when there are fewer rows than columns."""
    A = np.array([[1., 0., 1.], [0., 1., 1.]])
    b = np.array([1., 2.])

    solution, rank, factors = solve_least_squares(A, b, "QR")

    assert solution == pytest.approx(np.linalg.lstsq(A, b, rcond=None)[0])
    assert rank == 2
    assert np.linalg.norm(A @ solution - b) == pytest.approx(0)
    assert factors["Q"] @ factors["R"] == pytest.approx(A)


def test_approximation_validates_matrix_and_vector_dimensions():
    """Reject an observation vector whose length does not match the design matrix."""
    with pytest.raises(ValueError, match="one value per row"):
        solve_least_squares([[1., 0.], [1., 1.]], [1.], "QR")


def test_validation():
    """Check representative invalid integration and interpolation parameters."""
    with pytest.raises(ValueError): simpson(make_function("x"), 0, 1, 3)
    with pytest.raises(ValueError): simpson_three_eighths(make_function("x"), 0, 1, 4)
    with pytest.raises(ValueError): lagrange([0, 0], [1, 2], [0.5])
    with pytest.raises(ValueError):
        simpson(make_function("x"), 0, 1, 2.0)
    with pytest.raises(ValueError):
        cubic_spline([0, np.nan, 2], [0, 1, 4], [1])
    with pytest.raises(ValueError, match="integer"):
        simpson(make_function("x"), 0, 1, 2.5)


@pytest.mark.parametrize(
    ("strategy", "matrix", "rhs"),
    [
        ("No Pivoting", [[4.0, 1.0], [1.0, 3.0]], [6.0, 7.0]),
        ("Partial Pivoting", [[0.0, 2.0], [1.0, 3.0]], [4.0, 7.0]),
        ("Complete Pivoting", [[0.0, 4.0], [2.0, 1.0]], [8.0, 4.0]),
    ],
)
def test_gaussian_pivot_strategies_solve_original_variable_order(strategy, matrix, rhs):
    """Verify every elimination strategy and the complete-pivot variable restoration."""
    report = gaussian_elimination_report(matrix, rhs, strategy, ("x", "y"))
    assert report["solution"] == pytest.approx([1.0, 2.0])
    assert np.asarray(matrix) @ report["solution"] == pytest.approx(rhs)
    assert report["pivots"]
    assert report["intermediate_matrices"]
    if strategy == "Complete Pivoting":
        assert report["column_interchanges"]
        assert report["variable_order"] == ("y", "x")


def test_complete_pivoting_records_multiple_permutations_and_lu_reconstruction():
    """Exercise more than one column exchange and verify complete-pivot LU solves Ax=b."""
    A = np.array([[0.0, 0.0, 4.0], [3.0, 0.0, 1.0], [0.0, 2.0, 1.0]])
    expected = np.array([1.0, 2.0, 3.0])
    b = A @ expected
    report = gaussian_elimination_report(A, b, "Complete Pivoting", ("x", "y", "z"))
    assert len(report["column_interchanges"]) >= 2
    assert report["solution"] == pytest.approx(expected)

    P, L, U, Q = lu_factor_complete(A)
    _, _, _, solution = solve_lu_complete(P, L, U, Q, b)
    assert P @ A @ Q == pytest.approx(L @ U)
    assert solution == pytest.approx(expected)


def test_no_pivot_suggests_alternative_and_near_singular_is_rejected():
    """Explain a zero no-pivot diagonal and reject scale-relative near singularity."""
    with pytest.raises(ValueError, match="Choose Partial Pivoting or Complete Pivoting"):
        gaussian_elimination([[0.0, 2.0], [1.0, 3.0]], [4.0, 7.0], "No Pivoting")
    with pytest.raises(ValueError, match="singular|numerically too small"):
        gaussian_elimination_report(
            [[1.0, 1.0], [1.0, 1.0 + 1e-15]],
            [2.0, 2.0],
            "Complete Pivoting",
        )


def test_complete_pivot_lu_validates_strategy_and_reconstruction():
    """Confirm complete pivoting never loses Q through the row-pivot LU API."""
    with pytest.raises(ValueError, match="use lu_factor_complete"):
        lu_factor_pivoted([[0.0, 4.0], [2.0, 1.0]], "Complete Pivoting")


def test_negative_dominant_eigenvalue_and_unsorted_spline():
    """Cover direct eigenpairs and sorting spline input nodes."""
    values, vectors = eig(np.array([[-3., 0], [0, 1]]))
    assert values == pytest.approx([-3, 1])
    assert vectors.shape == (2, 2)
    assert abs(vectors[0, 0]) == pytest.approx(1)

    values = cubic_spline(
        np.array([2., 0., 1.]),
        np.array([4., 0., 1.]),
        np.array([0.5, 1.5]),
    )
    assert values == pytest.approx([0.25, 2.25])


def test_specification_benchmark_verification():
    """Run the stated root, integration, differentiation, ODE, fit, and eigen benchmarks."""
    f = make_function("x**3-x-2")
    assert bisection(f, 1, 2).root == pytest.approx(1.52137970680457, abs=1e-8)
    assert newton(f, 1.5).root == pytest.approx(1.52137970680457, abs=1e-8)
    assert secant(f, 1, 2).root == pytest.approx(1.52137970680457, abs=1e-8)

    x4 = make_function("x**4")
    assert midpoint(x4, 0, 1, 2)[0] == pytest.approx(0.16015625)
    assert trapezoidal(x4, 0, 1, 2)[0] == pytest.approx(0.28125)
    assert simpson(x4, 0, 1, 2)[0] == pytest.approx(0.208333333333, abs=1e-10)
    assert simpson_three_eighths(x4, 0, 1, 3)[0] == pytest.approx(0.203703703704, abs=1e-10)
    assert newton_cotes(x4, 0, 1, 4)[0] == pytest.approx(0.2, abs=1e-12)
    assert gaussian(x4, 0, 1, 3)[0] == pytest.approx(0.2, abs=1e-12)

    cubic = make_function("x**3")
    assert finite_difference(cubic, 2, 0.1, "forward") == pytest.approx(12.61)
    assert finite_difference(cubic, 2, 0.1, "second") == pytest.approx(12)

    _, y = solve_ode(make_function("y", ("x", "y")), 0, 1, 1, 1, "RK2")
    assert y[-1] == pytest.approx(2.5)

    result = fit_curve(np.array([1, 2, 3]), np.array([3, 5, 7]), "Linear")
    assert result["parameters"] == pytest.approx([2, 1])

    values, vectors = eig(np.array([[4., 1], [1, 4]]))
    assert values == pytest.approx([5, 3])


def test_spline_boundaries_and_ieee754():
    """Check spline coefficient shapes and the known binary32 encoding of 5.75."""
    natural = cubic_spline_details([0, 1, 2, 3], [0, 1, 4, 9], "natural")
    knots = natural["x"]
    coefficients = natural["coefficients"]
    assert coefficients.shape == (4, len(knots) - 1)
    not_a_knot = cubic_spline_details([0, 1, 2, 3], [0, 1, 4, 9], "not-a-knot")
    assert not_a_knot["coefficients"].shape == (4, 3)

    packed = ieee754(5.75, "single")
    assert packed["hexadecimal"] == "0x40B80000"
    assert packed["bits"] == "01000000101110000000000000000000"
    assert packed["bias"] == 127
    assert round_significant_digits(3.1415926535, 4) == pytest.approx(3.142)


def test_natural_equation_notation():
    """Verify supported mathematical syntax and reject unknown or invalid expressions."""
    cases = {
        "x^3 - x - 2": (2, 4),
        "2x + 3": (2, 7),
        "3(x + 1)": (2, 9),
        "(x + 1)(x - 1)": (2, 3),
        "sin(x) + cos(x)": (0, 1),
        "ln(x)": (1, 0),
        "sqrt(x + 4)": (5, 3),
        "(x^2 + 1)/(x - 2)": (3, 10),
    }
    for expression, (point, expected) in cases.items():
        assert make_function(expression)(point) == pytest.approx(expected)


def test_expression_domain_and_syntax_errors_are_specific():
    """Cover real-domain errors, tangent poles, overflow, and unsupported expressions."""
    invalid_cases = [
        ("1/(x-2)", 2, "Division by zero"),
        ("sqrt(x)", -1, "could not be evaluated"),
        ("ln(x)", 0, "could not be evaluated"),
        ("tan(x)", np.pi / 2, "tangent function is undefined"),
        ("exp(x)", 1000, "could not be evaluated"),
    ]
    for expression, point, message in invalid_cases:
        with pytest.raises(ValueError, match=message):
            make_function(expression)(point)
    for expression in ("unknown(x)", "x +", "sin(y)"):
        with pytest.raises(ValueError):
            make_function(expression)


def test_input_parsers_reject_missing_nonnumeric_and_nonfinite_values():
    """Ensure numeric text fields do not silently discard empty or invalid entries."""
    assert parse_numbers("1; 2,3", "points") == pytest.approx([1, 2, 3])
    for text in ("", "1,,2", "1,word", "1,nan", "inf"):
        with pytest.raises(ValueError):
            parse_numbers(text)
    np.testing.assert_allclose(parse_matrix("1,2\n3,4"), [[1, 2], [3, 4]])
    for text in ("", "1,,2\n3,4,5", "1,word\n3,4", "1,nan\n3,4"):
        with pytest.raises(ValueError):
            parse_matrix(text)


def test_singular_integrands_and_nonconvergent_roots_are_not_reported_as_success():
    """Reject sampled poles and keep a sign change at a discontinuity unconverged."""
    with pytest.raises(ValueError, match="vertical asymptote"):
        simpson(make_function("1/(x-0.1234)"), -1, 1, 100)
    with pytest.raises(ValueError, match="sign change does not establish a root"):
        bisection(make_function("1/(x-0.1234)"), -1, 1, tol=1e-8, max_iter=80)
    result = bisection(make_function("x^2-2"), 0, 2, tol=1e-14, max_iter=1)
    assert not result.converged
    assert abs(result.value) > 1e-8
    fixed = fixed_point(lambda x: x, 1.0, fn=lambda x: 1.0)
    assert not fixed.converged


def test_hermite_interpolation_matches_polynomial_and_nonpolynomial_derivatives():
    """Verify both interpolation values and derivative conditions at each node."""
    for function, derivative_function in (
        (lambda value: value**4 - 2*value + 1, lambda value: 4*value**3 - 2),
        (np.sin, np.cos),
    ):
        x = np.array([-0.5, 0.25, 1.0])
        values = function(x)
        derivatives = derivative_function(x)
        result = hermite_interpolation(x, values, derivatives, x)
        polynomial = np.poly1d(result["polynomial_coefficients"])
        derivative = np.polyder(polynomial)
        assert result["values"] == pytest.approx(values)
        assert derivative(x) == pytest.approx(derivatives)


def test_hermite_default_and_complete_pivot_lu():
    """Verify Hermite reproduction and complete-pivot LU permutation restoration."""
    hermite = hermite_interpolation(
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        np.array([0.0, 3.0]),
        np.array([0.5]),
    )
    assert hermite["values"][0] == pytest.approx(1.125)
    assert np.polyval(hermite["polynomial_coefficients"], 0.5) == pytest.approx(1.125)
    assert np.polyval(hermite["polynomial_coefficients"], [0.0, 1.0]) == pytest.approx([1.0, 2.0])

    A = np.array([[0.0, 4.0], [2.0, 1.0]])
    b = np.array([8.0, 4.0])
    P, L, U, Q = lu_factor_complete(A)
    _, _, _, solution = solve_lu_complete(P, L, U, Q, b)
    assert solution == pytest.approx([1.0, 2.0])
    assert P @ A @ Q == pytest.approx(L @ U)
    assert Q.shape == (2, 2)


def test_complete_pivot_singular_and_hermite_validation():
    """Reject singular complete-pivot systems and malformed Hermite inputs."""
    with pytest.raises(ValueError, match="singular|nearly singular"):
        lu_factor_complete(np.array([[1.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(ValueError, match="distinct"):
        hermite_interpolation([0.0, 0.0], [1.0, 2.0], [0.0, 1.0], [0.5])
    with pytest.raises(ValueError, match="same number"):
        hermite_interpolation([0.0, 1.0], [1.0], [0.0, 1.0], [0.5])
    with pytest.raises(ValueError):
        make_function("unknown(x)")
    with pytest.raises(ValueError):
        make_function("sqrt(x)")( -1)


def test_display_formatting():
    """Keep regular and very small numeric display values readable."""
    assert format_number(1.5213797068, 8) == "1.52137971"
    assert format_number(0.3333333333, 8) == "0.33333333"
    assert "e" in format_number(1.2e-8, 8)
    assert polynomial_latex([1, 0, 0, 1]) == "P(x) = x^{3} + 1"
