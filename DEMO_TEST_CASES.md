# Numerica Demo Test Cases

The calculator has **45 selectable calculation configurations**: root finding (4), interpolation and curve fitting (10), integration (6), differentiation and ODEs (3), linear algebra (10), approximation (4), eigenvalues (1), and arithmetic/error analysis (7). The count includes pivoting choices and curve-model choices, and excludes graph settings and comparison views.

## Root finding

For `f(x) = x^3 - x - 2`, bracket `[1, 2]`, and tolerance `1e-8`, Bisection, Newton–Raphson, and Secant converge to approximately `1.52137971`. Fixed-point iteration uses `g(x) = (x + 2)^(1/3)` and the same equation for its residual.

## Interpolation and fitting

The default tabulated data are `x = [0, 1, 2, 3]`, `y = [1, 2, 5, 10]`, representing `y = x^2 + 1`.

- Lagrange, Newton divided differences, and cubic spline evaluate `P(0.5) = 1.25`.
- Gauss Forward Interpolation for `f(x)=x^3`, nodes `x=[0,1,2,3,4]`, and `x=1.5` uses `h=1`, central node `x_0=2`, and `u=-0.5`; its complete difference table gives `P(1.5)=3.375`, matching direct evaluation.
- Degree-2 polynomial fitting recovers `x^2 + 1` with a residual near floating-point precision.
- Hermite verification data:

  | x | f(x) | f'(x) |
  |---|---:|---:|
  | 0 | 1 | 0 |
  | 1 | 2 | 3 |

  Evaluation at `0.5` gives `H(x) = x^3 + 1` and `H(0.5) = 1.125`.
- Curve models tested with exact generated data: Linear `2x + 1`, Exponential `2 exp(0.5x)`, Logarithmic `2 ln(x) + 1`, and Power `2x^1.5`.

## Integration and differentiation

For `f(x) = x^2` on `[0, 1]` with six subintervals (six points for Gauss–Legendre):

| Method | Actual result |
|---|---:|
| Midpoint | 0.3310185185 |
| Trapezoidal | 0.3379629630 |
| Simpson 1/3 | 0.3333333333 |
| Simpson 3/8 | 0.3333333333 |
| Newton–Cotes | 0.3333333333 |
| Gauss–Legendre | 0.3333333333 |

For `f(x)=x^2` at `x=2`, `h=0.1`, Forward Difference gives `4.1` and Central Second Derivative gives `2`.

For the default IVP `y' = y - x^2 + 1`, `y(0) = 0.5`, RK2 Midpoint with 20 steps to `x = 2` gives `y(2) ≈ 5.3017248770`.

## Linear systems and approximation

All three Gaussian pivoting strategies are tested on:

- `A = [[4,1],[1,3]]`, `b = [6,7]`; solution `[1,2]`.
- `A = [[0,2],[1,3]]`, `b = [4,7]`; row pivoting solution `[1,2]`.
- `A = [[0,4],[2,1]]`, `b = [8,4]`; complete pivoting solution `[1,2]` in original variable order.
- A 3-by-3 case requires multiple column permutations; Gaussian and LU complete-pivot solutions are checked against the original system.
- Singular and nearly singular matrices are rejected.

LU row-pivoting follows `PA = LU`. LU complete-pivoting follows `PAQ = LU`, then solves `Ly = Pb`, `Uz = y`, and `x = Qz`. Reconstruction and residuals are checked.

For least squares, QR, Gram–Schmidt, and SVD, use
`A = [[1,0],[1,1],[1,2]]`, `b = [1,2,2]`; the least-squares coefficients are approximately `[1.16666667, 0.5]`. SVD also covers rank-deficient and underdetermined matrices.

## Remaining methods

- **Root finding (4):** Bisection, Newton–Raphson, Secant, Fixed-point.
- **Interpolation and fitting (10):** Lagrange, Newton divided differences, Gauss Forward Interpolation, cubic spline, Hermite, polynomial fit, and Linear/Exponential/Logarithmic/Power curve fits.
- **Integration (6):** Midpoint, Trapezoidal, Simpson 1/3, Simpson 3/8, Newton–Cotes, Gauss–Legendre.
- **Differentiation and ODEs (3):** Forward Difference, Central Second Derivative, and RK2 Midpoint.
- **Linear algebra (10):** Gaussian elimination with No/Partial/Complete Pivoting; LU with No/Partial/Complete Pivoting; Cholesky; Jacobi; Gauss–Seidel; condition number.
- **Approximation (4):** Least squares, QR, Gram–Schmidt, SVD.
- **Eigenvalues (1):** Direct eigenvalue and eigenvector computation.
- **Arithmetic and error analysis (7):** single/double arithmetic with `+`, `-`, `*`, `/`; absolute/relative/percentage error; rounding and truncation; IEEE-754 inspection.

## Graph and invalid-input checks

Graph `sin(x)`, `x^2`, `exp(-x)`, `1/x`, `ln(x)`, `sqrt(x)`, and `tan(x)`. Undefined samples are masked, likely vertical-asymptote crossings are broken, and the graph warns when samples cannot be shown.

Also verify empty or nonnumeric fields, missing table entries, unequal matrix rows, incompatible right-hand-side dimensions, duplicate interpolation nodes, invalid Simpson panel counts, division by zero, and discontinuous root brackets.
