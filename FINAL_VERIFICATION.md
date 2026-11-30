# Final Verification

## Automated tests

`python -m pytest -q` — **58 passed in 26.19s**.

The suite covers the retained numerical methods, pivoting and permutation
restoration, Hermite and Gauss forward interpolation, invalid and non-finite
inputs, graph sampling and animation configuration, and Streamlit routes with
their default calculations. The Streamlit route test exercises all 31 retained
pages; graph, Hermite, Gauss forward, and differentiation behavior also have
focused UI assertions.

`python -m compileall -q app.py modules ui tests` and `git diff --check` pass.

## Verified behavior

- Hermite defaults use `(x, f(x), f'(x)) = (0, 1, 0), (1, 2, 3)`;
  evaluation at `0.5` yields `1.125`, and the expanded polynomial is `x^3 + 1`.
- Gauss Forward Interpolation on `f(x)=x^3` at nodes `[0,1,2,3,4]` gives
  `h=1`, central node `x_0=2`, `u=-0.5` at `x=1.5`, and `P(1.5)=3.375`;
  this matches direct polynomial evaluation. The full difference table and
  each term contribution are tested, and nonuniform nodes are rejected.
- The differentiation menu contains Forward Difference and Central Second
  Derivative; the calculation route has no differentiation comparison panel.
- Gaussian elimination supports no, partial, and complete pivoting and restores
  the solution to the original variable order. Complete-pivot LU follows
  `PAQ = LU`.
- Undefined plot samples remain visible as gaps; likely vertical asymptotes are
  broken, and the complete curve is present before animation.
- `.streamlit/config.toml` sets the dark Streamlit palette to match the graph
  colors, including in the hosted app.
- The retained calculator catalog has **45 selectable calculation
  configurations**, excluding graph settings and comparison views.
- Removed optimization and deprecated ODE/eigenvalue choices are absent from
  the user-facing menus.

## Numerical-detection limitation

Singularity checks sample the function at finite intervals (1,001 points for
integration and 257 for bisection); this is a practical safeguard, not a proof.
Very narrow or unsampled singularities may not be detected.

## Run the application

- `python app.py`
- `.\run_app.bat`
- `.\run_app.ps1`

Run tests with `.venv\Scripts\python.exe -m pytest -q` after project setup, or
`python -m pytest -q` when dependencies are available in the active environment.
