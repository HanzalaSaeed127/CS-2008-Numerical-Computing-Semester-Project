Numerica

Numerica is a numerical methods calculator built with Python and Streamlit.

What It Can Do

1. Find roots with bisection, Newton-Raphson, secant, and fixed-point methods.

2. Interpolate data with Lagrange, Newton divided differences, Gauss forward interpolation, cubic splines, and Hermite interpolation, then fit curves.

3. Calculate integrals, forward first derivatives, and central second derivatives.

4. Solve ordinary differential equations with the RK2 midpoint method.

5. Solve linear systems with no, partial, or complete pivoting; factor matrices with LU or Cholesky; and find eigenvalues directly.
6. Run least-squares and factor-based approximation methods.
7. Explore rounding, arithmetic errors, and IEEE-754 values.
8. View consistently styled dark-theme plots, editable tables, and downloadable CSV results.
9. Enter equations such as 2x, 3(x + 1), and x^3 - x - 2; unsupported or undefined real-valued inputs are reported with correction guidance.

The calculator includes **45 selectable calculation configurations**: root finding (4), interpolation and curve fitting (10), integration (6), differentiation and ODEs (3), linear algebra (10), approximation (4), eigenvalues (1), and arithmetic/error analysis (7). Graph settings and comparison views are not counted.

Setup on Windows

For guided setup, double-click Check and Install Requirements.bat and choose an option.

1. Check Python and project packages.

2. Install Python 3.12 if Python 3.10 or newer is not found.

3. Create .venv and install project packages. Python 3.10 or newer must already be installed.

4. Install Python if needed, then install all project packages. This is recommended for a new computer.

5. Exit.

Python installation uses winget. If winget is unavailable, install Python manually and run the file again. The first setup needs an internet connection.

After setup, open app.py in VS Code and click Run Python File. The app starts in your browser. You can also double-click run_app.bat or run this command from PowerShell:

python app.py

Alternatively, run `.\run_app.ps1` from PowerShell.

Later runs reuse .venv and reinstall packages only when requirements.txt changes.

Run Tests

After setup, run this command:

.venv\Scripts\python.exe -m pytest -q

Portable Windows Package

1. Download the latest release:

https://github.com/HanzalaSaeed127/CS-2008-Numerical-Computing-Semester-Project/releases

2. Extract the ZIP file.

3. Double-click Start Numerica.bat.

4. If the browser does not open automatically, visit http://localhost:8501.

The portable package includes Python and the required packages. It runs on 64-bit Windows without separate setup.

Create an Updated Release

1. Commit the latest project changes.

2. Create and push a version tag:

git tag v1.0.1

git push origin v1.0.1

GitHub builds the portable package and adds it to the release.

Expression Examples

Use x, or x and y, in equations.

1. x^3 - x - 2

2. 2x + 3

3. 3(x + 1)

4. sin(x) + exp(-x)

5. y - x^2 + 1

Supported functions and constants include trigonometric functions, exp, log, ln, sqrt, abs, pi, and e.

Matrix Format

Enter one row per line with comma-separated values.

4,1

2,3

Project Folders

1. modules contains the numerical methods and shared sampling, plotting, and input-validation helpers.
2. app.py is the main app.
3. ui contains reusable interface components.
4. tests contains numerical, graph/animation, and Streamlit route tests.
5. .streamlit/config.toml keeps the hosted Streamlit theme aligned with the graph palette.
