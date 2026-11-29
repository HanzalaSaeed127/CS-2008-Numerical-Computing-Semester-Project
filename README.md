Numerica

Numerica is a simple calculator for numerical methods. It is made with Python, Streamlit, NumPy, SciPy, and SymPy.

What It Can Do

1. Find roots with bisection, Newton-Raphson, secant, and fixed-point methods.

2. Find interpolation and curve values with Lagrange, Newton divided differences, cubic splines, polynomial approximation, and curve fitting.

3. Calculate integrals with midpoint, trapezoidal, Simpson, Newton-Cotes, and Gauss-Legendre methods.

4. Solve differential equations with Euler, Heun, RK2, and RK4 methods.

5. Work with linear systems using partial pivoting, LU, Cholesky, Jacobi, and Gauss-Seidel methods.

6. Find least squares, QR, Gram-Schmidt, and SVD results.

7. Find eigenvalues and eigenvectors with power and inverse-power methods.

8. Solve bounded and multivariable optimization problems.

9. Show arithmetic errors, rounding, truncation, machine limits, and IEEE-754 values.

10. Enter equations in a simple form. Examples include 2x, 3(x+1), and x^3 - x - 2.

11. Show plots, tables, and results that you can download as CSV files.

Setup on Windows

1. Open PowerShell in the project folder.

2. Create a virtual environment.

python -m venv .venv

3. Install the required packages.

.venv\Scripts\python.exe -m pip install -r requirements.txt

4. Start the app.

.venv\Scripts\python.exe -m streamlit run app.py

5. Open the app in a browser.

http://localhost:8501

You can also double-click run_app.bat.

Run Tests

Run this command to test the project.

.venv\Scripts\python.exe -m pytest -q

Portable Windows Package

1. Open the latest release page.

https://github.com/HanzalaSaeed127/CS-2008-Numerical-Computing-Semester-Project/releases

2. Download the latest Numerica-Portable-Windows.zip file.

3. Extract the downloaded ZIP file.

4. Double-click Start Numerica.bat.

5. Open http://localhost:8501 in the browser if it does not open automatically.

Python and all needed packages are already included. You do not need to install or set up anything. This package works on 64-bit Windows.

Create an Updated Release

1. Save and commit the latest project changes.

2. Create a new version tag.

git tag v1.0.1

3. Push the tag to GitHub.

git push origin v1.0.1

GitHub will build the portable package and add it to the release.

Expression Examples

Use x or x and y in equations.

1. x^3 - x - 2

2. 2x + 3

3. 3(x + 1)

4. sin(x) + exp(-x)

5. y - x^2 + 1

You can use trigonometric functions, exp, log, ln, sqrt, abs, pi, and e.

Matrix Format

Enter one matrix row on each line. Put commas between values.

4,1

2,3

Project Folders

1. modules contains the numerical methods.

2. app.py is the main app.

3. ui contains the reusable interface parts.

4. tests contains the automated tests.
