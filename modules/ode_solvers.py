"""Fixed-step RK2 midpoint ODE solver."""
from __future__ import annotations
import numpy as np


def solve_ode(fn, x0, y0, x_end, steps, method="RK2"):
    """Solve a scalar IVP using the RK2 midpoint method."""
    x0, y0, x_end = float(x0), float(y0), float(x_end)
    if (
        not np.isfinite([x0, y0, x_end]).all()
        or not isinstance(steps, (int, np.integer))
        or isinstance(steps, (bool, np.bool_))
        or steps < 1
        or x_end == x0
    ):
        raise ValueError("Use finite values, a nonzero interval, and positive step count.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        h = (x_end - x0) / steps
        x = np.linspace(x0, x_end, steps + 1)
    if not np.isfinite(h) or not np.all(np.isfinite(x)):
        raise ValueError("The ODE interval or step size is outside the finite numeric range.")
    y = np.empty(steps + 1); y[0] = y0
    for i in range(steps):
        xi, yi = x[i], y[i]
        # These stages are slopes; the common step size is applied in each method's update.
        if method != "RK2":
            raise ValueError("Only the RK2 Midpoint method is retained.")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                k1 = fn(xi, yi)
                k2 = fn(xi + h / 2, yi + h * k1 / 2)
                y[i + 1] = yi + h * k2
        except FloatingPointError as exc:
            raise ValueError(f"RK2 encountered a non-finite intermediate value at step {i + 1}.") from exc
        if not np.isfinite(y[i + 1]):
            raise ValueError("The RK2 calculation produced a non-finite result.")
    return x, y
