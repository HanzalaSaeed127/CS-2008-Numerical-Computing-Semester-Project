from __future__ import annotations
from decimal import Decimal, localcontext
import struct
import numpy as np


def error_metrics(exact, approximate):
    absolute = abs(float(exact) - float(approximate))
    relative = absolute / abs(float(exact)) if exact != 0 else None
    return {"absolute": absolute, "relative": relative, "percentage": None if relative is None else relative * 100}


def floating_point_operation(a, operator, b, precision="double"):
    operations = {
        "+": (lambda left, right: left + right, lambda left, right: left + right),
        "-": (lambda left, right: left - right, lambda left, right: left - right),
        "*": (lambda left, right: left * right, lambda left, right: left * right),
        "/": (lambda left, right: left / right, lambda left, right: left / right),
    }
    if operator not in operations:
        raise ValueError("Choose +, -, *, or /.")
    if precision not in {"single", "double"}:
        raise ValueError("Precision must be single or double.")
    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Operands must be finite numbers.")
    if operator == "/" and b == 0:
        raise ValueError("Division by zero is undefined.")

    decimal_operation, float_operation = operations[operator]
    with localcontext() as context:
        context.prec = 80
        exact = decimal_operation(Decimal(str(a)), Decimal(str(b)))

    dtype = np.float32 if precision == "single" else np.float64
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        approximate = float(float_operation(dtype(a), dtype(b)))

    if np.isfinite(approximate):
        absolute_error = abs(Decimal(str(approximate)) - exact)
        relative_error = absolute_error / abs(exact) if exact else None
        absolute_error = float(absolute_error)
        relative_error = None if relative_error is None else float(relative_error)
    else:
        absolute_error, relative_error = None, None

    return {
        "exact": str(exact),
        "approximate": approximate,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
    }


def ieee754(value, precision="double"):
    if precision == "single":
        bits = format(struct.unpack(">I", struct.pack(">f", float(value)))[0], "032b")
        exponent_bits, bias = 8, 127
    else:
        bits = format(struct.unpack(">Q", struct.pack(">d", float(value)))[0], "064b")
        exponent_bits, bias = 11, 1023
    return {"sign": bits[0], "exponent": bits[1:1 + exponent_bits], "fraction": bits[1 + exponent_bits:], "bits": bits, "bias": bias}


def machine_info():
    return {"epsilon": np.finfo(float).eps, "max": np.finfo(float).max, "tiny": np.finfo(float).tiny, "digits": np.finfo(float).nmant}


def rounding_demo(value, digits):
    rounded = round(float(value), int(digits))
    truncated = np.trunc(float(value) * 10**int(digits)) / 10**int(digits)
    return {"original": float(value), "rounded": rounded, "truncated": truncated}
