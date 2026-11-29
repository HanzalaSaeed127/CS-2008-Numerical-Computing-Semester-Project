"""Floating-point demonstrations, IEEE-754 fields, and basic error metrics."""
from __future__ import annotations
from decimal import Decimal, localcontext
import struct
import numpy as np


def error_metrics(exact, approximate):
    """Return absolute, relative, and percentage errors; relative error is undefined at zero."""
    absolute = abs(float(exact) - float(approximate))
    relative = absolute / abs(float(exact)) if exact != 0 else None
    return {"absolute": absolute, "relative": relative, "percentage": None if relative is None else relative * 100}


def floating_point_operation(a, operator, b, precision="double"):
    """Compare a high-precision decimal operation with a single/double float operation."""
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

    # Convert operands before arithmetic so rounding happens at the selected precision.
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
    """Expose the sign, exponent, fraction, hexadecimal word, and decoded float."""
    if precision not in {"single", "double"}:
        raise ValueError("Precision must be single or double.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Value must be finite.")
    try:
        if precision == "single":
            packed = struct.unpack(">I", struct.pack(">f", value))[0]
            bits = format(packed, "032b")
            exponent_bits, bias = 8, 127
            hex_value = f"0x{packed:08X}"
        else:
            packed = struct.unpack(">Q", struct.pack(">d", value))[0]
            bits = format(packed, "064b")
            exponent_bits, bias = 11, 1023
            hex_value = f"0x{packed:016X}"
    except (OverflowError, struct.error) as exc:
        raise ValueError("Value is outside the selected precision range.") from exc
    exponent_field = int(bits[1:1 + exponent_bits], 2)
    fraction_bits = bits[1 + exponent_bits:]
    unbiased = None if exponent_field == 0 else exponent_field - bias
    stored = struct.unpack(">f", struct.pack(">I", packed))[0] if precision == "single" else struct.unpack(">d", struct.pack(">Q", packed))[0]
    return {
        "sign": bits[0],
        "exponent": bits[1:1 + exponent_bits],
        "fraction": fraction_bits,
        "bits": bits,
        "bias": bias,
        "unbiased exponent": unbiased,
        "hexadecimal": hex_value,
        "reconstructed stored decimal": float(stored),
    }


def machine_info():
    """Summarize NumPy's IEEE single- and double-precision limits."""
    single = np.finfo(np.float32)
    double = np.finfo(np.float64)
    return {
        "single": {
            "epsilon": float(single.eps), "precision digits": int(single.nmant),
            "min normal": float(single.tiny), "max": float(single.max),
            "exponent range": (int(single.minexp), int(single.maxexp)),
        },
        "double": {
            "epsilon": float(double.eps), "precision digits": int(double.nmant),
            "min normal": float(double.tiny), "max": float(double.max),
            "exponent range": (int(double.minexp), int(double.maxexp)),
        },
    }


def rounding_demo(value, digits):
    """Compare decimal-place rounding with truncation toward zero."""
    rounded = round(float(value), int(digits))
    truncated = np.trunc(float(value) * 10**int(digits)) / 10**int(digits)
    return {"original": float(value), "rounded": rounded, "truncated": truncated}


def round_significant_digits(value, significant_digits):
    """Round a finite value to the requested count of significant digits."""
    value = float(value)
    significant_digits = int(significant_digits)
    if not np.isfinite(value):
        raise ValueError("Value must be finite.")
    if significant_digits < 1:
        raise ValueError("Significant digits must be positive.")
    if value == 0:
        return 0.0
    return float(f"{value:.{significant_digits}g}")
