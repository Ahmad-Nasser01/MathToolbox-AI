"""Validate an interpreted exercise before solving: syntax, missing values and
method prerequisites (sign change, even n for Simpson, square matrix, ...)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .math_parser import METHODS, Exercise, UnsupportedInput, parse_expression

REQUIRED = {
    "bisection": ["expression", "a", "b"],
    "false_position": ["expression", "a", "b"],
    "newton": ["expression", "x0"],
    "secant": ["expression", "x0", "x1"],
    "fixed_point": ["expression", "x0"],
    "trapezoidal": ["expression", "a", "b", "n"],
    "simpson13": ["expression", "a", "b", "n"],
    "simpson38": ["expression", "a", "b", "n"],
    "midpoint": ["expression", "a", "b", "n"],
    "romberg": ["expression", "a", "b"],
    "gauss": ["matrix", "rhs"],
    "lu": ["matrix", "rhs"],
    "jacobi": ["matrix", "rhs"],
    "gauss_seidel": ["matrix", "rhs"],
    "lagrange": ["xs", "ys", "eval_at"],
    "newton_divided": ["xs", "ys"],
    "least_squares": ["xs", "ys"],
    "euler": ["expression", "x0", "y0", "x_end"],
    "heun": ["expression", "x0", "y0", "x_end"],
    "rk4": ["expression", "x0", "y0", "x_end"],
    "derivative": ["expression", "eval_at"],
}
DEFAULTS = {"tol": 1e-6}


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.missing


def variables_for(method: str):
    return ("x", "y") if METHODS.get(method, ("", ""))[1] == "ode" else ("x",)


def validate(ex: Exercise) -> ValidationReport:
    r = ValidationReport()
    if ex.method not in METHODS:
        r.errors.append("No (supported) numerical method selected." if ex.method is None
                        else f"Unsupported method '{ex.method}'.")
        return r
    for fld in REQUIRED[ex.method]:
        if getattr(ex, fld) in (None, "", []):
            r.missing.append(fld)
    if ex.method == "euler" or ex.method in ("heun", "rk4"):
        if ex.h is None and ex.n is None:
            r.missing.append("h or n")
    if r.missing:
        return r

    f = None
    if ex.expression:
        try:
            f = parse_expression(ex.expression, variables_for(ex.method))
        except UnsupportedInput as exc:
            r.errors.append(str(exc))
            return r

    cat = METHODS[ex.method][1]
    if ex.tol is not None and ex.tol <= 0:
        r.errors.append("Tolerance must be positive.")
    if cat in ("root", "integral") and ex.a is not None and ex.b is not None and ex.a >= ex.b \
            and ex.method in ("bisection", "false_position"):
        r.errors.append(f"Interval must have a < b (got a={ex.a}, b={ex.b}).")
    if ex.method in ("bisection", "false_position"):
        try:
            fa, fb = f(ex.a), f(ex.b)
            if fa * fb > 0:
                r.errors.append(f"No sign change on [{ex.a}, {ex.b}]: f(a)={fa:.4g}, f(b)={fb:.4g}. "
                                "Choose another interval.")
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            r.errors.append(f"f cannot be evaluated at the interval end points: {exc}")
    if ex.method == "newton":
        try:
            d = f.derivative()(ex.x0)
            if d == 0:
                r.errors.append(f"f'(x0) = 0 at x0 = {ex.x0}: Newton's step is undefined.")
        except Exception:
            r.warnings.append("Could not evaluate symbolic derivative; a numerical derivative will be used.")
    if cat == "integral" and ex.n is not None:
        if ex.n < 1:
            r.errors.append("n must be a positive integer.")
        if ex.method == "simpson13" and ex.n % 2:
            r.errors.append(f"Simpson's 1/3 rule needs an even n (got n={ex.n}). Use n={ex.n + 1} or the trapezoidal rule.")
        if ex.method == "simpson38" and ex.n % 3:
            r.errors.append(f"Simpson's 3/8 rule needs n divisible by 3 (got n={ex.n}).")
    if cat == "integral" and f is not None and ex.a is not None and ex.b is not None and ex.n:
        try:
            for i in range(ex.n + 1):
                f(ex.a + i * (ex.b - ex.a) / ex.n)
        except (ValueError, ZeroDivisionError, OverflowError):
            r.errors.append("The integrand is undefined at one of the nodes (singularity?).")
    if cat == "linear":
        n = len(ex.matrix)
        if any(len(row) != n for row in ex.matrix):
            r.errors.append(f"Matrix must be square; rows have lengths {[len(x) for x in ex.matrix]}.")
        if len(ex.rhs) != n:
            r.errors.append(f"b has {len(ex.rhs)} entries but A has {n} rows.")
        if not r.errors and ex.method in ("jacobi", "gauss_seidel"):
            from ..linear import is_diagonally_dominant

            if not is_diagonally_dominant(ex.matrix):
                r.warnings.append("A is not diagonally dominant: iterative methods may diverge.")
    if cat == "interp":
        if len(ex.xs) != len(ex.ys):
            r.errors.append(f"x has {len(ex.xs)} values but y has {len(ex.ys)}.")
        elif len(set(ex.xs)) != len(ex.xs) and ex.method != "least_squares":
            r.errors.append("Interpolation nodes must be distinct.")
        if ex.method == "lagrange" and ex.eval_at is not None and ex.xs and not (min(ex.xs) <= ex.eval_at <= max(ex.xs)):
            r.warnings.append("Evaluation point is outside the data range (extrapolation).")
    if cat == "ode" and ex.x_end is not None and ex.x0 is not None and ex.x_end <= ex.x0:
        r.errors.append("x_end must be larger than x0.")
    if ex.tol is None and cat in ("root",) or (ex.tol is None and ex.method in ("jacobi", "gauss_seidel")):
        r.warnings.append(f"No tolerance given; using default tol = {DEFAULTS['tol']}.")
    return r
