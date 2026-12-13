"""Nonlinear equation solvers: bisection, false position, Newton-Raphson, secant,
fixed-point iteration.  All implemented from scratch (no scipy)."""
from __future__ import annotations

import math
from typing import Callable, Optional

from .result import NumericalError, Solution

Func = Callable[[float], float]


def _numeric_derivative(f: Func, x: float, h: float = 1e-6) -> float:
    return (f(x + h) - f(x - h)) / (2 * h)


def bisection(f: Func, a: float, b: float, tol: float = 1e-6, max_iter: int = 100) -> Solution:
    """Bisection method. Requires f(a)*f(b) < 0.

    Stops when the half-width of the bracket (b-a)/2 < tol, which is a
    guaranteed bound on |x* - c|.
    """
    if a >= b:
        raise NumericalError(f"Interval must satisfy a < b (got a={a}, b={b}).")
    fa, fb = f(a), f(b)
    if fa == 0:
        return Solution("Bisection", a, steps=[f"f(a) = 0, so x = {a} is a root."], error_estimate=0.0)
    if fb == 0:
        return Solution("Bisection", b, steps=[f"f(b) = 0, so x = {b} is a root."], error_estimate=0.0)
    if fa * fb > 0:
        raise NumericalError(
            f"Bisection needs a sign change: f({a}) = {fa:.6g} and f({b}) = {fb:.6g} have the same sign."
        )

    predicted = math.ceil(math.log2((b - a) / tol)) - 1 if tol > 0 else max_iter
    table, steps = [], [
        f"f({a}) = {fa:.6g}, f({b}) = {fb:.6g}: sign change confirmed.",
        f"Theoretical iterations needed for tol={tol}: n >= log2((b-a)/tol) - 1 = {max(predicted, 0)}",
    ]
    c = a
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        err = (b - a) / 2
        table.append({"n": k, "a": a, "b": b, "c": c, "f(a)": fa, "f(c)": fc, "error bound": err})
        if fc == 0 or err < tol:
            steps.append(f"Stopped at iteration {k}: |b-a|/2 = {err:.3e} < tol.")
            return Solution("Bisection", c, table, steps, error_estimate=err)
        if fa * fc < 0:
            b = c
        else:
            a, fa = c, fc
    return Solution("Bisection", c, table, steps, error_estimate=(b - a) / 2, converged=False,
                    warnings=[f"Reached max_iter={max_iter} before tol."])


def false_position(f: Func, a: float, b: float, tol: float = 1e-6, max_iter: int = 100) -> Solution:
    """Regula falsi. Requires a sign change; stops when |c_k - c_{k-1}| < tol."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise NumericalError("False position needs f(a) and f(b) of opposite signs.")
    table, c_old = [], None
    c = a
    for k in range(1, max_iter + 1):
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        err = abs(c - c_old) if c_old is not None else float("nan")
        table.append({"n": k, "a": a, "b": b, "c": c, "f(c)": fc, "|c_k - c_k-1|": err})
        if fc == 0 or (c_old is not None and err < tol):
            return Solution("False position", c, table, error_estimate=err)
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
        c_old = c
    return Solution("False position", c, table, converged=False, warnings=["Reached max_iter."])


def newton(f: Func, x0: float, df: Optional[Func] = None, tol: float = 1e-8, max_iter: int = 50) -> Solution:
    """Newton-Raphson: x_{k+1} = x_k - f(x_k)/f'(x_k). Quadratic convergence near simple roots."""
    warnings = []
    if df is None:
        df = lambda x: _numeric_derivative(f, x)  # noqa: E731
        warnings.append("No derivative supplied; using central-difference approximation.")
    x, table = x0, []
    for k in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if dfx == 0:
            raise NumericalError(f"f'(x) = 0 at x = {x}; Newton step undefined. Try another x0.")
        x_new = x - fx / dfx
        err = abs(x_new - x)
        table.append({"n": k, "x_n": x, "f(x_n)": fx, "f'(x_n)": dfx, "x_n+1": x_new, "|dx|": err})
        x = x_new
        if err < tol:
            return Solution("Newton-Raphson", x, table, error_estimate=err, warnings=warnings,
                            extra={"order": estimate_order([r["x_n"] for r in table] + [x])})
        if not math.isfinite(x):
            break
    warnings.append(f"Did not converge in {max_iter} iterations.")
    return Solution("Newton-Raphson", x, table, converged=False, warnings=warnings)


def secant(f: Func, x0: float, x1: float, tol: float = 1e-8, max_iter: int = 50) -> Solution:
    """Secant method: derivative replaced by finite slope. Order ~1.618."""
    table = []
    for k in range(1, max_iter + 1):
        f0, f1 = f(x0), f(x1)
        if f1 == f0:
            raise NumericalError("f(x_k) == f(x_k-1): secant slope is zero.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        err = abs(x2 - x1)
        table.append({"n": k, "x_n-1": x0, "x_n": x1, "f(x_n)": f1, "x_n+1": x2, "|dx|": err})
        x0, x1 = x1, x2
        if err < tol:
            return Solution("Secant", x2, table, error_estimate=err)
    return Solution("Secant", x1, table, converged=False, warnings=["Reached max_iter."])


def fixed_point(g: Func, x0: float, tol: float = 1e-8, max_iter: int = 100) -> Solution:
    """Fixed-point iteration x_{k+1} = g(x_k). Converges if |g'(x)| < 1 near the fixed point."""
    x, table = x0, []
    for k in range(1, max_iter + 1):
        x_new = g(x)
        err = abs(x_new - x)
        table.append({"n": k, "x_n": x, "g(x_n)": x_new, "|dx|": err})
        x = x_new
        if err < tol:
            return Solution("Fixed-point iteration", x, table, error_estimate=err)
        if not math.isfinite(x) or abs(x) > 1e12:
            break
    return Solution("Fixed-point iteration", x, table, converged=False,
                    warnings=["Diverged or reached max_iter (check |g'(x)| < 1)."])


def estimate_order(xs) -> Optional[float]:
    """Estimate order of convergence p from the last iterates:
    p ~ ln|e_{k+1}/e_k| / ln|e_k/e_{k-1}| with e_k = x_{k+1} - x_k."""
    e = [abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    scale = max(1.0, abs(xs[-1]))
    e = [v for v in e if v > 1e-13 * scale]  # ignore differences at round-off level
    if len(e) < 3:
        return None
    try:
        return math.log(e[-1] / e[-2]) / math.log(e[-2] / e[-3])
    except (ValueError, ZeroDivisionError):
        return None
