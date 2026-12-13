"""Dispatch a confirmed :class:`Exercise` to the student-implemented algorithm.

No LLM is involved here: the AI layer only produced the structured Exercise,
the numbers come from the functions in linear/roots/interp/integrate/ode."""
from __future__ import annotations

from . import integrate, interp, linear, ode, roots
from .ai_input.math_parser import Exercise, parse_expression
from .ai_input.validation import DEFAULTS, validate, variables_for
from .result import NumericalError, Solution


def solve(ex: Exercise) -> Solution:
    report = validate(ex)
    if not report.ok:
        problems = report.errors + [f"Missing value: {m}" for m in report.missing]
        raise NumericalError("; ".join(problems))

    tol = ex.tol if ex.tol is not None else DEFAULTS["tol"]
    f = parse_expression(ex.expression, variables_for(ex.method)) if ex.expression else None
    m = ex.method

    if m == "bisection":
        sol = roots.bisection(f, ex.a, ex.b, tol)
    elif m == "false_position":
        sol = roots.false_position(f, ex.a, ex.b, tol)
    elif m == "newton":
        df = f.derivative()
        sol = roots.newton(f, ex.x0, df=df, tol=tol)
        sol.steps.insert(0, f"f'(x) = {df.pretty()}  (symbolic derivative)")
    elif m == "secant":
        sol = roots.secant(f, ex.x0, ex.x1, tol)
    elif m == "fixed_point":
        sol = roots.fixed_point(f, ex.x0, tol)
    elif m in ("trapezoidal", "simpson13", "simpson38", "midpoint"):
        exact = _exact_integral(f, ex.a, ex.b)
        fn = {"trapezoidal": integrate.trapezoidal, "simpson13": integrate.simpson_13,
              "simpson38": integrate.simpson_38, "midpoint": integrate.midpoint}[m]
        sol = fn(f, ex.a, ex.b, ex.n, exact=exact)
    elif m == "romberg":
        sol = integrate.romberg(f, ex.a, ex.b)
    elif m == "gauss":
        sol = linear.gaussian_elimination(ex.matrix, ex.rhs)
    elif m == "lu":
        sol = linear.lu_solve(ex.matrix, ex.rhs)
    elif m == "jacobi":
        sol = linear.jacobi(ex.matrix, ex.rhs, tol=tol)
    elif m == "gauss_seidel":
        sol = linear.gauss_seidel(ex.matrix, ex.rhs, tol=tol)
    elif m == "lagrange":
        sol = interp.lagrange(ex.xs, ex.ys, ex.eval_at)
    elif m == "newton_divided":
        sol = interp.newton_divided(ex.xs, ex.ys, ex.eval_at)
    elif m == "least_squares":
        sol = interp.least_squares(ex.xs, ex.ys, degree=ex.n or 1)
    elif m in ("euler", "heun", "rk4"):
        fn = {"euler": ode.euler, "heun": ode.heun, "rk4": ode.rk4}[m]
        sol = fn(f, ex.x0, ex.y0, ex.x_end, h=ex.h, n=None if ex.h else ex.n)
    elif m == "derivative":
        exact = None
        try:
            exact = float(f.derivative()(ex.eval_at))
        except Exception:
            pass
        sol = integrate.differentiate(f, ex.eval_at, h=ex.h or 0.1, exact=exact)
    else:  # pragma: no cover - validate() prevents this
        raise NumericalError(f"Unknown method {m}")

    sol.warnings = report.warnings + sol.warnings
    if f is not None:
        sol.extra.setdefault("function", f)
        sol.extra["expression_pretty"] = f.pretty()
    return sol


def _exact_integral(f, a, b):
    """Symbolic check of the integral (SymPy used for verification only)."""
    import sympy as sp

    try:
        val = sp.integrate(f.sympy, (sp.Symbol("x"), a, b))
        return float(val) if val.is_finite and not val.has(sp.Integral) else None
    except Exception:
        return None
