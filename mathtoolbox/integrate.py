"""Numerical integration and differentiation."""
from __future__ import annotations

from typing import Callable, Optional

from .result import NumericalError, Solution

Func = Callable[[float], float]


def _nodes(a, b, n):
    if n < 1:
        raise NumericalError("Number of subintervals n must be at least 1.")
    if a == b:
        raise NumericalError("Integration limits are equal; integral is 0.")
    h = (b - a) / n
    return h, [a + i * h for i in range(n + 1)]


def trapezoidal(f: Func, a: float, b: float, n: int = 10, exact: Optional[float] = None) -> Solution:
    """Composite trapezoidal rule, error O(h^2)."""
    h, xs = _nodes(a, b, n)
    table, total = [], 0.0
    for i, x in enumerate(xs):
        w = 1 if i in (0, n) else 2
        fx = f(x)
        total += w * fx
        table.append({"i": i, "x_i": x, "f(x_i)": fx, "weight": w, "w*f": w * fx})
    value = h / 2 * total
    steps = [f"h = (b-a)/n = {h:.6g}", f"T = h/2 * sum(w_i f(x_i)) = {h / 2:.6g} * {total:.6g} = {value:.10g}"]
    # Richardson-style estimate: compare with n/2 if possible
    err = None
    if n >= 2 and n % 2 == 0:
        coarse = _trap_value(f, a, b, n // 2)
        err = abs(value - coarse) / 3
        steps.append(f"Error estimate |T_n - T_n/2|/3 = {err:.3e}")
    sol = Solution("Composite trapezoidal rule", value, table, steps, error_estimate=err, extra={"xs": xs})
    _attach_exact(sol, exact)
    return sol


def _trap_value(f, a, b, n):
    h = (b - a) / n
    return h * (0.5 * f(a) + sum(f(a + i * h) for i in range(1, n)) + 0.5 * f(b))


def simpson_13(f: Func, a: float, b: float, n: int = 10, exact: Optional[float] = None) -> Solution:
    """Composite Simpson's 1/3 rule (n must be even), error O(h^4)."""
    if n % 2 != 0:
        raise NumericalError(f"Simpson's 1/3 rule needs an even number of subintervals (got n={n}).")
    h, xs = _nodes(a, b, n)
    table, total = [], 0.0
    for i, x in enumerate(xs):
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        fx = f(x)
        total += w * fx
        table.append({"i": i, "x_i": x, "f(x_i)": fx, "weight": w, "w*f": w * fx})
    value = h / 3 * total
    steps = [f"h = (b-a)/n = ({b} - {a})/{n} = {h:.6g}",
             "Weights: 1, 4, 2, 4, ..., 2, 4, 1",
             f"S = h/3 * sum(w_i f(x_i)) = {h / 3:.6g} * {total:.6g} = {value:.10g}"]
    err = None
    if n % 4 == 0:
        coarse = _simpson_value(f, a, b, n // 2)
        err = abs(value - coarse) / 15
        steps.append(f"Richardson error estimate |S_n - S_n/2|/15 = {err:.3e}")
    sol = Solution("Composite Simpson's 1/3 rule", value, table, steps, error_estimate=err, extra={"xs": xs})
    _attach_exact(sol, exact)
    return sol


def _simpson_value(f, a, b, n):
    h = (b - a) / n
    s = f(a) + f(b) + sum((4 if i % 2 else 2) * f(a + i * h) for i in range(1, n))
    return h / 3 * s


def simpson_38(f: Func, a: float, b: float, n: int = 3, exact: Optional[float] = None) -> Solution:
    """Composite Simpson's 3/8 rule (n multiple of 3)."""
    if n % 3 != 0:
        raise NumericalError(f"Simpson's 3/8 rule needs n to be a multiple of 3 (got n={n}).")
    h, xs = _nodes(a, b, n)
    table, total = [], 0.0
    for i, x in enumerate(xs):
        w = 1 if i in (0, n) else (2 if i % 3 == 0 else 3)
        fx = f(x)
        total += w * fx
        table.append({"i": i, "x_i": x, "f(x_i)": fx, "weight": w, "w*f": w * fx})
    value = 3 * h / 8 * total
    sol = Solution("Composite Simpson's 3/8 rule", value, table,
                   [f"h = {h:.6g}", f"S = 3h/8 * {total:.6g} = {value:.10g}"], extra={"xs": xs})
    _attach_exact(sol, exact)
    return sol


def midpoint(f: Func, a: float, b: float, n: int = 10, exact: Optional[float] = None) -> Solution:
    h, _ = _nodes(a, b, n)
    table = []
    for i in range(n):
        m = a + (i + 0.5) * h
        table.append({"i": i, "m_i": m, "f(m_i)": f(m)})
    value = h * sum(r["f(m_i)"] for r in table)
    sol = Solution("Composite midpoint rule", value, table, [f"M = h * sum f(m_i) = {value:.10g}"])
    _attach_exact(sol, exact)
    return sol


def romberg(f: Func, a: float, b: float, levels: int = 5) -> Solution:
    """Romberg integration: trapezoid + repeated Richardson extrapolation."""
    R = [[0.0] * levels for _ in range(levels)]
    for k in range(levels):
        R[k][0] = _trap_value(f, a, b, 2 ** k)
        for j in range(1, k + 1):
            R[k][j] = R[k][j - 1] + (R[k][j - 1] - R[k - 1][j - 1]) / (4 ** j - 1)
    table = [{"n": 2 ** k, **{f"R[k,{j}]": R[k][j] for j in range(k + 1)}} for k in range(levels)]
    err = abs(R[-1][-1] - R[-2][-2]) if levels > 1 else None
    return Solution("Romberg integration", R[-1][-1], table, error_estimate=err)


def _attach_exact(sol: Solution, exact: Optional[float]):
    if exact is not None:
        sol.extra["exact"] = exact
        sol.extra["true_error"] = abs(exact - sol.value)
        sol.steps.append(f"Exact = {exact:.10g}, true error = {abs(exact - sol.value):.3e}")


# ---------------------------------------------------------------- differentiation
def forward_difference(f: Func, x: float, h: float = 1e-3) -> float:
    """f'(x) ~ (f(x+h) - f(x))/h, error O(h)."""
    return (f(x + h) - f(x)) / h


def backward_difference(f: Func, x: float, h: float = 1e-3) -> float:
    """f'(x) ~ (f(x) - f(x-h))/h, error O(h)."""
    return (f(x) - f(x - h)) / h


def central_difference(f: Func, x: float, h: float = 1e-3) -> float:
    """f'(x) ~ (f(x+h) - f(x-h))/(2h), error O(h^2)."""
    return (f(x + h) - f(x - h)) / (2 * h)


def second_derivative(f: Func, x: float, h: float = 1e-3) -> float:
    """f''(x) ~ (f(x+h) - 2f(x) + f(x-h))/h^2, error O(h^2)."""
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


def differentiate(f: Func, x: float, h: float = 0.1, exact: Optional[float] = None) -> Solution:
    """Compare forward/backward/central differences and Richardson extrapolation at one point."""
    fd, bd, cd = forward_difference(f, x, h), backward_difference(f, x, h), central_difference(f, x, h)
    rich = (4 * central_difference(f, x, h / 2) - cd) / 3
    rows = [("Forward  O(h)", fd), ("Backward O(h)", bd), ("Central  O(h^2)", cd), ("Richardson O(h^4)", rich)]
    table = [{"formula": name, "f'(x)": v, **({"abs error": abs(v - exact)} if exact is not None else {})}
             for name, v in rows]
    sol = Solution("Finite differences", rich, table, [f"x = {x}, h = {h}"],
                   error_estimate=abs(rich - cd))
    if exact is not None:
        sol.extra["exact"] = exact
    return sol
