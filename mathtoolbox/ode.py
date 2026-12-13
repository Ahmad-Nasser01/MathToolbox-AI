"""Initial value problems y' = f(x, y), y(x0) = y0: Euler, Heun (improved Euler),
midpoint and classical 4th-order Runge-Kutta."""
from __future__ import annotations

from typing import Callable, Optional

from .result import NumericalError, Solution

ODEFunc = Callable[[float, float], float]


def _setup(x0, x_end, h, n):
    if n is None and h is None:
        raise NumericalError("Give either the step size h or the number of steps n.")
    if n is None:
        n = int(round((x_end - x0) / h))
    if n < 1:
        raise NumericalError("Number of steps must be at least 1.")
    return (x_end - x0) / n, n


def _run(name, step, f, x0, y0, x_end, h, n, exact):
    h, n = _setup(x0, x_end, h, n)
    x, y = x0, y0
    table = [{"n": 0, "x_n": x, "y_n": y}]
    for k in range(1, n + 1):
        y = step(f, x, y, h)
        x = x0 + k * h
        table.append({"n": k, "x_n": x, "y_n": y})
    if exact is not None:
        for r in table:
            r["exact"] = exact(r["x_n"])
            r["abs error"] = abs(r["exact"] - r["y_n"])
    sol = Solution(name, y, table, [f"h = {h:.6g}, steps = {n}"],
                   error_estimate=table[-1].get("abs error"),
                   extra={"xs": [r["x_n"] for r in table], "ys": [r["y_n"] for r in table]})
    return sol


def _euler_step(f, x, y, h):
    return y + h * f(x, y)


def _heun_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h, y + h * k1)
    return y + h / 2 * (k1 + k2)


def _midpoint_step(f, x, y, h):
    return y + h * f(x + h / 2, y + h / 2 * f(x, y))


def _rk4_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h / 2, y + h / 2 * k1)
    k3 = f(x + h / 2, y + h / 2 * k2)
    k4 = f(x + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def euler(f: ODEFunc, x0, y0, x_end, h=None, n=None, exact: Optional[Callable] = None) -> Solution:
    """Explicit Euler, global error O(h)."""
    return _run("Euler's method", _euler_step, f, x0, y0, x_end, h, n, exact)


def heun(f: ODEFunc, x0, y0, x_end, h=None, n=None, exact: Optional[Callable] = None) -> Solution:
    """Heun / improved Euler (RK2), global error O(h^2)."""
    return _run("Heun's method (RK2)", _heun_step, f, x0, y0, x_end, h, n, exact)


def midpoint_method(f: ODEFunc, x0, y0, x_end, h=None, n=None, exact: Optional[Callable] = None) -> Solution:
    return _run("Midpoint method (RK2)", _midpoint_step, f, x0, y0, x_end, h, n, exact)


def rk4(f: ODEFunc, x0, y0, x_end, h=None, n=None, exact: Optional[Callable] = None) -> Solution:
    """Classical Runge-Kutta 4, global error O(h^4)."""
    return _run("Runge-Kutta 4", _rk4_step, f, x0, y0, x_end, h, n, exact)
