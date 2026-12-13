"""Interpolation and approximation: Lagrange, Newton divided differences,
Newton forward differences, linear least squares."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .result import NumericalError, Solution


def _check_nodes(xs, ys):
    xs, ys = np.array(xs, float), np.array(ys, float)
    if xs.size != ys.size:
        raise NumericalError(f"x has {xs.size} values but y has {ys.size}.")
    if xs.size < 2:
        raise NumericalError("Need at least two data points.")
    if len(set(xs.tolist())) != xs.size:
        raise NumericalError("Interpolation nodes x must be distinct.")
    return xs, ys


def lagrange(xs: Sequence[float], ys: Sequence[float], x: float) -> Solution:
    """Evaluate the Lagrange interpolating polynomial at x, showing each basis L_i(x)."""
    xs, ys = _check_nodes(xs, ys)
    n = xs.size
    table, total = [], 0.0
    for i in range(n):
        Li = 1.0
        for j in range(n):
            if j != i:
                Li *= (x - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * Li
        table.append({"i": i, "x_i": xs[i], "y_i": ys[i], "L_i(x)": Li, "y_i*L_i(x)": ys[i] * Li})
    warnings = []
    if x < xs.min() or x > xs.max():
        warnings.append("x is outside the data range: this is extrapolation.")
    return Solution(f"Lagrange interpolation (degree {n - 1})", total, table,
                    steps=[f"P({x}) = sum y_i L_i({x}) = {total:.10g}"], warnings=warnings,
                    extra={"xs": xs, "ys": ys})


def divided_differences(xs, ys) -> np.ndarray:
    """Return the full divided-difference table (n x n, upper-left triangle used)."""
    xs, ys = _check_nodes(xs, ys)
    n = xs.size
    F = np.zeros((n, n))
    F[:, 0] = ys
    for j in range(1, n):
        for i in range(n - j):
            F[i, j] = (F[i + 1, j - 1] - F[i, j - 1]) / (xs[i + j] - xs[i])
    return F


def newton_divided(xs, ys, x: Optional[float] = None) -> Solution:
    """Newton's divided-difference interpolation; coefficients are F[0, :]."""
    xs, ys = _check_nodes(xs, ys)
    F = divided_differences(xs, ys)
    coef = F[0, :]
    n = xs.size
    table = []
    for i in range(n):
        row = {"x_i": xs[i]}
        for j in range(n - i):
            row[f"f[{j}]" if j else "f(x_i)"] = F[i, j]
        table.append(row)

    def P(t):
        val = coef[-1]
        for k in range(n - 2, -1, -1):
            val = val * (t - xs[k]) + coef[k]
        return val

    terms = [f"{coef[0]:.6g}"]
    for k in range(1, n):
        terms.append(f"{coef[k]:+.6g}" + "".join(f"(x-{xs[j]:g})" for j in range(k)))
    poly = " ".join(terms)
    value = P(x) if x is not None else None
    steps = [f"P(x) = {poly}"] + ([f"P({x}) = {value:.10g}"] if x is not None else [])
    return Solution("Newton divided differences", value, table, steps,
                    extra={"coefficients": coef, "polynomial": P, "xs": xs, "ys": ys, "text": poly})


def newton_forward(xs, ys, x: float) -> Solution:
    """Newton forward-difference formula for equally spaced nodes."""
    xs, ys = _check_nodes(xs, ys)
    h = xs[1] - xs[0]
    if not np.allclose(np.diff(xs), h):
        raise NumericalError("Forward differences need equally spaced x values.")
    n = xs.size
    D = np.zeros((n, n))
    D[:, 0] = ys
    for j in range(1, n):
        for i in range(n - j):
            D[i, j] = D[i + 1, j - 1] - D[i, j - 1]
    s = (x - xs[0]) / h
    total, term = D[0, 0], 1.0
    for k in range(1, n):
        term *= (s - (k - 1)) / k
        total += term * D[0, k]
    table = [{"x_i": xs[i], **{("y" if j == 0 else f"Δ^{j}y"): D[i, j] for j in range(n - i)}} for i in range(n)]
    return Solution("Newton forward differences", total, table, steps=[f"s = (x - x0)/h = {s:.6g}"])


def least_squares(xs, ys, degree: int = 1) -> Solution:
    """Polynomial least squares via the normal equations (solved by our own Gaussian elimination)."""
    from .linear import gaussian_elimination

    xs, ys = np.array(xs, float), np.array(ys, float)
    if xs.size <= degree:
        raise NumericalError("Need more points than the polynomial degree.")
    V = np.vander(xs, degree + 1, increasing=True)
    sol = gaussian_elimination(V.T @ V, V.T @ ys)
    coef = sol.value
    fitted = V @ coef
    sse = float(np.sum((ys - fitted) ** 2))
    poly = " + ".join(f"{c:.6g}x^{k}" if k else f"{c:.6g}" for k, c in enumerate(coef))
    return Solution(f"Least squares (degree {degree})", coef,
                    [{"x": a, "y": b, "fit": c, "residual": b - c} for a, b, c in zip(xs, ys, fitted)],
                    steps=[f"p(x) = {poly}", f"SSE = {sse:.6g}"], error_estimate=sse,
                    extra={"xs": xs, "ys": ys})
