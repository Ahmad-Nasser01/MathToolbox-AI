"""Matplotlib figures for solutions (returned as Figure objects)."""
from __future__ import annotations

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .ai_input.math_parser import METHODS  # noqa: E402
from .result import Solution  # noqa: E402


def _safe_eval(f, xs):
    out = []
    for x in xs:
        try:
            out.append(float(f(x)))
        except (ValueError, ZeroDivisionError, OverflowError):
            out.append(np.nan)
    return np.array(out)


def plot_solution(method: str, sol: Solution, ex=None):
    cat = METHODS.get(method, ("", ""))[1]
    f = sol.extra.get("function")
    if cat == "root":
        return _plot_root(sol, f, ex)
    if cat == "integral" and f is not None:
        return _plot_integral(sol, f, ex, method)
    if cat == "interp":
        return _plot_interp(sol, ex)
    if cat == "ode":
        return _plot_ode(sol)
    if cat == "linear" and sol.table and "max|dx|" in sol.table[0]:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.semilogy([r["k"] for r in sol.table], [r["max|dx|"] for r in sol.table], "o-")
        ax.set_xlabel("iteration k")
        ax.set_ylabel("max |x_k - x_k-1|")
        ax.set_title(f"{sol.method}: convergence")
        ax.grid(alpha=.3)
        fig.tight_layout()
        return fig
    return None


def _plot_root(sol, f, ex):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    root = float(sol.value)
    if ex is not None and ex.a is not None and ex.b is not None:
        lo, hi = ex.a, ex.b
    else:
        lo, hi = root - 2, root + 2
    pad = 0.1 * (hi - lo)
    xs = np.linspace(lo - pad, hi + pad, 400)
    if f is not None:
        ax1.plot(xs, _safe_eval(f, xs), label="f(x)")
    ax1.axhline(0, color="k", lw=.8)
    ax1.plot([root], [0], "ro", label=f"root ≈ {root:.6g}")
    ax1.set_title("Function and root")
    ax1.legend()
    ax1.grid(alpha=.3)
    err_key = next((k for k in ("error bound", "|dx|", "|c_k - c_k-1|") if sol.table and k in sol.table[0]), None)
    if err_key:
        errs = [r[err_key] for r in sol.table if r[err_key] == r[err_key] and r[err_key] > 0]
        ax2.semilogy(range(1, len(errs) + 1), errs, "o-")
        ax2.set_xlabel("iteration")
        ax2.set_ylabel(err_key)
        ax2.set_title("Convergence")
        ax2.grid(alpha=.3)
    fig.tight_layout()
    return fig


def _plot_integral(sol, f, ex, method):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    a, b = ex.a, ex.b
    xs = np.linspace(a, b, 400)
    ax.plot(xs, _safe_eval(f, xs), "b", label="f(x)")
    nodes = sol.extra.get("xs", [])
    if nodes:
        ys = _safe_eval(f, nodes)
        if method == "trapezoidal":
            ax.fill_between(nodes, ys, alpha=.25, step=None, label="trapezoids")
        else:
            ax.fill_between(xs, _safe_eval(f, xs), alpha=.25, label="area")
        ax.plot(nodes, ys, "ro", label="nodes")
        ax.vlines(nodes, 0, ys, colors="r", alpha=.3)
    ax.axhline(0, color="k", lw=.8)
    ax.set_title(f"{sol.method}: ≈ {float(sol.value):.8g}")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def _plot_interp(sol, ex):
    xs, ys = np.array(sol.extra.get("xs", ex.xs)), np.array(sol.extra.get("ys", ex.ys))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(xs, ys, "ko", label="data")
    t = np.linspace(xs.min(), xs.max(), 300)
    if "polynomial" in sol.extra:
        ax.plot(t, [sol.extra["polynomial"](v) for v in t], label="Newton polynomial")
    elif sol.method.startswith("Least"):
        ax.plot(t, sum(c * t ** k for k, c in enumerate(sol.value)), label="least-squares fit")
    elif sol.method.startswith("Lagrange"):
        from .interp import lagrange

        ax.plot(t, [lagrange(xs, ys, v).value for v in t], label="Lagrange polynomial")
    if ex is not None and ex.eval_at is not None and sol.value is not None and np.isscalar(sol.value):
        ax.plot([ex.eval_at], [sol.value], "r*", ms=12, label=f"P({ex.eval_at}) = {sol.value:.6g}")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def _plot_ode(sol):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(sol.extra["xs"], sol.extra["ys"], "o-", label=sol.method)
    if sol.table and "exact" in sol.table[0]:
        ax.plot(sol.extra["xs"], [r["exact"] for r in sol.table], "k--", label="exact")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig
