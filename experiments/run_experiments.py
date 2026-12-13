"""Reproducible experiments for the report.

    python experiments/run_experiments.py           # numerical + recognition
    python experiments/run_experiments.py --no-media  # skip OCR / Whisper

Outputs go to experiments/results/ (PNG figures, CSV tables, summary.md).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathtoolbox import errors, integrate, linear, ode, roots  # noqa: E402
from mathtoolbox.ai_input import interpret  # noqa: E402
from mathtoolbox.solver import solve  # noqa: E402

OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)
summary = ["# Experiment results", ""]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 1. root finding convergence
def exp_roots():
    f = lambda x: x ** 3 - x - 2  # noqa: E731
    df = lambda x: 3 * x ** 2 - 1  # noqa: E731
    true = 1.5213797068045676
    runs = {
        "Bisection": roots.bisection(f, 1, 2, 1e-14),
        "False position": roots.false_position(f, 1, 2, 1e-14),
        "Secant": roots.secant(f, 1, 2, 1e-14),
        "Newton": roots.newton(f, 1.0, df, 1e-14),
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for name, sol in runs.items():
        key = "c" if "c" in sol.table[0] else ("x_n+1" if "x_n+1" in sol.table[0] else "x_n")
        errs = [abs(r[key] - true) for r in sol.table]
        errs = [e if e > 0 else 1e-17 for e in errs]
        ax.semilogy(range(1, len(errs) + 1), errs, "o-", label=name)
        xs = [r[key] for r in sol.table]
        p = roots.estimate_order(xs)
        rows.append({"method": name, "iterations": sol.iterations, "root": sol.value,
                     "abs error": abs(sol.value - true), "observed order p": p})
    ax.set_xlabel("iteration")
    ax.set_ylabel("|x_k - x*|")
    ax.set_title("Root finding: f(x) = x³ - x - 2")
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, "roots_convergence.png")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "roots.csv", index=False)
    summary.extend(["## 1. Root finding (x^3 - x - 2, tol 1e-14)", "", t.to_markdown(index=False, floatfmt=".4g"),
                    "", "![](roots_convergence.png)", ""])


# ---------------------------------------------------------------- 2. integration error vs h
def exp_integration():
    f, exact = math.exp, math.e - 1
    ns = [2, 4, 8, 16, 32, 64, 128, 256]
    data = {"n": ns}
    for name, fn in [("Trapezoidal", integrate.trapezoidal), ("Midpoint", integrate.midpoint),
                     ("Simpson 1/3", integrate.simpson_13)]:
        data[name] = [abs(fn(f, 0, 1, n).value - exact) for n in ns]
    data["Simpson 3/8"] = [abs(integrate.simpson_38(f, 0, 1, 3 * n).value - exact) for n in ns]
    t = pd.DataFrame(data)
    t["n"] = t["n"].astype(str)
    hs = [1 / n for n in ns]
    orders = {k: errors.observed_order(hs if k != "Simpson 3/8" else [1 / (3 * n) for n in ns],
                                       [e for e in v]) for k, v in data.items() if k != "n"}
    # Simpson reaches machine precision quickly; fit its order on the first points only
    orders["Simpson 1/3"] = errors.observed_order(hs[:5], data["Simpson 1/3"][:5])
    orders["Simpson 3/8"] = errors.observed_order([1 / (3 * n) for n in ns][:4], data["Simpson 3/8"][:4])
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in data:
        if k != "n":
            ax.loglog(hs, data[k], "o-", label=f"{k} (p≈{orders[k]:.2f})")
    ax.set_xlabel("h = 1/n")
    ax.set_ylabel("absolute error")
    ax.set_title("∫₀¹ eˣ dx: error vs step size")
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "integration_error.png")
    t.to_csv(OUT / "integration.csv", index=False)
    summary.extend(["## 2. Numerical integration of e^x on [0,1]", "", t.to_markdown(index=False, floatfmt=".3e"),
                    "", "Observed orders: " + ", ".join(f"{k}: {v:.2f}" for k, v in orders.items()),
                    "", "![](integration_error.png)", ""])


# ---------------------------------------------------------------- 3. differentiation: truncation vs round-off
def exp_differentiation():
    hs = np.logspace(-1, -13, 25)
    x, exact = 1.0, math.cos(1.0)
    fwd = [abs(integrate.forward_difference(math.sin, x, h) - exact) for h in hs]
    cen = [abs(integrate.central_difference(math.sin, x, h) - exact) for h in hs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hs, fwd, "o-", label="forward O(h)")
    ax.loglog(hs, cen, "s-", label="central O(h²)")
    ax.set_xlabel("h")
    ax.set_ylabel("|error|")
    ax.set_title("d/dx sin(x) at x=1: truncation vs round-off")
    ax.invert_xaxis()
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "differentiation_error.png")
    best_f, best_c = hs[int(np.argmin(fwd))], hs[int(np.argmin(cen))]
    summary.extend(["## 3. Finite differences", "",
                    f"Best h: forward ≈ {best_f:.1e} (theory √ε ≈ 1.5e-8), central ≈ {best_c:.1e} (theory ε^(1/3) ≈ 6e-6). "
                    "Below these, round-off dominates.", "", "![](differentiation_error.png)", ""])


# ---------------------------------------------------------------- 4. ODE orders
def exp_ode():
    F = lambda x, y: x + y  # noqa: E731
    exact = 2 * math.e - 2
    ns = [5, 10, 20, 40, 80, 160]
    data = {"h": [1 / n for n in ns]}
    for name, fn in [("Euler", ode.euler), ("Heun", ode.heun), ("RK4", ode.rk4)]:
        data[name] = [abs(fn(F, 0, 1, 1, n=n).value - exact) for n in ns]
    t = pd.DataFrame(data)
    orders = {k: errors.observed_order(data["h"], data[k]) for k in ("Euler", "Heun", "RK4")}
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in orders:
        ax.loglog(data["h"], data[k], "o-", label=f"{k} (p≈{orders[k]:.2f})")
    ax.set_xlabel("h")
    ax.set_ylabel("|y_N - y(1)|")
    ax.set_title("y' = x + y, y(0)=1: global error at x = 1")
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "ode_error.png")
    t.to_csv(OUT / "ode.csv", index=False)
    summary.extend(["## 4. ODE solvers", "", t.to_markdown(index=False, floatfmt=".3e"), "",
                    "Observed orders: " + ", ".join(f"{k}: {v:.2f}" for k, v in orders.items()), "",
                    "![](ode_error.png)", ""])


# ---------------------------------------------------------------- 5. linear systems: runtime + accuracy
def exp_linear():
    rng = np.random.default_rng(0)
    rows = []
    for n in [10, 20, 40, 80, 120]:
        A = rng.normal(size=(n, n)) + n * np.eye(n)
        b = rng.normal(size=n)
        ref = np.linalg.solve(A, b)
        sol, t_ge = errors.timed(linear.gaussian_elimination, A, b, repeat=1)
        gs, t_gs = errors.timed(linear.gauss_seidel, A, b, tol=1e-10, repeat=1)
        _, t_np = errors.timed(np.linalg.solve, A, b, repeat=3)
        rows.append({"n": n, "GE time [s]": t_ge, "GS time [s]": t_gs, "GS iters": gs.iterations,
                     "numpy time [s]": t_np, "GE max error": float(np.max(np.abs(sol.value - ref))),
                     "GE flops 2n³/3": round(2 * n ** 3 / 3)})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(t["n"], t["GE time [s]"], "o-", label="our Gaussian elimination")
    ax.loglog(t["n"], t["GS time [s]"], "s-", label="our Gauss-Seidel")
    ax.loglog(t["n"], t["numpy time [s]"], "^-", label="numpy.linalg.solve (LAPACK)")
    ref = t["GE time [s]"].iloc[-1] * (t["n"] / t["n"].iloc[-1]) ** 3
    ax.loglog(t["n"], ref, "k--", alpha=.5, label="∝ n³")
    ax.set_xlabel("n")
    ax.set_ylabel("time [s]")
    ax.set_title("Linear solvers: runtime")
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "linear_runtime.png")
    t.to_csv(OUT / "linear.csv", index=False)
    # conditioning experiment: Hilbert matrices
    hil = []
    for n in range(2, 11, 2):
        H = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)])
        x_true = np.ones(n)
        x = linear.gaussian_elimination(H, H @ x_true).value
        hil.append({"n": n, "cond_inf(H)": linear.condition_number(H),
                    "rel error": float(np.max(np.abs(x - x_true)))})
    h = pd.DataFrame(hil)
    h["n"] = h["n"].astype(str)
    h.to_csv(OUT / "hilbert.csv", index=False)
    summary.extend(["## 5. Linear systems", "", t.to_markdown(index=False, floatfmt=".3g"), "",
                    "![](linear_runtime.png)", "", "Ill-conditioning (Hilbert matrix, x = ones):", "",
                    h.to_markdown(index=False, floatfmt=".3e"), ""])


# ---------------------------------------------------------------- 6. recognition quality
TEXT_CASES = [
    ("Use bisection for f(x) = x^3 - x - 2 on [1, 2] with tolerance 0.001", "bisection", 1.5213797),
    ("∫₀² x² dx Simpson's 1/3, n = 4", "simpson13", 8 / 3),
    ("\\int_{0}^{1} e^{x} dx, trapezoidal, n = 50", "trapezoidal", math.e - 1),
    ("Newton-Raphson f(x) = cos(x) - x, x0 = 1", "newton", 0.7390851),
    ("secant for e^x - 3x, x0 = 0, x1 = 1", "secant", 0.6190613),
    ("Solve 2x + y - z = 8, -3x - y + 2z = -11, -2x + y + 2z = -3", "gauss", 2.0),
    ("Lagrange x = [1, 2, 4], y = [1, 4, 16], estimate f(3)", "lagrange", 9.0),
    ("RK4 y' = x + y, y(0) = 1, h = 0.1, find y(0.5)", "rk4", 1.7974425),
    ("Find a root of x^2 - 2 between 1 and 2", "bisection", 1.4142136),
    ("Shopping list: milk, eggs", None, None),
]


def _score(text, method, expected, spoken=False):
    ex = interpret(text, spoken=spoken)
    ok_method = ex.method == method
    try:
        v = solve(ex).value
        v = float(v[0]) if hasattr(v, "__len__") else float(v)
        ok_value = expected is not None and abs(v - expected) < 1e-3
    except Exception:
        v, ok_value = None, expected is None
    return ex, ok_method, ok_value, v


def exp_recognition(media: bool):
    rows = []
    for text, m, e in TEXT_CASES:
        ex, okm, okv, v = _score(text, m, e)
        rows.append({"channel": "text", "input": text[:60], "method": ex.method, "method ok": okm,
                     "solved correctly": okv})
    if media:
        from mathtoolbox.ai_input.image_input import recognize_image
        from mathtoolbox.ai_input.voice_input import transcribe

        img_cases = {"integral_simpson.png": ("simpson13", 8 / 3), "bisection_printed.png": ("bisection", 1.5213797),
                     "gauss_system.png": ("gauss", 2.0), "newton_handwritten.png": ("newton", 0.7390851),
                     "not_math.png": (None, None)}
        for name, (m, e) in img_cases.items():
            t0 = time.perf_counter()
            rec = recognize_image(ROOT / "samples" / name)
            dt = time.perf_counter() - t0
            ex, okm, okv, v = _score(rec.text, m, e)
            rows.append({"channel": "image (local OCR)", "input": name, "recognised": rec.text.replace("\n", " / "),
                         "confidence": round(rec.confidence, 3), "method": ex.method, "method ok": okm,
                         "solved correctly": okv, "latency [s]": round(dt, 2)})
        voice_cases = {"voice_bisection.wav": ("bisection", 1.5213797), "voice_simpson.wav": ("simpson13", 8 / 3),
                       "voice_newton.wav": ("newton", 2 ** .5), "voice_rk4.wav": ("rk4", 1.7974425)}
        for name, (m, e) in voice_cases.items():
            t0 = time.perf_counter()
            v = transcribe(ROOT / "samples" / name)
            dt = time.perf_counter() - t0
            ex, okm, okv, val = _score(v.transcript, m, e, spoken=True)
            rows.append({"channel": "voice (Whisper base.en)", "input": name, "recognised": v.transcript,
                         "confidence": round(v.confidence, 3), "method": ex.method, "method ok": okm,
                         "solved correctly": okv, "latency [s]": round(dt, 2)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "recognition.csv", index=False)
    acc = t.groupby("channel")[["method ok", "solved correctly"]].mean()
    summary.extend(["## 6. Recognition quality", "", t.astype(object).fillna("").to_markdown(index=False), "",
                    "Accuracy by channel:", "", acc.to_markdown(floatfmt=".0%"), ""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-media", action="store_true")
    args = ap.parse_args()
    exp_roots()
    exp_integration()
    exp_differentiation()
    exp_ode()
    exp_linear()
    exp_recognition(media=not args.no_media)
    (OUT / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
