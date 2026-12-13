"""Build notebooks/numerical_methods_demo.ipynb (then execute it with nbconvert)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# MathToolbox-AI — numerical methods demo\n"
       "Every method below is implemented in `mathtoolbox/`; numpy/scipy appear only to *verify* results."),
    code("import sys, math; sys.path.insert(0, '..')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from mathtoolbox import roots, linear, interp, integrate, ode, errors\n"
         "pd.set_option('display.float_format', '{:.8g}'.format)"),
    md("## 1. Nonlinear equations: $f(x) = x^3 - x - 2$"),
    code("f = lambda x: x**3 - x - 2\n"
         "sol = roots.bisection(f, 1, 2, tol=1e-3)\n"
         "print(sol.summary()); sol.to_frame()"),
    code("for name, s in [('Newton', roots.newton(f, 1.0, lambda x: 3*x*x - 1, 1e-12)),\n"
         "                ('Secant', roots.secant(f, 1, 2, 1e-12))]:\n"
         "    print(f'{name:7s} root={s.value:.15f} iterations={s.iterations}')"),
    md("## 2. Linear systems"),
    code("A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]; b = [8, -11, -3]\n"
         "ge = linear.gaussian_elimination(A, b)\n"
         "print('\\n'.join(ge.steps[-4:])); print('numpy check:', np.linalg.solve(A, b))"),
    code("M = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]]; rhs = [15, 10, 10]\n"
         "gs = linear.gauss_seidel(M, rhs, tol=1e-10); gs.to_frame().head(8)"),
    md("## 3. Interpolation"),
    code("xs, ys = [1, 2, 4, 5], [1, 4, 16, 25]\n"
         "nd = interp.newton_divided(xs, ys, 3)\n"
         "print(nd.steps[0]); print('P(3) =', nd.value); nd.to_frame()"),
    md("## 4. Integration — the image-input example $\\int_0^2 x^2\\,dx$, Simpson 1/3, $n=4$"),
    code("s = integrate.simpson_13(lambda x: x*x, 0, 2, 4, exact=8/3)\n"
         "print('\\n'.join(s.steps)); s.to_frame()"),
    code("ns = [2, 4, 8, 16, 32, 64]; exact = math.e - 1\n"
         "et = [abs(integrate.trapezoidal(math.exp, 0, 1, n).value - exact) for n in ns]\n"
         "es = [abs(integrate.simpson_13(math.exp, 0, 1, n).value - exact) for n in ns]\n"
         "plt.loglog([1/n for n in ns], et, 'o-', label='trapezoidal')\n"
         "plt.loglog([1/n for n in ns], es, 's-', label='Simpson 1/3')\n"
         "plt.xlabel('h'); plt.ylabel('error'); plt.legend(); plt.grid(alpha=.3)\n"
         "print('orders:', errors.observed_order([1/n for n in ns], et), errors.observed_order([1/n for n in ns][:5], es[:5]))"),
    md("## 5. Differentiation"),
    code("integrate.differentiate(math.sin, 1.0, h=0.1, exact=math.cos(1.0)).to_frame()"),
    md("## 6. ODE: $y' = x + y,\\ y(0) = 1$ (exact $y = 2e^x - x - 1$)"),
    code("exact = lambda x: 2*math.exp(x) - x - 1\n"
         "for m in (ode.euler, ode.heun, ode.rk4):\n"
         "    r = m(lambda x, y: x + y, 0, 1, 0.5, h=0.1, exact=exact)\n"
         "    print(f'{r.method:22s} y(0.5) = {r.value:.8f}   error = {r.error_estimate:.2e}')\n"
         "ode.rk4(lambda x, y: x + y, 0, 1, 0.5, h=0.1, exact=exact).to_frame()"),
    md("## 7. AI-assisted input (text path; image/voice give text into the same pipeline)"),
    code("from mathtoolbox.ai_input import interpret, validate\nfrom mathtoolbox.solver import solve\n"
         "ex = interpret('Use bisection for x cubed minus x minus two, between one and two, tolerance 0.001', spoken=True)\n"
         "print(ex.normalized_text); print(ex.method, ex.expression, ex.a, ex.b, ex.tol)\n"
         "print(validate(ex)); print(solve(ex).value)"),
]
nbf.write(nb, ROOT / "notebooks" / "numerical_methods_demo.ipynb")
print("written")
