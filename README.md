# MathToolbox-AI

**CS301 Applied Math for Computing**: a Python toolkit of numerical methods that you can feed by **typing**, **uploading a photo**, or **speaking** an exercise.

The AI is used only to *recognise* the exercise. Every number is computed by the toolkit's own algorithms in `mathtoolbox/`. No LLM produces answers, and no AI output is ever executed as code.

```
 Text / Image / Voice ──► Acquire ──► Recognize ──► Confirm (editable) ──► Validate ──► Solve ──► Explain
                          (OCR,        (rule-based      user approves,      sign change,   our own    table, plot,
                           Whisper)     parser + safe   can override        even n, ...    algorithm  error, export
                                        AST whitelist)  the method
```

## Methods implemented (from scratch)

| Area | Methods (`module`) |
|---|---|
| Linear algebra | Gaussian elimination with partial pivoting, back/forward substitution, LU (PA = LU), determinant, inverse, condition number, Jacobi, Gauss-Seidel, matrix multiply/transpose (`linear.py`) |
| Nonlinear equations | Bisection, false position, Newton-Raphson (symbolic or numeric f′), secant, fixed-point, order-of-convergence estimate (`roots.py`) |
| Interpolation / approximation | Lagrange, Newton divided differences, Newton forward differences, polynomial least squares (`interp.py`) |
| Integration | Composite trapezoidal, Simpson 1/3, Simpson 3/8, midpoint, Romberg, with Richardson error estimates (`integrate.py`) |
| Differentiation | Forward, backward, central, second derivative, Richardson extrapolation (`integrate.py`) |
| ODEs | Euler, Heun (RK2), midpoint (RK2), classical RK4 (`ode.py`) |
| Error analysis | Absolute/relative error, significant digits, observed order of convergence, timing (`errors.py`) |

Every method returns a `Solution` object containing the value, an iteration/calculation table, explanatory steps, an error estimate, a convergence flag and any warnings.

## Quick start (any computer)

Install **Python 3.12** (3.10–3.12 work; 3.13+ is not supported by the OCR package), then double-click (or run from a terminal):

- **Windows:** `run_windows.bat`
- **macOS / Linux:** `./run_mac_linux.sh`

The first run sets up `.venv` and installs the packages (a few minutes, internet needed). After that the app opens in the browser at http://localhost:8501.

## Install (manual)

```bash
cd MathToolbox-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer is required (developed on 3.12). The first voice transcription downloads the Whisper `base.en` weights (~150 MB) once.

## Run

```bash
streamlit run mathtoolbox/app.py                                # GUI (recommended)
python -m mathtoolbox "Use bisection for x^3 - x - 2 on [1, 2], tol 0.001"   # CLI, asks you to confirm
python -m mathtoolbox --image samples/integral_simpson.png
python -m mathtoolbox --voice samples/voice_bisection.wav
pytest                         # 109 tests; add -m "not slow" to skip the OCR/Whisper ones
python experiments/run_experiments.py                           # regenerates experiments/results/
```

In PyCharm, the project ships with run configurations: **Streamlit App**, **All tests**, **Experiments** and **CLI demo**.

## AI input: what is supported

| Channel | Engine | Privacy |
|---|---|---|
| Text | rule-based parser | local |
| Image | **RapidOCR** (ONNX) | local, offline |
| Voice | **faster-whisper** `base.en` | local, offline |

**Recognised syntax**
- Expressions in *x* (and *y* for ODEs): `+ - * / ^`, `sin cos tan asin acos atan sinh cosh tanh exp ln log log10 sqrt abs`, `pi`, `e`, implicit multiplication (`2x`, `(x+1)(x-1)`), Unicode `x² − 2·x`, LaTeX `\frac{}{}`, `\sqrt{}`.
- Integrals: `∫₀² x² dx`, `∫_0^2 …`, `\int_{0}^{2} … dx`, `integral of … from a to b`, `integrate … from a to b`.
- Linear systems: `2x + y - z = 8, …`, `A = [[2,1],[1,3]], b = [3,5]`, augmented `[[1,1,3],[1,-1,1]]`, `[2 1 | 3; 1 3 | 5]`.
- Data: `x = [..], y = [..]`, or point lists `(1, 2), (3, 4)`; `estimate f(3)`.
- ODE: `y' = x + y, y(0) = 1, h = 0.1, find y(0.5)` (also `dy/dx = …`).
- Parameters: `tol / tolerance / error`, `n = 4` / `4 subintervals`, `x0 = …` / `initial guess` / `starting at`, `on [a, b]` / `between a and b` / `from a to b`, `h = …` / `step size`.
- Spoken phrases: *squared, cubed, to the power of, plus, minus, times, divided by, over, negative, sine/cosine/tangent of, e to the, square root of, natural log of, y of zero, y prime, equals*, and number words (*zero point zero zero one* → 0.001, *twenty five* → 25).

**Ambiguity handling.** Phrases such as *sin x squared* (sin(x²) or sin(x)²?), *e to the x plus one*, or *x two* raise a warning, and the user corrects the expression in the confirm step.

**Unsupported input** (no method recognised, unknown symbols, unsupported functions) produces a clear message, and the solve button stays disabled.

## Safety

- Untrusted text is **never** given to `eval`, `exec` or `sympify`. It is parsed with `ast.parse`, every node is checked against a whitelist (numbers, allowed variables, `+ - * / **`, a fixed set of functions), and the tree is evaluated by our own interpreter. Power towers like `9**9**9**9` and exponents above 100 are rejected.
- Uploaded files are checked by magic bytes, limited in size (10 MB for images, 25 MB for audio) and pixel count, and images are re-encoded before use.
- All recognition runs offline; no data is sent to any server and no secrets are needed.

## Repository layout

```
mathtoolbox/
  linear.py  roots.py  interp.py  integrate.py  ode.py  errors.py  result.py
  solver.py          # Exercise -> our algorithms
  plots.py export.py # figures, Markdown export
  app.py             # Streamlit GUI      __main__.py  # CLI
  ai_input/
    math_parser.py   # safe parser, spoken-math, exercise recognition, method suggestion
    validation.py    # prerequisites & missing values
    image_input.py   # RapidOCR
    voice_input.py   # faster-whisper
    media.py         # untrusted-media checks
notebooks/           # numerical_methods_demo.ipynb (executed)
samples/             # sample images (printed + handwriting-style) and spoken WAVs
tests/               # numerical, parser/recognition, media (valid, ambiguous, unsupported)
experiments/         # run_experiments.py + results/ (figures, CSV, summary.md)
scripts/             # make_samples.py, build_notebook.py, build_report.py
docs/report.md       # project report (report.pdf is generated from it)
```

## Costs

Everything runs locally and offline at no cost. No API keys or accounts are needed.
