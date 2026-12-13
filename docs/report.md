# MathToolbox-AI: A Python Toolkit for CS301 Numerical Methods with Image and Voice Exercise Input

CS301 Applied Math for Computing · Course Project Report · Student: Ahmad Nasser Mohammed Farhan (ID 231100438)

## 1. Problem and goals

Students practise numerical methods by working exercises such as "use bisection on x³ − x − 2 in [1, 2] to 10⁻³" or "evaluate ∫₀² x² dx with Simpson's 1/3 rule, n = 4". Doing these by hand is slow, and most calculators hide the intermediate steps. Our goal was a reusable Python toolkit that:

1. implements the core CS301 methods ourselves and verifies them against independent references;
2. accepts an exercise as **typed text**, an **image** (printed or handwritten), or **speech**;
3. converts the input into an *editable, structured* exercise that the user must **confirm** before anything is computed;
4. validates prerequisites, solves with *our own* code, and explains the result with tables, plots and error estimates.

The AI components only recognise the input. They never produce the answer, and nothing they output is executed.

## 2. Numerical algorithms

All methods return one `Solution` object (value, iteration table, steps, error estimate, convergence flag, warnings), so the GUI, CLI, tests and experiments share one interface.

**Linear systems** (`linear.py`). Gaussian elimination with partial pivoting records every row operation. It reports the residual ‖Ax − b‖∞, the determinant and the cost (2n³/3 flops). We also implement Doolittle LU with pivoting (PA = LU) and forward/back substitution, and build the determinant (with permutation parity) and the inverse on top of them. The ∞-norm condition number and the iterative Jacobi and Gauss-Seidel methods are included, with a diagonal-dominance check that warns when convergence is not guaranteed. Singularity is detected with a *relative* pivot threshold of ε·max|aᵢⱼ|·n.

**Nonlinear equations** (`roots.py`). Bisection checks for a sign change and stops when the bracket half-width (b − a)/2 < tol, a guaranteed error bound; it also reports the theoretical iteration count. False position, Newton-Raphson (with a symbolic derivative from SymPy when the expression is known, otherwise a central difference), secant and fixed-point iteration are also implemented. The observed order of convergence is estimated from successive corrections, ignoring differences at round-off level.

**Interpolation** (`interp.py`). Lagrange form (showing each basis value Lᵢ(x)), Newton divided differences (full table plus nested evaluation of the polynomial), Newton forward differences for equally spaced data, and polynomial least squares through the normal equations, solved by our own Gaussian elimination.

**Integration and differentiation** (`integrate.py`). Composite trapezoidal, Simpson 1/3 (n even), Simpson 3/8 (n a multiple of 3), midpoint and Romberg rules. Each calculation table lists xᵢ, f(xᵢ), the weight and the weighted value. A Richardson a-posteriori error estimate is |Tₙ − Tₙ/₂|/3 for the trapezoidal rule and |Sₙ − Sₙ/₂|/15 for Simpson's rule. When SymPy can integrate the function exactly, the true error is shown as well. Derivatives use forward, backward and central differences, a second-derivative formula and Richardson extrapolation.

**ODEs** (`ode.py`). Euler, Heun (improved Euler), the midpoint method and classical RK4 for y′ = f(x, y). When an exact solution is supplied, each step is compared with it.

## 3. AI input pipeline

**Acquire.** The Streamlit GUI has three tabs. The *Text* tab offers example exercises. The *Image* tab accepts an upload, a camera photo or a sample image. The *Voice* tab offers in-browser recording (`st.audio_input`), an upload or a sample recording. The source image, audio player and recognised text or transcript are always displayed.

**Recognize.**
- *Image:* **RapidOCR** (PP-OCR models in ONNX) runs fully offline. Text boxes are grouped into lines, and a post-processing step fixes typical OCR confusions in mathematics (`x~3` → `x^3`, `0.oo1` → `0.001`, a stray capital `X`, `t0l` → `tol`).
- *Voice:* **faster-whisper** (`base.en`, int8, on the CPU) runs locally. Its initial prompt is biased with mathematical vocabulary. A spoken-math translator converts number words and phrases into symbols, for example "x cubed minus x minus two" → `x^3 - x - 2` and "zero point zero zero one" → `0.001`.
- *Structure:* a rule-based recogniser extracts the method, the function, the interval, initial guesses, the tolerance, n, h, matrices (as nested lists, augmented matrices or systems of equations), data points and ODE initial conditions.

**Safe parsing.** Untrusted text is normalised (Unicode, LaTeX, implicit multiplication) and parsed with `ast.parse`. Each node is checked against a whitelist: numbers, the allowed variables, `+ − × ÷ ^`, unary minus, and calls to 15 named math functions. The checked tree is then evaluated by our own interpreter and converted to SymPy node by node. `eval` and `sympify` are never called. Code-injection strings such as `__import__('os')`, attribute access, lambdas and power towers like `9**9**9**9` are rejected; this is covered by 16 tests.

**Confirm and override.** The interpretation appears as an editable form: a method selector, the expression rendered as LaTeX, and parameter fields. When the user did not name a method, an **explainable suggestion** is shown. For example: "n = 5 is odd, so Simpson's 1/3 is not applicable; using the trapezoidal rule" or "An interval [a, b] was given: bisection is guaranteed to converge if f changes sign". The suggestion can always be overridden. The *Solve* button stays disabled until validation passes and the user ticks "I approve this interpretation".

**Validate.** The validator reports missing fields (it asks for *a* and *b* if only a function was given) and checks prerequisites: a sign change for bracketing methods, f′(x₀) ≠ 0 for Newton, even n for Simpson 1/3, a multiple of 3 for the 3/8 rule, a square matrix with a matching right-hand side, distinct interpolation nodes, a defined integrand at every node, and x_end > x₀ for ODEs.

**Solve and explain.** `solver.py` maps the confirmed exercise to our algorithm. The GUI shows the result, the error estimate, the iteration table, the steps, a plot (function and root with a convergence curve, the shaded integral with its nodes, the interpolant through the data, or the ODE trajectory against the exact solution) and any warnings. The solution can be exported as Markdown.

## 4. Experiments

All figures and tables are reproduced by `python experiments/run_experiments.py`; see `experiments/results/summary.md`.

**Root finding** (f = x³ − x − 2, tol = 10⁻¹⁴). Bisection needed 47 iterations (observed order p ≈ 1.00), false position 27 (p ≈ 1.00), secant 8 (p ≈ 1.63, theory 1.618) and Newton 7 (p ≈ 2.00). Newton's quadratic convergence and the secant's golden-ratio order show clearly in `roots_convergence.png`.

![Root finding convergence](../experiments/results/roots_convergence.png)

**Integration** (∫₀¹ eˣ dx, n = 2…256). Observed orders: trapezoidal 2.00, midpoint 2.00, Simpson 1/3 3.99, Simpson 3/8 4.00. The midpoint error is about half the trapezoidal error, as theory predicts. Simpson 1/3 with n = 256 reaches 2.2 × 10⁻¹². In the doc's example, ∫₀² x² dx with n = 4 is exact (8/3), because Simpson's rule integrates cubics exactly.

![Integration error vs h](../experiments/results/integration_error.png)

**Differentiation.** For d/dx sin x at x = 1, the error first falls like O(h) (forward) and O(h²) (central), then grows again as round-off dominates. The measured best step sizes were 3 × 10⁻⁸ for the forward difference (theory √ε ≈ 1.5 × 10⁻⁸) and 3 × 10⁻⁶ for the central difference (theory ε^(1/3) ≈ 6 × 10⁻⁶).

![Differentiation error](../experiments/results/differentiation_error.png)

**ODEs** (y′ = x + y, y(0) = 1, error at x = 1). Observed orders: Euler 0.96, Heun 1.96, RK4 3.96. With h = 0.1 and five steps, RK4 gives y(0.5) = 1.7974413 against the exact 1.7974425.

![ODE global error](../experiments/results/ode_error.png)

**Linear systems.** On random diagonally shifted systems up to n = 120, our Gaussian elimination matches `numpy.linalg.solve` to about 10⁻¹⁷, and its runtime grows roughly like n³. As expected, it is orders of magnitude slower than LAPACK, because it is written as interpreted Python loops. Gauss-Seidel needed 8–13 iterations on these diagonally dominant systems. The Hilbert experiment illustrates conditioning: as cond∞(H) grows from 27 (n = 2) to 3.5 × 10¹³ (n = 10), the relative error of the computed solution grows from 7 × 10⁻¹⁶ to 6 × 10⁻⁴, roughly cond · ε.

**Recognition quality.** On our sample set, recognition was correct for 10/10 typed exercises (including one unsupported input, which was correctly rejected), 5/5 images (printed integral, printed bisection, a 3×3 system, handwriting-style Newton, and a non-math image that was correctly rejected) and 4/4 voice recordings (bisection, Simpson, Newton, RK4). In each case the method was identified correctly and the solved value matched the reference. OCR took 0.3–0.9 s per image, and Whisper 0.6–2.1 s per clip on a laptop CPU. Mean OCR confidence was 0.93, mean speech confidence 0.95. The correction flow was needed in practice: raw OCR returned `x~3 - X - 2` and `tolerance 0.oo1`, and the integral sign was read as "S。". The OCR clean-up rules repaired the first two. For the integral, the redundant written form ("Integrate x^2 from 0 to 2") carried the information, and the user could also fix the text in the editable box.

## 5. Testing

`pytest` runs 109 tests. Numerical results are checked against known answers and independent references (`numpy.linalg`, `scipy.integrate.quad`, `scipy.optimize.brentq`, `solve_ivp`, `numpy.polyfit`), including empirical convergence orders. Edge cases include no sign change, a zero derivative, singular and non-square matrices, pivoting-dependent systems, odd n for Simpson, duplicate nodes and divergent fixed-point iterations. Parser and recognition tests cover valid, ambiguous and unsupported inputs, injection attempts and every matrix layout. The media tests run the real OCR and Whisper models on every sample (marked `slow`), check that unsafe or corrupt files are rejected, and check that unknown recognition backends are refused.

## 6. Limitations

- The recogniser is rule-based. Exercises worded very differently from the supported patterns may need manual correction in the confirm step, which is by design.
- Local OCR reads printed text and neat handwriting-style fonts well, but not real 2-D handwritten notation (fractions, integral limits). Our image samples are rendered, not photographed, so accuracy on real photos will be lower.
- The voice samples are synthesised with macOS text-to-speech. Real speakers, accents and noise will lower accuracy, and only English is supported for now. Expressions are single-variable (two variables for ODEs), with no piecewise functions or systems of nonlinear equations.
- Our algorithms favour clarity over speed and are much slower than LAPACK and QUADPACK for large problems.

## 7. Privacy and safety

Images and recordings never leave the machine: both the OCR and the speech models run locally, and no network service or API key is used. Uploaded images are re-encoded, which strips their metadata. All uploads are treated as untrusted: they are checked by magic bytes, size and pixel count. AI output is treated as untrusted text: it is parsed by the whitelist grammar, shown to the user and confirmed before use, and it is never executed.
