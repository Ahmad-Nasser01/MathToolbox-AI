# Live demo script (about 8 minutes)

Before the demo: `streamlit run mathtoolbox/app.py` (or the **Streamlit App** run configuration in PyCharm). Transcribe one sample once beforehand so the Whisper model is already downloaded and cached.

## 0. Intro (1 min)
- The pipeline is Acquire → Recognize → Confirm → Validate → Solve → Explain.
- The AI only *reads* the exercise. All numbers come from our own code in `mathtoolbox/`.

## 1. Text: bisection (2 min)
1. In the **Text** tab, load the example *Bisection* and click **Use this text**.
2. Point out the recognised method, f(x), a, b and the tolerance.
3. Change the interval to [2, 3]. The validator shows *"No sign change"*, and Solve stays disabled.
4. Restore [1, 2], tick **approve**, and click **Solve**.
5. Show the iteration table (a, b, c, f(c), error bound), the plot with its convergence curve, and the final error bound of 9.8 × 10⁻⁴ (below tol = 0.001) after 10 iterations.
6. Switch the method to Newton-Raphson (override) and show the 2nd-order convergence.

## 2. Image: Simpson's rule (2 min)
1. In the **Image** tab, pick `integral_simpson.png` (or upload a photo of a printed exercise).
2. Click **Recognize image** and show the raw OCR text. The integral sign is misread ("S。"), but the written line is understood.
3. Edit n from 4 to 3. The validator says *"Simpson's 1/3 rule needs an even n"*. Set it back to 4.
4. Click **Solve** and show the table of weights 1 4 2 4 1, the result 2.6666667, the exact value 8/3 from the SymPy check, and a true error at round-off level.

## 3. Voice: root finding (2 min)
1. In the **Voice** tab, record: *"Use bisection for x cubed minus x minus two, between one and two, tolerance zero point zero zero one."* Or use `voice_bisection.wav`.
2. Click **Transcribe** and show the transcript and its symbolic form `x^3 - x - 2`.
3. Confirm the bounds, then solve, and show the final answer 1.5205.
4. Optionally say *"sine of x squared …"* to show the ambiguity warning.

## 4. Wrap-up (1 min)
- Run `pytest` and show 109 passing tests.
- Show `experiments/results/`: observed orders of 2 / 4 / 1 / 2 / 4, Newton p ≈ 2.0, and the Hilbert conditioning table.
- Privacy: OCR and Whisper run locally, so nothing leaves the computer.
