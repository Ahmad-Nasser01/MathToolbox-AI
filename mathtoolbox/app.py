"""Streamlit GUI for MathToolbox-AI.

Run:  streamlit run mathtoolbox/app.py

Workflow: Acquire -> Recognize -> Confirm (editable) -> Validate -> Solve -> Explain.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `streamlit run mathtoolbox/app.py`
    sys.path.insert(0, str(ROOT))

import re  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from mathtoolbox.ai_input.math_parser import (METHODS, NUM, Exercise, UnsupportedInput,  # noqa: E402
                                              interpret, parse_expression, suggest_method)
from mathtoolbox.ai_input.media import MediaError  # noqa: E402
from mathtoolbox.ai_input.validation import REQUIRED, validate, variables_for  # noqa: E402
from mathtoolbox.export import to_markdown  # noqa: E402
from mathtoolbox.plots import plot_solution  # noqa: E402
from mathtoolbox.result import NumericalError  # noqa: E402
from mathtoolbox.solver import solve  # noqa: E402

SAMPLES = ROOT / "samples"
st.set_page_config(page_title="MathToolbox-AI", page_icon="∑", layout="wide")

ss = st.session_state
ss.setdefault("raw_text", "")
ss.setdefault("spoken", False)
ss.setdefault("exercise", None)
ss.setdefault("solution", None)
ss.setdefault("source_note", "")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("∑ MathToolbox-AI")
    st.caption("CS301 Applied Math for Computing")
    st.subheader("Recognition settings")
    st.markdown("**Image**: local OCR (RapidOCR), images never leave this computer.")
    st.markdown("**Voice**: local Whisper (`faster-whisper`), audio never leaves this computer.")
    st.divider()
    st.markdown("**Safety**: AI output is parsed with a whitelisted grammar. "
                "No `eval()`, no generated code is ever executed.")
    with st.expander("Supported input"):
        st.markdown(
            "- Functions of *x*: `+ - * / ^`, `sin cos tan exp ln log sqrt abs`, `pi`, `e`, implicit `2x`\n"
            "- Integrals: `∫_0^2 x^2 dx`, `\\int_{0}^{2}`, `integral of ... from a to b`\n"
            "- Systems: `2x + y = 5, x - y = 1` or `A = [[2,1],[1,3]], b = [3,5]`\n"
            "- Data: `x = [..], y = [..]` or `(x1, y1), (x2, y2)`\n"
            "- ODE: `y' = x + y, y(0) = 1, h = 0.1, find y(0.5)`\n"
            "- Speech: *squared, cubed, to the power of, plus, minus, times, over, sine of, "
            "e to the, square root of, between a and b, tolerance, starting at, n equals*")

st.title("AI-assisted numerical methods")
st.caption("1 Acquire → 2 Recognize → 3 Confirm → 4 Validate → 5 Solve → 6 Explain")

# ------------------------------------------------------------------ 1. acquire
st.header("1 · Acquire the exercise")
tab_text, tab_img, tab_voice = st.tabs(["⌨️ Text", "🖼️ Image", "🎙️ Voice"])

with tab_text:
    examples = {
        "—": "",
        "Bisection": "Use bisection for f(x) = x^3 - x - 2 on [1, 2] with tolerance 0.001",
        "Newton": "Newton-Raphson for f(x) = cos(x) - x, x0 = 1, tol = 1e-10",
        "Simpson": "∫_0^2 x^2 dx using Simpson's 1/3 rule, n = 4",
        "Gauss": "Solve 2x + y - z = 8, -3x - y + 2z = -11, -2x + y + 2z = -3",
        "Gauss-Seidel": "A = [[4,-1,0],[-1,4,-1],[0,-1,4]], b = [15,10,10], Gauss-Seidel, tol 1e-8",
        "Interpolation": "Newton divided differences x = [1, 2, 4, 5], y = [1, 4, 16, 25], estimate f(3)",
        "ODE": "RK4: y' = x + y, y(0) = 1, h = 0.1, find y(0.5)",
    }
    pick = st.selectbox("Load an example", list(examples))
    typed = st.text_area("Type an exercise", value=examples[pick], height=90)
    if st.button("Use this text", type="primary"):
        ss.raw_text, ss.spoken, ss.source_note = typed, False, "Typed text"
        ss.exercise = ss.solution = None

with tab_img:
    up = st.file_uploader("Upload a JPG/PNG", type=["png", "jpg", "jpeg"])
    sample_imgs = sorted(p.name for p in SAMPLES.glob("*.png"))
    sample = st.selectbox("…or a sample image", ["—"] + sample_imgs)
    cam = st.camera_input("…or take a photo", disabled=not st.toggle("Use camera"))
    data = up.getvalue() if up else cam.getvalue() if cam else (
        (SAMPLES / sample).read_bytes() if sample != "—" else None)
    if data:
        st.image(data, caption="Source image", width=420)
        if st.button("Recognize image", type="primary"):
            from mathtoolbox.ai_input.image_input import recognize_image

            try:
                with st.spinner("Reading the image…"):
                    rec = recognize_image(data)
                ss.raw_text, ss.spoken = rec.text, False
                ss.source_note = f"Image ({rec.backend}, confidence {rec.confidence:.2f})"
                ss.exercise = ss.solution = None
                for n in rec.notes:
                    st.warning(n)
            except MediaError as exc:
                st.error(f"Image rejected: {exc}")
            except Exception as exc:  # OCR engine errors
                st.error(f"Recognition failed: {exc}")

with tab_voice:
    rec_audio = st.audio_input("Record your exercise") if hasattr(st, "audio_input") else None
    up_audio = st.file_uploader("…or upload audio", type=["wav", "mp3", "m4a", "ogg", "flac", "webm"])
    sample_wavs = sorted(p.name for p in SAMPLES.glob("*.wav"))
    sample_a = st.selectbox("…or a sample recording", ["—"] + sample_wavs)
    audio = rec_audio.getvalue() if rec_audio else up_audio.getvalue() if up_audio else (
        (SAMPLES / sample_a).read_bytes() if sample_a != "—" else None)
    if audio:
        st.audio(audio)
        if st.button("Transcribe", type="primary"):
            from mathtoolbox.ai_input.voice_input import transcribe

            suffix = "." + up_audio.name.rsplit(".", 1)[-1] if up_audio else ".wav"
            try:
                with st.spinner("Transcribing locally with Whisper (first run downloads the model)…"):
                    v = transcribe(audio, suffix=suffix)
                ss.raw_text, ss.spoken = v.transcript, True
                ss.source_note = f"Voice transcript (confidence {v.confidence:.2f})"
                ss.exercise = ss.solution = None
                for n in v.notes:
                    st.warning(n)
            except MediaError as exc:
                st.error(f"Audio rejected: {exc}")

if not ss.raw_text:
    st.stop()

# ------------------------------------------------------------------ 2. recognize
st.header("2 · Recognize")
st.caption(ss.source_note + (" — you can correct the text before interpreting it" if ss.raw_text else ""))
raw = st.text_area("Recognised text / transcript (editable)", ss.raw_text, height=80, key="raw_edit")
if ss.exercise is None or raw != ss.exercise.source_text:
    ss.exercise = interpret(raw, spoken=ss.spoken)
    ss.solution = None
ex: Exercise = ss.exercise
if ss.spoken:
    st.code(ex.normalized_text, language=None)
for n in ex.notes:
    st.warning(n)
if ex.method is None:
    st.error("Unsupported or unrecognised exercise. Please rephrase it, or pick a method and fill in the fields below.")

# ------------------------------------------------------------------ 3. confirm
st.header("3 · Confirm the interpretation")
keys = list(METHODS)
c1, c2 = st.columns([1, 2])
with c1:
    method = st.selectbox("Numerical method", keys, index=keys.index(ex.method) if ex.method in keys else 0,
                          format_func=lambda k: METHODS[k][0])
with c2:
    sug, why = suggest_method(ex) if ex.method_suggested or ex.method is None else (ex.method, ex.suggestion_reason)
    if ex.method_suggested:
        st.info(f"Suggested **{METHODS[sug][0]}** — {why} You can override it.")
    else:
        st.caption(ex.suggestion_reason)
cat = METHODS[method][1]
needs = set(REQUIRED[method]) | ({"tol"} if cat == "root" or method in ("jacobi", "gauss_seidel") else set())


def num_input(label, value, col, integer=False):
    s = col.text_input(label, "" if value is None else (str(int(value)) if integer else f"{value:g}"))
    if s.strip() == "":
        return None
    try:
        return int(s) if integer else float(s)
    except ValueError:
        col.error(f"'{s}' is not a number")
        return None


def list_input(label, value, col):
    s = col.text_input(label, "" if value is None else ", ".join(f"{v:g}" for v in value))
    vals = re.findall(NUM, s)
    return [float(v) for v in vals] if vals else None


edited = Exercise(source_text=ex.source_text, normalized_text=ex.normalized_text, method=method,
                  method_suggested=ex.method_suggested and method == ex.method,
                  suggestion_reason=ex.suggestion_reason)
if cat in ("root", "integral", "ode", "diff"):
    label = {"ode": "f(x, y) in y' = f(x, y)", "integral": "Integrand f(x)", "diff": "f(x)"}.get(
        cat, "g(x) for x = g(x)" if method == "fixed_point" else "f(x)  (solve f(x) = 0)")
    edited.expression = st.text_input(label, ex.expression or "")
    if edited.expression:
        try:
            pe = parse_expression(edited.expression, variables_for(method))
            st.latex(("y' = " if cat == "ode" else "f(x) = ") + pe.latex())
        except UnsupportedInput as exc:
            st.error(str(exc))
cols = st.columns(4)
fields = [f for f in ("a", "b", "x0", "x1", "y0", "x_end", "h", "n", "tol", "eval_at")
          if f in needs or (f == "h" and cat in ("ode", "diff")) or (f == "n" and cat == "ode")
          or (f == "n" and method == "least_squares") or (f == "eval_at" and method == "newton_divided")]
labels = {"a": "a (left)", "b": "b (right)", "x0": "x0", "x1": "x1", "y0": "y0 = y(x0)", "x_end": "x_end",
          "h": "step h", "n": "n (subintervals)" if cat == "integral" else ("degree" if cat == "interp" else "n steps"),
          "tol": "tolerance", "eval_at": "evaluate at x ="}
for i, fld in enumerate(fields):
    setattr(edited, fld, num_input(labels[fld], getattr(ex, fld), cols[i % 4], integer=(fld == "n")))
if cat == "linear":
    mtxt = "\n".join(", ".join(f"{v:g}" for v in row) for row in (ex.matrix or []))
    m_in = st.text_area("Matrix A (one row per line)", mtxt, height=110)
    rows = [[float(v) for v in re.findall(NUM, line)] for line in m_in.splitlines() if line.strip()]
    edited.matrix = rows or None
    edited.rhs = list_input("Right-hand side b", ex.rhs, st)
if cat == "interp":
    edited.xs = list_input("x values", ex.xs, st)
    edited.ys = list_input("y values", ex.ys, st)

# ------------------------------------------------------------------ 4. validate
st.header("4 · Validate")
report = validate(edited)
for m in report.missing:
    st.error(f"Missing value: **{m}** — please enter it above.")
for e in report.errors:
    st.error(e)
for w in report.warnings:
    st.warning(w)
if report.ok:
    st.success("All prerequisites satisfied.")

approved = st.checkbox("✅ I have checked the interpretation above and approve it", disabled=not report.ok)
if st.button("5 · Solve with our numerical code", type="primary", disabled=not (report.ok and approved)):
    try:
        ss.solution = (edited, solve(edited))
    except (NumericalError, UnsupportedInput, ValueError, ZeroDivisionError, OverflowError) as exc:
        ss.solution = None
        st.error(f"Solver error: {exc}")

# ------------------------------------------------------------------ 6. explain
if ss.solution:
    ex_s, sol = ss.solution
    st.header("6 · Results")
    val = sol.value
    a, b, c = st.columns(3)
    a.metric("Result", f"{val:.10g}" if isinstance(val, float) else "see below")
    b.metric("Error estimate", f"{sol.error_estimate:.2e}" if sol.error_estimate is not None else "—")
    c.metric("Iterations / rows", sol.iterations)
    if not isinstance(val, float):
        st.write(val)
    if "true_error" in sol.extra:
        st.info(f"Exact (SymPy check) = {sol.extra['exact']:.10g}, true error = {sol.extra['true_error']:.3e}")
    if sol.extra.get("order"):
        st.caption(f"Estimated order of convergence p ≈ {sol.extra['order']:.2f}")
    for w in sol.warnings:
        st.warning(w)
    if not sol.converged:
        st.error("The method did not converge.")
    with st.expander("Step-by-step explanation", expanded=True):
        for s in sol.steps:
            if "\n" in s:
                st.code(s, language=None)
            else:
                st.markdown(f"- {s}")
    if sol.table:
        st.subheader("Calculation table")
        st.dataframe(pd.DataFrame(sol.table), use_container_width=True)
    fig = plot_solution(ex_s.method, sol, ex_s)
    if fig is not None:
        st.pyplot(fig)
    st.download_button("⬇️ Export solution (Markdown)", to_markdown(ex_s, sol), file_name="solution.md")
