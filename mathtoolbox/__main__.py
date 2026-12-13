"""Command-line interface.

    python -m mathtoolbox "Use bisection for x^3 - x - 2 on [1, 2], tol 0.001"
    python -m mathtoolbox --image samples/integral_simpson.png
    python -m mathtoolbox --voice samples/voice_bisection.wav
    python -m mathtoolbox --yes ...      # skip the confirmation prompt (scripts / demos)
"""
from __future__ import annotations

import argparse
import sys

from .ai_input.math_parser import METHODS, interpret
from .ai_input.validation import validate
from .result import NumericalError
from .solver import solve

EDITABLE = ["method", "expression", "a", "b", "x0", "x1", "tol", "n", "h", "y0", "x_end", "eval_at"]


def show(ex):
    print(f"\n  method     : {ex.method} ({METHODS[ex.method][0] if ex.method in METHODS else '?'})"
          + ("  [suggested: " + ex.suggestion_reason + "]" if ex.method_suggested else ""))
    for k in EDITABLE[1:] + ["matrix", "rhs", "xs", "ys"]:
        v = getattr(ex, k)
        if v is not None:
            print(f"  {k:<11}: {v}")
    for n in ex.notes:
        print(f"  ! {n}")


def confirm_loop(ex):
    """Let the user approve or correct fields, e.g. `tol=1e-6` or `expression=x^2-2`."""
    while True:
        show(ex)
        rep = validate(ex)
        for m in rep.missing:
            print(f"  MISSING    : {m}")
        for e in rep.errors:
            print(f"  ERROR      : {e}")
        for w in rep.warnings:
            print(f"  warning    : {w}")
        ans = input("\nApprove? [y = solve / field=value to edit / q = quit] > ").strip()
        if ans.lower() in ("y", "yes") and rep.ok:
            return ex
        if ans.lower() in ("q", "quit"):
            sys.exit(0)
        if "=" in ans:
            k, v = (s.strip() for s in ans.split("=", 1))
            if k not in EDITABLE:
                print(f"  Unknown field '{k}'. Editable: {', '.join(EDITABLE)}")
                continue
            if k in ("method", "expression"):
                setattr(ex, k, v)
                if k == "method":
                    ex.method_suggested = False
            else:
                try:
                    setattr(ex, k, int(v) if k == "n" else float(v))
                except ValueError:
                    print("  Not a number.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="mathtoolbox", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="exercise as text")
    p.add_argument("--image", help="path to a PNG/JPG exercise")
    p.add_argument("--voice", help="path to an audio recording")
    p.add_argument("--yes", action="store_true", help="approve without prompting")
    args = p.parse_args(argv)

    spoken = False
    if args.image:
        from .ai_input.image_input import recognize_image

        rec = recognize_image(args.image)
        text = rec.text
        print(f"[image/{rec.backend}] recognised text (confidence {rec.confidence:.2f}):\n{text}")
    elif args.voice:
        from .ai_input.voice_input import transcribe

        v = transcribe(args.voice)
        text, spoken = v.transcript, True
        print(f"[voice] transcript: {v.transcript}\n[voice] as math  : {v.math_text}")
    elif args.text:
        text = args.text
    else:
        text = input("Exercise> ")

    ex = interpret(text, spoken=spoken)
    if args.yes:
        show(ex)
    else:
        ex = confirm_loop(ex)
    try:
        sol = solve(ex)
    except NumericalError as exc:
        print(f"\nCannot solve: {exc}")
        return 1
    print()
    for s in sol.steps:
        print(s)
    if sol.table:
        import pandas as pd

        with pd.option_context("display.max_rows", 40, "display.width", 140, "display.float_format", "{:.8g}".format):
            print(sol.to_frame().to_string(index=False))
    print("\n" + sol.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
