"""Export a solved exercise as Markdown (solution steps + table)."""
from __future__ import annotations

from .ai_input.math_parser import METHODS, Exercise
from .result import Solution


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def to_markdown(ex: Exercise, sol: Solution) -> str:
    lines = ["# MathToolbox-AI solution", "", "## Exercise", f"- Source: `{ex.source_text.strip()}`",
             f"- Method: **{METHODS[ex.method][0]}**" + (" (suggested)" if ex.method_suggested else "")]
    for k in ("expression", "a", "b", "x0", "x1", "tol", "n", "h", "y0", "x_end", "eval_at", "matrix", "rhs", "xs", "ys"):
        v = getattr(ex, k)
        if v not in (None, [], ""):
            lines.append(f"- {k} = `{v}`")
    lines += ["", "## Steps"] + [f"    {s}" if "\n" in s else f"- {s}" for s in sol.steps]
    if sol.table:
        cols = list(sol.table[0].keys())
        for r in sol.table:
            cols += [c for c in r if c not in cols]
        lines += ["", "## Table", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |" for r in sol.table]
    lines += ["", "## Result", f"**{sol.value}**"]
    if sol.error_estimate is not None:
        lines.append(f"\nError estimate: {sol.error_estimate:.3e}")
    for w in sol.warnings:
        lines.append(f"\n> Warning: {w}")
    return "\n".join(lines) + "\n"
