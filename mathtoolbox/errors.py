"""Error analysis helpers: absolute/relative error, significant digits,
empirical order of convergence, timing."""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence, Tuple


def absolute_error(true: float, approx: float) -> float:
    return abs(true - approx)


def relative_error(true: float, approx: float) -> float:
    if true == 0:
        raise ValueError("Relative error undefined for true value 0.")
    return abs(true - approx) / abs(true)


def significant_digits(true: float, approx: float) -> int:
    """Largest n with relative error <= 0.5 * 10^(1-n)  (approx. correct significant digits)."""
    rel = relative_error(true, approx)
    if rel == 0:
        return 16
    return max(0, int(math.floor(1 - math.log10(2 * rel))))


def observed_order(hs: Sequence[float], errors: Sequence[float]) -> float:
    """Least-squares slope of log(error) vs log(h): error ~ C h^p."""
    pts = [(math.log(h), math.log(e)) for h, e in zip(hs, errors) if e > 0]
    n = len(pts)
    if n < 2:
        return float("nan")
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return num / den


def timed(fn: Callable, *args, repeat: int = 5, **kwargs) -> Tuple[object, float]:
    """Return (result, best wall time in seconds over `repeat` runs)."""
    best, result = float("inf"), None
    for _ in range(repeat):
        t = time.perf_counter()
        result = fn(*args, **kwargs)
        best = min(best, time.perf_counter() - t)
    return result, best
