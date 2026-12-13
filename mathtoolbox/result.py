"""Common result container returned by every numerical method in the toolbox."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Solution:
    """Outcome of a numerical method.

    Attributes
    ----------
    method:          human-readable method name.
    value:           final answer (float, numpy array, polynomial value, ...).
    table:           iteration / calculation table as a list of row dicts
                     (convert with :meth:`to_frame`).
    steps:           explanatory text lines, in order.
    error_estimate:  a-posteriori error estimate if the method provides one.
    converged:       False when an iterative method stopped without meeting tol.
    warnings:        non-fatal issues the user should know about.
    extra:           method-specific data (e.g. nodes for plotting).
    """

    method: str
    value: Any
    table: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[str] = field(default_factory=list)
    error_estimate: Optional[float] = None
    converged: bool = True
    warnings: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def iterations(self) -> int:
        return len(self.table)

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self.table)

    def summary(self) -> str:
        lines = [f"Method: {self.method}", f"Result: {self.value}"]
        if self.error_estimate is not None:
            lines.append(f"Error estimate: {self.error_estimate:.3e}")
        if self.table:
            lines.append(f"Iterations/rows: {self.iterations}")
        if not self.converged:
            lines.append("WARNING: did not converge")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


class NumericalError(ValueError):
    """Raised when a method's prerequisites are not met (e.g. no sign change)."""
