"""MathToolbox-AI: CS301 numerical methods with AI-assisted (text / image / voice) exercise input.

The numerical algorithms in this package are implemented from scratch; numpy is used
for storage and scipy/numpy.linalg only in tests for independent verification.
"""
from . import errors, integrate, interp, linear, ode, roots
from .result import NumericalError, Solution

__all__ = ["linear", "roots", "interp", "integrate", "ode", "errors", "Solution", "NumericalError"]
__version__ = "1.0.0"
