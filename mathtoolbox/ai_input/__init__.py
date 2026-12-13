"""AI-assisted exercise input: text, image (OCR / vision) and voice (speech-to-text).

AI is used only to *recognise* the exercise. Solving is always done by the
toolbox's own numerical code in :mod:`mathtoolbox.solver`."""
from .math_parser import Exercise, UnsupportedInput, interpret, parse_expression, spoken_to_math
from .validation import ValidationReport, validate

__all__ = ["Exercise", "UnsupportedInput", "interpret", "parse_expression", "spoken_to_math",
           "validate", "ValidationReport"]
