"""Image -> exercise text.

Recognition uses RapidOCR (ONNX models), which runs fully offline, so no
image ever leaves the machine.  It is good for printed text and limited on
handwriting and 2-D notation.

OCR only *transcribes* the exercise.  Its output is then
parsed by :mod:`math_parser` (safe AST whitelist) and shown to the user for
confirmation; nothing it returns is executed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from .media import ImageSource, load_image


@dataclass
class ImageRecognition:
    text: str
    backend: str
    lines: List[str] = field(default_factory=list)
    confidence: float = 1.0
    notes: List[str] = field(default_factory=list)


def recognize_image(src: ImageSource, backend: str = "local") -> ImageRecognition:
    img = load_image(src)
    if backend == "local":
        return _local_ocr(img)
    raise ValueError(f"Unknown image backend '{backend}'.")


_ocr_engine = None


def _local_ocr(img) -> ImageRecognition:
    global _ocr_engine
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Local OCR needs `pip install rapidocr_onnxruntime`.") from exc
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(np.array(img))
    if not result:
        return ImageRecognition("", "local", [], 0.0, ["No text found in the image."])
    # sort boxes top-to-bottom, then left-to-right, group into lines
    boxes = sorted(result, key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    lines, current, last_y = [], [], None
    for box, txt, score in boxes:
        y = sum(p[1] for p in box) / 4
        h = max(p[1] for p in box) - min(p[1] for p in box)
        if last_y is not None and abs(y - last_y) > 0.6 * h:
            lines.append(" ".join(t for _, t in sorted(current)))
            current = []
        current.append((min(p[0] for p in box), txt))
        last_y = y
    if current:
        lines.append(" ".join(t for _, t in sorted(current)))
    conf = float(sum(r[2] for r in result) / len(result))
    text = clean_ocr_text("\n".join(lines))
    notes = [] if conf > 0.8 else ["Low OCR confidence: please check the recognised text carefully."]
    return ImageRecognition(text, "local", lines, conf, notes)


def clean_ocr_text(text: str) -> str:
    """Fix frequent OCR confusions in math text."""
    s = text
    s = re.sub(r"(?<=[0-9a-z\)])\s*[xX×]\s*(?=[0-9(])", "*", s) if "*" not in s and "matrix" in s.lower() else s
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("，", ",").replace("：", ":")
    s = re.sub(r"(?<=[xXyY)])\s*[~\"'`*]{1,2}\s*(?=\d)", "^", s)  # x~3, x"2 -> x^3 (caret misread)
    s = re.sub(r"(?<=\d\.)[oO0]+\d*|\b[oO](?=\.[\doO])", lambda m: m.group(0).replace("o", "0").replace("O", "0"), s)
    s = re.sub(r"\b([oO])\.(?=[\doO])", "0.", s)
    s = re.sub(r"(?<=[-+*/=(\s])X(?=[\s)+\-*/^]|$)", "x", s)  # stray capital X in formulas
    s = re.sub(r"\bt0l\b|\bto1\b", "tol", s)
    s = re.sub(r"\bO(?=\.\d)", "0", s)  # O.001 -> 0.001
    s = re.sub(r"(?<=\d)O\b", "0", s)
    s = re.sub(r"\bl(?=\d)", "1", s)  # l0 -> 10
    s = re.sub(r"(?<=x)\s*\^\s*", "^", s)
    s = re.sub(r"\bdX\b", "dx", s)
    return s
