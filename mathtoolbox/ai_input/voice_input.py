"""Voice -> exercise text with local Whisper (faster-whisper).

The recording is transcribed on this machine; no audio is sent anywhere.  The
first run downloads the Whisper model weights (~150 MB for ``base.en``) from
Hugging Face and caches them.  The transcript is then converted from spoken
math to symbols by :func:`math_parser.spoken_to_math` and shown for review.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional

from .media import ImageSource, check_audio
from .math_parser import ambiguity_warnings, spoken_to_math

WHISPER_MODEL = os.environ.get("MATHTOOLBOX_WHISPER_MODEL", "base.en")

# Biasing prompt: helps Whisper spell math words and numbers consistently.
MATH_VOCAB_PROMPT = (
    "Use bisection for x cubed minus x minus two between one and two, tolerance 0.001. "
    "Newton-Raphson, secant, Simpson's rule, trapezoidal rule, Gauss-Seidel, Runge-Kutta, "
    "integral of x squared from zero to two, sine, cosine, e to the x, square root."
)

_model = None


@dataclass
class VoiceRecognition:
    transcript: str
    math_text: str
    language: Optional[str] = None
    confidence: float = 1.0
    notes: List[str] = field(default_factory=list)


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _model


def transcribe(src: ImageSource, suffix: str = ".wav") -> VoiceRecognition:
    data = check_audio(src)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        segments, info = _get_model().transcribe(path, beam_size=5, initial_prompt=MATH_VOCAB_PROMPT,
                                                 vad_filter=False)
        segments = list(segments)
    finally:
        os.unlink(path)
    transcript = " ".join(s.text.strip() for s in segments).strip()
    if not transcript:
        return VoiceRecognition("", "", info.language, 0.0, ["No speech detected."])
    import math

    conf = math.exp(sum(s.avg_logprob for s in segments) / len(segments))
    notes = ambiguity_warnings(transcript)
    if conf < 0.5:
        notes.append("Low transcription confidence: please review the transcript.")
    return VoiceRecognition(transcript, spoken_to_math(transcript), info.language, conf, notes)
