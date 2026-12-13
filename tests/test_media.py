"""Image / voice pipelines on the sample assets, plus untrusted-media handling.

The OCR and Whisper tests run the real local models and are marked `slow`
(skip them with `pytest -m "not slow"`)."""
import importlib.util
from pathlib import Path

import pytest

from mathtoolbox.ai_input import interpret
from mathtoolbox.ai_input.image_input import clean_ocr_text, recognize_image
from mathtoolbox.ai_input.media import MediaError, check_audio, load_image
from mathtoolbox.solver import solve

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
has_ocr = importlib.util.find_spec("rapidocr_onnxruntime") is not None
has_whisper = importlib.util.find_spec("faster_whisper") is not None


def test_rejects_non_image_bytes():
    with pytest.raises(MediaError):
        load_image(b"#!/bin/sh\nrm -rf /\n")
    with pytest.raises(MediaError):
        load_image(b"\x89PNG\r\n\x1a\n" + b"garbage")
    with pytest.raises(MediaError):
        load_image(b"")


def test_rejects_non_audio_bytes():
    with pytest.raises(MediaError):
        check_audio(b"MZ\x90\x00 this is an exe")


def test_unknown_image_backend_rejected():
    with pytest.raises(ValueError):
        recognize_image(SAMPLES / "integral_simpson.png", backend="cloud")


def test_ocr_cleanup_rules():
    assert clean_ocr_text("f(x) = x~3 - X - 2") == "f(x) = x^3 - x - 2"
    assert clean_ocr_text("tolerance 0.oo1") == "tolerance 0.001"
    assert clean_ocr_text("x0 = 1, t0l = 1e-6") == "x0 = 1, tol = 1e-6"


IMAGE_CASES = {
    "integral_simpson.png": ("simpson13", 8 / 3),
    "bisection_printed.png": ("bisection", 1.5213797),
    "newton_handwritten.png": ("newton", 0.7390851),
}


@pytest.mark.slow
@pytest.mark.skipif(not has_ocr, reason="rapidocr not installed")
@pytest.mark.parametrize("name", list(IMAGE_CASES))
def test_image_samples_end_to_end(name):
    rec = recognize_image(SAMPLES / name)
    ex = interpret(rec.text)
    method, expected = IMAGE_CASES[name]
    assert ex.method == method
    assert solve(ex).value == pytest.approx(expected, abs=1e-3)


@pytest.mark.slow
@pytest.mark.skipif(not has_ocr, reason="rapidocr not installed")
def test_image_gauss_and_unsupported():
    ex = interpret(recognize_image(SAMPLES / "gauss_system.png").text)
    assert list(solve(ex).value) == pytest.approx([2, 3, -1])
    ex = interpret(recognize_image(SAMPLES / "not_math.png").text)
    assert ex.method is None


VOICE_CASES = {
    "voice_bisection.wav": ("bisection", 1.5213797),
    "voice_simpson.wav": ("simpson13", 8 / 3),
    "voice_newton.wav": ("newton", 2 ** 0.5),
    "voice_rk4.wav": ("rk4", 1.7974425),
}


@pytest.mark.slow
@pytest.mark.skipif(not has_whisper, reason="faster-whisper not installed")
@pytest.mark.parametrize("name", list(VOICE_CASES))
def test_voice_samples_end_to_end(name):
    from mathtoolbox.ai_input.voice_input import transcribe

    v = transcribe(SAMPLES / name)
    ex = interpret(v.transcript, spoken=True)
    method, expected = VOICE_CASES[name]
    assert ex.method == method
    assert solve(ex).value == pytest.approx(expected, abs=1e-3)
