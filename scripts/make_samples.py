"""Regenerate the sample exercise images and audio in samples/.

Images: rendered with matplotlib (printed + handwriting-style font).
Audio:  macOS `say` text-to-speech -> 16 kHz WAV via `afconvert` (macOS only).
Run:  python scripts/make_samples.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "samples"
OUT.mkdir(exist_ok=True)

IMAGES = {
    "integral_simpson.png": [
        (r"$\int_0^2 x^2\,dx$", 34),
        ("Integrate x^2 from 0 to 2", 20),
        ("using Simpson's 1/3 rule, n = 4", 20),
    ],
    "bisection_printed.png": [
        ("Use bisection to find the root of", 20),
        ("f(x) = x^3 - x - 2 on [1, 2]", 22),
        ("tolerance 0.001", 20),
    ],
    "gauss_system.png": [
        ("Solve by Gaussian elimination:", 20),
        ("2x + y - z = 8", 22),
        ("-3x - y + 2z = -11", 22),
        ("-2x + y + 2z = -3", 22),
    ],
    "newton_handwritten.png": [
        ("Newton-Raphson", 26),
        ("f(x) = cos(x) - x", 26),
        ("x0 = 1, tol = 0.000001", 24),
    ],
    "not_math.png": [("Shopping list: milk, eggs, bread", 22)],
}

AUDIO = {
    "voice_bisection": "Use bisection for x cubed minus x minus two, between one and two, tolerance 0.001.",
    "voice_simpson": "Integrate x squared from zero to two using Simpson's one third rule with n equals four.",
    "voice_newton": "Use Newton's method for x squared minus two, starting at one.",
    "voice_rk4": "Use Runge Kutta for y prime equals x plus y, y of zero equals one, step size 0.1, find y of 0.5.",
}


def handwriting_font():
    for name in ["Bradley Hand", "Noteworthy", "Chalkboard", "Marker Felt", "Comic Sans MS"]:
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
            return font_manager.FontProperties(fname=path)
        except ValueError:
            continue
    return None


def make_images():
    hand = handwriting_font()
    for fname, lines in IMAGES.items():
        fig = plt.figure(figsize=(6, 0.75 * len(lines) + 0.6), dpi=150)
        fig.patch.set_facecolor("white")
        for i, (txt, size) in enumerate(lines):
            kw = {"fontproperties": hand} if ("handwritten" in fname and hand) else {}
            fig.text(0.05, 1 - (i + 0.8) / (len(lines) + 0.4), txt, fontsize=size, va="center", **kw)
            if kw:
                kw["fontproperties"].set_size(size)
        fig.savefig(OUT / fname, facecolor="white")
        plt.close(fig)
        print("wrote", OUT / fname)


def make_audio():
    if not shutil.which("say") or not shutil.which("afconvert"):
        print("`say`/`afconvert` not available (macOS only); skipping audio.")
        return
    for name, text in AUDIO.items():
        aiff, wav = OUT / f"{name}.aiff", OUT / f"{name}.wav"
        subprocess.run(["say", "-r", "160", "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], check=True)
        aiff.unlink()
        (OUT / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        print("wrote", wav)


if __name__ == "__main__":
    make_images()
    make_audio()
