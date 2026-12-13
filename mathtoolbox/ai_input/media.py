"""Untrusted-media checks shared by the image and voice pipelines."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

ImageSource = Union[str, Path, bytes]


class MediaError(ValueError):
    """Raised when an uploaded file is rejected."""


def read_bytes(src: ImageSource, limit: int) -> bytes:
    data = src if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
    if len(data) == 0:
        raise MediaError("The file is empty.")
    if len(data) > limit:
        raise MediaError(f"File is larger than {limit // (1024 * 1024)} MB.")
    return bytes(data)


def load_image(src: ImageSource):
    """Decode a JPG/PNG safely: check magic bytes, size and pixel count, then
    re-encode to a clean RGB PNG (drops metadata / embedded payloads)."""
    from PIL import Image

    data = read_bytes(src, MAX_IMAGE_BYTES)
    if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise MediaError("Only PNG and JPEG images are accepted.")
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # PIL raises many types for corrupt files
        raise MediaError(f"Could not decode image: {exc}") from None
    return img.convert("RGB")


def image_to_png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


AUDIO_MAGIC = {
    b"RIFF": "wav", b"ID3": "mp3", b"\xff\xfb": "mp3", b"\xff\xf3": "mp3", b"OggS": "ogg",
    b"fLaC": "flac", b"FORM": "aiff", b"\x1aE\xdf\xa3": "webm",
}


def check_audio(src: ImageSource) -> bytes:
    data = read_bytes(src, MAX_AUDIO_BYTES)
    if any(data.startswith(m) for m in AUDIO_MAGIC) or data[4:8] == b"ftyp":  # mp4/m4a
        return data
    raise MediaError("Unsupported audio format (use WAV, MP3, M4A, OGG, FLAC, WEBM or AIFF).")
