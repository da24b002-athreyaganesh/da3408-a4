"""Decoding uploaded bytes into RGB images, with per-image metrics."""

from __future__ import annotations

import io
import time

from PIL import Image, ImageOps

from captioner import metrics

# BLIP resizes to 384x384 anyway; shrinking first keeps memory flat for huge photos.
MAX_SIDE = 1024
# Pillow raises DecompressionBombError above 2x this many pixels (100 MP).
Image.MAX_IMAGE_PIXELS = 50_000_000


class ImageDecodeError(Exception):
    """The bytes could not be turned into an image."""

    def __init__(self, error_type: str) -> None:
        super().__init__(error_type)
        self.error_type = error_type


def load_image(data: bytes, mode: str) -> Image.Image:
    start = time.perf_counter()
    try:
        with Image.open(io.BytesIO(data)) as src:
            megapixels = src.width * src.height / 1e6
            image = ImageOps.exif_transpose(src).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    except Exception as exc:  # untrusted input: Pillow raises many exception types
        raise ImageDecodeError(type(exc).__name__) from exc
    metrics.PREPROCESS_SECONDS.labels(mode).observe(time.perf_counter() - start)
    metrics.IMAGE_MEGAPIXELS.labels(mode).observe(megapixels)
    return image
