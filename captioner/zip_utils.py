"""Reading images out of an uploaded ZIP, safely and entirely in memory.

Nothing is extracted to disk, so path-traversal entries such as
"../../etc/passwd" are harmless. Size limits guard against ZIP bombs.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
MAX_IMAGES = int(os.getenv("CAPTION_MAX_ZIP_IMAGES", "200"))
MAX_ENTRY_BYTES = 25 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024


class ZipRejected(Exception):
    """The archive as a whole cannot be processed."""

    def __init__(self, message: str, error_type: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class ZipEntryError(Exception):
    """One entry could not be read out of the archive."""

    def __init__(self, error_type: str) -> None:
        super().__init__(error_type)
        self.error_type = error_type


@dataclass
class ZipScan:
    archive: zipfile.ZipFile
    images: list[zipfile.ZipInfo]
    skipped: Counter[str]

    def read(self, info: zipfile.ZipInfo) -> bytes:
        try:
            with self.archive.open(info) as fh:
                # Read at most one byte past the limit: a lying header cannot exhaust RAM.
                data = fh.read(MAX_ENTRY_BYTES + 1)
        except Exception as exc:  # CRC errors, unsupported compression, encryption, ...
            raise ZipEntryError(type(exc).__name__) from exc
        if len(data) > MAX_ENTRY_BYTES:
            raise ZipEntryError("EntryTooLarge")
        return data


def _skip_reason(info: zipfile.ZipInfo) -> str | None:
    path = PurePosixPath(info.filename)
    if "__MACOSX" in path.parts or path.name.startswith("._"):
        return "macos_metadata"
    if any(part.startswith(".") for part in path.parts):
        return "hidden_file"
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return "not_an_image"
    if info.file_size == 0:
        return "empty_file"
    if info.file_size > MAX_ENTRY_BYTES:
        return "too_large"
    if info.flag_bits & 0x1:
        return "encrypted"
    return None


def scan_zip(data: bytes, max_images: int = MAX_IMAGES) -> ZipScan:
    """Open the archive and sort its entries into images to caption and skipped ones."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ZipRejected("This file is not a valid ZIP archive.", "BadZipFile") from exc

    entries = sorted((i for i in archive.infolist() if not i.is_dir()), key=lambda i: i.filename)
    if sum(i.file_size for i in entries) > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise ZipRejected("The ZIP expands to more than 1 GiB; refusing to process it.", "ZipTooLarge")

    images: list[zipfile.ZipInfo] = []
    skipped: Counter[str] = Counter()
    for info in entries:
        reason = _skip_reason(info)
        if reason is None and len(images) >= max_images:
            reason = "over_image_limit"
        if reason is None:
            images.append(info)
        else:
            skipped[reason] += 1
    return ZipScan(archive, images, skipped)
