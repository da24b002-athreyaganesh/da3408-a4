"""Single and Bulk captioning flows. This layer records request- and image-level metrics."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from captioner import metrics
from captioner.client import ClientInfo
from captioner.images import ImageDecodeError, load_image
from captioner.model import Caption, Captioner
from captioner.zip_utils import MAX_IMAGES, ZipEntryError, ZipRejected, scan_zip


class CaptionError(Exception):
    """A request failed in a way the UI should show to the user."""


@dataclass(frozen=True)
class ImageRow:
    filename: str
    status: str
    caption: str = ""
    confidence: float | None = None
    inference_ms: float | None = None
    error: str = ""


@dataclass(frozen=True)
class BulkReport:
    rows: list[ImageRow]
    skipped: dict[str, int]
    seconds: float

    @property
    def succeeded(self) -> int:
        return sum(row.status == "success" for row in self.rows)

    @property
    def failed(self) -> int:
        return len(self.rows) - self.succeeded


def _record_caption(mode: str, caption: Caption) -> None:
    metrics.IMAGES_PROCESSED.labels(mode, "success").inc()
    metrics.INFERENCE_SECONDS.labels(mode).observe(caption.inference_seconds)
    metrics.CAPTION_CONFIDENCE.labels(mode).observe(caption.confidence)
    metrics.CAPTION_LENGTH_WORDS.labels(mode).observe(len(caption.text.split()))
    metrics.LAST_SUCCESS_TIMESTAMP.labels(mode).set_to_current_time()


def _record_failure(mode: str, stage: str, error_type: str, images: int = 1) -> None:
    """One error event that cost `images` images (0 when the whole request was rejected)."""
    metrics.ERRORS.labels(mode, stage, error_type).inc()
    if images:
        metrics.IMAGES_PROCESSED.labels(mode, "error").inc(images)


def _count_request(mode: str, status: str, client: ClientInfo) -> None:
    metrics.REQUESTS.labels(mode, status, client.client_ip, client.session_id, client.browser).inc()


def caption_single(captioner: Captioner, data: bytes, client: ClientInfo) -> Caption:
    mode = "single"
    status = "error"
    metrics.UPLOAD_BYTES.labels(mode, client.client_ip).inc(len(data))
    metrics.IMAGE_SIZE_BYTES.labels(mode).observe(len(data))
    try:
        with metrics.INFLIGHT.labels(mode).track_inprogress(), metrics.REQUEST_SECONDS.labels(mode).time():
            try:
                image = load_image(data, mode)
            except ImageDecodeError as exc:
                _record_failure(mode, "decode", exc.error_type)
                raise CaptionError(f"This file could not be read as an image ({exc.error_type}).") from exc
            try:
                caption = captioner.caption([image], mode)[0]
            except Exception as exc:
                _record_failure(mode, "inference", type(exc).__name__)
                raise CaptionError(f"The model failed on this image ({type(exc).__name__}).") from exc
            _record_caption(mode, caption)
            status = "success"
            return caption
    finally:
        _count_request(mode, status, client)


def caption_zip(
    captioner: Captioner,
    data: bytes,
    client: ClientInfo,
    batch_size: int,
    on_progress: Callable[[int, int], None],
    max_images: int = MAX_IMAGES,
) -> BulkReport:
    mode = "bulk"
    # Stays "cancelled" if Streamlit stops the script mid-job (e.g. the user
    # clicks another widget); Streamlit does that by raising inside on_progress.
    status = "cancelled"
    queued = 0
    started = time.perf_counter()
    metrics.UPLOAD_BYTES.labels(mode, client.client_ip).inc(len(data))
    try:
        with metrics.INFLIGHT.labels(mode).track_inprogress(), metrics.REQUEST_SECONDS.labels(mode).time():
            try:
                with metrics.ZIP_EXTRACTION_SECONDS.time():
                    scan = scan_zip(data, max_images)
            except ZipRejected as exc:
                status = "error"
                _record_failure(mode, "zip", exc.error_type, images=0)
                raise CaptionError(str(exc)) from exc

            for reason, count in scan.skipped.items():
                metrics.ZIP_ENTRIES_SKIPPED.labels(reason).inc(count)
            total = len(scan.images)
            metrics.ZIP_IMAGES.observe(total)
            if total == 0:
                status = "error"
                _record_failure(mode, "zip", "NoImages", images=0)
                raise CaptionError("The ZIP contains no supported images.")

            queued = total
            metrics.BULK_QUEUE_REMAINING.inc(total)
            metrics.BULK_PROGRESS.set(0)
            rows: list[ImageRow] = []

            for offset in range(0, total, batch_size):
                images, names = [], []
                for info in scan.images[offset : offset + batch_size]:
                    try:
                        raw = scan.read(info)
                        metrics.IMAGE_SIZE_BYTES.labels(mode).observe(len(raw))
                        images.append(load_image(raw, mode))
                        names.append(info.filename)
                    except (ZipEntryError, ImageDecodeError) as exc:
                        stage = "zip" if isinstance(exc, ZipEntryError) else "decode"
                        _record_failure(mode, stage, exc.error_type)
                        rows.append(ImageRow(info.filename, "error", error=exc.error_type))
                        metrics.BULK_QUEUE_REMAINING.dec()
                        queued -= 1

                if images:
                    try:
                        captions = captioner.caption(images, mode)
                    except Exception as exc:
                        _record_failure(mode, "inference", type(exc).__name__, images=len(images))
                        rows.extend(ImageRow(n, "error", error=type(exc).__name__) for n in names)
                    else:
                        for name, caption in zip(names, captions):
                            _record_caption(mode, caption)
                            rows.append(
                                ImageRow(
                                    name,
                                    "success",
                                    caption.text,
                                    round(caption.confidence, 3),
                                    round(caption.inference_seconds * 1000, 1),
                                )
                            )
                    finally:
                        metrics.BULK_QUEUE_REMAINING.dec(len(images))
                        queued -= len(images)

                done = min(offset + batch_size, total)
                metrics.BULK_PROGRESS.set(done / total)
                on_progress(done, total)

            report = BulkReport(rows, dict(scan.skipped), time.perf_counter() - started)
            if report.failed == 0:
                status = "success"
            elif report.succeeded == 0:
                status = "error"
            else:
                status = "partial"
            return report
    finally:
        if queued:  # job was interrupted: don't leave phantom images in the queue gauge
            metrics.BULK_QUEUE_REMAINING.dec(queued)
        _count_request(mode, status, client)
