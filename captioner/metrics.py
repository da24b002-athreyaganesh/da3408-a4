"""Every Prometheus metric the captioning app exposes, defined in one place.

Names follow Prometheus conventions: a ``captioner_`` namespace, base units
(seconds, bytes) and ``_total`` on counters. On /metrics, prometheus_client
adds the type-specific series:

    Counter    <name>_total, <name>_created
    Gauge      <name>
    Histogram  <name>_bucket{le="..."}, <name>_sum, <name>_count
    Summary    <name>_sum, <name>_count   (the Python client computes no quantiles)
    Info       <name>_info{...} 1
    Enum       <name>{<name>="<state>"} 1 for the current state, 0 otherwise

Label rule of thumb: only bounded values (mode, status, stage, reason) go on
the high-volume metrics. Client metadata (client_ip, session_id, browser) is
attached only to the per-request counters so the number of series stays small.
"""

from __future__ import annotations

import logging
import threading
import time

from prometheus_client import (
    REGISTRY,
    Counter,
    Enum,
    Gauge,
    Histogram,
    Info,
    Summary,
    start_http_server,
)

log = logging.getLogger(__name__)

NAMESPACE = "captioner"
MODES = ("single", "bulk")
ACTIVE_SESSION_WINDOW_SECONDS = 300


def _metric(cls, name, documentation, labelnames=(), **kwargs):
    """Create a metric, or return it if this module already registered it.

    The default REGISTRY lives for the whole process. If Streamlit re-imports
    this module, creating the same metric again would raise
    "Duplicated timeseries in CollectorRegistry" and crash the app.
    """
    existing = REGISTRY._names_to_collectors.get(f"{NAMESPACE}_{name}")
    if existing is not None:
        return existing
    return cls(name, documentation, labelnames, namespace=NAMESPACE, **kwargs)


# --- Counters: only ever go up; query with rate() / increase() ---------------

REQUESTS = _metric(
    Counter,
    "requests_total",
    "Caption requests: one per Single-mode click or per Bulk ZIP job.",
    ["mode", "status", "client_ip", "session_id", "browser"],
)
IMAGES_PROCESSED = _metric(
    Counter,
    "images_processed_total",
    "Images that went through the captioning pipeline.",
    ["mode", "status"],
)
ERRORS = _metric(
    Counter,
    "errors_total",
    "Pipeline errors by stage (zip, decode, inference) and exception type.",
    ["mode", "stage", "error_type"],
)
UPLOAD_BYTES = _metric(
    Counter,
    "upload_bytes_total",
    "Bytes received from clients (image files or ZIP archives).",
    ["mode", "client_ip"],
)
ZIP_ENTRIES_SKIPPED = _metric(
    Counter,
    "zip_entries_skipped_total",
    "ZIP entries ignored in Bulk mode, by reason.",
    ["reason"],
)
SESSIONS_STARTED = _metric(
    Counter,
    "sessions_started_total",
    "New browser sessions opened.",
    ["client_ip", "browser"],
)

# --- Gauges: current value, can go up and down -------------------------------

INFLIGHT = _metric(
    Gauge,
    "inflight_requests",
    "Requests currently being processed.",
    ["mode"],
)
ACTIVE_SESSIONS = _metric(
    Gauge,
    "active_sessions",
    f"Browser sessions that interacted in the last {ACTIVE_SESSION_WINDOW_SECONDS} s.",
)
MODEL_PARAMETERS_BYTES = _metric(
    Gauge,
    "model_parameters_bytes",
    "Memory held by the model's weights and buffers.",
    ["model", "dtype"],
)
MODEL_LOAD_SECONDS = _metric(
    Gauge,
    "model_load_seconds",
    "Time taken to load the model at startup.",
    ["model"],
)
BULK_QUEUE_REMAINING = _metric(
    Gauge,
    "bulk_queue_remaining_images",
    "Images still waiting in running Bulk jobs (summed over all sessions).",
)
BULK_PROGRESS = _metric(
    Gauge,
    "bulk_job_progress_ratio",
    "Progress of the most recently updated Bulk job (0 to 1).",
)
LAST_SUCCESS_TIMESTAMP = _metric(
    Gauge,
    "last_success_timestamp_seconds",
    "Unix time of the last successful caption.",
    ["mode"],
)

# --- Histograms: distributions with fixed buckets (quantiles in PromQL) ------

INFERENCE_SECONDS = _metric(
    Histogram,
    "inference_seconds",
    "Model inference time per image (Bulk: batch time divided by batch size).",
    ["mode"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0),
)
BATCH_INFERENCE_SECONDS = _metric(
    Histogram,
    "batch_inference_seconds",
    "Wall time of one model.generate() call, by number of images in the batch.",
    ["batch_size"],
    buckets=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 30.0, 60.0),
)
PREPROCESS_SECONDS = _metric(
    Histogram,
    "preprocess_seconds",
    "Image decode + resize time per image.",
    ["mode"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
REQUEST_SECONDS = _metric(
    Histogram,
    "request_duration_seconds",
    "End-to-end request time (Single: one image, Bulk: the whole ZIP).",
    ["mode"],
    buckets=(0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0),
)
IMAGE_SIZE_BYTES = _metric(
    Histogram,
    "image_size_bytes",
    "Size of each image file received.",
    ["mode"],
    buckets=(1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2.5e7),
)
IMAGE_MEGAPIXELS = _metric(
    Histogram,
    "image_megapixels",
    "Resolution of each decoded image, in megapixels.",
    ["mode"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 48.0),
)
ZIP_IMAGES = _metric(
    Histogram,
    "zip_images",
    "Valid images found per ZIP archive.",
    buckets=(1, 5, 10, 20, 50, 100, 200, 500),
)
CAPTION_LENGTH_WORDS = _metric(
    Histogram,
    "caption_length_words",
    "Words per generated caption.",
    ["mode"],
    buckets=(2, 4, 6, 8, 10, 12, 15, 20, 30),
)

# --- Summaries: running _sum and _count (average = rate(_sum) / rate(_count)) -

CAPTION_CONFIDENCE = _metric(
    Summary,
    "caption_confidence",
    "Mean probability of the tokens in each caption (0-1), a rough model-certainty score.",
    ["mode"],
)
ZIP_EXTRACTION_SECONDS = _metric(
    Summary,
    "zip_extraction_seconds",
    "Time to open and validate a ZIP archive.",
)
MODEL_LOCK_WAIT_SECONDS = _metric(
    Summary,
    "model_lock_wait_seconds",
    "Time a request waited for the shared model (contention between sessions).",
    ["mode"],
)

# --- Info / Enum -------------------------------------------------------------

BUILD_INFO = _metric(Info, "build", "Static information about the running app.")
MODEL_STATE = _metric(
    Enum,
    "model_state",
    "Lifecycle state of the captioning model.",
    states=["not_loaded", "loading", "ready", "failed"],
)


# --- Active-session tracking (feeds the ACTIVE_SESSIONS gauge) ---------------

_session_last_seen: dict[str, float] = {}
_session_lock = threading.Lock()


def touch_session(session_id: str) -> None:
    """Record that a browser session just interacted with the app."""
    with _session_lock:
        _session_last_seen[session_id] = time.time()


def _count_active_sessions() -> float:
    cutoff = time.time() - ACTIVE_SESSION_WINDOW_SECONDS
    with _session_lock:
        for session_id in [s for s, seen in _session_last_seen.items() if seen < cutoff]:
            del _session_last_seen[session_id]
        return len(_session_last_seen)


# Evaluated lazily on every Prometheus scrape instead of being pushed by the app.
ACTIVE_SESSIONS.set_function(_count_active_sessions)


def _initialise_series() -> None:
    """Create zero-valued series for known label values.

    A labelled series only appears after .labels() is first called. Creating
    them up front means rate() and ratios return 0 instead of "no data"
    before the first image is processed.
    """
    for mode in MODES:
        INFLIGHT.labels(mode)
        for status in ("success", "error"):
            IMAGES_PROCESSED.labels(mode, status)
        INFERENCE_SECONDS.labels(mode)
        PREPROCESS_SECONDS.labels(mode)
        REQUEST_SECONDS.labels(mode)


_initialise_series()


def start_metrics_server(port: int, addr: str) -> bool:
    """Serve /metrics on its own port, separate from Streamlit's UI port."""
    try:
        start_http_server(port, addr=addr)
    except OSError as exc:  # port already in use
        log.warning("Metrics server not started on %s:%s: %s", addr, port, exc)
        return False
    log.info("Serving Prometheus metrics on http://%s:%s/metrics", addr, port)
    return True
