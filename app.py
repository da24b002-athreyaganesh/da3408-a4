"""Streamlit UI for CPU image captioning (Single image + Bulk ZIP), instrumented for Prometheus.

Run from the repository root:  streamlit run app.py
UI:       http://localhost:8501
Metrics:  http://localhost:8000/metrics   (separate port, served by prometheus_client)
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from captioner import metrics
from captioner.client import get_client
from captioner.model import MODEL_ID, Captioner
from captioner.pipeline import CaptionError, caption_single, caption_zip
from captioner.zip_utils import IMAGE_EXTENSIONS, MAX_IMAGES

METRICS_PORT = int(os.getenv("METRICS_PORT", "8000"))
METRICS_ADDR = os.getenv("METRICS_ADDR", "127.0.0.1")
IMAGE_TYPES = sorted(ext.lstrip(".") for ext in IMAGE_EXTENSIONS)

st.set_page_config(page_title="CPU Image Captioner", page_icon="🖼️", layout="wide")


# st.cache_resource runs each of these once per server process and shares the
# result across every browser session (Streamlit re-runs this file on each click).
@st.cache_resource
def start_metrics_server() -> bool:
    return metrics.start_metrics_server(METRICS_PORT, METRICS_ADDR)


@st.cache_resource(show_spinner="Loading the BLIP model on CPU (the first run downloads about 1 GB)…")
def load_captioner() -> Captioner:
    return Captioner()


metrics_ok = start_metrics_server()
client = get_client()
try:
    captioner = load_captioner()
except Exception as exc:  # e.g. no internet on the very first run
    st.error(f"Could not load the captioning model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Monitoring")
    if metrics_ok:
        st.success(f"Metrics: http://localhost:{METRICS_PORT}/metrics")
    else:
        st.warning(f"Port {METRICS_PORT} is busy, so this process is not exposing /metrics.")
    st.caption("Labels attached to your requests")
    st.code(
        f"session_id = {client.session_id}\nclient_ip  = {client.client_ip}\nbrowser    = {client.browser}",
        language="text",
    )
    st.header("Bulk settings")
    batch_size = st.select_slider(
        "Batch size (images per model call)",
        options=[1, 2, 4, 8],
        value=4,
        help="Bigger batches use the CPU more efficiently but each model call takes longer.",
    )
    st.caption(f"Model: `{MODEL_ID}` on CPU · up to {MAX_IMAGES} images per ZIP")

st.title("🖼️ CPU Image Captioner")
st.caption("BLIP (base) running on CPU · caption one image or a whole ZIP · every request is measured by Prometheus")

single_tab, bulk_tab = st.tabs(["Single image", "Bulk (ZIP)"])

with single_tab:
    upload = st.file_uploader("Upload an image", type=IMAGE_TYPES, key="single_upload")
    if upload is not None:
        preview, result_col = st.columns([3, 2])
        try:
            preview.image(upload, width="stretch")
        except Exception:
            preview.warning("Preview unavailable: this file does not look like a valid image.")

        if result_col.button("Generate caption", type="primary", key="single_go"):
            try:
                with result_col, st.spinner("Captioning on CPU…"):
                    caption = caption_single(captioner, upload.getvalue(), client)
                st.session_state["single_result"] = (upload.file_id, caption, None)
            except CaptionError as exc:
                st.session_state["single_result"] = (upload.file_id, None, str(exc))

        saved = st.session_state.get("single_result")
        if saved and saved[0] == upload.file_id:
            _, caption, error = saved
            if error:
                result_col.error(error)
            else:
                result_col.subheader(f"“{caption.text}”")
                a, b = result_col.columns(2)
                a.metric("Inference time", f"{caption.inference_seconds * 1000:.0f} ms")
                b.metric("Confidence", f"{caption.confidence:.0%}")

with bulk_tab:
    st.write(
        f"Upload a ZIP of images ({', '.join(IMAGE_TYPES)}). Up to {MAX_IMAGES} images are captioned; "
        "everything else (folders, text files, macOS metadata, …) is skipped and counted."
    )
    archive = st.file_uploader("Upload a ZIP file", type=["zip"], key="bulk_upload")
    if archive is not None:
        st.caption(f"{archive.name} · {archive.size / 1e6:.1f} MB")
        if st.button("Caption all images", type="primary", key="bulk_go"):
            progress = st.progress(0.0, text="Opening the ZIP…")

            def on_progress(done: int, total: int) -> None:
                progress.progress(done / total, text=f"Captioned {done} of {total} images")

            try:
                report = caption_zip(captioner, archive.getvalue(), client, batch_size, on_progress)
                st.session_state["bulk_result"] = (archive.file_id, report, None)
            except CaptionError as exc:
                st.session_state["bulk_result"] = (archive.file_id, None, str(exc))
            progress.empty()

        saved = st.session_state.get("bulk_result")
        if saved and saved[0] == archive.file_id:
            _, report, error = saved
            if error:
                st.error(error)
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Captioned", report.succeeded)
                c2.metric("Failed", report.failed)
                c3.metric("Skipped entries", sum(report.skipped.values()))
                c4.metric("Throughput", f"{len(report.rows) / report.seconds:.2f} img/s")
                if report.skipped:
                    st.caption("Skipped: " + ", ".join(f"{n} × {reason}" for reason, n in report.skipped.items()))
                table = pd.DataFrame([asdict(row) for row in report.rows])
                st.dataframe(table, width="stretch", hide_index=True)
                st.download_button(
                    "Download captions (CSV)",
                    table.to_csv(index=False).encode(),
                    file_name=f"{Path(archive.name).stem}_captions.csv",
                    mime="text/csv",
                    on_click="ignore",
                )
