# DA3408 A4: Observability for a CPU-only image-captioning app

## Dashboard Video Link
[https://drive.google.com/file/d/1r6fJFGc4HrkxJjdVhn7PgYBGHbNTJmXl/view?usp=sharing](https://drive.google.com/file/d/1r6fJFGc4HrkxJjdVhn7PgYBGHbNTJmXl/view?usp=sharing)

## Introduction

A Streamlit app that captions images with **BLIP (Salesforce/blip-image-captioning-base) on CPU**, in
**Single** (one image) and **Bulk** (ZIP of images) modes. It is instrumented with `prometheus_client`
(Counters, Gauges, Histograms, Summaries, plus Info and Enum) on a separate `/metrics` port. Prometheus
scrapes the app and **node_exporter**, and a Grafana dashboard correlates application load with host
CPU, RAM and disk.

## Architecture

```
 Browser (laptop / phone on the same Wi-Fi)
        │ :8501  Streamlit UI
        ▼
┌──────────────────────────────── host (Ubuntu) ────────────────────────────────┐
│  streamlit run app.py ──► captioner/  (BLIP on CPU, one shared model + lock)  │
│        └── prometheus_client ──► 127.0.0.1:8000/metrics                        │
│                                                                                │
│  docker compose (network_mode: host, all bound to 127.0.0.1)                   │
│   node-exporter :9100 ◄── host /proc, /sys, / (read-only)                      │
│   prometheus    :9090 ── scrapes every 5 s ──► :8000  :9100  :9090             │
│                       └─ evaluates prometheus/alert_rules.yml                  │
│   grafana       :3000 ── PromQL ──► :9090   (data source auto-provisioned)     │
└────────────────────────────────────────────────────────────────────────────────┘
```

## Repository layout

```
app.py                         Streamlit UI (tabs: Single image, Bulk ZIP)
captioner/metrics.py           every Prometheus metric, in one place
captioner/model.py             BLIP loading + batched CPU inference (+ model metrics)
captioner/pipeline.py          Single / Bulk flows (+ request and image metrics)
captioner/zip_utils.py         safe, in-memory ZIP scanning (limits, skip reasons)
captioner/images.py            image decoding (EXIF rotation, RGB, resize, bomb guard)
captioner/client.py            client metadata labels: client_ip, session_id, browser
.streamlit/config.toml         upload limit, no file watcher, headless
prometheus/prometheus.yml      scrape config: app, node_exporter, Prometheus
prometheus/alert_rules.yml     alert rules (app down, slow p95, error ratio, host CPU/RAM)
grafana/provisioning/          auto-provisioned Prometheus data source
grafana/dashboards/            exported dashboard JSON
docker-compose.yml             Prometheus + node_exporter + Grafana
scripts/make_test_data.py      downloads sample photos, builds test ZIPs (incl. edge cases)
scripts/smoke_test_model.py    loads BLIP and captions one image outside Streamlit
docs/screenshots/              evidence screenshots (listed under "Evidence" below)
docs/dashboard_demo_compressed_2026-10-21.mp4   dashboard recording (5 s refresh)
```

## Running it

Requirements: Linux with Docker Engine and the Compose plugin, Python ≥ 3.11 (tested on 3.14), ~3 GB of free
disk space (model ~1 GB, CPU-only torch, Docker images).

```bash
# 1. Python environment (CPU-only torch comes from the PyTorch CPU index in requirements.txt)
python3 -m venv .venv            # git-ignored; any location works
source .venv/bin/activate
pip install -r requirements.txt

# 2. Test data (photos from picsum.photos + edge-case ZIPs) into sample_data/
python scripts/make_test_data.py --count 120

# 3. Monitoring stack
docker compose up -d
#    Prometheus  http://localhost:9090/targets   (3 targets should be UP once the app runs)
#    Grafana     http://localhost:3000            (admin / admin, then change the password)

# 4. The app (from the repository root, so .streamlit/config.toml is picked up)
streamlit run app.py
#    UI       http://localhost:8501
#    Metrics  http://localhost:8000/metrics
```

Open the UI once after starting: Streamlit runs `app.py` (and therefore starts the `/metrics` server) only when
the first browser session connects.

Import the dashboard: Grafana → Dashboards → New → Import → upload
`grafana/dashboards/DA3408 A4-1792613657738.json`. It uses the provisioned *Prometheus* data source (uid `prometheus`).

Environment variables (all optional): `METRICS_PORT` (8000), `METRICS_ADDR` (127.0.0.1),
`CAPTION_MODEL_ID`, `CAPTION_TORCH_THREADS`, `CAPTION_MAX_ZIP_IMAGES` (200).

## Application logic: how it avoids crashing on a CPU

* **One model per process**: `st.cache_resource` loads BLIP once and shares it with every session.
* **Serialised inference**: a lock means two users never run `generate()` at the same time (each call already
  uses every core); the waiting time is exported as `captioner_model_lock_wait_seconds`.
* **Batched Bulk mode**: images are decoded lazily from the in-memory ZIP and captioned in batches of 1/2/4/8
  (chosen in the sidebar), so memory stays flat no matter how big the ZIP is.
* **Defensive input handling**: corrupt, truncated, empty and non-image files, macOS `__MACOSX` metadata,
  hidden files, oversized entries, ZIP bombs (declared size > 1 GiB, entry > 25 MiB) and decompression-bomb
  images (> 100 MP) are skipped or reported per file. The request carries on, and each case is counted in a metric.
* **Gauges stay correct when interrupted**: if the user navigates away mid-job, `try/finally` restores the
  queue gauge and records the request as `status="cancelled"`.

## Instrumentation: metric catalogue

All app metrics are defined in [`captioner/metrics.py`](captioner/metrics.py) under the `captioner_` namespace.

| Metric | Type | Labels | What it measures |
|---|---|---|---|
| `captioner_requests_total` | Counter | mode, status, **client_ip, session_id, browser** | One per Single click / Bulk job. status = success, partial, error, cancelled |
| `captioner_images_processed_total` | Counter | mode, status | Images through the pipeline (success / error) |
| `captioner_errors_total` | Counter | mode, stage, error_type | Errors by stage (zip, decode, inference) and exception class |
| `captioner_upload_bytes_total` | Counter | mode, **client_ip** | Bytes uploaded |
| `captioner_zip_entries_skipped_total` | Counter | reason | Junk skipped in ZIPs (not_an_image, macos_metadata, hidden_file, empty_file, too_large, encrypted, over_image_limit) |
| `captioner_sessions_started_total` | Counter | **client_ip, browser** | New browser sessions |
| `captioner_inflight_requests` | Gauge | mode | Requests in progress (`track_inprogress()`) |
| `captioner_active_sessions` | Gauge | none | Sessions active in the last 5 min (computed at scrape time via `set_function`) |
| `captioner_model_parameters_bytes` | Gauge | model, dtype | Memory held by model weights + buffers |
| `captioner_model_load_seconds` | Gauge | model | Cold-start load time |
| `captioner_bulk_queue_remaining_images` | Gauge | none | Images waiting in running Bulk jobs |
| `captioner_bulk_job_progress_ratio` | Gauge | none | Progress of the latest Bulk job, 0 to 1 |
| `captioner_last_success_timestamp_seconds` | Gauge | mode | Unix time of the last successful caption |
| `captioner_inference_seconds` | Histogram | mode | Per-image model time (Bulk: batch time / batch size) |
| `captioner_batch_inference_seconds` | Histogram | batch_size | Time per `generate()` call |
| `captioner_preprocess_seconds` | Histogram | mode | Decode + resize time per image |
| `captioner_request_duration_seconds` | Histogram | mode | End-to-end request time |
| `captioner_image_size_bytes` | Histogram | mode | Uploaded image file sizes |
| `captioner_image_megapixels` | Histogram | mode | Image resolutions |
| `captioner_zip_images` | Histogram | none | Valid images per ZIP |
| `captioner_caption_length_words` | Histogram | mode | Words per caption |
| `captioner_caption_confidence` | Summary | mode | Mean token probability per caption (0–1) |
| `captioner_zip_extraction_seconds` | Summary | none | ZIP open + validate time |
| `captioner_model_lock_wait_seconds` | Summary | mode | Time waiting for the shared model |
| `captioner_build_info` | Info | app_version, model, device, python, torch, transformers, torch_threads | Static build information |
| `captioner_model_state` | Enum | captioner_model_state | not_loaded / loading / ready / failed |

Plus the client library's default `process_*` (CPU seconds, RSS, open fds, start time) and `python_*` collectors.

**Summary suffixes.** The Python client's `Summary` exposes `<name>_sum` and `<name>_count` (it does not compute
quantiles). `_count` is the total number of observations, and every Counter exposes `<name>_total`. Averages are
computed in PromQL as `rate(x_sum[w]) / rate(x_count[w])`.

**Label cardinality.** `client_ip`, `session_id` and `browser` appear only on the per-request counters. High-volume
histograms carry only bounded labels (`mode`, `batch_size`). `browser` is collapsed to about 12 values
(e.g. `firefox_desktop`). `session_id` is a random 8-hex-character id per browser tab. `client_ip` is `localhost`
for the local browser (Streamlit reports no IP for localhost) and the LAN address for other devices.

## Node exporter integration

`node-exporter` runs with `pid: host`, `network_mode: host` and the host root mounted read-only at `/host`
(`--path.rootfs=/host`), so it reports the real machine. `prometheus.yml` scrapes it as job `node`, alongside
`captioner-app`, every 5 s. Both jobs share the static label `host="local-machine"`. `metric_relabel_configs` drop
virtual network and disk devices (lo, veth, docker, loop, zram) and in-memory filesystems.

![Prometheus target health: captioner-app, node and prometheus all UP](docs/screenshots/20_prometheus_targets.png)

## Dashboard

* **Exported JSON:** [`grafana/dashboards/DA3408 A4-1792613657738.json`](grafana/dashboards/DA3408%20A4-1792613657738.json)
* **Demo video** (5 s refresh, recorded during a Bulk job, about 4 min):
  [`docs/dashboard_demo_compressed_2026-10-21.mp4`](docs/dashboard_demo_compressed_2026-10-21.mp4)

Rows flow from high-level health down to the hardware:

| Row | Panels |
|---|---|
| Service Health | app status · node exporter status · model state · time since last caption |
| Throughput and Latency | throughput by mode · inference latency p50 / p95 / p99 |
| Model Internals | in-flight requests · model weights vs process RSS |
| App load vs Hardware | host CPU vs throughput (two axes) · host RAM vs captioner RSS · disk space used |
| AI Attribution | a text panel stating which parts of the dashboard were AI-generated |

![Service Health and Throughput and Latency during a Bulk job](docs/screenshots/27a_dashboard_rows_1_2_during_bulk.png)

![Model Internals and App load vs Hardware: host CPU and images per second rise and fall together](docs/screenshots/27b_dashboard_rows_3_4_cpu_vs_throughput.png)

![Disk space used and the AI Attribution row](docs/screenshots/27c_dashboard_disk_and_ai_attribution.png)

## Alerting (bonus)

The objective mentions an alerting pipeline (section C is not in the handout). `prometheus/alert_rules.yml` defines
CaptionerAppDown, CaptionerSlowInference, CaptionerHighErrorRatio, NodeExporterDown, HostHighCpu and HostLowMemory.
They are visible at http://localhost:9090/alerts. Notification routing (Alertmanager) is out of scope.
Stopping the app made CaptionerAppDown fire (screenshots `23`, `24a`, `24b` below).

## Evidence

All screenshots are in [`docs/screenshots/`](docs/screenshots/).

| Area | Screenshot | Shows |
|---|---|---|
| Setup | `01_pip_install.png` | CPU-only torch, transformers, Streamlit, prometheus_client installed |
| | `02_test_data.png` | Generated test images and ZIPs |
| | `03_smoke_test.png` | BLIP loaded and captioning on CPU (≈ 0.45 s per image) |
| App (Single) | `04_app_home_with_labels.png` | The UI, with the client labels shown in the sidebar |
| | `05_single_success.png` | One image captioned |
| | `06_single_broken_file.png` | A corrupt file rejected with a message, without a crash |
| App (Bulk) | `08_bulk_results.png` | `bulk_small.zip`: 10 images captioned |
| | `09_bulk_edge_cases.png` | `edge_cases.zip`: 6 captioned, 3 failed (corrupt, truncated, decompression bomb), 5 skipped |
| | `10_bulk_not_a_zip.png` | A non-ZIP file rejected |
| Instrumentation | `12_metrics_in_browser.png` | Raw `/metrics` on port 8000, including histogram buckets |
| | `13_metrics_counters.png` | Counters with mode / status / client labels |
| | `14a_metrics_gauges_idle.png`, `14b_metrics_gauges_during_bulk.png` | Gauges at idle and during a Bulk job (in-flight 1, queue 100) |
| | `15_metrics_histogram_sum_count.png` | Histogram `_sum` and `_count` |
| | `16_metrics_summary_info_enum.png` | Summaries, Info and Enum |
| | `17a_second_client_lan_ip.png`, `17b_labels_multiple_clients.png` | Custom labels from a second client (LAN IP) and a phone (`chrome_mobile`) |
| Node exporter / Prometheus | `19_node_exporter_metrics.png` | Host CPU, memory, load and filesystem metrics |
| | `20_prometheus_targets.png` | All three scrape targets UP |
| | `21_prometheus_config_page.png` | The loaded scrape configuration |
| | `22a_prometheus_query_cpu_busy.png`, `22b_prometheus_query_throughput.png` | Host CPU busy % and throughput queried in Prometheus |
| Alerting | `23_prometheus_alert_rules.png` | The six alert rules, inactive |
| | `24a_alert_firing.png`, `24b_targets_app_down_during_alert.png` | CaptionerAppDown firing after the app was stopped |
| Dashboard | `27a_…`, `27b_…`, `27c_…` | The dashboard rows (embedded above) |
| Manual checks | `33a_manual_calc_inference_sum_count.png`, `33b_manual_calc_throughput_panel_max.png` | Raw values used in the hand calculations |

## Manual verification of metric logic ("Black Box" rule)

Each row checks one dashboard panel by hand. Raw values were read by me with `curl` from the app's `/metrics` (port 8000) and
node_exporter (port 9100). The arithmetic in rows 4–6 was done with AI help (see the note below the table). The last column is the same quantity from
Prometheus (http://localhost:9090/query, **Table** tab) and from the Grafana panel. **When** says whether to
measure during a Bulk job or with the app idle.

| # | Panel (metric type) | When | Raw values recorded | Hand calculation | Prometheus query = value · Grafana panel |
|---|---|---|---|---|---|
| 1 | App status (`up`, written by Prometheus) | Any time | HTTP status of `localhost:8000/metrics` = 200 | status 200 ⇒ the scrape succeeds ⇒ up = **1** | `up{job="captioner-app"}` = **1** · panel shows **▲ UP** |
| 2 | Node exporter status (`up`) | Any time | HTTP status of `localhost:9100/metrics` = 200 | status 200 ⇒ up = **1** | `up{job="node"}` = **1** · panel shows **▲ UP** |
| 3 | Throughput (Counter → rate) | During Bulk | `captioner_images_processed_total{mode="bulk",status="success"}`: v1 = 924 at t1 = 0 s; v2 = 988 at t2 = 30 s | (v2 − v1) / (t2 − t1) = (988 − 924) / 30 = **2.13 img/s** | `rate(captioner_images_processed_total{mode="bulk",status="success"}[1m])` = **2.11 img/s** · panel max **2.11 img/s** |
| 4 | Model weights (Gauge) | Any time | `captioner_model_parameters_bytes` = 8.95890672e+08 bytes | 895,890,672 ÷ 1,048,576 (bytes per MiB) = **854.39 MiB** | `sum(captioner_model_parameters_bytes)` = 895890672 · panel shows **854 MiB** |
| 5 | Captioner RSS (Gauge) | Any time | `process_resident_memory_bytes` = 2.706255872e+09 bytes; OS cross-check `ps -o rss=` = 2583132 KiB | 2,706,255,872 ÷ 1,073,741,824 (bytes per GiB) = **2.52 GiB**; ps: 2,583,132 KiB × 1024 = 2,645,127,168 bytes = **2.46 GiB** | `process_resident_memory_bytes{job="captioner-app"}` = 2514817024 (= 2.34 GiB) · panel shows **2.34 GiB** |
| 6 | Time since last caption (Gauge holding a timestamp) | Idle | `captioner_last_success_timestamp_seconds`: bulk = 1.7924095377481468e+09, single = 1.792406169946515e+09; now (`date +%s`) = 1792409602 | max(bulk, single) = bulk = 1,792,409,537.75; now − max = 1,792,409,602 − 1,792,409,537.75 = 64.25 s; ÷ 3600 = 0 h, ÷ 60 = 1 min, remainder 4.25 s ⇒ **hh:mm:ss = 00:01:04**. The panel's 00:01:02 is the value at the last 5-second evaluation boundary before `now`: 1,792,409,600 − 1,792,409,537.75 = 62.25 s | panel shows **00:01:02** |
| 7 | Model state (Enum) | Any time | `captioner_model_state{captioner_model_state=…}`: not_loaded = 0.0, loading = 0.0, ready = 1.0, failed = 0.0 | exactly one state has value 1 ⇒ current state = **ready** | `captioner_model_state == 1` → series `captioner_model_state="ready"`, value **1** · panel shows **ready** |
| 8 | In-flight requests (Gauge) | During Bulk | `captioner_inflight_requests`: bulk = 1.0, single = 0.0 | one Bulk job running and no Single caption ⇒ expected bulk = **1**, single = **0** | `sum by (mode) (captioner_inflight_requests)` = bulk 1.0, single 0.0 · panel shows **bulk 1.0, single 0.0** |

**Why some values match exactly and others only closely.** Gauges (rows 4, 7, 8) agree exactly when read at the same
moment. RSS (row 5) changes from moment to moment, especially just after a Bulk job as PyTorch releases buffers; my
three readings were taken at different moments, hence 2.52 GiB (`/metrics`), 2.46 GiB (`ps`) and 2.34 GiB (panel). Both
`/metrics` and `ps` read the same kernel counter (`/proc/<pid>/stat`). Time since last caption (row 6) differs by the
seconds that pass between the `curl` and the query. Throughput (row 3) differs slightly (2.13 vs 2.11 img/s): my snapshots were 30 s
apart, while `rate(…[1m])` uses the 5-second samples inside a 1-minute window and extrapolates to the window's edges.

*The comparison queries in this table were drafted with AI (Claude Opus 5.5). All raw values were measured by me.
The throughput calculation (row 3) is my own; the unit conversions and elapsed-time arithmetic in rows 4–6 were done by
Claude from my raw values. See AI_DISCLOSURE.md.*

## Design decisions

* **BLIP-base over ViT-GPT2**: better captions at similar CPU cost (~1 GB float32); the processor resizes to 384 px.
* **Host networking for the stack**: Prometheus reaches the host app at `localhost:8000` with no Docker networking
  tricks. Everything binds to 127.0.0.1 for safety on shared Wi-Fi.
* **Separate metrics port**: `start_http_server` (prometheus_client) runs alongside Streamlit, which cannot serve
  arbitrary routes.
* **5 s scrape and evaluation intervals**, to match the 5 s dashboard refresh. Rates use 1 min windows (12 samples).
* **Pre-initialised label sets**, so ratios and rates show 0 instead of "No data" before the first event.
