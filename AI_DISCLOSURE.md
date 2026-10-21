# AI disclosure (DA3408 Assignment 4)

## 1. Tools used

**Claude Code**

## 2. How the tool was used

I used the AI to help me generate scripts, boilerplates, etc. and to debug whenever I ran into an error while executing the programs.

I also used AI to automate all the math behind the metric calculations after I've collected and entered the data from the terminal and the dashboards.

**What the AI generated (boilerplate and first drafts):**

* Python code: `app.py` and the `captioner/` package (Streamlit UI, BLIP inference, metric definitions, ZIP handling), plus the helper scripts in `scripts/`.
* Configuration: `docker-compose.yml`, `prometheus/prometheus.yml` (including the relabelling regexes), `prometheus/alert_rules.yml` (PromQL), the Grafana data-source provisioning file and `.streamlit/config.toml`.
* The dashboard design specification and every PromQL query.
* First drafts of `README.md` and this file.

**What I did myself:**
  * Read and reviewed every generated file before running it to the point where I can explain everything abuot the generated files.
  * Ran **every** command myself in my own terminal (installation, test-data generation, the app, Docker, curl checks, git), and recorded the terminal sessions with `script`.
  * Built the Grafana dashboard by hand in the Grafana UI, chose and adjusted the panel layout, thresholds and descriptions after looking at my own data.
  * Generated all traffic by actually using the app (Single uploads, Bulk ZIPs, a second device), took all screenshots, and recorded the dashboard video myself. No dashboard output was simulated.
  * Checked the key metric calculations by hand against /metrics (README → *Manual verification*), and can explain the logic of every dashboard query (handout §4 "Black Box" rule).

## 3. Impact

The AI shortened the boilerplate work (instrumentation scaffolding, Docker and Prometheus configuration, and PromQL syntax), so my time went into running and testing the system, building and tuning the dashboard, and verifying the metrics by hand.