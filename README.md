# 🚦 AI Automated Traffic Signal Management System

An end-to-end computer-vision and AI-driven **Adaptive Traffic Signal Management System** tailored for mixed Indian road conditions. Built with **Python**, **OpenCV**, **YOLOv8 (Ultralytics)**, and **Streamlit**.

This system analyzes vehicles in `.mp4` traffic footage, maps detections to individual road lanes, computes **Indian PCU (Passenger Car Unit)** weighted traffic density, and simulates configurable **Red / Yellow / Green** signal timing. It supports controlled fixed-time and adaptive-mode experiments; it does not demonstrate physical traffic-light control or real-world traffic-performance improvements.

---

## ✨ Key Features

- **YOLOv8n Vehicle Detection (`src/detector.py`):** Detects `car`, `motorcycle`, `bus`, and `truck` classes in `.mp4` video streams with configurable confidence thresholds and inference resolution (`640px` or `480px`).
- **Lane ROI Mapping (`src/lane_counter.py`):** Maps each vehicle's bottom-center tire point into normalized or pixel lane polygons without double-counting, caching polygon arrays per frame resolution.
- **Indian PCU Density Estimation (`src/density_estimator.py`):** Models mixed Indian traffic (`motorcycle: 0.5`, `car: 1.0`, `bus: 2.5`, `truck: 3.0`) and classifies each lane into `Low`, `Moderate`, `High`, or `Severe` congestion.
- **Adaptive Signal Controller (`src/signal_controller.py`):**
  - Prioritizes the highest-demand waiting lane.
  - Dynamically scales green time (`base_green + PCU × seconds_per_pcu`) clamped between `min_green` (`10s`) and `max_green` (`60s`).
  - Enforces `YELLOW` (`3s`) and `ALL_RED` (`1s`) safety clearance phases.
  - Prevents starvation (`max_skipped_cycles`) so low-volume lanes always receive a turn.
  - Includes a **Fixed Timer** baseline mode for direct comparison.
- **Timestamp-Based Congestion Forecasting (`src/congestion_predictor.py`):**
  - Uses a three-observation median smoothing window and a least-squares trend.
  - Forecast horizons and elapsed performance values use timezone-aware timestamps, not frame counts or processing FPS.
  - Stores predictions and the first later observed traffic in SQLite for offline comparison. The default configured file is `data/logs/congestion_history.sqlite3`; `:memory:` databases do not persist across predictor instances or application sessions.
  - Forecasts are observational only and do not replace the adaptive or emergency signal controllers.
- **Phase 4 Multi-Junction Coordination (`src/junction_coordinator.py`):**
  - Supports independent junction runtimes and an in-process timestamped communication bus.
  - Uses configured road links and downstream PCU data to bound local green timing.
  - Supports ordered emergency routes that activate only at the current junction and advance only on explicit validated arrival updates; elapsed time does not imply arrival.
- **Emergency Priority (`src/emergency_detection.py`, `src/ambulance_detector.py`):** Accepts validated external status and, when dedicated custom weights are configured, confirmed ambulance detections. Requests safely pass through `YELLOW` and `ALL_RED`, then recover to normal adaptive operation. The standard vehicle model is never used to infer ambulance identity.
- **Interactive Streamlit Dashboard (`app.py`):** A dark navy dashboard organized into Overview, Vehicle Detection, Emergency Vehicle Monitoring, Smart Signal Control, Congestion Prediction, Multi-Junction Coordination, and Performance Experiment sections. Its sidebar groups controls by task; the overview shows fresh-observation KPIs and junction cards, while the signal panel displays controller-reported North/East/South/West states. Missing observations remain unavailable, visible timestamps identify UTC, and unconfigured ambulance weights are reported without creating detections. Annotated video, signal safety phases, event history, analytics, fixed/adaptive comparison, and CSV exports remain available.
- **AI Ambulance Detector (`src/ambulance_detector.py`):** Loads only a custom YOLO model containing a dedicated `ambulance` class. Confidence filtering, stable frame-to-frame association, consecutive-frame confirmation, stale-detection clearing, and unambiguous lane mapping are required before AI emergency priority can be requested.
- **Ambulance Training (`scripts/train_ambulance.py`):** Separate configurable training and validation workflow. It reports measured precision, recall, mAP50, and mAP50-95; it does not train during application startup.
- **Paired Signal Performance Experiment (`src/traffic_experiment.py`):** Detects each sampled frame once and replays its lane/PCU observations into fresh fixed-time and adaptive controllers for the same selected video and junction.

### Analytics history and interpretation

The dashboard distinguishes video-derived measured observations, schedule-based red-delay
estimates, and predicted PCU. The default SQLite prediction database preserves forecasts
and their later observation pairs across simulation runs. Latest observations, signal-cycle
history, emergency-event history, and fixed/adaptive comparison samples are held only in
the current Streamlit session; they reset with a new session or process. Per-run telemetry
is also exported to CSV. The **Fixed vs Adaptive Performance Experiment** uses the
currently selected video, junction, and lane setup, detects each sampled frame once, then
feeds the same observations and elapsed timestamps to independent signal controllers.
Cumulative vehicle counts are frame detections, not unique tracked vehicles; scheduled
green allocation does not measure throughput, queue discharge, or actual waiting time.
The allocation sums the full scheduled duration of each grant, including a final grant
that may extend beyond the video. Cycle duration and estimated red delay use only complete
same-lane green-start intervals.
Red delay assumes uniformly distributed arrivals and excludes queues, trajectories, and
non-signal delay. Simulated metrics do not establish real-world improvement.

---

## 🏗️ System Architecture

```text
Traffic Video (.mp4)
   │
   ▼
OpenCV Frame Reader & Resizer (src/utils.py)
   │
   ▼
YOLOv8n Vehicle Detector (src/detector.py)
   │  └─ cars, motorcycles, buses, trucks + bottom_center points
   ▼
Custom Ambulance Detector (optional; src/ambulance_detector.py)
   │  └─ dedicated ambulance class + frame confirmation; no COCO fallback
   ▼
Lane Polygon Counter (src/lane_counter.py)
   │  └─ maps vehicle counts and ambulance detections to configured lane polygons
   ▼
Indian PCU Density Estimator (src/density_estimator.py)
   │  └─ PCU load score + Low / Moderate / High / Severe tier
   ├─ One shared observation stream → fresh Fixed and Adaptive controllers (experiment)
   ▼
Timestamped Congestion Forecaster (src/congestion_predictor.py)
   │  └─ median smoothing + 5-minute linear trend; stored for later comparison
   ▼
Emergency Request (AI ambulance or validated external status)
   │  └─ confirmed lane/status input; safe yellow/all-red priority and recovery
   ▼
Adaptive Signal Controller (src/signal_controller.py)
   │  └─ highest demand + min/max green bounds + anti-starvation
   ▼
Streamlit Live Dashboard & CSV Telemetry (app.py, src/traffic_analyzer.py)
```

---

## 📁 Project Structure

```text
AUTOMATED AI TRAFFIC SIGNAL/
├── app.py                        # Streamlit web dashboard (Stage 5)
├── config/
│   └── settings.yaml             # Video, YOLO, PCU, density, lane & signal config
├── data/
│   ├── ambulance_dataset/        # Dataset folders and YOLO dataset.yaml
│   ├── sample_videos/            # Sample .mp4 traffic videos
│   └── logs/                     # Exported CSV telemetry logs
├── docs/
│   ├── FINAL_REPORT.md           # Complete Stage 1-6 technical & test report
│   └── screenshots/              # Pipeline output screenshots
├── models/
│   └── yolov8n.pt                # Downloaded on first run if not present
├── scripts/
│   └── train_ambulance.py        # Separate ambulance model training/validation
├── src/
│   ├── __init__.py
│   ├── ambulance_detector.py     # Custom ambulance-class detection/confirmation
│   ├── utils.py                  # Config loading, resizing, color & HUD helpers
│   ├── detector.py               # Stage 2: YOLOv8n vehicle detection
│   ├── emergency_detection.py    # External emergency status and event types
│   ├── lane_counter.py           # Stage 3: Lane polygon mapping & overlays
│   ├── density_estimator.py      # Stage 3: Indian PCU density classification
│   ├── signal_controller.py      # Stage 4: Adaptive signal state machine
│   ├── traffic_experiment.py     # Paired fixed/adaptive signal experiment
│   └── traffic_analyzer.py       # Integrated Stage 2-5 streaming & logging pipeline
├── tests/
│   ├── test_ambulance_detector.py # Mocked custom-model and confirmation tests
│   ├── test_ambulance_training.py # Training configuration without model downloads
│   ├── test_detector.py          # Stage 2 unit tests
│   ├── test_stage3_density.py    # Stage 3 lane & density tests
│   ├── test_stage4_signal.py     # Stage 4 signal control & scenario tests
│   ├── test_stage5_integration.py# Stage 5 streaming & Streamlit AppTest suite
│   ├── test_traffic_experiment.py# Fixed/adaptive paired experiment tests
│   └── test_stage6_scenarios.py  # Stage 6 Low/Medium/Heavy & caching tests
├── requirements.txt
└── README.md
```

---

## Streamlit Cloud deployment

1. Commit `app.py`, `requirements.txt`, `config/settings.yaml`, `src/`, `models/yolov8n.pt`, and the Streamlit theme directory.
2. Use `app.py` as the Streamlit entry point.
3. No sample video is required for startup; users can upload an `.mp4` in the dashboard sidebar.
4. Keep `models/ambulance_yolov8.pt` optional. The dashboard reports it as unavailable and continues without AI ambulance priority unless valid dedicated weights are committed and configured.
5. Do not commit the optional ambulance dataset, local SQLite database, generated logs, `.venv/`, or uploaded temporary videos.
6. Streamlit Cloud may recreate generated files. `data/logs/congestion_history.sqlite3` is session/runtime storage unless an external persistent database is configured.

---

## 🚀 Setup & Installation (Windows PowerShell)

### 1. Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

The first vehicle-detection run downloads the configured `yolov8n.pt` weights into
`models/` when they are not already present. The weights are reused on later
runs; the initial download requires network access. For offline use, place a
valid Ultralytics YOLOv8n weights file at `models/yolov8n.pt` before starting
the application. A missing custom weights path is reported with an actionable
error instead of silently substituting another model.

Ambulance weights are optional and are **not** downloaded automatically. Until
you train and configure a dedicated ambulance model, the dashboard reports the
ambulance model as unavailable; ordinary vehicle detection and signal control
continue, and no AI ambulance request is generated.

### Emergency Priority Input

External emergency input is disabled by default (`emergency.enabled: false`).
The standard YOLOv8n COCO vehicle model has no ambulance class and does not infer
ambulance identity from vehicle color. AI priority requires a separately
configured custom ambulance model (`ambulance.priority_enabled`) and valid
weights. To use external emergency status, connect a validated provider
implementing `EmergencySignalProvider.get_signal()` and return a current
`EmergencySignal` with an explicit lane, source, and timezone-aware timestamp.
Providers must return the current status on each frame; returning `None` or an
inactive signal clears the request safely.
Inputs are freshness-checked, repeated lane requests do not restart clearance,
and priority timeout/recovery still use yellow and all-red phases. A `demo`
source is always labeled demonstration-only and is not real detection. The
dashboard and telemetry record emergency status, source, lane, timestamps,
junction ID, and signal actions.

### Ambulance dataset and custom model training

The repository includes an empty YOLO dataset layout under
`data/ambulance_dataset/`, with `dataset.yaml` defining exactly one class:
`ambulance` (class ID `0`). Dataset images and labels are intentionally not
included in Git. Add labeled images to `images/train/` and `images/val/`;
for each image, add a same-basename text file under `labels/train/` or
`labels/val/`. Each label line must use the standard YOLO format:
`class_id x_center y_center width height`, with normalized coordinates in
`[0, 1]` and `class_id` set to `0`. Empty label files are valid for images
without ambulances.

Training is a separate command and requires a prepared dataset. For example:

```powershell
.\.venv\Scripts\python.exe scripts\train_ambulance.py --epochs 100 --imgsz 640 --batch 16 --device cpu
```

The script also accepts `--data`, `--base-model`, `--project`, and `--name`.
Use `--device 0` for a supported CUDA GPU. The selected base YOLO model is
fine-tuned for the dedicated ambulance class; training and validation results
are printed as measured precision, recall, mAP50, and mAP50-95. Values are not
available until training and validation have actually run. Review validation
quality and false positives on representative local footage before enabling
priority in an operational setting.

After training, copy the resulting
`runs/ambulance/train/weights/best.pt` to `models/ambulance_yolov8.pt`, or set
`ambulance.model_path` in `config/settings.yaml` to the chosen
weights path. Configure `confidence_threshold`, `confirmation_frames`,
`stale_frames`, and `device` in that same section. The detector will only use
weights with a dedicated class named `ambulance`; missing or incompatible
weights leave ambulance detection unavailable rather than falling back to
COCO. Model weights and dataset images/labels are excluded from Git.

### Launch the Integrated Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open **`http://localhost:8501`** in your browser and choose a sample clip or upload an `.mp4`.
The regular **▶ Start Simulation** remains available. To run a controlled comparison, use
the **Fixed vs Adaptive Performance Experiment** section and click **▶ Start comparison**.
It uses the currently selected video and junction, frame-skip, resize, and simulation-speed
settings; configure the fixed green duration in that section and download the experiment CSV.

### Streamlit Community Cloud

Deploy the repository using `app.py` as the application entry point and install
dependencies from `requirements.txt`. Keep the ambulance model path in the
deployed settings pointed at a model file that is actually available to the
deployment, or leave it unconfigured. Community Cloud deployments without
custom ambulance weights display a model-unavailable warning and continue to
support vehicle analysis; they do not activate AI emergency priority. Do not
commit datasets, trained weights, or secrets to the repository.

---


## 🖥️ CLI Execution Modes (Optional)

You can also run individual pipeline stages directly from the terminal:

- **Stage 2 (YOLO Detection Only):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.detector --video data/sample_videos/traffic_sample.mp4
  ```
- **Stage 3 (Detection + Lane Mapping + PCU Density):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.traffic_analyzer --video data/sample_videos/traffic_sample.mp4
  ```
- **Stage 4 (Full Adaptive Signal Control CLI):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.signal_controller --video data/sample_videos/traffic_sample.mp4 --time-scale 8.0
  ```
- **Run All Automated Tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```

---

## 📊 Measured CPU Benchmarks (`traffic_sample.mp4`)

Measured on CPU (`torch 2.15.0+cpu`, `OpenCV 5.1.0`, `Ultralytics 8.4.218`) at `960×540` input resolution:

| Benchmark | Inference Size | Measured Speed | Detections / Mean Confidence |
| :--- | :--- | :--- | :--- |
| **Raw YOLOv8n Inference (40 frames)** | `imgsz=640` | **21.65 FPS** (`46.2 ms/frame`) | `740` vehicles (`mean_conf = 0.613`) |
| **Raw YOLOv8n Inference (40 frames)** | `imgsz=480` | **32.04 FPS** (`31.2 ms/frame`) | `530` vehicles (`mean_conf = 0.573`) |
| **Full Pipeline (120 processed frames)** | `imgsz=640` | **16.47 FPS** (Adaptive) / **14.68 FPS** (Fixed) | `2,485` detections (`mean_conf = 0.616`) |

*Note: Mean YOLO confidence reflects model certainty on unannotated footage, not ground-truth mAP/precision/recall.*

---

## 📸 Pipeline Screenshots

- **Stage 2 — YOLOv8n Vehicle Detection:** `docs/screenshots/stage2_detection.png`
- **Stage 3 — Lane ROI & Indian PCU Density:** `docs/screenshots/stage3_lane_density.png`
- **Stage 4 — Adaptive Signal Control HUD:** `docs/screenshots/stage4_signal_control.png`

---

## ⚠️ Known Limitations & Future Roadmap

1. **Ambulance training data and weights:** No ambulance dataset or trained custom weights are included. AI ambulance detection is awaiting labeled data, training, and deployment of `ambulance_yolov8.pt`; until then, only validated external emergency inputs can request priority. The COCO vehicle model is never treated as an ambulance detector.
2. **Emergency corridor setup:** No ambulance route or arrival/progress provider is configured by default. AI detections request priority only at the selected junction; the dashboard does not infer a downstream arrival or advance a route from elapsed time.
3. **Pre-recorded `.mp4` Input Only:** Live webcam and RTSP CCTV stream ingestion are left for post-MVP deployment.
4. **Frame-Level Queue Counting:** Uses per-frame spatial counts in lane polygons rather than cross-frame ByteTrack/DeepSORT ID tracking.
5. **No Ground-Truth Dataset Labels:** True precision, recall, and mAP require a labeled Indian intersection validation set.
