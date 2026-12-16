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
  - Supports ordered emergency routes that activate only at the current junction.
- **Emergency Priority (`src/emergency_detection.py`):** Accepts validated, time-bounded externally supplied emergency status and lane information. Requests safely pass through `YELLOW` and `ALL_RED`, then recover to normal adaptive operation. The feature is disabled by default; YOLOv8n does not identify ambulances.
- **Interactive Streamlit Dashboard (`app.py`):** Live annotated video feed, KPI cards, per-lane traffic light status board, PCU vs. vehicle bar charts, signal cycle history, `.mp4` upload support, and timestamped CSV telemetry export.

### Analytics history and interpretation

The dashboard distinguishes video-derived measured observations, schedule-based red-delay
estimates, and predicted PCU. The default SQLite prediction database preserves forecasts
and their later observation pairs across simulation runs. Latest observations, signal-cycle
history, emergency-event history, and fixed/adaptive comparison samples are held only in
the current Streamlit session; they reset with a new session or process. Per-run telemetry
is also exported to CSV. Red-delay assumes uniform arrivals across a signal cycle and is
not measured vehicle waiting time. Fixed/adaptive runs are comparable only where the same
junction, video clip, frame, and lane were observed in both modes; other mode summaries
come from separate runs and do not support percentage-improvement claims.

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
Lane Polygon Counter (src/lane_counter.py)
   │  └─ assigns each vehicle to North / East / South / West ROI
   ▼
Indian PCU Density Estimator (src/density_estimator.py)
   │  └─ PCU load score + Low / Moderate / High / Severe tier
   ▼
Timestamped Congestion Forecaster (src/congestion_predictor.py)
   │  └─ median smoothing + 5-minute linear trend; stored for later comparison
   ▼
Adaptive Signal Controller (src/signal_controller.py)
   │  └─ highest demand + min/max green bounds + anti-starvation
   ▼
External Emergency Status (optional; disabled by default)
   │  └─ validated lane/status input; safe yellow/all-red priority and recovery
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
│   ├── sample_videos/            # Sample .mp4 traffic videos
│   └── logs/                     # Exported CSV telemetry logs
├── docs/
│   ├── FINAL_REPORT.md           # Complete Stage 1-6 technical & test report
│   └── screenshots/              # Pipeline output screenshots
├── models/
│   └── yolov8n.pt                # Downloaded on first run if not present
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Config loading, resizing, color & HUD helpers
│   ├── detector.py               # Stage 2: YOLOv8n vehicle detection
│   ├── emergency_detection.py    # External emergency status and event types
│   ├── lane_counter.py           # Stage 3: Lane polygon mapping & overlays
│   ├── density_estimator.py      # Stage 3: Indian PCU density classification
│   ├── signal_controller.py      # Stage 4: Adaptive signal state machine
│   └── traffic_analyzer.py       # Integrated Stage 2-5 streaming & logging pipeline
├── tests/
│   ├── test_detector.py          # Stage 2 unit tests
│   ├── test_stage3_density.py    # Stage 3 lane & density tests
│   ├── test_stage4_signal.py     # Stage 4 signal control & scenario tests
│   ├── test_stage5_integration.py# Stage 5 streaming & Streamlit AppTest suite
│   └── test_stage6_scenarios.py  # Stage 6 Low/Medium/Heavy & caching tests
├── requirements.txt
└── README.md
```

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

The first application run downloads the configured `yolov8n.pt` weights into
`models/` when they are not already present. The weights are reused on later
runs; the initial download requires network access. For offline use, place a
valid Ultralytics YOLOv8n weights file at `models/yolov8n.pt` before starting
the application. A missing custom weights path is reported with an actionable
error instead of silently substituting another model.

### Emergency Priority Input

Emergency priority is disabled by default (`emergency.enabled: false`). The
included YOLOv8n COCO model has no ambulance class and does not infer ambulance
identity from vehicle color. To enable the corridor, connect a validated
external provider implementing `EmergencySignalProvider.get_signal()` and
return a current `EmergencySignal` with an explicit lane, source, and
timezone-aware timestamp. Providers must return the current status on each
frame; returning `None` or an inactive signal clears the request safely.
Inputs are freshness-checked, repeated lane requests do not restart clearance,
and priority timeout/recovery still use yellow and all-red phases. A `demo`
source is always labeled demonstration-only and is not real detection. The
dashboard and telemetry record emergency status, source, lane, timestamps,
junction ID, and signal actions.

### 3. Launch the Integrated Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open **`http://localhost:8501`** in your browser, select `traffic_sample.mp4` (or upload any `.mp4` traffic video), and click **▶ Start Simulation**.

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

1. **Pre-trained COCO Model (`yolov8n.pt`):** Does not include a dedicated ambulance or **auto-rickshaw / tempo / e-rickshaw** class. Ambulance priority therefore requires a separately validated external signal; no visual ambulance detection is claimed or enabled.
2. **Pre-recorded `.mp4` Input Only:** Live webcam and RTSP CCTV stream ingestion are left for post-MVP deployment.
3. **Frame-Level Queue Counting:** Uses per-frame spatial counts in lane polygons rather than cross-frame ByteTrack/DeepSORT ID tracking.
4. **No Ground-Truth Dataset Labels:** True precision, recall, and mAP require a labeled Indian intersection validation set.
