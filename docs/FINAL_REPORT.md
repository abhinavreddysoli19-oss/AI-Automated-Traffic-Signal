# Final Project Documentation — AI Automated Traffic Signal Management System

## 1. Executive Summary

This project delivers a complete, modular, CPU-capable **AI Automated Traffic Signal Management System** built in Python using **OpenCV**, **Ultralytics YOLOv8**, and **Streamlit**. Designed with mixed Indian traffic in mind, the application ingests `.mp4` traffic videos, detects road vehicles, maps them to configurable lane polygons, estimates **Passenger Car Unit (PCU)** congestion loads, dynamically schedules traffic signal phases with starvation protection, and streams live analytics and telemetry to an interactive web dashboard.

---

## 2. End-to-End Architecture & Module Inventory

| Stage | Module / File | Responsibility |
| :--- | :--- | :--- |
| **Stage 1** | `config/settings.yaml`, `requirements.txt`, `src/utils.py` | Environment configuration, YAML parameters, frame resizing, color & HUD drawing utilities |
| **Stage 2** | `src/detector.py` (`VehicleDetector`) | Loads `models/yolov8n.pt`, filters COCO classes (`car`, `motorcycle`, `bus`, `truck`), computes `bottom_center` anchor points |
| **Stage 3** | `src/lane_counter.py`, `src/density_estimator.py` | Assigns vehicles to lane polygons (with shape-cached pixel polygons), calculates Indian PCU load & `Low`/`Moderate`/`High`/`Severe` tiers |
| **Stage 4** | `src/signal_controller.py` (`SignalController`) | Selects highest-demand lane, computes clamped green duration (`min_green`–`max_green`), executes `GREEN → YELLOW → ALL_RED` transitions, prevents starvation |
| **Stage 5** | `src/traffic_analyzer.py`, `app.py` | Streams unified analysis events to CLI and Streamlit dashboard (`app.py`) with live KPIs, signal light cards, charts, and CSV export |
| **Stage 6** | `tests/test_stage6_scenarios.py`, `README.md`, `docs/` | Performance benchmarking, Low/Medium/Heavy traffic scenario validation, documentation, and screenshots |

---

## 3. Adaptive Signal Algorithm & Indian PCU Model

### 3.1 PCU Weighting
To reflect road space consumption and clearance time on Indian roads:
- `motorcycle`: `0.5`
- `car`: `1.0`
- `bus`: `2.5`
- `truck`: `3.0`

### 3.2 Density Classification
Per-lane total PCU score (`pcu_score`):
- **Low:** `0.0 – 5.0`
- **Moderate:** `> 5.0 – 14.0`
- **High:** `> 14.0 – 25.0`
- **Severe:** `> 25.0`

### 3.3 Dynamic Green Time & Safety Rules
- **Formula:** `green_seconds = clamp(base_green + pcu_score * seconds_per_pcu, min_green, max_green)`
  - Default bounds: `min_green = 10s`, `max_green = 60s`, `seconds_per_pcu = 1.8s`.
- **Clearance Phases:** `yellow = 3s`, `all_red = 1s`.
- **Anti-Starvation Rule:** Tracks `skipped_cycles` for every waiting lane (`pcu_score > 0`). Once any waiting lane reaches `max_skipped_cycles` (`3` turns for a 4-lane junction), it receives immediate **Starvation Prevention** priority regardless of heavier traffic elsewhere.

---

## 4. Measured Performance & Scenario Validation

### 4.1 Real-Video Benchmarks (`data/sample_videos/traffic_sample.mp4`, CPU)
Hardware/Runtime: `Python 3.14.8`, `PyTorch 2.15.0+cpu` (`CUDA: False`), `OpenCV 5.1.0`, `Ultralytics 8.4.218`, frame resized to `960×540`.

- **YOLO Inference Speed (40 frames):**
  - `imgsz=640`: **21.65 FPS** (`46.2 ms/frame`), `740` detections, mean confidence `0.613`.
  - `imgsz=480`: **32.04 FPS** (`31.2 ms/frame`), `530` detections, mean confidence `0.573`.
- **Complete Integrated Pipeline (240 video frames, `frame_skip=2`, `120` processed frames, `time_scale=12.0`):**
  - **Adaptive Mode:** `16.47` avg pipeline FPS (`10.62s` total), `2,485` detections (`min=15`, `avg=20.71`, `max=26` vehicles/frame), mean confidence `0.616`.
    - Observed adaptive cycle sequence:
      1. Cycle 1: `Lane 3 (South)` — `17.2s` (`Initial Highest Demand (PCU 4.0)`)
      2. Cycle 2: `Lane 2 (East)` — `20.8s` (`Highest Demand (PCU 6.0)`)
      3. Cycle 3: `Lane 3 (South)` — `22.6s` (`Highest Demand (PCU 7.0)`)
      4. Cycle 4: `Lane 1 (North)` — `15.4s` (`Starvation Prevention (waited 3 turns)`)
      5. Cycle 5: `Lane 3 (South)` — `26.2s` (`Highest Demand (PCU 9.0)`)
  - **Fixed Baseline Mode:** `14.68` avg pipeline FPS (`9.21s` total), strict `30.0s` fixed round-robin regardless of traffic load.

### 4.2 Scenario Test Coverage (`tests/test_stage6_scenarios.py`)
- **Low Traffic (`<= 5.0 PCU`):** Adaptive assigns `15.4s` to busiest lane (`3.0 PCU`) vs. `30.0s` wasted in fixed mode.
- **Medium Traffic (`5.0–14.0 PCU`):** Adaptive selects `Lane 2 (East)` (`11.0 PCU`, `Moderate`) and allocates `29.8s` green.
- **Heavy / Severe Traffic (`> 25.0 PCU`):** Adaptive caps `Lane 1 (North)` (`33.5 PCU`, `Severe`) at `60.0s` (`max_green_seconds`) and guarantees `Lane 3 (South)` (`1.0 PCU`, `Low`) still receives green within the rotation window.

---

## 5. Saved Visual Artifacts

- [stage2_detection.png](file:///c:/Users/abhin/OneDrive/Desktop/AUTOMATED%20AI%20TRAFFIC%20SIGNAL/docs/screenshots/stage2_detection.png) — YOLOv8n bounding boxes, class labels, confidence scores, and vehicle count HUD.
- [stage3_lane_density.png](file:///c:/Users/abhin/OneDrive/Desktop/AUTOMATED%20AI%20TRAFFIC%20SIGNAL/docs/screenshots/stage3_lane_density.png) — Normalized 4-lane ROI polygons with PCU load and congestion severity badges.
- [stage4_signal_control.png](file:///c:/Users/abhin/OneDrive/Desktop/AUTOMATED%20AI%20TRAFFIC%20SIGNAL/docs/screenshots/stage4_signal_control.png) — Full Stage 1–4 visual overlay with live Red/Yellow/Green lane status panel.

---

## 6. Honest Limitations & Recommended Next Steps

1. **Detection Accuracy Measurement:** Because `traffic_sample.mp4` does not ship with human-labeled bounding box ground truth, true precision, recall, and mAP could not be computed; only detection counts and model confidence (`~0.61`) were measured.
2. **Indian Vehicle Classes:** Pre-trained `yolov8n.pt` (COCO) lacks explicit classes for **auto-rickshaws**, **e-rickshaws**, and **tempos**. Fine-tuning on an Indian road dataset (e.g., IDD / Roboflow Indian traffic datasets) is the top accuracy upgrade.
3. **Live Camera & Hardware Interfacing:** Current input targets `.mp4` videos; adding RTSP/webcam feeds and GPIO/MQTT controller output would bridge the system to physical signal hardware.
4. **Live Browser Screenshot:** Headless Streamlit `AppTest` and HTTP `200` server startup were verified directly, while an interactive Chrome DevTools browser screenshot was not captured because Chrome remote debugging was unavailable in this environment.
