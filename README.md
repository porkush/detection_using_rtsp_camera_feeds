# NVR Live Camera Behavior Monitoring System

A real-time AI-powered computer vision system that processes live RTSP video streams from NVR cameras and detects human presence and behaviors including mobile phone usage, laptop usage, bag detection, hat detection, and leaving-area events.

---

## Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Output Format](#output-format)
- [Module Reference](#module-reference)
- [Hat Detection](#hat-detection)
- [Performance Notes](#performance-notes)
- [Future Enhancements](#future-enhancements)

---

## Features

| Feature | Description | Output |
|---|---|---|
| People Detection | Count persons present in the frame | `people_count: int` |
| Bag Detection | Detect backpacks, handbags, suitcases | `bag_count: int` |
| Hat Detection | Detect hats, caps, helmets (requires custom model) | `hat_count: int` |
| Mobile Phone Usage | Detect if a person is holding/using a phone | `using_mobile: true/false` per person |
| Laptop Usage | Detect if a person is interacting with a laptop | `using_laptop: true/false` per person |
| Leaving Detection | Track persons that disappear from the monitored area | `left_area: [person_ids]` |

---

## System Architecture

```
RTSP Stream
     │
     ▼
CameraStream          ← Captures frames, handles reconnection
     │
     ▼
Detector (YOLOv8)     ← Detects: person, backpack, handbag, suitcase,
     │                            cell phone, laptop, hat (custom model)
     ▼
Tracker (ByteTrack)   ← Assigns persistent IDs to people,
     │                   detects when they leave the frame
     ▼
BehaviorAnalyzer      ← Combines detections + tracks to infer behaviors
     │                   via bounding-box proximity logic
     ▼
JSON Output / Live Display
```

### Detection Model

- **Model:** YOLOv8 (default: `yolov8n.pt`, auto-downloaded on first run)
- **Framework:** [Ultralytics](https://github.com/ultralytics/ultralytics)
- **COCO classes used:**

| Class Name | COCO ID |
|---|---|
| person | 0 |
| backpack | 24 |
| handbag | 26 |
| suitcase | 28 |
| laptop | 63 |
| cell phone | 67 |

### Tracking

- **Algorithm:** ByteTrack (built into Ultralytics)
- Assigns a persistent numeric ID to each person across frames
- Marks a person as `left_area` after they disappear for a configurable number of frames

### Behavior Analysis

- **Mobile usage:** cell phone bounding box is within ~60% of the person's height distance from the person center
- **Laptop usage:** laptop bounding box is within ~120% of the person's height distance from the person center

---

## Project Structure

```
aidetection/
├── main.py                 # Entry point — CLI, main loop, display
├── camera_stream.py        # RTSP stream capture with auto-reconnect
├── detector.py             # YOLOv8 object detection wrapper
├── tracker.py              # ByteTrack person tracking wrapper
├── behavior_analysis.py    # Proximity-based behavior inference
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── claude.md               # Original project specification
├── models/
│   └── weights/            # Place custom model .pt files here
└── output/
    └── logs/               # Per-session JSON logs and monitor.log
```

---

## Requirements

- Python 3.10 or higher
- CUDA-capable GPU (recommended for real-time performance)
- RTSP-capable NVR camera

### Python Dependencies

```
ultralytics>=8.2.0
opencv-python>=4.9.0
numpy>=1.26.0
torch>=2.2.0
torchvision>=0.17.0
```

---

## Installation

### 1. Clone or download the project

```bash
cd C:\Users\asus\Desktop\aidetection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**GPU support (CUDA 12.x):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 4. Verify installation

```bash
python -c "import ultralytics; ultralytics.checks()"
```

The YOLOv8 model weights (`yolov8n.pt`) are downloaded automatically on the first run.

---

## Configuration

All settings are passed as command-line arguments to `main.py`.

| Argument | Default | Description |
|---|---|---|
| `--rtsp` | *(required)* | RTSP stream URL |
| `--model` | `yolov8n.pt` | Path to YOLO model weights |
| `--hat-model` | `None` | Path to custom hat-detection model (optional) |
| `--conf` | `0.4` | Detection confidence threshold (0.0–1.0) |
| `--missing-frames` | `30` | Frames before a person is marked as left |
| `--show` | `False` | Display live annotated video window |
| `--output-json` | `False` | Write per-frame JSON to `output/` directory |

---

## Usage

### Basic — output to console only

```bash
python main.py --rtsp "rtsp://username:password@192.168.1.100:554/stream"
```

### With live display window

```bash
python main.py --rtsp "rtsp://username:password@192.168.1.100:554/stream" --show
```

### Save JSON logs to disk

```bash
python main.py --rtsp "rtsp://username:password@192.168.1.100:554/stream" --output-json
```

### Use a larger, more accurate model

```bash
python main.py --rtsp "rtsp://..." --model yolov8m.pt --conf 0.5 --show
```

### Full example with all options

```bash
python main.py \
  --rtsp "rtsp://admin:password@192.168.1.100:554/stream1" \
  --model models/weights/yolov8s.pt \
  --hat-model models/weights/hat_detector.pt \
  --conf 0.45 \
  --missing-frames 45 \
  --show \
  --output-json
```

### Stop the system

Press `q` in the display window, or `Ctrl+C` in the terminal.

---

## Output Format

Each frame produces a JSON object:

```json
{
  "timestamp": "2026-03-17T10:30:00+00:00",
  "people_count": 3,
  "bag_count": 2,
  "hat_count": 1,
  "people": [
    {
      "id": 1,
      "using_mobile": true,
      "using_laptop": false
    },
    {
      "id": 2,
      "using_mobile": false,
      "using_laptop": true
    },
    {
      "id": 3,
      "using_mobile": false,
      "using_laptop": false
    }
  ],
  "left_area": [4, 7]
}
```

### Log files

| File | Description |
|---|---|
| `output/session_YYYYMMDD_HHMMSS.jsonl` | Per-frame JSON results (one object per line) |
| `output/logs/monitor.log` | Runtime log with info, warnings, errors |

---

## Module Reference

### `camera_stream.py` — `CameraStream`

Handles RTSP connection and frame capture.

```python
stream = CameraStream(rtsp_url="rtsp://...", reconnect_delay=5.0)
ok, frame = stream.read_frame()  # returns (bool, np.ndarray | None)
stream.release()
```

### `detector.py` — `Detector`

Wraps YOLOv8 for multi-class object detection.

```python
detector = Detector(model_path="yolov8n.pt", conf_threshold=0.4)
detections = detector.detect(frame)  # returns list[Detection]
# Detection fields: class_id, class_name, confidence, bbox (x1,y1,x2,y2), track_id
```

### `tracker.py` — `Tracker`

Wraps ByteTrack for persistent person tracking.

```python
tracker = Tracker(model_path="yolov8n.pt", max_missing_frames=30)
tracked = tracker.update(frame, timestamp=time.time())  # list[TrackedPerson]
left    = tracker.get_left_persons()                    # list[TrackedPerson]
# TrackedPerson fields: track_id, bbox, frames_missing, first_seen, last_seen, left_area
```

### `behavior_analysis.py` — `BehaviorAnalyzer`

Infers behaviors from detections and tracked persons.

```python
analyzer = BehaviorAnalyzer()
analysis = analyzer.analyze(detections, tracked_persons, left_persons)
# analysis.people_count, .bag_count, .hat_count, .people (list[PersonBehavior]), .left_area
result_dict = analysis.to_dict(timestamp)
```

---

## Hat Detection

Hat/cap/helmet is **not** a standard COCO class, so the default YOLOv8 model cannot detect headwear.

To enable hat detection:

1. Train or download a custom YOLO model that includes a hat class.
2. Pass the model path via `--hat-model`:

```bash
python main.py --rtsp "rtsp://..." --hat-model models/weights/hat_detector.pt
```

Resources for custom hat models:
- [Roboflow Universe — hat detection datasets](https://universe.roboflow.com)
- [Ultralytics custom training guide](https://docs.ultralytics.com/modes/train/)

---

## Performance Notes

| Model | Speed (GPU) | Accuracy | Recommended for |
|---|---|---|---|
| `yolov8n.pt` | Fastest (~60 FPS) | Lower | Real-time on modest GPU |
| `yolov8s.pt` | Fast (~40 FPS) | Good | Balanced performance |
| `yolov8m.pt` | Moderate (~25 FPS) | Better | Higher accuracy needs |
| `yolov8l.pt` | Slow (~15 FPS) | High | Offline / powerful GPU |

**Minimum target:** 10–15 FPS on GPU.

**Tips:**
- Use `yolov8n.pt` or `yolov8s.pt` for real-time streaming.
- Ensure CUDA is properly installed for GPU acceleration.
- Reduce stream resolution at the NVR if FPS drops below target.
- The system uses `CAP_PROP_BUFFERSIZE=1` to minimize latency.

---

## Future Enhancements

- Face recognition and identity matching
- Attendance tracking with entry/exit timestamps
- Suspicious activity detection (fighting, running, loitering)
- Movement heatmaps
- Real-time alerts on phone usage events (email / webhook)
- FastAPI REST endpoint for external integrations
- WebSocket live dashboard for browser-based monitoring
