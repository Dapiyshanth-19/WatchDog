# WatchDog – AI Crowd Surveillance System

Real-time people detection, tracking and crowd-safety analysis for webcams, IP cameras and video files, shown on a live web dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3-000000?logo=flask&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

## Features

| Area | What it does |
|------|--------------|
| **Detection and tracking** | YOLO11 detection with SORT tracking (Kalman filter + Hungarian matching). Modes for people, vehicles or all objects |
| **Behaviour analysis** | Running, loitering and overcrowding alerts |
| **Crowd anomalies** | Stampede, dispersal, convergence, density spikes and flow reversal |
| **Threat detection** | Falls, fire-coloured regions, restricted-zone intrusion and crowd-crush risk |
| **Crowd forecasting** | Short-term trend, risk level and hourly pattern from recorded counts |
| **Face recognition** (optional) | Labels registered people by name |
| **Voice alerts** | Offline narration and alerts with pyttsx3; Tamil needs a Tamil voice installed on the OS |
| **Visual modes** | Thermal, X-ray, neon and heatmap views |
| **Squid Game mode** | Red Light / Green Light game with elimination and a finish line |
| **Multi-camera** | Several feeds at once, through the REST API |

The anomaly, threat and forecasting features use rules and statistics on top of the YOLO detections; they are not separately trained models.

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| Language | Python 3.10+ |
| Computer vision | Ultralytics YOLO11, OpenCV |
| Tracking | SORT, FilterPy (Kalman filter), SciPy (Hungarian algorithm), NumPy |
| Face recognition (optional) | DeepFace (FaceNet) or face_recognition (dlib) |
| Backend | Flask, Flask-CORS, MJPEG streaming |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Voice | pyttsx3 |

## Architecture

```mermaid
flowchart LR
    A[Camera / RTSP / Video] --> B[YOLO11 detection]
    B --> C[SORT tracker]
    C --> D[Behaviour, anomaly and threat analysis]
    C --> E[Crowd forecasting]
    C -.optional.-> F[Face recognition]
    D --> G[(SQLite)]
    D --> H[Flask API + MJPEG]
    E --> H
    F --> H
    H --> I[Web dashboard]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the detailed design.

## Quick Start

```bash
git clone https://github.com/Dapiyshanth-19/WatchDog.git
cd WatchDog
pip install -r requirements.txt    # Windows: you can run setup.bat instead
python app.py
```

Open **http://localhost:5000** and press **Start**. The YOLO weights download on the first run.

**Optional face recognition:** install one backend.

```bash
pip install deepface tf-keras
# or: pip install face-recognition dlib   (needs C++ build tools)
```

**Headless mode** shows an OpenCV window with detection, tracking and behaviour alerts only. Press **Q** to quit.

```bash
python run_headless.py              # default webcam
python run_headless.py sample.mp4   # video file
```

### Video sources

| Source | Value |
|--------|-------|
| Webcam | `0`, `1`, ... |
| Video file | `path/to/video.mp4` |
| Android IP Webcam | `http://192.168.x.x:8080/video` |
| DroidCam (USB) | `http://127.0.0.1:4747/video` |
| RTSP camera | `rtsp://user:pass@192.168.x.x:554/stream1` |

## Configuration

Edit `core/config.py`. The main settings are:

| Setting | Default | Description |
|---------|---------|-------------|
| `CAMERA_SOURCE` | `0` | Default video source |
| `MODEL_NAME` | `yolo11s.pt` | YOLO weights; `yolo11n.pt` is faster on CPU |
| `CONFIDENCE_THRESHOLD` | `0.35` | Minimum detection confidence |
| `CROWD_THRESHOLD` | `8` | People count that triggers a crowd alert |
| `LOITERING_TIME_THRESHOLD` | `15.0` | Seconds stationary before a loitering alert |
| `FACE_SIMILARITY_THRESHOLD` | `0.65` | Minimum score to accept a face match |

## REST API

| Group | Endpoints |
|-------|-----------|
| Pipeline | `POST /start`, `POST /stop`, `GET /status`, `GET /video_feed`, `POST /config`, `POST /model`, `POST /vision` |
| Alerts and counts | `GET /alerts`, `POST /alert`, `GET /counts/history`, `GET /cameras` |
| Analytics | `GET /analytics/crowd`, `/analytics/prediction`, `/analytics/threats`, `/analytics/full` |
| Zones | `GET /zones`, `POST /zones`, `POST /zones/clear` |
| Faces | `POST /face/register`, `GET /face/users`, `POST /face/delete` |
| Game | `POST /game/mode`, `/game/configure`, `/game/start`, `/game/freeze`, `/game/unfreeze`, `/game/reset`, `/game/set_zone`; `GET /game/status`, `/game/config`, `/game/winners` |
| Multi-camera | `POST /multicam/set_model`, `/multicam/add`, `/multicam/start`, `/multicam/stop`, `/multicam/remove`; `GET /multicam/status`, `/multicam/feed/<cam_id>` |

For multi-camera, call `/multicam/set_model` before starting a feed.

## Privacy and Security

- Face recognition is **off unless you install a backend**.
- Registering a face stores the person's **name, photo and face embedding** locally under `data/`. Get their consent first.
- `POST /face/delete` removes the database record, **not the photo file**. Delete that from `data/faces/` yourself.
- Live video frames are not recorded. Alerts and people counts are saved in SQLite.
- The server has **no login** and listens on all network interfaces. Run it only on a trusted network, and do not expose it to the internet.

## Known Limitations

- Fire detection is colour-based, and all thresholds need tuning per camera, so expect false alarms.
- Accuracy has not been benchmarked.

## Team

Built by [Dapiyshanth-19](https://github.com/Dapiyshanth-19), NivethigaS, Thivaharan-25 and pirakee. See all [contributors](https://github.com/Dapiyshanth-19/WatchDog/graphs/contributors).
