# 🔐 Dual Camera Security Monitor

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PyQt5 Main Window                        │
│  ┌──────────────────────┐  ┌──────────────────────────────┐ │
│  │  Camera 1 Feed       │  │  Camera 2 Feed               │ │
│  │  [ROI Polygon]       │  │  [Face BBoxes + Names]       │ │
│  └──────────────────────┘  └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
        │                              │
        ▼                              ▼
┌──────────────────┐         ┌──────────────────────┐
│ FrameGrabberThread│         │ FrameGrabberThread   │
│ (RTSP + Queue)   │         │ (RTSP + Queue)       │
└────────┬─────────┘         └──────────┬───────────┘
         │                              │
         ▼                              ▼
┌──────────────────┐         ┌──────────────────────┐
│IntrusionDetection│         │FaceRecognitionThread  │
│  YOLOv8 (CUDA)  │         │InsightFace (CUDA)     │
│  ROI Polygon    │         │MongoDB Cosine Match   │
└─────────────────┘         └──────────────────────┘
```

---

## Setup (Ubuntu + Conda + RTX 3060)

### Step 1 — Create conda environment

```bash
conda env create -f environment.yml
conda activate security_cam
```

### Step 2 — Install GPU ONNX Runtime for InsightFace

```bash
# Uninstall CPU version first
pip uninstall onnxruntime -y

# Install GPU version
pip install onnxruntime-gpu
```

### Step 3 — Verify CUDA

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True  NVIDIA GeForce RTX 3060
```

### Step 4 — Start MongoDB

```bash
# Install if needed:
# sudo apt install mongodb
# Or use Docker:
docker run -d -p 27017:27017 --name mongo mongo:7

# Verify:
mongosh --eval "db.runCommand({ connectionStatus: 1 })"
```

### Step 5 — Initialize database

```bash
python db_manager.py setup
```

---

## Enrolling Faces

### From image file(s)

```bash
# Single image
python db_manager.py enroll-image --name "Nguyen Van A" --images /path/to/photo.jpg

# Multiple images (averages embeddings for better accuracy)
python db_manager.py enroll-image --name "Tran Thi B" --images img1.jpg img2.jpg img3.jpg
```

### From webcam (interactive)

```bash
python db_manager.py enroll-webcam --name "Le Van C" --cam 0
# Press SPACE to capture 5 samples, Q to quit
```

### List enrolled users

```bash
python db_manager.py list
```

### Delete a user

```bash
python db_manager.py delete --id <user_id>
```

---

## Running the Application

```bash
conda activate security_cam
python main_app.py
```

### UI Guide

| Element | Description |
|---------|-------------|
| **Camera URL fields** | Enter RTSP or HTTP stream URLs |
| **YOLO Confidence slider** | Adjust person detection sensitivity |
| **Edit Detection Zone** | Define ROI polygon via text input (normalized 0-1 coords) |
| **Similarity Threshold** | Cosine similarity cutoff (default 0.5) |
| **Refresh Face DB** | Reload embeddings from MongoDB without restarting |
| **CONNECT ALL** | Start both camera streams |
| **STOP ALL** | Gracefully shut down all threads |
| **Event Log** | Real-time intrusion alerts + recognition events |

---

## Camera URL Examples

```
# RTSP (Hikvision / Dahua)
rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101

# RTSP (generic)
rtsp://192.168.1.100:554/stream1

# HTTP MJPEG
http://192.168.1.100:8080/video

# Local webcam (for testing)
0       ← just enter the number 0, 1, 2...
```

---

## Performance Notes (RTX 3060)

| Component | Expected FPS |
|-----------|-------------|
| YOLOv8n (nano) | ~60 FPS |
| YOLOv8m (medium) | ~30 FPS |
| InsightFace buffalo_l | ~25-40 FPS |

For higher FPS on InsightFace, use `buffalo_s` (lighter model):
Change `name="buffalo_l"` → `name="buffalo_s"` in `main_app.py` and `db_manager.py`

---

## MongoDB Document Schema

```json
{
  "user_id": "uuid-string",
  "name": "Nguyen Van A",
  "embedding": [0.123, -0.456, ...],   // 512 floats (ArcFace)
  "created_at": "2024-01-01T00:00:00Z",
  "updated_at": "2024-01-01T00:00:00Z",
  "metadata": {}                        // optional
}
```

---

## Troubleshooting

**InsightFace using CPU instead of GPU:**
```bash
pip install onnxruntime-gpu --force-reinstall
# Verify:
python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
# Should include: CUDAExecutionProvider
```

**RTSP stream laggy:**
- Reduce `frame_queue_size` to 1 in CONFIG
- Use `rtsp_transport` flag: `cv2.CAP_PROP_FOURCC` adjustments
- Test stream first with: `ffplay rtsp://...`

**MongoDB connection refused:**
```bash
sudo systemctl start mongod
# or
sudo service mongodb start
```