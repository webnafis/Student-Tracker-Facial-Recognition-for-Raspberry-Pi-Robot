# 🤖 Student Tracker & Facial Recognition for Raspberry Pi Robot

An intelligent, lightweight computer vision system engineered for mobile robotics platforms (like the Raspberry Pi). This project integrates real-time **human body counting** and **biometric facial recognition** to identify and monitor up to 40+ enrolled students in real-time.

---

## 🌟 Key Features

1. **Full-Body Crowd Counting (YOLOv8 Nano)**:
   - Powered by Ultralytics YOLOv8 Nano (`yolov8n.pt`).
   - Detects full human bodies in frame regardless of orientation (facing away, sitting, or moving).
   - Displays live frame rate (FPS) and dynamic presence count.
2. **Biometric Face Recognition & Identification (InsightFace & ONNX Runtime)**:
   - Uses InsightFace's lightweight `buffalo_s` deep-learning model pack optimized for CPU and edge hardware.
   - Extracts 512-dimensional facial embedding vectors from clear student photos.
   - Matches visible faces in real-time against an enrolled database with customizable verification confidence thresholds.
   - Smooth presence verification window prevents count flickering when individuals briefly turn their heads.
3. **Raspberry Pi Robotics & Edge Ready**:
   - Designed to operate efficiently on CPU execution providers without requiring discrete GPUs.

---

## 📁 Project Structure

```text
student-tracker/
│
├── known_faces/          # Store front-facing reference photos of students here
│   ├── 1001_Rahim.jpg
│   └── 1002_Sonia.jpg
│
├── requirements.txt      # All required Python packages and AI runtimes
├── person_count.py       # Mode 1: Full-body detection & counting using YOLOv8
├── build_database.py     # Setup script: Scans known_faces/ and generates embeddings
├── recognize.py          # Mode 2: Real-time biometric face recognition & tracking
└── .gitignore            # Keeps repository clean by ignoring venv, models, and cache
```
*(Note: Files like `yolov8n.pt` and `face_database.pkl` are automatically generated or downloaded upon your first run and are safely ignored by git).*

---

## 🚀 Setup Instructions (Windows / Raspberry Pi)

### 1. Create and Activate Virtual Environment
Open your terminal inside the project directory and create a fresh isolated environment:
```powershell
# Create virtual environment
python -m venv venv

# Activate environment on Windows (PowerShell)
venv\Scripts\activate

# (On Linux / Raspberry Pi OS):
# source venv/bin/activate
```

### 2. Install Dependencies
Install OpenCV, YOLOv8, InsightFace, and ONNX Runtime directly into your virtual environment:
```powershell
python -m pip install -r requirements.txt
```
*(Tip: On Windows PowerShell, if your venv ever misbehaves, explicitly use `venv\Scripts\python.exe -m pip install -r requirements.txt`).*

---

## 🛠️ How to Use

### Mode 1: Full-Body Human Counting
To launch general crowd tracking and human presence detection:
```powershell
python person_count.py
```
* Press **`q`** in the pop-up video window to terminate the video feed.
* *First Run Note*: YOLOv8 will automatically download the `yolov8n.pt` weight file (~6 MB) on the very first execution.

---

### Mode 2: Enrolling Students & Facial Recognition

#### Step 1: Add Reference Photos
Place **one clear, well-lit, front-facing photograph** per student inside the `known_faces/` folder. Name each image file with the student's unique ID or Name (the filename without the extension becomes their system identifier):
* Example: `known_faces/1001_Rahim.jpg`

#### Step 2: Build the Face Database
Execute the database builder script to extract facial fingerprints:
```powershell
python build_database.py
```
* This scans all images in `known_faces/`, checks for valid face bounding boxes, extracts embeddings, and creates `face_database.pkl`.
* Whenever you add new students to `known_faces/`, simply re-run this command!

#### Step 3: Start Real-Time Face Recognition
Launch the identification feed:
```powershell
python recognize.py
```
* Recognized students will appear with a **Green** bounding box containing their ID and matching confidence score.
* Unrecognized individuals will appear with a **Red** box labeled `"Unknown"`.
* The top-left corner dynamically tracks total enrolled attendance in view (e.g., `Present: 3 / 40`).

---

## ⚙️ Performance Tuning for Raspberry Pi

When deploying this software onto your Raspberry Pi robot, consider these optimizations for high FPS:
1. **Reduce Image Resolution**: In `person_count.py`, add `imgsz=320` when calling the model (e.g., `model(frame, classes=[0], imgsz=320)`). This drastically lowers ARM CPU math overload and doubles FPS.
2. **Export to NCNN / ONNX**: Convert raw PyTorch `.pt` models to ARM-friendly Edge formats using Ultralytics' built-in export command: `model.export(format="ncnn")`.
3. **Adjust Recognition Thresholds**: In `recognize.py`, tuning `THRESHOLD = 0.45` allows you to tighten or relax identification strictness depending on your robot's webcam lighting conditions.

---

## 🔮 Future Roadmap: Server Offloading (Edge-to-Server Architecture)

Depending on hardware power constraints and computational requirements on your Raspberry Pi robot, a powerful future upgrade is transitioning from local onboard inference to an **Edge-to-Server streaming pipeline**:

### 1. Why Offload to a Server?
* **Battery & Thermal Efficiency**: Offloading deep learning matrix computations reduces Raspberry Pi CPU utilization from ~95% down to <10%, significantly extending robotic battery life and avoiding CPU throttling or overheating.
* **High-FPS Processing**: An external laptop, desktop PC, or local AI server running this codebase can analyze live video streams at **30 to 60+ FPS** and easily utilize heavier, higher-precision AI models (`yolov8x.pt` or multi-angle facial verification).

### 2. Implementation Strategies
* **Network Video Stream (RTSP / MJPEG)**:
  The Raspberry Pi acts purely as a wireless IP camera sensor using lightweight tools like `uStreamer`, `mjpeg-streamer`, or a simple OpenCV streaming script. In your server-side tracking scripts (`person_count.py` and `recognize.py`), simply replace the local USB camera index `0` with the network stream URL:
  ```python
  # Instead of local usb camera cap = cv2.VideoCapture(0):
  # Connect OpenCV directly to the Raspberry Pi's wireless video network stream!
  cap = cv2.VideoCapture("http://<RASPBERRY_PI_IP>:8000/stream.mjpg")
  ```
* **Bidirectional Control Loop (ZMQ / UDP / WebSockets)**:
  For real-time responsive robotics, the Pi compresses frames into tiny JPEG buffers over fast network sockets. The processing server decodes the frame, verifies student identities, and immediately transmits lightweight JSON command payloads back to the robot's motor controllers:
  ```json
  { "detected": true, "student_id": "1001_Rahim", "confidence": 0.82, "command": "track_target" }
  ```

