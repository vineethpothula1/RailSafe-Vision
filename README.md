<<<<<<< HEAD
# 🚆 RailSafe Vision
### AI-Powered Railway Obstacle Detection & Track Monitoring

RailSafe Vision is a computer vision-based railway safety monitoring application that uses YOLOv11, OpenCV, and Streamlit to identify potential obstacles on railway tracks.

The application analyzes uploaded railway images and videos, detects objects using two YOLO models, and applies a configurable Region of Interest (ROI) to identify objects that may be present on the track.

## 🚀 Features

- **Dual YOLO Detection:** Combines a custom-trained YOLO model with a COCO-pretrained YOLO model.
- **Image Detection:** Upload railway images and detect potential obstacles.
- **Video Detection:** Analyze uploaded railway videos frame by frame.
- **GIF Support:** Convert animated GIF files into MP4 for analysis.
- **Track ROI Filtering:** Define a polygon-shaped railway track region to filter out objects outside the selected area.
- **Danger & Warning Alerts:** Classify detected objects based on their position in the frame.
- **Object Detection Visualization:** Display bounding boxes, object labels, confidence scores, and safety status.
- **Video Analysis Report:** Generate frame-by-frame detection summaries.
- **CSV Export:** Download detection reports.
- **Processed Video Download:** Save and download the analyzed video.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| YOLOv11 | Object detection |
| Ultralytics | YOLO model implementation |
| OpenCV | Image and video processing |
| Streamlit | Interactive web application |
| NumPy | Image arrays and ROI calculations |
| Pandas | Detection reports and CSV generation |
| Pillow | Image processing and GIF conversion |

## 🧠 System Architecture

The application follows this workflow:

1. Upload a railway image or video.
2. Load the custom YOLO model and COCO YOLO model.
3. Perform object detection using both models.
4. Merge duplicate detections using IoU-based filtering.
5. Create a configurable railway track Region of Interest.
6. Filter detections based on their position inside the ROI.
7. Classify detected objects as DANGER or WARNING.
8. Display annotated images or processed video.
9. Generate a detection summary and downloadable CSV report.

## 📂 Project Structure

```text
RailSafe-Vision/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── best.pt
└── yolo11s.pt
```

**Model files:**

- `best.pt` – Custom-trained YOLO model.
- `yolo11s.pt` – COCO-pretrained YOLO model.

Both model files must be accessible to the application.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RailSafe-Vision.git
```

### 2. Navigate to the project directory

```bash
cd RailSafe-Vision
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

The following packages are used:

```text
streamlit
ultralytics
opencv-python
numpy
pandas
Pillow
```

## 🎯 Detection Configuration

The application provides configurable settings through the Streamlit sidebar.

- Custom model confidence threshold
- COCO model confidence threshold
- NMS IoU threshold
- YOLO inference image size
- Track ROI polygon coordinates
- Minimum ROI overlap threshold
- Danger threshold
- Number of video frames to analyze
- Maximum video processing width

### Track ROI Filtering

A polygon-shaped Region of Interest identifies the selected railway track area.

Two filtering methods are available:

1. **Base Point on Track:** Checks whether the bottom-centre point of an object's bounding box falls inside the ROI.
2. **Box Overlap with Track:** Checks whether the object's bounding box overlaps the ROI by the configured minimum percentage.

Objects outside the selected ROI are ignored.

## 📊 Detection Status

| Status | Meaning |
|---|---|
| 🟢 TRACK CLEAR | No qualifying obstacle detected inside the selected ROI |
| 🟠 WARNING | An object is detected inside the ROI, outside the configured danger zone |
| 🔴 DANGER | An object is detected inside the ROI and within the configured danger zone |

The danger classification is based on the detected object's bounding-box position relative to the frame height.

## 🎬 Supported File Formats

**Images**
- JPG
- JPEG
- PNG

**Videos**
- MP4
- AVI
- MOV
- MPEG4
- M4V
- MPG
- MPEG

**Animated images**
- GIF (converted to MP4 before processing)

Video codec compatibility depends on the installed OpenCV environment.

## 📈 Project Applications

- Railway track obstacle monitoring research
- Computer vision-based railway safety systems
- Vehicle and object detection on railway tracks
- Image and video-based safety analysis
- AI-powered railway monitoring prototypes

## 🔮 Future Improvements

- Real-time camera and CCTV stream integration
- Object tracking across consecutive video frames
- Railway-specific obstacle classification
- Improved distance estimation and collision-risk assessment
- Audio and visual alert notifications
- Edge-device deployment for railway monitoring

## ⚠️ Disclaimer

RailSafe Vision is an experimental research prototype developed for educational and computer vision applications.

Its detection results depend on model accuracy, video quality, ROI configuration, and environmental conditions.

**This application is not certified for operational railway safety and should not replace approved railway signalling, monitoring, or safety systems.**

## 👨‍💻 Author

Developed as an AI and Computer Vision project using Python, YOLOv11, OpenCV, and Streamlit.

---

⭐ If you find this project interesting, consider starring the repository!
=======
# RailSafe-Vision
AI-powered railway track obstacle detection using YOLOv11, OpenCV, and Streamlit. Supports image and video analysis, track ROI filtering, danger alerts, and downloadable detection reports.
>>>>>>> a5c010a5122fde402dd89eff84760fac93fda0c5
