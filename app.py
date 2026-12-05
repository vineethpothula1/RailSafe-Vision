
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import time
from ultralytics import YOLO

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RailSafe Vision",
    page_icon="🚆",
    layout="wide"
)

st.title("🚆 RailSafe Vision")
st.caption("AI-Powered Railway Obstacle Detection & Active Track ROI Segmentation")

# =====================================================
# SIDEBAR CONFIGURATION
# =====================================================

st.sidebar.header("⚙️ Configuration")

custom_path = st.sidebar.text_input(
    "Custom YOLO Model",
    "best.pt"
)

coco_path = st.sidebar.text_input(
    "COCO YOLO Model",
    "yolo11s.pt"
)

st.sidebar.subheader("Model Confidence")

custom_conf = st.sidebar.slider(
    "Custom Model Confidence",
    0.05, 1.0, 0.35, 0.01
)

coco_conf = st.sidebar.slider(
    "COCO Model Confidence",
    0.05, 1.0, 0.35, 0.01
)

iou_threshold = st.sidebar.slider(
    "NMS IoU Threshold",
    0.10, 0.90, 0.45, 0.05
)

st.sidebar.subheader("Inference Settings")

inference_size = st.sidebar.selectbox(
    "Inference Size",
    [320, 480, 640, 960, 1280],
    index=2
)

processing_width = st.sidebar.selectbox(
    "Video Processing Width",
    [640, 960, 1280, 1920],
    index=1
)

st.sidebar.subheader("Video Frame Settings")

frame_option = st.sidebar.selectbox(
    "Number of Frames to Analyse",
    ["40", "100", "200", "400", "800", "All Frames"],
    index=2
)

st.sidebar.subheader("Track ROI Settings")

top_y = st.sidebar.slider(
    "ROI Top Y",
    0.1, 0.8, 0.40
)

top_left_x = st.sidebar.slider(
    "ROI Top Left X",
    0.0, 0.8, 0.40
)

top_right_x = st.sidebar.slider(
    "ROI Top Right X",
    0.2, 1.0, 0.60
)

bottom_y = st.sidebar.slider(
    "ROI Bottom Y",
    0.5, 1.0, 0.95
)

bottom_left_x = st.sidebar.slider(
    "ROI Bottom Left X",
    0.0, 0.8, 0.15
)

bottom_right_x = st.sidebar.slider(
    "ROI Bottom Right X",
    0.2, 1.0, 0.85
)

minimum_overlap = st.sidebar.slider(
    "Minimum ROI Overlap",
    0.0, 1.0, 0.05
)

danger_threshold = st.sidebar.slider(
    "Danger Threshold (Frame Height Fraction)",
    0.1, 0.95, 0.65
)

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
def load_models(custom_model_path, coco_model_path):

    custom_model = YOLO(custom_model_path)
    coco_model = YOLO(coco_model_path)

    return custom_model, coco_model


# =====================================================
# MODEL VALIDATION
# =====================================================

if not os.path.exists(custom_path):
    st.error(f"Custom model not found: {custom_path}")
    st.stop()

try:
    with st.spinner("Loading YOLO models..."):

        custom_model, coco_model = load_models(
            custom_path,
            coco_path
        )

    st.success("Both YOLO models loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# CREATE RAILWAY ROI
# =====================================================

def create_roi(frame):

    h, w = frame.shape[:2]

    points = np.array([
        [int(top_left_x * w), int(top_y * h)],
        [int(top_right_x * w), int(top_y * h)],
        [int(bottom_right_x * w), int(bottom_y * h)],
        [int(bottom_left_x * w), int(bottom_y * h)]
    ], dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)

    cv2.fillPoly(mask, [points], 255)

    return mask, points


# =====================================================
# CALCULATE IOU
# =====================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union


# =====================================================
# DUAL YOLO DETECTION
# =====================================================

COCO_OBSTACLES = {
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "train",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe"
}


def detect_objects(frame):

    detections = []

    # CUSTOM YOLO MODEL
    result1 = custom_model.predict(
        frame,
        conf=custom_conf,
        imgsz=inference_size,
        verbose=False
    )[0]

    for box in result1.boxes:

        cls = int(box.cls[0])

        detections.append({
            "box": box.xyxy[0].cpu().numpy(),
            "confidence": float(box.conf[0]),
            "class": str(custom_model.names[cls]),
            "source": "Custom YOLO"
        })

    # COCO YOLO MODEL
    result2 = coco_model.predict(
        frame,
        conf=coco_conf,
        imgsz=inference_size,
        verbose=False
    )[0]

    for box in result2.boxes:

        cls = int(box.cls[0])

        name = coco_model.names[cls]

        if name not in COCO_OBSTACLES:
            continue

        detections.append({
            "box": box.xyxy[0].cpu().numpy(),
            "confidence": float(box.conf[0]),
            "class": str(name),
            "source": "COCO YOLO"
        })

    return detections


# =====================================================
# CROSS MODEL NMS
# =====================================================

def merge_detections(detections):

    detections.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    final_detections = []

    for detection in detections:

        duplicate = False

        for existing in final_detections:

            if calculate_iou(
                detection["box"],
                existing["box"]
            ) > iou_threshold:

                duplicate = True
                break

        if not duplicate:
            final_detections.append(detection)

    return final_detections


# =====================================================
# ROI ANALYSIS
# =====================================================

def analyze_roi(detections, mask, frame):

    h, w = frame.shape[:2]

    final_results = []

    danger_found = False
    warning_found = False

    for detection in detections:

        x1, y1, x2, y2 = map(
            int, detection["box"]
        )

        x1 = max(0, min(w, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h, y1))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        box_mask = mask[y1:y2, x1:x2]

        overlap = (
            np.count_nonzero(box_mask) /
            max(box_mask.size, 1)
        )

        detection["roi_overlap"] = overlap

        if overlap >= minimum_overlap and overlap > 0:

            center_y = (y1 + y2) / 2

            if center_y >= danger_threshold * h:

                detection["status"] = "DANGER"
                danger_found = True

            else:

                detection["status"] = "WARNING"
                warning_found = True

        else:

            detection["status"] = "SAFE"

        final_results.append(detection)

    if danger_found:
        status = "DANGER"

    elif warning_found:
        status = "WARNING"

    else:
        status = "TRACK CLEAR"

    return final_results, status


# =====================================================
# DRAW DETECTIONS
# =====================================================

def draw_results(frame, detections, mask, points, status):

    output = frame.copy()

    overlay = output.copy()

    overlay[mask > 0] = (0, 180, 0)

    output = cv2.addWeighted(
        output,
        0.75,
        overlay,
        0.25,
        0
    )

    cv2.polylines(
        output,
        [points],
        True,
        (0, 255, 0),
        3
    )

    colors = {
        "DANGER": (0, 0, 255),
        "WARNING": (0, 165, 255),
        "SAFE": (255, 180, 0)
    }

    for detection in detections:

        x1, y1, x2, y2 = map(
            int, detection["box"]
        )

        color = colors[detection["status"]]

        label = (
            f'{detection["class"]} '
            f'{detection["confidence"]:.2f} '
            f'{detection["status"]}'
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    status_colors = {
        "DANGER": (0, 0, 255),
        "WARNING": (0, 165, 255),
        "TRACK CLEAR": (0, 200, 0)
    }

    color = status_colors[status]

    cv2.rectangle(
        output,
        (10, 10),
        (330, 60),
        color,
        -1
    )

    cv2.putText(
        output,
        status,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    return output


# =====================================================
# PROCESS ONE FRAME
# =====================================================

def process_frame(frame):

    mask, points = create_roi(frame)

    detections = detect_objects(frame)

    detections = merge_detections(detections)

    detections, status = analyze_roi(
        detections,
        mask,
        frame
    )

    output = draw_results(
        frame,
        detections,
        mask,
        points,
        status
    )

    return output, detections, status


# =====================================================
# MAIN INTERFACE
# =====================================================

mode = st.radio(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"],
    horizontal=True
)


# =====================================================
# IMAGE DETECTION
# =====================================================

if mode == "Image Detection":

    uploaded_image = st.file_uploader(
        "Upload Railway Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image:

        image_bytes = np.frombuffer(
            uploaded_image.read(),
            np.uint8
        )

        frame = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            st.error("Unable to read image.")
            st.stop()

        if st.button("🔍 Detect Obstacles"):

            with st.spinner("Detecting obstacles..."):

                scale = min(
                    1.0,
                    processing_width / frame.shape[1]
                )

                if scale < 1:
                    frame = cv2.resize(
                        frame,
                        None,
                        fx=scale,
                        fy=scale
                    )

                result, detections, status = process_frame(
                    frame
                )

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            with col2:
                st.subheader("Detection Result")
                st.image(
                    cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            st.subheader("🚦 Track Safety Status")
            st.header(status)

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Objects", len(detections))

            c2.metric(
                "Danger Objects",
                sum(d["status"] == "DANGER" for d in detections)
            )

            c3.metric(
                "Warning Objects",
                sum(d["status"] == "WARNING" for d in detections)
            )

            if detections:

                df = pd.DataFrame([
                    {
                        "Object": d["class"],
                        "Confidence": round(d["confidence"], 3),
                        "Model": d["source"],
                        "ROI Overlap": round(d["roi_overlap"], 3),
                        "Status": d["status"]
                    }
                    for d in detections
                ])

                st.dataframe(
                    df,
                    use_container_width=True
                )

            else:
                st.info("No obstacles detected.")


# =====================================================
# VIDEO DETECTION
# =====================================================

else:

    uploaded_video = st.file_uploader(
        "Upload Railway Video",
        type=["mp4", "avi", "mov", "mpeg"]
    )

    if uploaded_video:

        st.info(
            f"Uploaded video: {uploaded_video.name} | "
            f"{uploaded_video.size / (1024 * 1024):.2f} MB"
        )

        if st.button("▶️ Process Video", type="primary"):

            input_path = None
            output_path = None
            cap = None
            writer = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(uploaded_video.getbuffer())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error("Unable to open uploaded video.")
                    st.stop()

                original_fps = cap.get(cv2.CAP_PROP_FPS)

                if not np.isfinite(original_fps) or original_fps <= 0:
                    original_fps = 25.0

                original_width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                original_height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if total_frames <= 0:
                    st.error("Unable to determine video frame count.")
                    st.stop()

                duration = total_frames / original_fps

                # Resize video while preserving aspect ratio
                scale = min(
                    1.0,
                    processing_width / original_width
                )

                output_width = max(
                    2,
                    int(original_width * scale) // 2 * 2
                )

                output_height = max(
                    2,
                    int(original_height * scale) // 2 * 2
                )

                # Determine number of frames
                if frame_option == "All Frames":
                    max_frames = total_frames
                else:
                    max_frames = min(
                        total_frames,
                        int(frame_option)
                    )

                # Select frames evenly across entire video
                frame_indices = np.linspace(
                    0,
                    total_frames - 1,
                    max_frames,
                    dtype=int
                )

                selected_indices = set(
                    frame_indices.tolist()
                )

                # Output FPS preserves approximately original duration
                output_fps = max(
                    1.0,
                    len(selected_indices) / duration
                )

                output_path = tempfile.mktemp(
                    suffix=".mp4"
                )

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (output_width, output_height)
                )

                if not writer.isOpened():
                    st.error("Unable to create output video.")
                    st.stop()

                st.subheader("📹 Video Processing")

                progress = st.progress(0)

                status_text = st.empty()

                video_placeholder = st.empty()

                metric1, metric2, metric3 = st.columns(3)

                processed_frames = 0
                total_objects = 0
                danger_frames = 0
                warning_frames = 0
                clear_frames = 0

                detection_records = []

                start_time = time.time()

                frame_number = 0

                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    if frame_number in selected_indices:

                        # Resize frame
                        frame = cv2.resize(
                            frame,
                            (output_width, output_height)
                        )

                        result, detections, status = process_frame(
                            frame
                        )

                        writer.write(result)

                        processed_frames += 1

                        total_objects += len(detections)

                        if status == "DANGER":
                            danger_frames += 1

                        elif status == "WARNING":
                            warning_frames += 1

                        else:
                            clear_frames += 1

                        for d in detections:

                            detection_records.append({
                                "Video Frame": frame_number,
                                "Object": d["class"],
                                "Confidence": round(d["confidence"], 3),
                                "Model": d["source"],
                                "ROI Overlap": round(d["roi_overlap"], 3),
                                "Status": d["status"]
                            })

                        # Display latest processed frame
                        video_placeholder.image(
                            cv2.cvtColor(
                                result,
                                cv2.COLOR_BGR2RGB
                            ),
                            channels="RGB",
                            use_container_width=True
                        )

                        elapsed = time.time() - start_time

                        processing_fps = (
                            processed_frames / elapsed
                            if elapsed > 0 else 0
                        )

                        progress.progress(
                            processed_frames / max_frames
                        )

                        status_text.markdown(
                            f"**Analysed {processed_frames}/{max_frames} "
                            f"frames** | Video frame {frame_number + 1}/"
                            f"{total_frames} | Status: **{status}** | "
                            f"Processing speed: {processing_fps:.2f} FPS"
                        )

                        metric1.metric(
                            "Frames Analysed",
                            f"{processed_frames}/{max_frames}"
                        )

                        metric2.metric(
                            "Detected Objects",
                            total_objects
                        )

                        metric3.metric(
                            "Processing FPS",
                            f"{processing_fps:.2f}"
                        )

                    frame_number += 1

                cap.release()
                cap = None

                writer.release()
                writer = None

                progress.progress(1.0)

                elapsed = time.time() - start_time

                st.success("Video processing completed!")

                st.subheader("📊 Final Video Analysis")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Frames Analysed",
                    processed_frames
                )

                col2.metric(
                    "Danger Frames",
                    danger_frames
                )

                col3.metric(
                    "Warning Frames",
                    warning_frames
                )

                col4.metric(
                    "Clear Frames",
                    clear_frames
                )

                st.write(
                    f"**Total processing time:** {elapsed:.2f} seconds"
                )

                st.write(
                    f"**Average processing FPS:** "
                    f"{processed_frames / elapsed:.2f}"
                    if elapsed > 0 else "FPS unavailable"
                )

                st.subheader("🎬 Processed Video")

                with open(output_path, "rb") as video_file:
                    video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    label="⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="railsafe_output.mp4",
                    mime="video/mp4"
                )

                # Download detection report
                if detection_records:

                    report = pd.DataFrame(
                        detection_records
                    )

                    st.subheader("📋 Detection Report")

                    st.dataframe(
                        report,
                        use_container_width=True
                    )

                    csv_data = report.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Detection Report",
                        data=csv_data,
                        file_name="railsafe_detection_report.csv",
                        mime="text/csv"
                    )

                else:
                    st.info(
                        "No objects detected in the analysed frames."
                    )

            except Exception as e:

                st.error(f"Video processing error: {e}")

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                for path in [input_path, output_path]:

                    if path and os.path.exists(path):
                        os.remove(path)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "RailSafe Vision | YOLOv11 + OpenCV + Streamlit | "
    "Research Prototype – Not certified for operational railway safety."
)
