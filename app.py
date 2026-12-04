import os
import io
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, ImageSequence
from ultralytics import YOLO


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RailSafe Vision",
    page_icon="🚆",
    layout="wide"
)

st.title("🚆 RailSafe Vision")
st.caption("AI-Powered Railway Obstacle Detection & Track Monitoring")


# ---------------- SIDEBAR ----------------

st.sidebar.header("⚙️ Configuration")

custom_path = st.sidebar.text_input("Custom YOLO Model", "best.pt")
coco_path = st.sidebar.text_input("COCO YOLO Model", "yolo11s.pt")

custom_conf = st.sidebar.slider(
    "Custom Model Confidence", 0.05, 1.0, 0.35
)
coco_conf = st.sidebar.slider(
    "COCO Model Confidence", 0.05, 1.0, 0.35
)

iou_threshold = st.sidebar.slider("NMS IoU Threshold", 0.1, 0.9, 0.45)

imgsz = st.sidebar.selectbox(
    "Inference Size (try 960/1280 for far-away objects)",
    [640, 960, 1280],
    index=0
)

on_track_rule = st.sidebar.radio(
    "What counts as 'on the track'?",
    ["Base point on track (recommended)", "Box overlap with track"],
    help=(
        "Base point: the middle of the object's bottom edge (where it "
        "touches the ground) must be inside the green track zone. "
        "Objects beside the track are ignored completely."
    )
)

overlap_threshold = st.sidebar.slider(
    "Minimum ROI Overlap (used by 'Box overlap' rule)",
    0.0, 1.0, 0.30
)

danger_threshold = st.sidebar.slider(
    "Danger Threshold (Frame Height Fraction)", 0.1, 0.9, 0.65
)

st.sidebar.subheader("Video Speed Settings")

target_frames = st.sidebar.slider(
    "Frames to analyse per video", 10, 200, 40, 5,
    help=(
        "Frames are picked evenly across the whole video, "
        "so a 10 s clip with 40 frames is analysed about every 0.25 s."
    )
)

max_width = st.sidebar.selectbox(
    "Shrink video width to (px)",
    [960, 1280, 1920],
    index=1,
    help=(
        "4K frames are resized before detection. "
        "This is much faster and the model resizes them anyway."
    )
)

st.sidebar.subheader("Track ROI Settings")

top_y = st.sidebar.slider("ROI Top Y", 0.0, 0.8, 0.40)
top_left_x = st.sidebar.slider("ROI Top Left X", 0.0, 0.8, 0.40)
top_right_x = st.sidebar.slider("ROI Top Right X", 0.2, 1.0, 0.60)
bottom_y = st.sidebar.slider("ROI Bottom Y", 0.5, 1.0, 0.95)
bottom_left_x = st.sidebar.slider("ROI Bottom Left X", 0.0, 0.8, 0.15)
bottom_right_x = st.sidebar.slider("ROI Bottom Right X", 0.2, 1.0, 0.85)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_models(custom, coco):
    return YOLO(custom), YOLO(coco)


# ---------------- HELPERS ----------------

def resize_frame(frame, width_limit):
    """Shrink large frames (e.g. 4K) so processing is fast."""
    h, w = frame.shape[:2]
    if w <= width_limit:
        return frame

    scale = width_limit / w
    return cv2.resize(
        frame,
        (width_limit, int(h * scale)),
        interpolation=cv2.INTER_AREA
    )


def pick_frame_indices(total_frames, target):
    """Evenly spaced frame numbers across the whole video."""
    if total_frames <= target:
        return list(range(total_frames))

    return sorted(set(
        np.linspace(0, total_frames - 1, target).astype(int).tolist()
    ))


def make_video_writer(path, fps, size):
    """Try a browser-friendly codec first, then fall back to mp4v."""
    for code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            path,
            cv2.VideoWriter_fourcc(*code),
            fps,
            size
        )
        if writer.isOpened():
            return writer
        writer.release()

    return None


def convert_gif_to_mp4(gif_bytes, output_path):
    """
    Convert every frame of an animated GIF to MP4.
    GIF frame durations are used to approximate the original playback speed.
    """
    gif = Image.open(io.BytesIO(gif_bytes))
    width, height = gif.size

    # Video encoders generally require even frame dimensions.
    width -= width % 2
    height -= height % 2

    if width < 2 or height < 2:
        gif.close()
        raise ValueError("GIF dimensions are too small.")

    default_duration_ms = gif.info.get("duration", 100)
    output_fps = 10.0

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height)
    )

    if not writer.isOpened():
        gif.close()
        raise RuntimeError(
            "Could not create an MP4 file. Check your OpenCV video codec installation."
        )

    frames_written = 0

    try:
        for frame in ImageSequence.Iterator(gif):
            # Convert each GIF frame (including transparency) to RGB.
            rgb_image = frame.convert("RGB")
            rgb_image = rgb_image.resize((width, height), Image.Resampling.LANCZOS)

            rgb = np.asarray(rgb_image)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            duration_ms = frame.info.get("duration", default_duration_ms)
            duration_ms = max(int(duration_ms), 20)

            repeat_count = max(
                1,
                int(round((duration_ms / 1000.0) * output_fps))
            )

            for _ in range(repeat_count):
                writer.write(bgr)
                frames_written += 1

    finally:
        writer.release()
        gif.close()

    if frames_written == 0:
        raise ValueError("The GIF did not contain any readable frames.")


# ---------------- TRACK ROI ----------------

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


# ---------------- IOU CALCULATION ----------------

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


# ---------------- DUAL YOLO DETECTION ----------------

COCO_OBSTACLES = {
    "car", "motorcycle", "bus", "truck",
    "bicycle", "train",
    "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe"
}


def detect_objects(frame, custom_model, coco_model):
    detections = []

    # Model 1: custom model
    result1 = custom_model.predict(
        frame,
        conf=custom_conf,
        iou=iou_threshold,
        imgsz=imgsz,
        verbose=False
    )[0]

    for box in result1.boxes:
        cls = int(box.cls[0])
        detections.append({
            "box": box.xyxy[0].cpu().numpy().astype(int),
            "confidence": float(box.conf[0]),
            "class": str(custom_model.names[cls]),
            "source": "Custom YOLO"
        })

    # Model 2: COCO model
    result2 = coco_model.predict(
        frame,
        conf=coco_conf,
        iou=iou_threshold,
        imgsz=imgsz,
        verbose=False
    )[0]

    for box in result2.boxes:
        name = coco_model.names[int(box.cls[0])]
        if name not in COCO_OBSTACLES:
            continue

        detections.append({
            "box": box.xyxy[0].cpu().numpy().astype(int),
            "confidence": float(box.conf[0]),
            "class": str(name),
            "source": "COCO YOLO"
        })

    return detections


# ---------------- CROSS MODEL NMS ----------------

def merge_detections(detections):
    detections = sorted(
        detections,
        key=lambda x: x["confidence"],
        reverse=True
    )

    final = []

    for detection in detections:
        duplicate = False

        for existing in final:
            if calculate_iou(
                detection["box"], existing["box"]
            ) > iou_threshold:
                duplicate = True
                break

        if not duplicate:
            final.append(detection)

    return final


# ---------------- ROI ANALYSIS ----------------

def analyze_roi(detections, mask, frame):
    h, w = frame.shape[:2]

    output = []
    danger_found = False
    warning_found = False

    roi_rows = np.where(mask.any(axis=1))[0]
    roi_bottom = int(roi_rows.max()) if len(roi_rows) else -1

    for det in detections:
        x1, y1, x2, y2 = det["box"]

        x1 = max(0, min(w, int(x1)))
        x2 = max(0, min(w, int(x2)))
        y1 = max(0, min(h, int(y1)))
        y2 = max(0, min(h, int(y2)))

        if x2 <= x1 or y2 <= y1:
            continue

        box_mask = mask[y1:y2, x1:x2]
        overlap = np.count_nonzero(box_mask) / max(box_mask.size, 1)
        det["roi_overlap"] = overlap

        if on_track_rule.startswith("Base point"):
            # Bottom-centre of the detected object's bounding box.
            foot_x = min(max((x1 + x2) // 2, 0), w - 1)
            foot_y = min(max(y2 - 1, 0), h - 1)

            if roi_bottom >= 0:
                foot_y = min(foot_y, roi_bottom)

            on_track = (
                roi_bottom >= 0 and mask[foot_y, foot_x] > 0
            )
        else:
            on_track = overlap >= overlap_threshold and overlap > 0

        # Ignore objects beside the track.
        if not on_track:
            continue

        center_y = (y1 + y2) / 2

        if center_y >= danger_threshold * h:
            det["status"] = "DANGER"
            danger_found = True
        else:
            det["status"] = "WARNING"
            warning_found = True

        output.append(det)

    if danger_found:
        overall_status = "DANGER"
    elif warning_found:
        overall_status = "WARNING"
    else:
        overall_status = "TRACK CLEAR"

    return output, overall_status


# ---------------- VISUALIZATION ----------------

def draw_results(frame, detections, mask, points, status):
    output = frame.copy()

    overlay = output.copy()
    overlay[mask > 0] = (0, 180, 0)
    output = cv2.addWeighted(output, 0.75, overlay, 0.25, 0)

    cv2.polylines(output, [points], True, (0, 255, 0), 3)

    colors = {
        "DANGER": (0, 0, 255),
        "WARNING": (0, 165, 255),
        "SAFE": (255, 180, 0)
    }

    scale = max(output.shape[1] / 1280, 0.6)
    thick = max(int(2 * scale), 2)

    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        color = colors[det["status"]]

        label = (
            f'{det["class"]} '
            f'{det["confidence"]:.2f} '
            f'{det["status"]}'
        )

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thick)
        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, int(25 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * scale,
            color,
            thick
        )

    status_color = (
        (0, 0, 255) if status == "DANGER"
        else (0, 165, 255) if status == "WARNING"
        else (0, 200, 0)
    )

    box_w, box_h = int(310 * scale), int(45 * scale)
    cv2.rectangle(
        output, (10, 10), (10 + box_w, 10 + box_h),
        status_color, -1
    )
    cv2.putText(
        output,
        status,
        (20, 10 + int(33 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9 * scale,
        (255, 255, 255),
        thick
    )

    return output


# ---------------- PROCESS FRAME ----------------

def process_frame(frame, model1, model2):
    mask, points = create_roi(frame)

    detections = detect_objects(frame, model1, model2)
    detections = merge_detections(detections)
    detections, status = analyze_roi(detections, mask, frame)

    output = draw_results(frame, detections, mask, points, status)
    return output, detections, status


# ---------------- MAIN INTERFACE ----------------

mode = st.radio(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"],
    horizontal=True
)

if not os.path.exists(custom_path):
    st.error(f"Custom model not found: {custom_path}")
    st.info("Place your trained best.pt next to this file.")
    st.stop()

if not os.path.exists(coco_path):
    st.error(f"COCO model not found: {coco_path}")
    st.info("Place yolo11s.pt next to this file or change its path in the sidebar.")
    st.stop()

try:
    with st.spinner("Loading YOLO models..."):
        custom_model, coco_model = load_models(custom_path, coco_path)
    st.success("Both YOLO models loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------- IMAGE DETECTION ----------------

if mode == "Image Detection":
    uploaded_file = st.file_uploader(
        "Upload Railway Image",
        type=["jpg", "jpeg", "png"],
        help="Supported image formats: JPG, JPEG and PNG."
    )

    if uploaded_file:
        try:
            image = ImageOps.exif_transpose(
                Image.open(uploaded_file)
            ).convert("RGB")
        except Exception as e:
            st.error(f"Unable to open image: {e}")
            st.stop()

        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        frame = resize_frame(frame, max_width)

        if st.button("🔍 Detect Obstacles", type="primary"):
            with st.spinner("Analyzing railway image..."):
                result, detections, status = process_frame(
                    frame, custom_model, coco_model
                )

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("Detection Result")
                st.image(
                    cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            st.divider()
            st.subheader("📊 Detection Summary")

            c1, c2, c3 = st.columns(3)
            c1.metric("Obstacles on Track", len(detections))
            c2.metric(
                "Danger Objects",
                sum(d["status"] == "DANGER" for d in detections)
            )
            c3.metric(
                "Warning Objects",
                sum(d["status"] == "WARNING" for d in detections)
            )

            st.subheader("🚦 Track Safety Status")
            st.header(status)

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
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No obstacles on the track.")


# ---------------- VIDEO DETECTION ----------------

else:
    video_extensions = [
        "mp4", "avi", "mov", "mpeg4", "m4v", "mpg", "mpeg", "gif"
    ]

    uploaded_video = st.file_uploader(
        "Upload Railway Video or Animated GIF",
        type=video_extensions,
        help=(
            "Supported formats: MP4, AVI, MOV, MPEG4, M4V, MPG, MPEG and GIF. "
            "Animated GIF files are converted to MP4 before detection."
        )
    )

    if uploaded_video:
        file_size_mb = len(uploaded_video.getvalue()) / (1024 * 1024)

        st.info(
            f"Selected file: **{uploaded_video.name}** "
            f"({file_size_mb:.2f} MB)"
        )

        if uploaded_video.name.lower().endswith(".gif"):
            try:
                preview_gif = Image.open(
                    io.BytesIO(uploaded_video.getvalue())
                )
                st.image(
                    preview_gif,
                    caption="Uploaded animated GIF preview",
                    use_container_width=True
                )
                preview_gif.close()
            except Exception:
                st.warning("GIF preview unavailable; conversion will be attempted during processing.")

        if st.button("▶️ Process Video", type="primary"):
            input_path = None
            output_path = None
            cap = None
            writer = None

            try:
                uploaded_bytes = uploaded_video.getvalue()
                extension = os.path.splitext(
                    uploaded_video.name
                )[1].lower()

                # Convert GIF to MP4; save other video formats with
                # their original extension so OpenCV can inspect them.
                if extension == ".gif":
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".mp4"
                    ) as temp_input:
                        input_path = temp_input.name

                    with st.spinner("Converting animated GIF to MP4..."):
                        convert_gif_to_mp4(
                            uploaded_bytes,
                            input_path
                        )

                    st.success("GIF converted successfully!")
                else:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=extension
                    ) as temp_input:
                        temp_input.write(uploaded_bytes)
                        input_path = temp_input.name

                output_path = tempfile.mktemp(suffix=".mp4")

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error(
                        "Unable to read this video. The file may use an "
                        "unsupported codec. Try converting it to MP4 (H.264)."
                    )
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)
                fps = fps if fps > 0 else 25

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                # Pick evenly spaced frames across the full clip.
                if total_frames > 0:
                    indices = pick_frame_indices(
                        total_frames, target_frames
                    )
                    duration = total_frames / fps
                else:
                    indices = None
                    duration = None
                    step = max(1, int(round(fps / 4)))

                wanted = set(indices) if indices is not None else None
                expected = len(indices) if indices is not None else 0

                # Preserve approximately the original clip duration.
                out_fps = (
                    max(1.0, expected / max(duration, 0.1))
                    if indices is not None else 4.0
                )

                progress = st.progress(0)
                status_text = st.empty()
                video_placeholder = st.empty()

                rows = []
                danger_frames = 0
                warning_frames = 0
                processed = 0
                frame_idx = -1

                while True:
                    if not cap.grab():
                        break

                    frame_idx += 1

                    if wanted is not None:
                        if frame_idx not in wanted:
                            continue
                    elif frame_idx % step != 0:
                        continue

                    ok, frame = cap.retrieve()
                    if not ok:
                        continue

                    frame = resize_frame(frame, max_width)

                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = make_video_writer(
                            output_path, out_fps, (w, h)
                        )

                        if writer is None:
                            st.error("Unable to create the output video.")
                            st.stop()

                    result, detections, status = process_frame(
                        frame, custom_model, coco_model
                    )

                    if status == "DANGER":
                        danger_frames += 1
                    elif status == "WARNING":
                        warning_frames += 1

                    writer.write(result)
                    processed += 1

                    rows.append({
                        "Frame No.": frame_idx,
                        "Time (s)": round(frame_idx / fps, 2),
                        "Status": status,
                        "Obstacles on Track": len(detections),
                        "Danger": sum(
                            d["status"] == "DANGER" for d in detections
                        ),
                        "Warning": sum(
                            d["status"] == "WARNING" for d in detections
                        ),
                    })

                    video_placeholder.image(
                        cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True
                    )

                    progress.progress(
                        min(processed / max(expected, 1), 1.0)
                        if expected else 0.0
                    )

                    status_text.text(
                        f"Analysed {processed}"
                        f"{f'/{expected}' if expected else ''} frames "
                        f"(video frame {frame_idx}) | "
                        f"Current status: {status}"
                    )

                cap.release()
                cap = None

                if writer is not None:
                    writer.release()
                    writer = None

                if processed == 0:
                    st.error("No frames could be read from this video.")
                    st.stop()

                progress.progress(1.0)
                st.success("Video processing completed!")

                st.subheader("📊 Video Analysis")
                log = pd.DataFrame(rows)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "Frames in Video",
                    max(total_frames, frame_idx + 1)
                )
                c2.metric("Frames Analysed", processed)
                c3.metric("Danger Frames", danger_frames)
                c4.metric("Warning Frames", warning_frames)

                danger_rows = log[log["Status"] == "DANGER"]
                if not danger_rows.empty:
                    st.error(
                        f"First DANGER at "
                        f"{danger_rows.iloc[0]['Time (s)']} s "
                        f"of the video."
                    )

                st.subheader("🕒 Frame-by-Frame Status")
                st.dataframe(
                    log,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ Download Status Report (CSV)",
                    data=log.to_csv(index=False).encode("utf-8"),
                    file_name="railsafe_report.csv",
                    mime="text/csv"
                )

                st.subheader("🎬 Processed Video")

                with open(output_path, "rb") as video_file:
                    video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="railsafe_output.mp4",
                    mime="video/mp4"
                )

            except Exception as e:
                st.error(f"Video processing error: {e}")

            finally:
                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                for path in (input_path, output_path):
                    if path and os.path.exists(path):
                        try:
                            os.unlink(path)
                        except OSError:
                            pass


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "RailSafe Vision | YOLOv11 + OpenCV + Streamlit | "
    "Research prototype — not certified for operational railway safety."
)
