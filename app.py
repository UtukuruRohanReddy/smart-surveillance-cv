"""Streamlit dashboard for the modular smart-surveillance CV pipeline."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import tempfile
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from modules import (
    FaceDetector,
    FrameProcessor,
    HOGFeatureExtractor,
    ImageSegmenter,
    MotionDetector,
    ObjectDetector,
    ObjectTracker,
    OCRReader,
    ShapeClassifier,
)


ROOT = Path(__file__).resolve().parent
SCREENSHOTS = ROOT / "outputs" / "screenshots"
VIDEOS = ROOT / "outputs" / "videos"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)
VIDEOS.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Smart Surveillance CV", page_icon=":camera:", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #0b1220 0%, #111c2c 60%, #10242b 100%); }
    [data-testid="stSidebar"] { background-color: #101927; }
    h1, h2, h3 { letter-spacing: -0.03em; }
    </style>
    """,
    unsafe_allow_html=True,
)


def synthetic_frame(index, width=960, height=540):
    """Make a reproducible moving-shape scene for testing without a camera."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (28, 35, 44)
    cv2.rectangle(frame, (45, 70), (width - 45, height - 45), (45, 55, 66), 2)
    x = 120 + (index * 13) % (width - 240)
    cv2.circle(frame, (x, height // 2), 42, (0, 180, 255), -1)
    cv2.rectangle(frame, (width - 210, 145), (width - 125, 230), (30, 210, 100), -1)
    cv2.putText(frame, "SYNTHETIC SCENE  |  frame {}".format(index), (65, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 230, 235), 2, cv2.LINE_AA)
    cv2.putText(frame, "No camera or model required for classical CV demos",
                (65, height - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (175, 190, 200), 1, cv2.LINE_AA)
    return frame


def get_state(key, factory):
    if key not in st.session_state:
        st.session_state[key] = factory()
    return st.session_state[key]


def run_pipeline(frame, mode, settings):
    """Dispatch one frame through exactly one selected analysis pipeline."""
    output = FrameProcessor.resize(frame, max_size=640)
    counts = {}
    metadata = {}
    if mode == "Image Enhancement":
        processor = FrameProcessor()
        output = processor.enhance_low_light(
            output, brightness=settings["brightness"], contrast=settings["contrast"]
        )
        output = processor.denoise(output, method=settings["denoise"])
    elif mode == "Canny / Otsu Segmentation":
        segmenter = get_state("segmenter", ImageSegmenter)
        if settings["segmentation"] == "Canny":
            mask = segmenter.canny(output, settings["canny_low"], settings["canny_high"])
        elif settings["segmentation"] == "Adaptive Threshold":
            mask = segmenter.threshold(output, mode="adaptive")
        else:
            mask = segmenter.threshold(output, mode="otsu")
        output = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        metadata["mask_pixels"] = int(cv2.countNonZero(mask))
    elif mode == "HOG View":
        descriptor, visualization = get_state(
            "hog_extractor", HOGFeatureExtractor
        ).extract(output, visualize=True)
        output = cv2.cvtColor(visualization, cv2.COLOR_GRAY2BGR)
        metadata["descriptor_length"] = len(descriptor)
        if settings["shape_demo"]:
            label = get_state("shape_classifier", ShapeClassifier).predict(frame)
            cv2.putText(output, "Synthetic-shape classifier: {}".format(label),
                        (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 255, 2, cv2.LINE_AA)
    elif mode == "Haar Face Detection":
        output, faces = get_state("face_detector", FaceDetector).detect(output)
        metadata["faces"] = len(faces)
    elif mode == "YOLO Object Detection":
        output, detections, counts = get_state("object_detector", ObjectDetector).detect(output)
        metadata["detections"] = len(detections)
    elif mode == "Background Subtraction":
        output, mask, motion = get_state("motion_detector", MotionDetector).background_subtraction(output)
        metadata.update(motion)
        metadata["motion_mask"] = mask
    elif mode == "Optical Flow":
        output, tracks = get_state("motion_detector", MotionDetector).optical_flow(output)
        metadata["flow_tracks"] = tracks
    elif mode == "Integrated Smart Surveillance":
        output, detections, counts = get_state("object_tracker", ObjectTracker).track(output)
        output, faces = get_state("face_detector", FaceDetector).detect(output)
        motion_output, mask, motion = get_state(
            "integrated_motion_detector", MotionDetector
        ).background_subtraction(output)
        output = motion_output
        metadata.update(motion)
        metadata["faces"] = len(faces)
        metadata["detections"] = len(detections)
        metadata["motion_mask"] = mask
    return output, counts, metadata


def write_video(frames, filename, fps):
    """Write BGR frames to an MP4 file and report encoder failures."""
    if not frames:
        raise ValueError("There are no processed frames to save")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(filename), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(1.0, float(fps)), (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open an MP4 video encoder")
    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()


def read_uploaded_image(upload):
    encoded = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The uploaded image could not be decoded")
    return frame


def process_video_upload(upload, mode, settings, progress, frame_stride=3):
    """Sample a bounded upload, process selected frames, and report analysis counts."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    suffix = Path(upload.name).suffix or ".mp4"
    outputs = []
    counts = Counter()
    metadata = {}
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temp_path = Path(temporary.name)
        temporary.write(upload.getvalue())
    capture = cv2.VideoCapture(str(temp_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("OpenCV could not open the uploaded video")
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = min(frame_count if frame_count > 0 else 300, 300)
        source_frames = 0
        analyzed_frames = 0
        while source_frames < limit:
            should_analyze = source_frames % frame_stride == 0
            if should_analyze:
                ok, frame = capture.read()
            else:
                ok = capture.grab()
                frame = None
            if not ok:
                break
            source_frames += 1
            if not should_analyze:
                continue
            rendered, frame_counts, metadata = run_pipeline(frame, mode, settings)
            outputs.append(rendered)
            counts.update(frame_counts)
            analyzed_frames += 1
            progress.progress(
                min(source_frames / max(limit, 1), 1.0),
                text="Analyzed {} frame(s); reading source frame {} of {}".format(
                    analyzed_frames, source_frames, limit
                ),
            )
        if not outputs:
            raise RuntimeError("No readable frames were found in the uploaded video")
        summary = {
            "source_frames_read": source_frames,
            "source_frames_available": frame_count,
            "frames_analyzed": analyzed_frames,
            "frame_stride": frame_stride,
            "truncated": frame_count > limit,
        }
        return outputs, dict(counts), metadata, source_fps / frame_stride, summary
    finally:
        capture.release()
        temp_path.unlink(missing_ok=True)


if "frame_index" not in st.session_state:
    st.session_state.frame_index = 0
if "rendered_frames" not in st.session_state:
    st.session_state.rendered_frames = []
if "object_counts" not in st.session_state:
    st.session_state.object_counts = {}
if "ocr_log" not in st.session_state:
    st.session_state.ocr_log = []
if "fps_samples" not in st.session_state:
    st.session_state.fps_samples = []
if "latest_metadata" not in st.session_state:
    st.session_state.latest_metadata = {}

st.title("Smart Surveillance & Object Detection")
st.caption("Real-time CV building blocks with a synthetic source for dependable demos.")

with st.sidebar:
    st.header("Input & pipeline")
    source = st.selectbox("Input source", ["Synthetic Test Video", "Browser Webcam",
                                           "Upload Video", "Upload Image"])
    mode = st.selectbox(
        "Pipeline mode",
        ["Integrated Smart Surveillance", "Image Enhancement",
         "Canny / Otsu Segmentation", "HOG View", "Haar Face Detection",
         "YOLO Object Detection", "Background Subtraction", "Optical Flow"],
        index=5,
    )
    settings = {
        "brightness": st.slider("Brightness", -80, 80, 15),
        "contrast": st.slider("Contrast", 0.5, 2.5, 1.2, 0.1),
        "denoise": st.selectbox("Noise filter", ["gaussian", "bilateral"]),
        "segmentation": st.selectbox("Segmentation algorithm",
                                     ["Canny", "Otsu Threshold", "Adaptive Threshold"]),
        "canny_low": st.slider("Canny low threshold", 0, 255, 60),
        "canny_high": st.slider("Canny high threshold", 1, 255, 160),
        "shape_demo": st.checkbox("Run synthetic HOG shape classifier", value=False),
    }
    do_ocr = st.button("Run OCR on current frame", width="stretch")
    st.divider()
    fps_metric = st.empty()
    object_metric = st.empty()
    motion_metric = st.empty()
    object_summary = st.empty()
    ocr_summary = st.empty()

upload = None
camera_capture = None
if source == "Browser Webcam":
    st.info(
        "Camera access is requested by your browser when you click **Take photo**. "
        "The captured frame is sent to this server for analysis. This captures "
        "one frame; continuous webcam streaming is not enabled."
    )
    camera_capture = st.camera_input("Take a webcam photo")
if source in ("Upload Video", "Upload Image"):
    accepted = ["mp4", "avi", "mov"] if source == "Upload Video" else ["jpg", "jpeg", "png"]
    upload = st.file_uploader("Choose media", type=accepted)
    st.caption("Your browser opens a file picker when you choose media; no files are accessed without your selection.")
    if source == "Upload Video":
        st.caption("Select **Video analysis sampling** below to trade detail for speed. Up to 300 source frames are scanned per run.")

video_frame_stride = 1
if source == "Upload Video":
    sampling_label = st.selectbox(
        "Video analysis sampling",
        ["Every frame (slowest)", "Every 2nd frame", "Every 3rd frame", "Every 5th frame (recommended)"],
        index=3,
        help="Object detection and tracking run on sampled frames. Skipped frames are still read for video order but not sent through the CV pipeline.",
    )
    video_frame_stride = {
        "Every frame (slowest)": 1,
        "Every 2nd frame": 2,
        "Every 3rd frame": 3,
        "Every 5th frame (recommended)": 5,
    }[sampling_label]

if source == "Upload Video":
    process_label = "Analyze uploaded video"
    process_key = "analyze-uploaded-video"
elif source == "Upload Image":
    process_label = "Analyze uploaded image"
    process_key = "analyze-uploaded-image"
elif source == "Browser Webcam":
    process_label = "Analyze captured frame"
    process_key = "analyze-captured-frame"
else:
    process_label = "Process synthetic frame"
    process_key = "process-synthetic-frame"

capture_action = st.button(
    process_label,
    type="primary",
    width="stretch",
    key=process_key,
)

left, right = st.columns([1.7, 1])
with left:
    preview = st.empty()
    status = st.empty()
with right:
    st.subheader("Session analytics")
    analytics_summary = st.empty()

if capture_action:
    started = time.perf_counter()
    try:
        video_summary = None
        if source == "Synthetic Test Video":
            input_frame = synthetic_frame(st.session_state.frame_index)
            st.session_state.frame_index += 1
            output_frame, counts, metadata = run_pipeline(input_frame, mode, settings)
            rendered_frames = [output_frame]
            source_fps = 15.0
        elif source == "Browser Webcam":
            if camera_capture is None:
                raise ValueError(
                    "No captured photo is attached to this session. Capture a new photo, then analyze it."
                )
            input_frame = read_uploaded_image(camera_capture)
            output_frame, counts, metadata = run_pipeline(input_frame, mode, settings)
            rendered_frames = [output_frame]
            source_fps = 1.0
        elif upload is None:
            raise ValueError(
                "The selected media is no longer attached to this session. Reselect the file and analyze it again; "
                "Render may clear uploads after a connection or session reset."
            )
        elif source == "Upload Image":
            input_frame = read_uploaded_image(upload)
            output_frame, counts, metadata = run_pipeline(input_frame, mode, settings)
            rendered_frames = [output_frame]
            source_fps = 1.0
        else:
            progress_slot = st.empty()
            rendered_frames, counts, metadata, source_fps, video_summary = process_video_upload(
                upload, mode, settings, progress_slot, frame_stride=video_frame_stride
            )
            output_frame = rendered_frames[-1]
        elapsed = max(time.perf_counter() - started, 1e-6)
        measured_fps = len(rendered_frames) / elapsed
        st.session_state.rendered_frames = rendered_frames[-300:]
        st.session_state.object_counts = counts
        st.session_state.latest_metadata = metadata
        st.session_state.fps_samples.append(measured_fps)
        st.session_state.fps_samples = st.session_state.fps_samples[-100:]
        st.session_state.last_output_frame = output_frame
        st.session_state.video_fps = source_fps
        st.session_state.video_analysis_summary = video_summary
        if video_summary:
            status.success(
                "Analyzed {} of {} scanned video frames in {:.2f}s ({:.1f} analysis FPS).{}".format(
                    video_summary["frames_analyzed"],
                    video_summary["source_frames_read"],
                    elapsed,
                    measured_fps,
                    " Only the first 300 source frames were scanned." if video_summary["truncated"] else "",
                )
            )
        else:
            st.session_state.video_analysis_summary = None
            status.success("Processed {} frame(s) in {:.2f}s ({:.1f} processing FPS).".format(
                len(rendered_frames), elapsed, measured_fps
            ))
    except Exception as exc:
        status.error("Pipeline error: {}".format(exc))

with analytics_summary.container():
    st.write("**Input:** {}".format(source))
    st.write("**Mode:** {}".format(mode))
    st.write("**Frames processed:** {}".format(len(st.session_state.rendered_frames)))
    if st.session_state.get("video_analysis_summary"):
        summary = st.session_state.video_analysis_summary
        st.write(
            "**Video analysis:** {} of {} scanned frames (every {} frame{})".format(
                summary["frames_analyzed"],
                summary["source_frames_read"],
                summary["frame_stride"],
                "" if summary["frame_stride"] == 1 else "s",
            )
        )
    if st.session_state.object_counts:
        st.write("**Detections across analyzed frames:**")
        for label, amount in st.session_state.object_counts.items():
            st.write("- {}: {}".format(label, amount))
    st.write("Motion analysis is stateful; video frames are processed in sequence.")

if hasattr(st.session_state, "last_output_frame"):
    preview.image(st.session_state.last_output_frame, channels="BGR",
                  caption="Processed output — {}".format(mode), width="stretch")
    metadata = st.session_state.latest_metadata
    if metadata:
        clean_metadata = {key: value for key, value in metadata.items() if key != "motion_mask"}
        st.json(clean_metadata)
    if "motion_mask" in metadata:
        st.image(metadata["motion_mask"], caption="Motion foreground mask")

    save_columns = st.columns(2)
    with save_columns[0]:
        if st.button("Save Screenshot", width="stretch"):
            output_path = SCREENSHOTS / "surveillance_{}.jpg".format(
                datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            if not cv2.imwrite(str(output_path), st.session_state.last_output_frame):
                st.error("OpenCV failed to save the screenshot.")
            else:
                st.success("Saved {}".format(output_path.relative_to(ROOT)))
    with save_columns[1]:
        if st.button("Save Video Clip", width="stretch"):
            output_path = VIDEOS / "surveillance_{}.mp4".format(
                datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            try:
                write_video(st.session_state.rendered_frames, output_path,
                            st.session_state.get("video_fps", 15.0))
                st.success("Saved {}".format(output_path.relative_to(ROOT)))
            except Exception as exc:
                st.error("Video export failed: {}".format(exc))

    if do_ocr:
        reader = get_state("ocr_reader", OCRReader)
        records, hint = reader.read(st.session_state.last_output_frame)
        if hint:
            st.warning(hint)
        else:
            for record in records:
                if record["text"]:
                    st.session_state.ocr_log.append(record["text"])
            st.info("OCR: " + (" | ".join(item["text"] for item in records if item["text"])
                               or "No text recognized."))
else:
    if source == "Upload Video" and upload is not None:
        preview.info("Video selected. Click **Analyze uploaded video** above to process frames and populate analytics.")
    elif source == "Upload Video":
        preview.info("No video is attached to this session. Reselect a video, then click **Analyze uploaded video**. Uploads can be cleared if the Render session reconnects.")
    elif source == "Upload Image" and upload is not None:
        preview.info("Image selected. Click **Analyze uploaded image** above to run the pipeline.")
    elif source == "Browser Webcam" and camera_capture is not None:
        preview.info("Photo captured. Click **Analyze captured frame** above to run the pipeline.")
    else:
        preview.info("Choose an input source, then use the visible analyze button above to start the pipeline.")

fps_value = st.session_state.fps_samples[-1] if st.session_state.fps_samples else 0.0
fps_metric.metric("Latest processing FPS", "{:.1f}".format(fps_value))
object_metric.metric(
    "Tracked / detected objects",
    sum(st.session_state.object_counts.values()),
)
motion_detected = st.session_state.latest_metadata.get("detected", False)
motion_metric.metric(
    "Motion status", "MOTION DETECTED" if motion_detected else "NORMAL"
)
if st.session_state.object_counts:
    object_summary.caption("Objects: " + ", ".join(
        "{}: {}".format(name, amount)
        for name, amount in st.session_state.object_counts.items()
    ))
if st.session_state.ocr_log:
    ocr_summary.caption("Recent OCR: " + " | ".join(st.session_state.ocr_log[-4:]))

with st.expander("Analytics charts", expanded=True):
    if st.session_state.object_counts or st.session_state.fps_samples:
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        if st.session_state.object_counts:
            labels = list(st.session_state.object_counts)
            values = list(st.session_state.object_counts.values())
            axes[0].bar(labels, values, color="#27c4a8")
            axes[0].set_title("Detections across analyzed frames")
            axes[0].tick_params(axis="x", rotation=35)
        else:
            axes[0].set_axis_off()
        if st.session_state.fps_samples:
            axes[1].plot(st.session_state.fps_samples, color="#f0a54b", marker="o")
            axes[1].set_title("Processing FPS telemetry")
            axes[1].set_xlabel("Run")
            axes[1].set_ylabel("Frames / second")
        else:
            axes[1].set_axis_off()
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
    else:
        st.caption("Process a frame to populate object and FPS telemetry.")

st.caption("YOLOv8n weights are downloaded on first YOLO/Integrated run. OCR requires a separate Tesseract installation.")
