"""Smoke tests that exercise all eight CV modules without camera/model downloads."""

from collections import namedtuple
from pathlib import Path
import tempfile

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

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


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class FakeBox:
    def __init__(self, xyxy, class_id=0, confidence=0.9, track_id=None):
        self.xyxy = [np.asarray(xyxy, dtype=np.float32)]
        self.cls = [np.asarray([class_id], dtype=np.float32)]
        self.conf = [np.asarray([confidence], dtype=np.float32)]
        self.id = None if track_id is None else [np.asarray([track_id], dtype=np.float32)]


class FakeResult:
    names = {0: "person"}

    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __call__(self, frame, **kwargs):
        return [FakeResult([FakeBox((30, 30, 100, 120))])]

    def track(self, frame, **kwargs):
        return [FakeResult([FakeBox((30, 30, 100, 120), track_id=1)])]


def main():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 45), (160, 170), (240, 240, 240), -1)
    cv2.circle(frame, (235, 90), 32, (30, 150, 240), -1)

    processor = FrameProcessor()
    check(processor.resize(frame, max_size=160).shape[:2] == (120, 160),
          "aspect-ratio resize failed")
    check(processor.grayscale(frame).ndim == 2, "grayscale conversion failed")
    check(processor.denoise(frame).shape == frame.shape, "Gaussian filtering failed")
    check(processor.denoise(frame, method="bilateral").shape == frame.shape,
          "bilateral filtering failed")
    check(processor.enhance_low_light(frame).shape == frame.shape, "CLAHE failed")

    segmenter = ImageSegmenter()
    check(segmenter.canny(frame).shape == frame.shape[:2], "Canny failed")
    check(segmenter.threshold(frame, "otsu").shape == frame.shape[:2], "Otsu failed")
    check(segmenter.threshold(frame, "adaptive").shape == frame.shape[:2],
          "adaptive threshold failed")
    _, contour_mask, boxes = segmenter.segment_contours(frame, min_area=30)
    check(contour_mask.shape == frame.shape[:2] and len(boxes) > 0, "contours failed")

    extractor = HOGFeatureExtractor()
    descriptor, hog_image = extractor.extract(frame, visualize=True)
    check(descriptor.size > 0 and hog_image.shape == frame.shape[:2], "HOG failed")
    classifier = ShapeClassifier().fit_synthetic(samples_per_class=4)
    check(classifier.predict(frame) in {"circle", "square", "triangle"},
          "shape classifier failed")

    annotated_faces, faces = FaceDetector().detect(frame)
    check(annotated_faces.shape == frame.shape and isinstance(faces, list),
          "Haar face detection failed")

    detector = ObjectDetector()
    detector.model = FakeModel()
    detected_frame, detections, counts = detector.detect(frame)
    check(detected_frame.shape == frame.shape and counts == {"person": 1},
          "YOLO result handling failed")
    tracker = ObjectTracker()
    tracker.detector.model = FakeModel()
    tracked_frame, tracks, track_counts = tracker.track(frame)
    check(tracked_frame.shape == frame.shape and tracks[0]["track_id"] == 1
          and track_counts == {"person": 1}, "ByteTrack result handling failed")

    motion = MotionDetector(min_area=10)
    background_frame, mask, motion_state = motion.background_subtraction(frame)
    check(background_frame.shape == frame.shape and mask.shape == frame.shape[:2]
          and "detected" in motion_state, "MOG2 motion detection failed")
    flow_frame, flow_count = motion.optical_flow(frame)
    check(flow_frame.shape == frame.shape and isinstance(flow_count, int),
          "Lucas-Kanade optical flow failed")
    shifted = np.roll(frame, 2, axis=1)
    flow_frame, flow_count = motion.optical_flow(shifted)
    check(flow_frame.shape == frame.shape, "optical flow update failed")

    reader = OCRReader(executable_path="nonexistent-tesseract-for-smoke-test")
    text_records, hint = reader.read(frame)
    check(text_records == [] and isinstance(hint, str), "OCR missing-binary handling failed")

    with tempfile.TemporaryDirectory() as temporary_directory:
        video_path = Path(temporary_directory) / "short-test.avi"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120)
        )
        if not writer.isOpened():
            raise RuntimeError("Could not create the dashboard video-upload smoke-test clip")
        for index in range(7):
            writer.write(np.full((120, 160, 3), index * 40, dtype=np.uint8))
        writer.release()

        app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run(timeout=60)
        next(widget for widget in app.selectbox if widget.label == "Input source").select(
            "Upload Video"
        ).run(timeout=60)
        next(widget for widget in app.selectbox if widget.label == "Pipeline mode").select(
            "Image Enhancement"
        ).run(timeout=60)
        app.get("file_uploader")[0].upload(
            video_path.name, video_path.read_bytes(), "video/avi"
        ).run(timeout=60)
        next(
            widget for widget in app.selectbox if widget.label == "Video analysis sampling"
        ).select("Every 3rd frame").run(timeout=60)
        analyze_button = next(
            button for button in app.button if button.label == "Analyze uploaded video"
        )
        analyze_button.click().run(timeout=120)
        check(not app.exception, "dashboard upload pipeline raised an exception")
        check(
            any("Analyzed 3 of 7 scanned video frames" in item.value for item in app.success),
            "dashboard did not report sampled uploaded video frames",
        )
        check(
            len(app.get("image")) >= 2,
            "dashboard should display the processed frame and analytics chart",
        )
        fps_metric = next(metric for metric in app.metric if metric.label == "Latest processing FPS")
        check(float(fps_metric.value) > 0, "sidebar FPS metric did not refresh after video processing")
    print("ALL MODULES PASSED")


if __name__ == "__main__":
    main()
