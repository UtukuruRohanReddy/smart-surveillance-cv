"""Persistent YOLO ByteTrack multi-object tracking with trajectory history."""

from collections import defaultdict, deque

import cv2

from .object_detection import ObjectDetector


class ObjectTracker:
    """Use Ultralytics ByteTrack IDs and retain a short center-point trail.

    ByteTrack associates high- and low-confidence detections across adjacent
    frames using motion and overlap cues. The persistent tracker state is
    important: call ``track`` in chronological frame order with ``persist``
    enabled so IDs remain stable. Centers are appended to bounded deques to
    render trajectories without unbounded memory growth.
    """

    def __init__(self, model_path="yolov8n.pt", confidence=0.25, trail_length=30):
        self.detector = ObjectDetector(model_path=model_path, confidence=confidence)
        self.history = defaultdict(lambda: deque(maxlen=trail_length))

    def track(self, frame):
        """Return ``(annotated_frame, detections, per_class_counts)``."""
        result = self.detector._ensure_model().track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=self.detector.confidence, imgsz=self.detector.image_size, verbose=False
        )[0]
        output, detections, counts = self.detector.detect_result(result, frame)
        for item in detections:
            track_id = item.get("track_id")
            if track_id is None:
                continue
            x1, y1, x2, y2 = item["box"]
            self.history[track_id].append(((x1 + x2) // 2, (y1 + y2) // 2))
        for track_id, points in list(self.history.items()):
            if len(points) > 1:
                for start, end in zip(points, list(points)[1:]):
                    cv2.line(output, start, end, (255, 80, 20), 2)
        return output, detections, counts
