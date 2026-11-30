"""Lazy YOLOv8 object detection wrapper."""

from collections import Counter

import cv2


class ObjectDetector:
    """Run YOLOv8n on BGR frames and summarize detections by class.

    YOLO predicts bounding boxes, objectness/class probabilities, and labels
    in one forward pass. The small ``yolov8n.pt`` model is selected for speed.
    The Ultralytics import and model construction are deferred until the first
    inference, keeping classical CV tests and dashboard startup lightweight.
    """

    def __init__(self, model_path="yolov8n.pt", confidence=0.25, device=None, image_size=512):
        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.image_size = image_size
        self.model = None

    def _ensure_model(self):
        if self.model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Install ultralytics to use YOLO object detection") from exc
            self.model = YOLO(self.model_path)
        return self.model

    @staticmethod
    def _parse_result(result):
        names = result.names
        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections
        for box in boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class_id": class_id,
                "label": str(names[class_id]),
                "confidence": float(box.conf[0].item()),
                "box": tuple(int(value) for value in box.xyxy[0].tolist()),
                "track_id": None,
            })
            if box.id is not None:
                detections[-1]["track_id"] = int(box.id[0].item())
        return detections

    @staticmethod
    def annotate(frame, detections, show_ids=False):
        """Draw boxes and labels without mutating the caller's frame."""
        output = frame.copy()
        for item in detections:
            x1, y1, x2, y2 = item["box"]
            color = (0, 220, 80)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = "{} {:.2f}".format(item["label"], item["confidence"])
            if show_ids and item.get("track_id") is not None:
                label = "ID #{} {}".format(item["track_id"], label)
            cv2.putText(output, label, (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        return output

    def detect(self, frame):
        """Return ``(annotated_frame, detections, per_class_counts)``."""
        options = {
            "conf": self.confidence,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.device is not None:
            options["device"] = self.device
        result = self._ensure_model()(frame, **options)[0]
        detections = self._parse_result(result)
        return self.annotate(frame, detections), detections, dict(
            Counter(item["label"] for item in detections)
        )

    def detect_result(self, result, frame):
        """Convert an existing Ultralytics result (e.g. from tracking) to summaries."""
        detections = self._parse_result(result)
        return self.annotate(frame, detections), detections, dict(
            Counter(item["label"] for item in detections)
        )
