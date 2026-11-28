"""OpenCV Haar-cascade frontal face detection."""

import cv2


class FaceDetector:
    """Detect frontal faces with the Viola-Jones cascade classifier.

    Viola-Jones evaluates Haar-like intensity-contrast features efficiently
    using integral images. AdaBoost selects discriminative features, and a
    cascade rejects most non-face windows in early stages. ``minNeighbors``
    controls how many overlapping detections must agree; the returned
    neighbor count is a detection-strength proxy, not a calibrated probability.
    """

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(cascade_path)
        if self.classifier.empty():
            raise RuntimeError("OpenCV frontal-face Haar cascade could not be loaded")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame, draw=True):
        """Return ``(output_frame, detections)``; each detection has box and neighbors."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        boxes, reject_levels, weights = self.classifier.detectMultiScale3(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            outputRejectLevels=True,
        )
        output = frame.copy()
        detections = []
        for (x, y, width, height), weight in zip(boxes, weights):
            neighbors = float(weight)
            detections.append({
                "box": (int(x), int(y), int(width), int(height)),
                "neighbors": neighbors,
            })
            if draw:
                cv2.rectangle(output, (x, y), (x + width, y + height), (255, 180, 0), 2)
                cv2.putText(output, "Face ({:.1f})".format(neighbors), (x, max(18, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1, cv2.LINE_AA)
        return output, detections
