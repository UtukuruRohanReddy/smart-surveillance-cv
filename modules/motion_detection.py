"""Background-subtraction and Lucas-Kanade motion estimation."""

import cv2
import numpy as np


class MotionDetector:
    """Track scene changes with MOG2 or sparse optical-flow feature tracks.

    MOG2 maintains per-pixel Gaussian-mixture models for background appearance;
    morphology removes isolated mask noise before contours are measured.
    Lucas-Kanade assumes local brightness constancy and small displacement,
    solving a least-squares image-gradient system around each selected corner.
    """

    def __init__(self, history=300, variance_threshold=25, min_area=500):
        self.background = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=variance_threshold, detectShadows=True
        )
        self.min_area = min_area
        self.previous_gray = None
        self.points = None
        self.lk_parameters = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        }

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    def background_subtraction(self, frame, learning_rate=-1):
        """Return annotated frame, cleaned foreground mask, and motion metadata."""
        mask = self.background.apply(frame, learningRate=learning_rate)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        output = frame.copy()
        regions = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            regions.append({"box": (x, y, width, height), "area": area})
            cv2.rectangle(output, (x, y), (x + width, y + height), (0, 0, 255), 2)
        return output, mask, {"detected": bool(regions), "regions": regions}

    def optical_flow(self, frame):
        """Return frame with sparse motion trails and the number of active tracks."""
        gray = self._gray(frame)
        output = frame.copy()
        if self.previous_gray is None or self.points is None or len(self.points) == 0:
            self.points = cv2.goodFeaturesToTrack(
                gray, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7
            )
            self.previous_gray = gray
            return output, 0
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, self.points, None, **self.lk_parameters
        )
        moved = 0
        if next_points is not None and status is not None:
            good_new = next_points[status.ravel() == 1]
            good_old = self.points[status.ravel() == 1]
            for new, old in zip(good_new, good_old):
                x1, y1 = np.round(new).astype(int).ravel()
                x0, y0 = np.round(old).astype(int).ravel()
                cv2.line(output, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.circle(output, (x1, y1), 3, (0, 0, 255), -1)
            moved = len(good_new)
            self.points = good_new.reshape(-1, 1, 2)
        else:
            self.points = None
        self.previous_gray = gray
        return output, moved
