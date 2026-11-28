"""Classical edge, threshold, and contour segmentation algorithms."""

import cv2
import numpy as np


class ImageSegmenter:
    """Segment foreground structure with gradient and intensity assumptions.

    Canny uses smoothed image gradients and hysteresis thresholds to retain
    connected strong edges. Otsu chooses a global intensity split that
    minimizes within-class variance, while adaptive thresholding computes a
    local split for uneven illumination. Contours turn binary boundaries into
    regions; minimum-area filtering removes small specks.
    """

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    def canny(self, frame, low_threshold=60, high_threshold=160):
        """Return a binary Canny edge map."""
        if low_threshold >= high_threshold:
            raise ValueError("low_threshold must be less than high_threshold")
        return cv2.Canny(self._gray(frame), int(low_threshold), int(high_threshold))

    def threshold(self, frame, mode="otsu", block_size=21, constant=5):
        """Return an Otsu or Gaussian-adaptive binary mask."""
        gray = self._gray(frame)
        if mode == "otsu":
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return mask
        if mode == "adaptive":
            if block_size < 3:
                raise ValueError("block_size must be at least 3")
            if block_size % 2 == 0:
                block_size += 1
            return cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                block_size, constant
            )
        raise ValueError("mode must be 'otsu' or 'adaptive'")

    def segment_contours(self, frame, min_area=100, mask=None):
        """Return ``(annotated_frame, filled_mask, bounding_boxes)`` for regions."""
        binary = self.threshold(frame, mode="otsu") if mask is None else mask
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        kept = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
        output = frame.copy()
        filled = np.zeros(binary.shape, dtype=np.uint8)
        boxes = []
        for contour in kept:
            x, y, width, height = cv2.boundingRect(contour)
            boxes.append((x, y, width, height))
            cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
            cv2.rectangle(output, (x, y), (x + width, y + height), (0, 220, 0), 2)
        return output, filled, boxes
