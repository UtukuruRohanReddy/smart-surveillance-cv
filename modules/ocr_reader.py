"""Optional Tesseract OCR with graceful handling when the system binary is absent."""

import os

import cv2
import pytesseract


class OCRReader:
    """Extract text from a full frame or supplied rectangular regions.

    ``pytesseract`` is only a Python bridge; the OCR engine is a separately
    installed Tesseract executable. This wrapper checks conventional host paths
    and preserves a clear setup hint when the executable cannot be found.
    """

    WINDOWS_PATHS = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    )
    UNIX_PATHS = ("/usr/bin/tesseract", "/usr/local/bin/tesseract")

    def __init__(self, executable_path=None):
        self.setup_hint = "Tesseract OCR is unavailable. Install the system Tesseract binary."
        candidate = executable_path
        if candidate is None:
            candidate = next((path for path in self.WINDOWS_PATHS + self.UNIX_PATHS
                              if os.path.isfile(path)), None)
            if candidate is None:
                from shutil import which
                candidate = which("tesseract")
        self.available = candidate is not None
        if self.available:
            pytesseract.pytesseract.tesseract_cmd = candidate

    def read(self, frame, regions=None, config="--psm 6"):
        """Return ``(text_records, setup_hint)``; each record includes text and ROI."""
        if not self.available:
            return [], self.setup_hint
        height, width = frame.shape[:2]
        areas = regions or [(0, 0, width, height)]
        records = []
        for region in areas:
            if isinstance(region, dict):
                region = region.get("box", region)
            x, y, region_width, region_height = (int(value) for value in region)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + region_width), min(height, y + region_height)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = frame[y0:y1, x0:x1]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
            try:
                text = pytesseract.image_to_string(gray, config=config).strip()
            except pytesseract.TesseractNotFoundError:
                self.available = False
                return records, self.setup_hint
            records.append({"text": text, "box": (x0, y0, x1 - x0, y1 - y0)})
        return records, None
