"""Reusable computer-vision components for the smart-surveillance dashboard."""

from .face_detection import FaceDetector
from .feature_extraction import HOGFeatureExtractor, ShapeClassifier
from .image_processing import FrameProcessor
from .motion_detection import MotionDetector
from .object_detection import ObjectDetector
from .object_tracking import ObjectTracker
from .ocr_reader import OCRReader
from .segmentation import ImageSegmenter

__all__ = [
    "FaceDetector",
    "FrameProcessor",
    "HOGFeatureExtractor",
    "ImageSegmenter",
    "MotionDetector",
    "ObjectDetector",
    "ObjectTracker",
    "OCRReader",
    "ShapeClassifier",
]
