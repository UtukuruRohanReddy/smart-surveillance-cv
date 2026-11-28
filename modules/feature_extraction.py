"""HOG descriptors and a small scikit-learn shape-classification example."""

import cv2
import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class HOGFeatureExtractor:
    """Compute Histogram of Oriented Gradients for shape and patch structure.

    HOG converts local intensity derivatives into orientation histograms.
    Neighboring cells are normalized in blocks, reducing sensitivity to
    illumination while preserving edges and silhouettes. Its visualization
    draws each cell's dominant gradient as a line.
    """

    def __init__(self, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    @staticmethod
    def _gray_float(image):
        if image.ndim == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return rgb2gray(rgb)
        return image.astype(np.float32) / 255.0 if image.max() > 1 else image.astype(np.float32)

    def extract(self, image, visualize=False):
        """Return a descriptor, or ``(descriptor, display_image)`` if requested."""
        gray = self._gray_float(image)
        descriptor, visualization = hog(
            gray,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            visualize=True,
            feature_vector=True,
        )
        if not visualize:
            return descriptor
        display = np.clip(visualization * 255.0, 0, 255).astype(np.uint8)
        return descriptor, display


class ShapeClassifier:
    """Train a lightweight SVM or KNN from reproducible synthetic shapes."""

    def __init__(self, algorithm="svm", random_state=7):
        if algorithm not in ("svm", "knn"):
            raise ValueError("algorithm must be 'svm' or 'knn'")
        self.algorithm = algorithm
        self.extractor = HOGFeatureExtractor()
        self.model = None
        self._random_state = random_state

    @staticmethod
    def _shape_image(shape, rng):
        image = np.zeros((64, 64), dtype=np.uint8)
        shift_x, shift_y = rng.randint(-5, 6, size=2)
        center = (32 + int(shift_x), 32 + int(shift_y))
        if shape == "circle":
            cv2.circle(image, center, int(rng.randint(17, 24)), 255, -1)
        elif shape == "square":
            side = int(rng.randint(32, 43))
            cv2.rectangle(image, (center[0] - side // 2, center[1] - side // 2),
                          (center[0] + side // 2, center[1] + side // 2), 255, -1)
        else:
            points = np.array([
                [center[0], center[1] - 23],
                [center[0] - 22, center[1] + 18],
                [center[0] + 22, center[1] + 18],
            ], dtype=np.int32)
            cv2.fillPoly(image, [points], 255)
        return image

    def fit_synthetic(self, samples_per_class=18):
        """Fit on translated/size-jittered circle, square, and triangle patches."""
        rng = np.random.RandomState(self._random_state)
        features, labels = [], []
        for label in ("circle", "square", "triangle"):
            for _ in range(samples_per_class):
                features.append(self.extractor.extract(self._shape_image(label, rng)))
                labels.append(label)
        self.model = (
            SVC(kernel="linear", probability=True, random_state=self._random_state)
            if self.algorithm == "svm"
            else KNeighborsClassifier(n_neighbors=3)
        )
        self.model.fit(np.asarray(features), labels)
        return self

    def predict(self, image):
        """Predict one image patch, lazily fitting the synthetic demonstration set."""
        if self.model is None:
            self.fit_synthetic()
        gray = self.extractor._gray_float(image)
        patch = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        return str(self.model.predict([self.extractor.extract(patch)])[0])
