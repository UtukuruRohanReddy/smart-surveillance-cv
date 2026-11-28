"""Basic frame transforms used to normalize camera and upload inputs."""

import cv2


class FrameProcessor:
    """Resize and enhance BGR frames while retaining camera color semantics.

    CLAHE operates on the luminance channel rather than independently changing
    RGB/BGR channels. This boosts local contrast in dark scenes without
    strongly distorting color. Brightness and contrast are then applied as the
    affine transform ``output = alpha * input + beta``.
    """

    @staticmethod
    def resize(frame, width=None, height=None, max_size=None):
        """Resize with aspect ratio preserved; ``max_size`` caps both axes."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        source_h, source_w = frame.shape[:2]
        if max_size is not None:
            scale = min(1.0, float(max_size) / max(source_w, source_h))
        elif width is not None and height is not None:
            scale = min(float(width) / source_w, float(height) / source_h)
        elif width is not None:
            scale = float(width) / source_w
        elif height is not None:
            scale = float(height) / source_h
        else:
            return frame.copy()
        target = (max(1, round(source_w * scale)), max(1, round(source_h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(frame, target, interpolation=interpolation)

    @staticmethod
    def grayscale(frame):
        """Convert BGR to a single intensity channel."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()

    @staticmethod
    def denoise(frame, method="gaussian", kernel_size=5, sigma_color=75, sigma_space=75):
        """Suppress sensor noise using Gaussian or edge-preserving bilateral blur."""
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        if kernel_size % 2 == 0:
            kernel_size += 1
        if method == "gaussian":
            return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
        if method == "bilateral":
            return cv2.bilateralFilter(frame, kernel_size, sigma_color, sigma_space)
        raise ValueError("method must be 'gaussian' or 'bilateral'")

    @staticmethod
    def enhance_low_light(frame, clip_limit=2.0, tile_grid=(8, 8), brightness=0, contrast=1.0):
        """Improve low-light detail with luminance CLAHE and affine controls."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        if frame.ndim == 2:
            enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(frame)
        else:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            luminance, channel_a, channel_b = cv2.split(lab)
            luminance = cv2.createCLAHE(
                clipLimit=clip_limit, tileGridSize=tile_grid
            ).apply(luminance)
            enhanced = cv2.cvtColor(
                cv2.merge((luminance, channel_a, channel_b)), cv2.COLOR_LAB2BGR
            )
        return cv2.convertScaleAbs(enhanced, alpha=float(contrast), beta=int(brightness))
