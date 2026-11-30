# Smart Surveillance & Object Detection

A modular Streamlit computer-vision demonstration for image, video, and camera
frames. The classical algorithms run locally on CPU; YOLOv8n model weights are
loaded only after choosing a YOLO or integrated pipeline.

## Project team

| Group member |
|---|
| U. Rohan Reddy |
| K. Tharun |
| M. Harish Reddy |
| V. Bhupathi Sai |

## Architecture

```text
app.py
  ├── FrameProcessor       resize, denoise, CLAHE enhancement
  ├── ImageSegmenter       Canny, Otsu/adaptive threshold, contours
  ├── HOGFeatureExtractor  skimage HOG descriptor and visualization
  ├── ShapeClassifier     scikit-learn SVM/KNN synthetic-shape demo
  ├── FaceDetector        OpenCV Viola-Jones Haar cascade
  ├── ObjectDetector      Ultralytics YOLOv8n inference
  ├── MotionDetector      MOG2 foreground or Lucas-Kanade sparse flow
  ├── ObjectTracker       persistent YOLO ByteTrack IDs and trajectories
  └── OCRReader           pytesseract bridge with missing-engine detection
```

The dashboard offers synthetic moving shapes, one-frame webcam capture, image
uploads, and sequential video processing (up to 300 source frames per run). By
default the dashboard uses YOLO object detection and analyzes every fifth video
frame at a maximum 640-pixel image dimension and a 512-pixel YOLO inference
size; choose every frame or every third frame for more detail. Integrated
tracking, face, and motion processing remains available but is more
computationally expensive. The OCR button reads the current full output frame.
Screenshots and processed clips are written beneath `outputs/`.

The webcam source uses Streamlit's browser camera widget: click **Take a
webcam photo** and allow camera access in the browser prompt, then process the
captured frame. This is a one-frame capture, not continuous webcam streaming.
The browser must support camera access and the site must be served from HTTPS
(Render does this) or localhost. Uploaded media is selected explicitly through
the browser's file picker. The application does not request microphone access.

## Viva cheat sheet: how the algorithms work

### Image processing

Resize computes one scale factor from the requested width/height limits, so
both dimensions scale equally and the image aspect ratio is unchanged.
Gaussian filtering averages local values with a Gaussian-weighted kernel;
bilateral filtering also weights by color similarity, smoothing noise while
preserving strong edges. CLAHE divides luminance into tiles, equalizes each
tile's histogram, and clips histogram peaks to avoid amplifying noise. The
dashboard applies brightness/contrast as `alpha * pixel + beta`.

### Segmentation

Canny smooths the image, estimates gradients, thins responses with
non-maximum suppression, and uses two thresholds with hysteresis to connect
weak edges to strong ones. Otsu searches intensity thresholds to minimize
within-class variance globally. Adaptive thresholding calculates a local
threshold, handling uneven lighting. Contours trace connected binary regions;
area filtering rejects small components and filled contours yield masks.

### HOG and the classifier demo

Histogram of Oriented Gradients calculates local image derivatives, bins their
directions within small cells, and normalizes adjacent-cell blocks using
L2-Hys. This emphasizes object boundaries and is less sensitive to overall
brightness. The optional shape demo trains an SVM (linear decision boundary
in HOG feature space) or KNN (nearest descriptors) on jittered synthetic
circles, squares, and triangles. It is an educational example, not a
production object classifier.

### Face detection: Viola-Jones

Haar-like features represent contrast between neighboring rectangular image
regions. Integral images make their sums inexpensive. AdaBoost selects useful
features and a cascade rejects most non-face image windows quickly. The
neighbor count is an indication of overlapping detection agreement, not a
statistically calibrated confidence score.

### Object detection: YOLOv8n

YOLO predicts candidate object boxes and class scores in a single neural
network pass. Non-maximum suppression removes redundant overlapping
predictions. The nano model balances speed and accuracy; Ultralytics downloads
`yolov8n.pt` automatically on first use and needs internet access unless the
weights are already cached.

### Motion detection

MOG2 models each pixel's background as a mixture of Gaussians and labels
foreground deviations. Morphological opening/closing removes isolated noise
and fills small gaps before contour/area analysis. Lucas-Kanade optical flow
tracks selected corners by assuming brightness constancy and approximately
small motion inside a local window, then solves a least-squares system for
displacement vectors.

### Multi-object tracking: ByteTrack

ByteTrack associates detections between frames using bounding-box overlap and
motion, including lower-confidence detections to recover objects. Its IDs
persist across sequential frames when the tracker state is retained. The app
stores a bounded deque of center positions for each ID and draws its recent
trajectory.

### OCR

`pytesseract` passes preprocessed image regions to the Tesseract executable;
it is not itself an OCR engine. OCR works best with legible, well-lit text and
appropriately cropped regions. When the executable cannot be found, the app
shows a setup hint rather than stopping the pipeline.

## Setup and launch

From the project directory on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux/macOS, substitute `.venv/bin/python` for
`.\.venv\Scripts\python.exe`. Open the local Streamlit URL printed in the
terminal. Choose **Synthetic Test Video** first to try the dashboard without a
camera. The **Browser Webcam** source asks for browser camera permission when
you click **Take a webcam photo**, then sends that captured frame to the app
server for processing. It cannot access a camera attached to the Render server
and does not provide continuous streaming. Uploaded video processing is
sequential, samples frames according to the selected stride, and scans at most
the first 300 source frames per run. If a Render reconnect clears a selected
upload, select the file again before analysis.

## Deploy on Render

The repository includes a `render.yaml` Blueprint for a free Python web
service. Connect the GitHub repository in Render and create a Blueprint
instance; Render installs `requirements.txt`, launches Streamlit on its
assigned port, and checks `/_stcore/health`. On the hosted service, use the
synthetic scene or upload media: a server-side webcam is not the visitor's
local camera. The first YOLO request may take longer while the model initializes.

### Hosted demo and deployment status

- **Live app:** https://smart-surveillance-cv.onrender.com
- **Host:** Render free web service, configured in `render.yaml`
- **Runtime:** Python 3.10.11; Streamlit listens on Render's assigned `$PORT`
- **Health check:** `https://smart-surveillance-cv.onrender.com/_stcore/health`
- **Source:** GitHub `main`, with Render auto-deploy enabled

The deployment was verified live on November 30, 2026, from application
commit `e5a820f`. The homepage and health check returned HTTP 200. A live
synthetic-frame run displayed the processed preview and FPS analytics chart.
The local uploaded-video regression test analyzed 24 of 120 scanned frames
from the sample clip and verified the preview and chart. This test summary
does not include or publish the sample video itself.

Render's free instance may spin down after inactivity, so the first request
can take 50 seconds or longer. A deployment can also take several minutes
while Render starts the service and waits for its internal health check.

## Tesseract system installation

Install the OCR engine separately from this Python environment:

- **Windows:** Install the Tesseract OCR package (for example the UB Mannheim
  Windows build). The application checks `C:\Program Files\Tesseract-OCR\`
  and `C:\Program Files (x86)\Tesseract-OCR\`, then searches `PATH`.
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
- **macOS with Homebrew:** `brew install tesseract`

Restart the dashboard after installation. If Tesseract is installed in a
non-standard location, add its executable directory to `PATH`.

## Verification and outputs

`test_pipeline.py` runs deterministic smoke checks for image processing,
segmentation, HOG/classification, Haar face detection, mocked YOLO/ByteTrack
result handling, both motion algorithms, and graceful missing-Tesseract
behavior. It also uploads a generated seven-frame clip through Streamlit's UI
test harness, verifies frame sampling, and checks that processing renders both
output and the analytics chart. YOLO inference is intentionally not downloaded
during smoke tests.

Generated screenshots and MP4 clips are stored in `outputs/screenshots/` and
`outputs/videos/`. YOLO model weights are managed by Ultralytics' cache rather
than stored in the repository.
