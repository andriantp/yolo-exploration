# YOLO Exploration

A hands-on journey into Computer Vision and Object Detection using **Ultralytics YOLO**, Python, and OpenCV.

This repository contains practical examples covering different computer vision tasks, from basic object detection to video analytics, custom model training, multi-model inference, and real-time streaming in the browser.

The goal is to understand how YOLO works and explore how it can be used to build practical computer vision applications.

## Table of Contents

- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Models, Images, and Datasets](#models-images-and-datasets)
- [Running the Examples](#running-the-examples)
- [Learning Roadmap](#learning-roadmap)
- [Technologies](#technologies)
- [Future Improvements](#future-improvements)

## Project Structure

```text
yolo-exploration/
├── examples/
│   ├── detection.py, classification.py, segmentation.py, pose.py, tracking.py
│   ├── webcam.py                 # Real-time detection with OpenCV window
│   ├── webcam/                   # Browser webcam → YOLO via WebRTC
│   ├── go2rtc/                   # go2rtc stream (RTSP/WebRTC) → YOLO → browser
│   ├── video_analytics/          # Standalone video analytics scripts
│   ├── video_analytics_app/      # Modular video analytics application
│   ├── prepare_mini_dataset.py, custom_training.py, custom_inference.py
│   └── download_models.py, verify_models.py, multi_model_*.py, benchmark_*.py
├── data.yaml                     # Full helmet dataset config
├── data-mini.yaml                # Mini helmet dataset config
├── requirements.txt
│
│   # Not tracked by Git (see .gitignore):
├── models/                       # Custom / downloaded weights (*.pt)
├── images/, videos/              # Sample inputs and inference results
├── helmet-detection-dataset/     # Extracted full dataset
├── datasets/helmet-mini/         # Generated mini dataset
└── runs/                         # Ultralytics training output
```

## Requirements

- Python 3.11+
- Ultralytics (installs PyTorch automatically)
- OpenCV
- Hugging Face Hub (for downloading models)
- aiohttp, aiortc, av (only for the WebRTC streaming servers)

Tested with Python 3.11, Ultralytics 8.4, PyTorch 2.15, and OpenCV 5.0.

## Installation

```bash
git clone https://github.com/andriantp/yolo-exploration.git
cd yolo-exploration

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Models, Images, and Datasets

Model weights, sample media, and datasets are **not** committed to the repository. Prepare them before running the examples.

### Pretrained YOLO models

Official models (`yolo11n.pt`, `yolo11s.pt`, `yolo11s-cls.pt`, `yolo11s-seg.pt`, `yolo11s-pose.pt`) are downloaded automatically by Ultralytics the first time they are used.

The multi-model examples expect their weights in `models/`:

| File | Purpose | Source |
|---|---|---|
| `models/yolo11s.pt` | General detection (person, elephant, …) | Copy of the official `yolo11s.pt` |
| `models/fire-smoke.pt` | Fire and smoke detection | `rabahdev/fire-smoke-yolov8n` (Hugging Face) |
| `models/elephant.pt` | Elephant detection | `iamhelitha/EleFind-yolo11-elephant` (Hugging Face) |
| `models/animal.pt` | Animal detection | `bsgcasa/yolov8-animal-detector` (Hugging Face) |

Download them with:

```bash
python examples/download_models.py   # uncomment the models you need in the script
python examples/verify_models.py     # print the task and classes of each model
```

### Sample images and videos

The examples read from `images/` and `videos/`. Provide your own files with the names used in the scripts, for example:

- `images/sample.png`: general detection, classification, segmentation, and pose
- `images/human-fire-smoke.png`, `images/elephant-left.png`: multi-model examples
- `videos/sample.mp4`: video detection, tracking, and video analytics

Results are written to `images/output/`, `images/*-result.*`, and `videos/`.

### Helmet detection dataset

Used in Chapter 11. Classes: `0: Helmet`, `1: No-Helmet`.

1. Extract the dataset so it matches the path in `data.yaml`:
   ```text
   helmet-detection-dataset/datasetmodelloscelto/dataset10kadjusted/{train,val,test}/{images,labels}
   ```
2. Create a smaller dataset (200 train / 50 val / 50 test) for quick CPU training:
   ```bash
   python examples/prepare_mini_dataset.py   # → datasets/helmet-mini (data-mini.yaml)
   ```

## Running the Examples

> **Run every script from the repository root.** The scripts use relative paths such as `images/`, `videos/`, and `models/`.

```bash
python examples/detection.py
python examples/multi_model_app.py images/elephant-left.png
```

The table in each chapter below lists its scripts.

## Learning Roadmap

The project is organized into 12 chapters that follow a progressive learning path. Chapters 1 and 2 are conceptual. Chapters 3 to 12 come with code.

### Chapter 1: Introduction to Computer Vision

- What is Computer Vision?
- Image processing and computer vision.
- Common computer vision tasks.
- Practical applications of computer vision.

### Chapter 2: Understanding YOLO Architecture

- Understanding object detection.
- YOLO architecture overview.
- How YOLO processes images.
- Bounding boxes, class predictions, and confidence scores.

### Chapter 3: Installing Ultralytics and Running First Detection

- Python environment setup and installing Ultralytics.
- Understanding pretrained models.
- Running the first object detection and interpreting results.

| Script | Description |
|---|---|
| `examples/detection.py` | First inference with `yolo11s.pt` |

### Chapter 4: Object Detection

- Detecting multiple objects.
- Bounding box coordinates, class labels, and confidence scores.
- Confidence threshold, IoU, and detection filtering (`conf`, `iou`, `classes`, `max_det`).
- Processing images and videos.

| Script | Description |
|---|---|
| `examples/detection.py` | Image and video detection. Parameter variations are kept as comments. |

### Chapter 5: Image Classification

- Understanding image classification.
- Classification probabilities, Top-1 and Top-5 predictions.

| Script | Description |
|---|---|
| `examples/classification.py` | Classification with `yolo11s-cls.pt` |

### Chapter 6: Instance Segmentation

- Object masks and segmentation results.
- Bounding boxes versus segmentation masks.

| Script | Description |
|---|---|
| `examples/segmentation.py` | Segmentation with `yolo11s-seg.pt` |

### Chapter 7: Pose Estimation

- Keypoints and coordinates.
- Skeleton visualization.

| Script | Description |
|---|---|
| `examples/pose.py` | Pose estimation with `yolo11s-pose.pt` |

### Chapter 8: Object Tracking

- Object detection versus object tracking.
- Tracking IDs.
- ByteTrack and BoT-SORT.

| Script | Description |
|---|---|
| `examples/tracking.py` | Track objects in `videos/sample.mp4` with ByteTrack |

### Chapter 9: Real-Time Object Detection with Webcam

- Capturing webcam frames with OpenCV.
- Running YOLO inference on live frames.
- Frame resolution, FPS, and real-time visualization.
- Streaming detection results to the browser with WebRTC.

| Script | Description |
|---|---|
| `examples/webcam.py` | Local webcam (`source=0`) shown in an OpenCV window |
| `examples/webcam/server.py` | Web server: the browser sends its webcam over WebRTC and receives annotated frames |
| `examples/go2rtc/server.py` | Pulls a camera stream from [go2rtc](https://github.com/AlexxIT/go2rtc) (RTSP or WebRTC), runs YOLO, and streams the result to the browser |

```bash
# Browser webcam → http://localhost:8085
python examples/webcam/server.py [--model models/yolo11s.pt] [--port 8085]

# go2rtc stream → http://localhost:8086
python examples/go2rtc/server.py rtsp rtsp://<go2rtc-host>:8554/<stream>
python examples/go2rtc/server.py webrtc 'http://<go2rtc-host>:1984/stream.html?src=<stream>&mode=webrtc'
```

Both servers accept `--host`, `--port`, `--model`, `--cert-file`, and `--key-file`. Browsers only allow camera access on `localhost` or over HTTPS, so pass a certificate when you open the page from another device.

### Chapter 10: Video Analytics with OpenCV

- Reading and processing video files.
- Object detection in video.
- Object counting.
- Direction-based counting.
- Region monitoring.
- Saving processed video results.

| Script | Description |
|---|---|
| `examples/video_analytics/read_video.py` | Read frames and apply basic OpenCV operations |
| `examples/video_analytics/detect_objects.py` | Frame-by-frame detection |
| `examples/video_analytics/object_counting.py` | Count unique objects per class using tracking IDs |
| `examples/video_analytics/direction_counting.py` | Count objects crossing a line (IN / OUT) |
| `examples/video_analytics/region_monitoring.py` | Count objects inside a polygon region |
| `examples/video_analytics/save_result.py` | Save the annotated video to `videos/analytics-result.mp4` |

The **modular video analytics app** (`examples/video_analytics_app/`) combines all of the above and splits the logic into separate components:

| Module | Responsibility |
|---|---|
| `config.py` | Settings in one place: model, source, tracker, line, region, and output |
| `detector.py`, `tracker.py` | YOLO detection and ByteTrack tracking |
| `analytics/counting.py` | Object counting |
| `analytics/line_counter.py` | Direction counting across a line |
| `analytics/region_monitor.py` | Region monitoring |
| `visualizer.py` | Drawing boxes, counts, line, and region |
| `statistics.py` | Statistics summary |
| `video_writer.py` | Saving the output video |
| `main.py` | Entry point that wires everything together |

```bash
python examples/video_analytics_app/main.py      # output: videos/app-result.mp4
```

Each module also has a `test_*.py` script that runs it on its own against `videos/sample.mp4`. These are manual visual checks, not pytest tests:

```bash
python examples/video_analytics_app/test_line_counter.py
```

### Chapter 11: Custom Dataset and Model Training

- Understanding custom datasets and the YOLO dataset structure.
- Preparing a mini dataset.
- Configuring and training a custom YOLO model.
- Evaluating model performance.
- Running inference with a custom model.

| Script | Description |
|---|---|
| `examples/prepare_mini_dataset.py` | Sample a mini dataset from the full helmet dataset |
| `examples/custom_training.py` | Train `yolo11n.pt` on `data-mini.yaml` (2 epochs, CPU). A config for the full dataset is kept as comments. |
| `examples/custom_inference.py` | Run inference with the trained `best.pt` |

```bash
python examples/prepare_mini_dataset.py
python examples/custom_training.py
python examples/custom_inference.py
```

Training output (weights, metrics, and plots) is saved under `runs/detect/runs/custom/<name>/`.

### Chapter 12: Multi-Model Deployment with Ultralytics YOLO

- Understanding multi-model inference.
- Sequential inference and combining detection results.
- Parallel inference with `ThreadPoolExecutor`.
- Benchmarking sequential versus parallel inference.

The implementation uses two models:
- **Fire & Smoke Detection** (`models/fire-smoke.pt`): specialized in detecting fire and smoke.
- **YOLO11s** (`models/yolo11s.pt`): general-purpose detection, including the person and elephant classes.

| Script | Description |
|---|---|
| `examples/download_models.py` | Download models from Hugging Face into `models/` |
| `examples/verify_models.py` | Print the task and classes of each model |
| `examples/multi_model_inference.py` | Run the models sequentially on one image |
| `examples/multi_model_app.py` | Combine detections and save an annotated image |
| `examples/multi_model_parallel.py` | Same as above, with models running in parallel |
| `examples/benchmark_multi_model.py` | Benchmark sequential inference |
| `examples/benchmark_parallel.py` | Benchmark sequential versus parallel inference |

```bash
python examples/multi_model_app.py images/human-fire-smoke.png
python examples/multi_model_parallel.py images/human-fire-smoke.png
python examples/benchmark_parallel.py images/human-fire-smoke.png
```

Annotated results are saved to `images/output/`.

## Technologies

- **Python:** main programming language.
- **Ultralytics YOLO:** object detection and other computer vision tasks.
- **PyTorch:** deep learning framework.
- **OpenCV:** image and video processing.
- **Hugging Face Hub:** downloading pretrained models.
- **aiohttp + aiortc:** WebRTC streaming servers.
- **ThreadPoolExecutor:** parallel model inference.

## Future Improvements

- Real-time video analytics with multiple models.
- Backend service integration.
- Model optimization and alternative inference runtimes (ONNX, TensorRT, OpenVINO).
- Deployment on edge devices and cloud infrastructure.
