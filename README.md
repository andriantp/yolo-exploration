# YOLO Exploration

A hands-on journey into Computer Vision and Object Detection using **Ultralytics YOLO**, Python, and OpenCV.

This repository contains practical examples and experiments covering different computer vision tasks, from basic object detection to video analytics, custom model training, and multi-model inference.

The goal is to understand how YOLO works and explore how it can be used to build practical computer vision applications.

## Learning Roadmap

This project is organized into 12 chapters, following a progressive learning path.

### Chapter 1: Introduction to Computer Vision

An introduction to Computer Vision and how machines interpret visual information.

Topics:
- What is Computer Vision?
- Image processing and computer vision.
- Common computer vision tasks.
- Practical applications of computer vision.

### Chapter 2: Understanding YOLO Architecture

Explore the fundamental concepts behind YOLO (You Only Look Once).

Topics:
- Understanding object detection.
- YOLO architecture overview.
- How YOLO processes images.
- Bounding boxes, class predictions, and confidence scores.

### Chapter 3: Installing Ultralytics and Running First Detection

Set up the development environment and run the first YOLO inference.

Topics:
- Python environment setup.
- Installing Ultralytics.
- Understanding pretrained models.
- Running the first object detection.
- Interpreting inference results.

### Chapter 4: Object Detection

Explore object detection in images and videos using pretrained YOLO models.

Topics:
- Detecting multiple objects.
- Bounding box coordinates.
- Class labels and confidence scores.
- Confidence threshold.
- IoU and detection filtering.
- Processing images and videos.

### Chapter 5: Image Classification

Understand how YOLO classifies images into predefined categories.

Topics:
- Understanding image classification.
- Classification probabilities.
- Top-1 and Top-5 predictions.
- Running classification with pretrained models.

### Chapter 6: Instance Segmentation

Explore pixel-level object segmentation using YOLO.

Topics:
- Understanding instance segmentation.
- Object masks and segmentation results.
- Bounding boxes versus segmentation masks.
- Running segmentation inference.

### Chapter 7: Pose Estimation

Explore how YOLO identifies human body keypoints and estimates poses.

Topics:
- Understanding pose estimation.
- Keypoints and coordinates.
- Skeleton visualization.
- Running pose estimation.

### Chapter 8: Object Tracking

Learn how to track detected objects across video frames.

Topics:
- Object detection versus object tracking.
- Tracking IDs.
- ByteTrack and BoT-SORT.
- Tracking objects across video frames.

### Chapter 9: Real-Time Object Detection with Webcam

Build a real-time object detection application using a webcam.

Topics:
- Capturing webcam frames with OpenCV.
- Running YOLO inference on live frames.
- Camera configuration.
- Frame resolution and FPS.
- Real-time visualization.

### Chapter 10: Video Analytics with OpenCV

Explore how object detection and tracking can be used to build video analytics applications.

Topics:
- Reading and processing video files.
- Object detection in video.
- Object counting.
- Direction-based counting.
- Region monitoring.
- Saving processed video results.

This chapter also introduces a modular video analytics application that separates detection, tracking, visualization, statistics, and analytics logic.

### Chapter 11: Custom Dataset and Model Training

Learn how to prepare a custom dataset and train a YOLO model for a specific detection task.

Topics:
- Understanding custom datasets.
- YOLO dataset structure.
- Preparing a mini dataset.
- Configuring the training environment.
- Training a custom YOLO model.
- Evaluating model performance.
- Running inference with a custom model.

### Chapter 12: Multi-Model Deployment with Ultralytics YOLO

Explore how multiple YOLO models with different detection capabilities can work together in one Python application.

Topics:
- Understanding multi-model inference.
- Preparing pretrained models.
- Sequential inference.
- Combining detection results.
- Building a multi-model detection application.
- Parallel inference with ThreadPoolExecutor.
- Benchmarking sequential versus parallel inference.

The implementation uses two models:
- **Fire & Smoke Detection:** Specialized in detecting fire and smoke.
- **YOLO11s:** General-purpose object detection, including person and elephant classes.

## Requirements

- Python 3.11+
- Ultralytics
- PyTorch
- OpenCV
- Hugging Face Hub

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd yolo-exploration
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install ultralytics opencv-python huggingface_hub
```

## Running an Example

Each chapter contains practical Python examples inside the `examples/` directory.

For example, run object detection:

```bash
python examples/detection.py
```

Refer to the corresponding examples and configuration files for other chapters.

## Models and Datasets

This project uses pretrained YOLO models and custom datasets for experimentation.

Model weights and datasets may need to be downloaded separately depending on the example being executed.

Large model files and datasets are excluded from Git through `.gitignore`.

For custom training examples, prepare the dataset and configure the corresponding YAML file before running the training script.

## Technologies

- **Python:** Main programming language.
- **Ultralytics YOLO:** Object detection and other computer vision tasks.
- **PyTorch:** Deep learning framework.
- **OpenCV:** Image and video processing.
- **Hugging Face Hub:** Downloading pretrained models.
- **ThreadPoolExecutor:** Parallel model inference.

## Project Goals

This repository is intended as a practical learning resource for understanding YOLO and exploring computer vision applications.

By following the chapters, readers can progressively learn how to:

- Understand fundamental computer vision concepts.
- Run different YOLO tasks using pretrained models.
- Process images, videos, and webcam streams.
- Build video analytics applications.
- Prepare datasets and train custom models.
- Combine multiple models in a single inference pipeline.

## Future Improvements

Possible directions for further exploration include:

- Real-time video analytics with multiple models.
- Backend service integration.
- Model optimization and alternative inference runtimes.
- Deployment on edge devices and cloud infrastructure.

## License

This repository is intended for learning and experimentation.

Please check the licenses and usage terms of the pretrained models and datasets before using them in commercial applications.