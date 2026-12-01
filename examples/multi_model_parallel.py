
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
from ultralytics import YOLO


parser = argparse.ArgumentParser()
parser.add_argument("image", help="Path to input image")
args = parser.parse_args()

image_path = args.image

image = cv2.imread(image_path)

if image is None:
    raise ValueError(f"Failed to read image: {image_path}")

models = {
    "Fire & Smoke": YOLO("models/fire-smoke.pt"),
    "General": YOLO("models/yolo11s.pt"),
}


def run_inference(name, model):
    results = model.predict(
        source=image,
        conf=0.5,
        verbose=False,
    )

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        detections.append({
            "model": name,
            "class_name": class_name,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2),
        })

    return detections


# Run models in parallel
with ThreadPoolExecutor(max_workers=2) as executor:
    futures = [
        executor.submit(run_inference, name, model)
        for name, model in models.items()
    ]

    detections = []

    for future in futures:
        detections.extend(future.result())


print(f"Total detections: {len(detections)}")

# Visualize results
colors = {
    "person": (255, 0, 0),
    "elephant": (0, 255, 0),
    "fire": (0, 0, 255),
    "smoke": (128, 128, 128),
}

for detection in detections:
    x1, y1, x2, y2 = detection["bbox"]
    class_name = detection["class_name"]
    confidence = detection["confidence"]

    color = colors.get(class_name, (255, 255, 255))
    label = f"{class_name}: {confidence:.2f}"

    cv2.rectangle(
        image, (x1, y1), (x2, y2), color, 2
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )


# Save output
image_file = Path(image_path)
output_dir = Path("images/output")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / (
    f"{image_file.stem}-parallel-result{image_file.suffix}"
)

cv2.imwrite(str(output_path), image)

print(f"Result saved to: {output_path}")
