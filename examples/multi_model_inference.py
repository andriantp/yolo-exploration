
from ultralytics import YOLO

image_path = "images/human-fire-smoke.png"

models = {
    "Fire & Smoke": YOLO("models/fire-smoke.pt"),
    "General": YOLO("models/yolo11s.pt"),
}

for name, model in models.items():
    print(f"\nRunning [{name}] on {image_path}")

    results = model.predict(
        source=image_path,
        conf=0.5,
        verbose=False,
    )

    result = results[0]

    print(f"Detected objects: {len(result.boxes)}")

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(f"- {class_name}: {confidence:.2f}")

    result.show()
