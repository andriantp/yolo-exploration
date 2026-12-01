
from ultralytics import YOLO

models = {
    # "Elephant": "models/elephant.pt",
    "Elephant": "models/animal.pt",
    "Fire & Smoke": "models/fire-smoke.pt",
    "Person": "models/yolo11s.pt",
}

for name, path in models.items():
    print(f"\nLoading {name} model...")

    model = YOLO(path)

    print(f"Model: {name}")
    print(f"Task: {model.task}")
    print(f"Classes: {model.names}")
