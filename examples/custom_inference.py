from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/custom/helmet-mini/weights/best.pt"
)

results = model.predict(
    source="images/sample.png",
    conf=0.25,
    save=True
)

for result in results:
    print(result.boxes)