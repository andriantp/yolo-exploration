
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect(self, frame, confidence: float = 0.5, image_size: int = 640):
        result = self.model.predict(
            source=frame,
            conf=confidence,
            imgsz=image_size,
            verbose=False
        )

        return result[0]
