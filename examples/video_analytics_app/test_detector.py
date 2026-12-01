import cv2

from config import AppConfig
from detector import YOLODetector


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    cap = cv2.VideoCapture(config.source)

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    try:
        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Failed to read frame")

        result = detector.detect(
            frame,
            confidence=config.confidence,
            image_size=config.image_size
        )

        print(f"Detected Objects: {len(result.boxes)}")

        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = detector.model.names[cls]

            print(f"Class: {name}, Confidence: {conf:.2f}")

        cv2.imshow("Detector Test", result.plot())
        cv2.waitKey(0)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()