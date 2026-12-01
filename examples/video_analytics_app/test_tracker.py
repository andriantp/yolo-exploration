
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    cap = cv2.VideoCapture(config.source)

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            result = tracker.track(
                frame,
                confidence=config.confidence,
                image_size=config.image_size
            )

            if result.boxes is not None:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = detector.model.names[cls]

                    object_id = (
                        int(box.id[0])
                        if box.id is not None
                        else None
                    )

                    print(
                        f"ID: {object_id}, "
                        f"Class: {name}, "
                        f"Confidence: {conf:.2f}"
                    )

            cv2.imshow("Object Tracking", result.plot())

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
