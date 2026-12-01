
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker
from analytics.counting import ObjectCounter


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    counter = ObjectCounter()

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

            stats = counter.update(
                result,
                detector.model.names
            )

            print("Current:", stats["current"])
            print("Unique:", stats["unique"])
            print("Total Current:", stats["total_current"])
            print("Total Unique:", stats["total_unique"])
            print("-" * 40)

            cv2.imshow("Counting Test", result.plot())

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
