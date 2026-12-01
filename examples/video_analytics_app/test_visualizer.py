
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker
from visualizer import Visualizer
from analytics.counting import ObjectCounter


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    counter = ObjectCounter()
    visualizer = Visualizer()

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

            visualizer.draw_detections(
                frame, result, detector.model.names
            )

            visualizer.draw_counts(
                frame, stats["current"], "Current Objects"
            )

            visualizer.draw_total(
                frame, stats["total_unique"], "Unique Objects"
            )

            cv2.imshow("Visualizer Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
