
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker
from analytics.line_counter import LineCounter


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    line_counter = LineCounter(line_y=150)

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

            stats = line_counter.update(
                result,
                detector.model.names
            )

            for crossing in stats["crossings"]:
                print(
                    f'{crossing["direction"]}: '
                    f'ID {crossing["id"]}, '
                    f'Class: {crossing["class"]}'
                )

            print("Direction Counts:", stats["counts"])
            print("Total IN:", stats["total_in"])
            print("Total OUT:", stats["total_out"])
            print("-" * 40)

            # Draw virtual line
            cv2.line(
                frame,
                (0, line_counter.line_y),
                (frame.shape[1], line_counter.line_y),
                (0, 0, 255),
                2
            )

            cv2.imshow("Line Counter Test", result.plot())

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
