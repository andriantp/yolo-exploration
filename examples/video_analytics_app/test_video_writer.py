
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker
from visualizer import Visualizer
from video_writer import VideoWriter


def main():
    config = AppConfig()

    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    visualizer = Visualizer()

    cap = cv2.VideoCapture(config.source)

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = VideoWriter(
        output=config.output,
        fps=fps,
        width=width,
        height=height
    )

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

            visualizer.draw_detections(
                frame,
                result,
                detector.model.names
            )

            writer.write(frame)

            if config.show:
                cv2.imshow("Video Writer Test", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Video saved: {config.output}")


if __name__ == "__main__":
    main()
