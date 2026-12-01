
import cv2


class VideoWriter:
    def __init__(self, output: str, fps: float, width: int, height: int):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            output,
            fourcc,
            fps,
            (width, height)
        )

        if not self.writer.isOpened():
            raise RuntimeError("Failed to initialize video writer")

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
