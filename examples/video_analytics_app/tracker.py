
class ObjectTracker:
    def __init__(self, model, tracker: str):
        self.model = model
        self.tracker = tracker

    def track(
        self,
        frame,
        confidence: float,
        image_size: int
    ):
        result = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            conf=confidence,
            imgsz=image_size,
            verbose=False
        )

        return result[0]
