
import cv2


class Visualizer:
    def draw_detections(self, frame, result, names):
        if result.boxes is None:
            return frame

        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = names[cls]

            object_id = (
                int(box.id[0])
                if box.id is not None
                else None
            )

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            label = f"ID:{object_id} {name} {conf:.2f}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return frame

    def draw_line(self, frame, line_y):
        cv2.line(
            frame,
            (0, line_y),
            (frame.shape[1], line_y),
            (0, 0, 255),
            2
        )

        return frame

    def draw_region(self, frame, region):
        cv2.polylines(
            frame,
            [region],
            True,
            (255, 0, 0),
            2
        )

        return frame

    def draw_counts(self, frame, stats, title="Object Count"):
        y = 30

        cv2.putText(
            frame,
            title,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        y += 30

        for name, count in stats.items():
            cv2.putText(
                frame,
                f"{name}: {count}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            y += 25

        return frame

    def draw_total(self, frame, total, label="Total Objects"):
        cv2.putText(
            frame,
            f"{label}: {total}",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

        return frame
