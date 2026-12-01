
import cv2
from ultralytics import YOLO
from collections import Counter, defaultdict
import numpy as np


def main():
    model = YOLO("yolo11s.pt")

    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    # Define monitoring region
    region = np.array([
        (100, 80),
        (450, 80),
        (500, 250),
        (80, 250)
    ], dtype=np.int32)

    # Store unique object IDs by class
    unique_objects = defaultdict(set)

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.5,
                verbose=False
            )[0]

            # Count objects currently inside region
            current_counts = Counter()

            if result.boxes is not None:
                for box in result.boxes:
                    if box.id is None:
                        continue

                    object_id = int(box.id[0])
                    cls = int(box.cls[0])
                    name = model.names[cls]

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Check whether object is inside region
                    inside = cv2.pointPolygonTest(
                        region,
                        (float(center_x), float(center_y)),
                        False
                    ) >= 0

                    if inside:
                        current_counts[name] += 1
                        unique_objects[name].add(object_id)

                    color = (0, 255, 0) if inside else (128, 128, 128)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        4,
                        color,
                        -1
                    )

                    label = f"ID:{object_id} {name}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )

            # Draw monitoring region
            cv2.polylines(
                frame,
                [region],
                True,
                (255, 0, 0),
                2
            )

            # Display current object statistics
            y = 30

            cv2.putText(
                frame,
                "Objects Inside Region:",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            y += 30

            for name, count in current_counts.items():
                cv2.putText(
                    frame,
                    f"{name}: {count}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )
                y += 25

            total = sum(current_counts.values())

            cv2.putText(
                frame,
                f"Total Inside: {total}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow("Region Monitoring", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Print unique object summary
    print("\nUnique Objects Entered Region:")

    unique_total = 0

    for name, object_ids in unique_objects.items():
        count = len(object_ids)
        unique_total += count

        print(f"  {name}: {count}")

    print(f"Total Unique Objects: {unique_total}")


if __name__ == "__main__":
    main()
