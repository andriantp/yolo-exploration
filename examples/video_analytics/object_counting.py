
import cv2
from ultralytics import YOLO
from collections import Counter, defaultdict


def main():
    model = YOLO("yolo11s.pt")
    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    # Store unique object IDs by class
    unique_objects = defaultdict(set)

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Run object tracking
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.5,
                verbose=False
            )[0]

            counts = Counter()

            if result.boxes is not None:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = model.names[cls]

                    object_id = (
                        int(box.id[0])
                        if box.id is not None
                        else None
                    )

                    # Store unique object IDs
                    if object_id is not None:
                        unique_objects[name].add(object_id)

                    counts[name] += 1

                    # Get bounding box coordinates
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

                    print(
                        f"ID: {object_id}, "
                        f"Class: {name}, "
                        f"Confidence: {conf:.2f}"
                    )

            # Current frame statistics
            total = sum(counts.values())

            print("Object Count:")

            for name, count in counts.items():
                print(f"  {name}: {count}")

            print(f"Total Objects: {total}")

            # Unique object statistics
            print("Unique Objects:")

            unique_total = 0

            for name, object_ids in unique_objects.items():
                count = len(object_ids)
                unique_total += count

                print(f"  {name}: {count}")

            print(f"Total Unique Objects: {unique_total}")
            print("-" * 40)

            # Display current frame statistics
            y = 30

            for name, count in counts.items():
                cv2.putText(
                    frame,
                    f"{name}: {count}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                y += 30

            cv2.putText(
                frame,
                f"Total Objects: {total}",
                (10, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.imshow("Video Analytics", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
