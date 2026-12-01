
import cv2
from ultralytics import YOLO
from collections import Counter, defaultdict


def main():
    model = YOLO("yolo11s.pt")

    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    # Read video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        "videos/analytics-result.mp4",
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize video writer")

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

            # Calculate current object count
            total = sum(counts.values())

            # Display current frame statistics
            y = 30

            cv2.putText(
                frame,
                "Current Objects:",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            y += 30

            for name, count in counts.items():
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

            cv2.putText(
                frame,
                f"Total Objects: {total}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            # Display unique object statistics
            unique_total = sum(
                len(object_ids)
                for object_ids in unique_objects.values()
            )

            y += 35

            cv2.putText(
                frame,
                "Unique Objects:",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            y += 30

            for name, object_ids in unique_objects.items():
                cv2.putText(
                    frame,
                    f"{name}: {len(object_ids)}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )
                y += 25

            cv2.putText(
                frame,
                f"Total Unique: {unique_total}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            # Write annotated frame to output video
            writer.write(frame)

            # Display processed frame
            cv2.imshow("Video Analytics", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print("Video analytics completed.")
    print("Output: videos/analytics-result.mp4")

    print("\nUnique Object Summary:")

    for name, object_ids in unique_objects.items():
        print(f"  {name}: {len(object_ids)}")

    print(f"Total Unique Objects: {unique_total}")


if __name__ == "__main__":
    main()
