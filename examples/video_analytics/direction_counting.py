
import cv2
from ultralytics import YOLO
from collections import defaultdict


def main():
    model = YOLO("yolo11s.pt")
    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    line_y = 150

    previous_positions = {}
    counted_ids = set()

    direction_counts = {
        "IN": defaultdict(int),
        "OUT": defaultdict(int)
    }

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

                    if object_id in previous_positions:
                        previous_y = previous_positions[object_id]

                        if object_id not in counted_ids:
                            direction = None

                            if previous_y < line_y and center_y >= line_y:
                                direction = "IN"

                            elif previous_y > line_y and center_y <= line_y:
                                direction = "OUT"

                            if direction is not None:
                                direction_counts[direction][name] += 1
                                counted_ids.add(object_id)

                                print(
                                    f"{direction}: "
                                    f"ID {object_id}, "
                                    f"Class: {name}"
                                )

                    previous_positions[object_id] = center_y

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        4,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        f"ID:{object_id} {name}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

            # Draw virtual line
            cv2.line(
                frame,
                (0, line_y),
                (frame.shape[1], line_y),
                (0, 0, 255),
                2
            )

            # Display statistics
            y = 30

            for direction in ("IN", "OUT"):
                total = sum(direction_counts[direction].values())

                cv2.putText(
                    frame,
                    f"{direction}: {total}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if direction == "IN" else (255, 0, 0),
                    2
                )

                y += 30

            cv2.imshow("Direction Counting", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Print final analytics
    print("\nDirection Analytics:")

    for direction in ("IN", "OUT"):
        print(f"\n{direction}:")

        total = 0

        for name, count in direction_counts[direction].items():
            print(f"  {name}: {count}")
            total += count

        print(f"  Total {direction}: {total}")

    total_crossings = sum(
        sum(counts.values())
        for counts in direction_counts.values()
    )

    print(f"\nTotal Crossings: {total_crossings}")


if __name__ == "__main__":
    main()
