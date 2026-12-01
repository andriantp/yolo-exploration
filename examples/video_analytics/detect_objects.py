
import cv2
from ultralytics import YOLO

def main():
    model = YOLO("yolo11s.pt")
    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Run YOLO inference
            result = model(frame, verbose=False)[0]

            # Draw detection results
            if result.boxes is not None:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = model.names[cls]

                    print(f"Detected: {name}, Confidence: {conf:.2f}")
                    
                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = f"{model.names[cls]} {conf:.2f}"

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Draw class label
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            cv2.imshow("YOLO + OpenCV", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
