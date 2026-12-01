
from ultralytics import YOLO

def main():
    # Load pretrained model
    # model = YOLO("yolo11n.pt")
    model = YOLO("yolo11s.pt")

    # Run object detection
    # results = model("images/sample.png")

    # Run inference with custom parameters
    # results = model(
    #     "images/sample.png",
    #     # conf=0.5,
    #     conf=0.8,
    #     iou=0.45,
    #     imgsz=640
    # )

    # Run inference with class filtering and max detections
    # results = model(
    #     "images/sample.png",
    #     classes=[0, 2, 3],
    #     max_det=5
    # )

    # Run inference on a video file and save the results
    results = model.predict(
        source="videos/sample.mp4",
        save=True,
        project="videos",
        name="detection-result"
    )

    # Display and save detection results
    # for result in results:
    #     # result.show()
    #     # result.save(filename="images/result-sample.png")
    #     results[0].save(filename="images/parameter-result.jpg")

    # Read detection information
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()

            print(f"Class: {model.names[cls]}")
            print(f"Confidence: {confidence:.2f}")
            print(f"Bounding Box: {coordinates}")
            print("-" * 30)

if __name__ == "__main__":
    main()
