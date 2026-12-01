from ultralytics import YOLO


def main():
    # Load pretrained detection model
    model = YOLO("yolo11s.pt")

    # Run object tracking
    results = model.track(
        source="videos/sample.mp4",
        tracker="bytetrack.yaml",
        conf=0.5,
        save=True,
        show=True,
        project="videos",
        name="tracking-result"
    )


if __name__ == "__main__":
    main()

