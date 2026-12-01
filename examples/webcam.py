from ultralytics import YOLO

def main():
    model = YOLO("yolo11s.pt")
    try:
        model.predict(
            source=0,
            show=True,
            conf=0.5,
            imgsz=640
        )
    except KeyboardInterrupt:
        print("Detection stopped by user.")
    finally:
        print("Webcam detection finished.")
if __name__ == "__main__":
    main()
