
from ultralytics import YOLO


def main():
    # Load pretrained segmentation model
    model = YOLO("yolo11s-seg.pt")

    # Run segmentation
    results = model("images/sample.png")

    # Display and save result
    results[0].show()
    results[0].save(filename="images/segmentation-result.jpg")

    # Visualizing masks and polygons
    result = results[0]

    if result.masks is not None:
        print("Number of masks:", len(result.masks.data))

        for i, polygon in enumerate(result.masks.xy):
            cls = int(result.boxes.cls[i])
            confidence = float(result.boxes.conf[i])

            print(
                f"Mask {i}: "
                f"{model.names[cls]}, "
                f"Confidence: {confidence:.2f}, "
                f"Points: {len(polygon)}"
            )


if __name__ == "__main__":
    main()
