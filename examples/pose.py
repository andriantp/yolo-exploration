
from ultralytics import YOLO


def main():
    # Load pretrained pose model
    model = YOLO("yolo11s-pose.pt")

    # Run pose estimation
    results = model("images/sample.png")

    # Display and save result
    results[0].show()
    results[0].save(filename="images/pose-result.jpg")

    # Accessing and Understanding Keypoint Coordinates
    result = results[0]
    if result.keypoints is not None:
        for person_idx, person in enumerate(result.keypoints.data):
            print(f"Person {person_idx}")
            for point_idx, point in enumerate(person):
                x, y, confidence = point.tolist()
                print(
                    f"Keypoint {point_idx}: "
                    f"X={x:.2f}, Y={y:.2f}, "
                    f"Confidence={confidence:.2f}"
                )

if __name__ == "__main__":
    main()
