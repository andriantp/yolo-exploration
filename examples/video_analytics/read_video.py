
import cv2

def main():
    cap = cv2.VideoCapture("videos/sample.mp4")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    try:
        # Read frame at index 10
        cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Failed to read frame")

        # Original frame
        original = frame

        # Resize: reduce dimensions by 50%
        resized = cv2.resize(
            frame,
            None,
            fx=0.5,
            fy=0.5
        )

        # Crop: select a specific region
        cropped = frame[50:250, 100:450]

        # Grayscale: convert to black and white
        grayscale = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Display results
        cv2.imshow("Original", original)
        cv2.imshow("Resized", resized)
        cv2.imshow("Cropped", cropped)
        cv2.imshow("Grayscale", grayscale)

        cv2.waitKey(0)

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
