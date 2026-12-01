from ultralytics import YOLO

def main():
    model = YOLO("yolo11s-cls.pt")

    results = model("images/sample.png")

    results[0].show()
    results[0].save(filename="images/classification-result.jpg")

    # result = results[0]
    # class_id = result.probs.top1
    # confidence = result.probs.top1conf
    # print(f"Prediction: {model.names[class_id]}")
    # print(f"Score: {confidence:.2f}")

if __name__ == "__main__":
    main()