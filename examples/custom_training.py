# python examples/custom_training.py

# from ultralytics import YOLO

# def main():
#     model = YOLO("yolo11s.pt")

#     model.train(
#         data="data.yaml",
#         epochs=10,
#         batch=4,
#         imgsz=416,
#         device="cpu",
#         workers=2,
#         project="runs/custom",
#         name="helmet-detection"
#     )

# if __name__ == "__main__":
#     main()


from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="data-mini.yaml",
    epochs=2,
    batch=4,
    imgsz=320,
    device="cpu",
    workers=2,
    project="runs/custom",
    name="helmet-mini"
)

