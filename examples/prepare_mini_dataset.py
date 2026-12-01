# python examples/prepare_mini_dataset.py
import random
import shutil
from pathlib import Path

SOURCE = Path(
    "helmet-detection-dataset/datasetmodelloscelto/dataset10kadjusted"
)

DEST = Path("datasets/helmet-mini")

SPLITS = {
    "train": 200,
    "val": 50,
    "test": 50,
}

random.seed(42)

for split, limit in SPLITS.items():
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    output_images = DEST / split / "images"
    output_labels = DEST / split / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = [
        image for image in image_dir.iterdir()
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and (label_dir / f"{image.stem}.txt").exists()
    ]

    selected = random.sample(images, min(limit, len(images)))

    for image in selected:
        label = label_dir / f"{image.stem}.txt"

        shutil.copy2(image, output_images / image.name)
        shutil.copy2(label, output_labels / label.name)

    print(f"{split}: {len(selected)} images copied")

print("Mini dataset created.")
