# python -m pip install huggingface_hub
# python examples/download_models.py

from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download


models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

models = [
    # {
    #     "repo_id": "iamhelitha/EleFind-yolo11-elephant",
    #     "filename": "best.pt",
    #     "output": "elephant.pt",
    # },
    # {
    #     "repo_id": "rabahdev/fire-smoke-yolov8n",
    #     "filename": "best.pt",
    #     "output": "fire-smoke.pt",
    # },
    {
        "repo_id": "bsgcasa/yolov8-animal-detector",
        "filename": "best.pt",
        "output": "animal.pt",
    }
]

for item in models:
    print(f"Downloading {item['repo_id']}...")

    downloaded = hf_hub_download(
        repo_id=item["repo_id"],
        filename=item["filename"],
        repo_type="model",
    )

    destination = models_dir / item["output"]
    shutil.copy2(downloaded, destination)

    print(f"Saved: {destination}")

print("All models downloaded successfully.")
