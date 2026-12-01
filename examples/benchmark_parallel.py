
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
from ultralytics import YOLO


parser = argparse.ArgumentParser(
    description="Parallel Multi-Model Inference Benchmark"
)
parser.add_argument("image", help="Path to input image")
args = parser.parse_args()

image = cv2.imread(args.image)

if image is None:
    raise ValueError(f"Failed to read image: {args.image}")

models = {
    "Fire & Smoke": YOLO("models/fire-smoke.pt"),
    "General": YOLO("models/yolo11s.pt"),
}

iterations = 5


def run_inference(name, model):
    start = time.perf_counter()

    results = model.predict(
        source=image,
        conf=0.5,
        verbose=False,
    )

    elapsed = time.perf_counter() - start

    return {
        "name": name,
        "time": elapsed * 1000,
        "detections": len(results[0].boxes),
    }


# Warm-up
print("Warming up models...")

with ThreadPoolExecutor(max_workers=2) as executor:
    futures = [
        executor.submit(run_inference, name, model)
        for name, model in models.items()
    ]

    for future in futures:
        future.result()


# Parallel benchmark
parallel_times = []

print("\nParallel Benchmark:")

with ThreadPoolExecutor(max_workers=2) as executor:
    for i in range(iterations):
        start = time.perf_counter()

        futures = [
            executor.submit(run_inference, name, model)
            for name, model in models.items()
        ]

        results = [future.result() for future in futures]

        elapsed = (time.perf_counter() - start) * 1000
        parallel_times.append(elapsed)

        print(f"\nIteration {i + 1}: {elapsed:.2f} ms")

        for result in results:
            print(
                f"{result['name']}: "
                f"{result['time']:.2f} ms, "
                f"{result['detections']} objects"
            )


average = sum(parallel_times) / len(parallel_times)

print("\nParallel Benchmark Summary:")
print(f"Average: {average:.2f} ms")
print(f"Minimum: {min(parallel_times):.2f} ms")
print(f"Maximum: {max(parallel_times):.2f} ms")
