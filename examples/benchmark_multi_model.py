
import argparse
import time

import cv2
from ultralytics import YOLO


parser = argparse.ArgumentParser(
    description="Multi-Model Inference Benchmark"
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
benchmark_results = {}

for name, model in models.items():
    print(f"\nBenchmarking: {name}")

    # Warm-up
    model.predict(
        source=image,
        conf=0.5,
        verbose=False,
    )

    times = []

    for i in range(iterations):
        start = time.perf_counter()

        results = model.predict(
            source=image,
            conf=0.5,
            verbose=False,
        )

        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

        print(
            f"Iteration {i + 1}: {times[-1]:.2f} ms"
        )

    benchmark_results[name] = times

print("\nBenchmark Summary:")

total_average = 0

for name, times in benchmark_results.items():
    avg = sum(times) / len(times)
    minimum = min(times)
    maximum = max(times)

    total_average += avg

    print(f"\n{name}")
    print(f"Average: {avg:.2f} ms")
    print(f"Minimum: {minimum:.2f} ms")
    print(f"Maximum: {maximum:.2f} ms")

print(f"\nTotal average: {total_average:.2f} ms")
