
from collections import Counter


class Statistics:
    def __init__(self):
        self.total_frames = 0
        self.total_detections = Counter()
        self.unique_objects = {}
        self.direction_counts = {
            "IN": Counter(),
            "OUT": Counter()
        }

    def update(self, counting_stats=None, line_stats=None):
        self.total_frames += 1

        if counting_stats:
            self.unique_objects = counting_stats["unique"]

            for name, count in counting_stats["current"].items():
                self.total_detections[name] += count

        if line_stats:
            for direction, counts in line_stats["counts"].items():
                for name, count in counts.items():
                    self.direction_counts[direction][name] = count

    def summary(self):
        return {
            "total_frames": self.total_frames,
            "total_detections": dict(self.total_detections),
            "total_unique": sum(self.unique_objects.values()),
            "unique_objects": self.unique_objects,
            "direction_counts": {
                direction: dict(counts)
                for direction, counts in self.direction_counts.items()
            },
            "total_in": sum(self.direction_counts["IN"].values()),
            "total_out": sum(self.direction_counts["OUT"].values())
        }

    def print_summary(self):
        stats = self.summary()

        print("\nVideo Analytics Summary")
        print("=" * 40)

        print(f"Total Frames: {stats['total_frames']}")

        print("\nTotal Detections:")
        for name, count in stats["total_detections"].items():
            print(f"  {name}: {count}")

        print("\nUnique Objects:")
        for name, count in stats["unique_objects"].items():
            print(f"  {name}: {count}")

        print(f"Total Unique Objects: {stats['total_unique']}")

        print("\nDirection Counts:")
        for direction, counts in stats["direction_counts"].items():
            print(f"  {direction}:")
            for name, count in counts.items():
                print(f"    {name}: {count}")

        print(f"\nTotal IN: {stats['total_in']}")
        print(f"Total OUT: {stats['total_out']}")
        print("=" * 40)
