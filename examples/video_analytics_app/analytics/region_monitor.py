
import cv2
import numpy as np
from collections import Counter, defaultdict


class RegionMonitor:
    def __init__(self, region):
        self.region = np.array(region, dtype=np.int32)
        self.unique_objects = defaultdict(set)

    def update(self, result, names):
        current_counts = Counter()
        inside_objects = []

        if result.boxes is not None:
            for box in result.boxes:
                if box.id is None:
                    continue

                object_id = int(box.id[0])
                cls = int(box.cls[0])
                name = names[cls]

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                inside = cv2.pointPolygonTest(
                    self.region,
                    (float(center_x), float(center_y)),
                    False
                ) >= 0

                if inside:
                    current_counts[name] += 1
                    self.unique_objects[name].add(object_id)

                    inside_objects.append({
                        "id": object_id,
                        "class": name
                    })

        unique_counts = {
            name: len(object_ids)
            for name, object_ids in self.unique_objects.items()
        }

        return {
            "inside_objects": inside_objects,
            "current": dict(current_counts),
            "unique": unique_counts,
            "total_current": sum(current_counts.values()),
            "total_unique": sum(unique_counts.values())
        }
