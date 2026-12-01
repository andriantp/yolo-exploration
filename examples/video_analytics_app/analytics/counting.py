
from collections import Counter, defaultdict


class ObjectCounter:
    def __init__(self):
        self.unique_objects = defaultdict(set)

    def update(self, result, names):
        current_counts = Counter()

        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0])
                name = names[cls]

                object_id = (
                    int(box.id[0])
                    if box.id is not None
                    else None
                )

                current_counts[name] += 1

                if object_id is not None:
                    self.unique_objects[name].add(object_id)

        return {
            "current": dict(current_counts),
            "unique": {
                name: len(object_ids)
                for name, object_ids in self.unique_objects.items()
            },
            "total_current": sum(current_counts.values()),
            "total_unique": sum(
                len(object_ids)
                for object_ids in self.unique_objects.values()
            )
        }
