
from collections import defaultdict


class LineCounter:
    def __init__(self, line_y: int):
        self.line_y = line_y

        self.previous_positions = {}
        self.counted_ids = set()

        self.direction_counts = {
            "IN": defaultdict(int),
            "OUT": defaultdict(int)
        }

    def update(self, result, names):
        crossings = []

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

                center_y = (y1 + y2) // 2

                if object_id in self.previous_positions:
                    previous_y = self.previous_positions[object_id]

                    if object_id not in self.counted_ids:
                        direction = None

                        if previous_y < self.line_y and center_y >= self.line_y:
                            direction = "IN"

                        elif previous_y > self.line_y and center_y <= self.line_y:
                            direction = "OUT"

                        if direction is not None:
                            self.direction_counts[direction][name] += 1
                            self.counted_ids.add(object_id)

                            crossings.append({
                                "id": object_id,
                                "class": name,
                                "direction": direction
                            })

                self.previous_positions[object_id] = center_y

        return {
            "crossings": crossings,
            "counts": {
                direction: dict(counts)
                for direction, counts in self.direction_counts.items()
            },
            "total_in": sum(self.direction_counts["IN"].values()),
            "total_out": sum(self.direction_counts["OUT"].values())
        }
