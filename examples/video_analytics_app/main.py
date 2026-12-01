
import cv2

from config import AppConfig
from detector import YOLODetector
from tracker import ObjectTracker
from visualizer import Visualizer
from video_writer import VideoWriter
from statistics import Statistics

from analytics.counting import ObjectCounter
from analytics.line_counter import LineCounter
from analytics.region_monitor import RegionMonitor


def main():
    config = AppConfig()

    # Initialize detector and tracker
    detector = YOLODetector(config.model)

    tracker = ObjectTracker(
        model=detector.model,
        tracker=config.tracker
    )

    # Initialize analytics modules
    counter = (
        ObjectCounter()
        if config.enable_counting
        else None
    )

    line_counter = (
        LineCounter(config.line_y)
        if config.enable_line_counter
        else None
    )

    region_monitor = (
        RegionMonitor(config.region)
        if config.enable_region_monitor
        else None
    )

    # Initialize supporting components
    visualizer = Visualizer()
    statistics = Statistics()

    # Initialize video input
    cap = cv2.VideoCapture(config.source)

    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    # Initialize video output
    writer = None

    if config.save:
        writer = VideoWriter(
            output=config.output,
            fps=fps,
            width=width,
            height=height
        )

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Detection and tracking
            result = tracker.track(
                frame,
                confidence=config.confidence,
                image_size=config.image_size
            )

            # Object counting
            counting_stats = None

            if counter:
                counting_stats = counter.update(
                    result,
                    detector.model.names
                )

            # Direction counting
            line_stats = None

            if line_counter:
                line_stats = line_counter.update(
                    result,
                    detector.model.names
                )

            # Region monitoring
            region_stats = None

            if region_monitor:
                region_stats = region_monitor.update(
                    result,
                    detector.model.names
                )

            # Update application statistics
            statistics.update(
                counting_stats=counting_stats,
                line_stats=line_stats
            )

            # Draw detections
            visualizer.draw_detections(
                frame,
                result,
                detector.model.names
            )

            # Prepare analytics overlay
            display_counts = {}

            if counting_stats:
                display_counts.update({
                    f"Current {name}": count
                    for name, count in counting_stats["current"].items()
                })

            if line_stats:
                display_counts["IN"] = line_stats["total_in"]
                display_counts["OUT"] = line_stats["total_out"]

            if region_stats:
                display_counts.update({
                    f"Region {name}": count
                    for name, count in region_stats["current"].items()
                })

            # Draw analytics
            if display_counts:
                visualizer.draw_counts(
                    frame,
                    display_counts,
                    title="Video Analytics"
                )

            if counting_stats:
                visualizer.draw_total(
                    frame,
                    counting_stats["total_unique"],
                    label="Unique Objects"
                )

            if line_counter:
                visualizer.draw_line(
                    frame,
                    line_counter.line_y
                )

            if region_monitor:
                visualizer.draw_region(
                    frame,
                    region_monitor.region
                )

            # Save processed frame
            if writer:
                writer.write(frame)

            # Display processed frame
            if config.show:
                cv2.imshow("YOLO Video Analytics", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()

        if writer:
            writer.release()

        cv2.destroyAllWindows()

    # Print final statistics
    statistics.print_summary()

    if line_counter:
        print("\nLine Counter:")
        print(f"IN: {line_stats['total_in'] if line_stats else 0}")
        print(f"OUT: {line_stats['total_out'] if line_stats else 0}")

    if region_monitor:
        print("\nRegion Monitor:")
        for name, object_ids in region_monitor.unique_objects.items():
            print(f"  {name}: {len(object_ids)}")

    if writer:
        print(f"\nVideo saved: {config.output}")


if __name__ == "__main__":
    main()
