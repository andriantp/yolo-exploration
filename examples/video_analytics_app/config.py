
from dataclasses import dataclass, field


@dataclass
class AppConfig:
    # Model configuration
    model: str = "yolo11s.pt"
    confidence: float = 0.5
    image_size: int = 640

    # Video configuration
    source: str = "videos/sample.mp4"

    # Tracking configuration
    tracker: str = "bytetrack.yaml"

    # Analytics configuration
    enable_counting: bool = True
    enable_line_counter: bool = True
    enable_region_monitor: bool = True

    line_y: int = 150

    region: list = field(default_factory=lambda: [
        (100, 80),
        (450, 80),
        (500, 250),
        (80, 250)
    ])

    # Output configuration
    show: bool = True
    save: bool = True
    output: str = "videos/app-result.mp4"
