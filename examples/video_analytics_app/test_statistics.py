
from statistics import Statistics


def main():
    stats = Statistics()

    counting_stats = {
        "current": {
            "person": 2,
            "car": 2,
            "motorcycle": 1
        },
        "unique": {
            "person": 2,
            "car": 3,
            "motorcycle": 1
        }
    }

    line_stats = {
        "counts": {
            "IN": {
                "person": 1
            },
            "OUT": {
                "car": 1
            }
        }
    }

    stats.update(counting_stats, line_stats)
    stats.update(counting_stats, line_stats)

    stats.print_summary()


if __name__ == "__main__":
    main()
