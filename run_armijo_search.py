"""Run the progressive Armijo search from a source checkout."""

from pathlib import Path
import sys


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from recommendation_system.tuning.tune_armijo_progressive import main as run

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
