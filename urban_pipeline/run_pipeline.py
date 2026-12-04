import argparse
from pathlib import Path

from pipeline_framework_library import PipelineRunner, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(str(config_path))
    PipelineRunner(config).run(force=args.force)


if __name__ == "__main__":
    main()

