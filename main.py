from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from capstone.logger import Logger


def main():
    logger = Logger("main", "main.log")
    logger.info("Started")
    try:
        print("Hello from capstone2!")
    except Exception as error:
        logger.error("Main failed", error)
        raise
    logger.info("Completed")


if __name__ == "__main__":
    main()
