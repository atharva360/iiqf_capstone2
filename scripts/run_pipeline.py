"""Run the whole pipeline through the agent supervisor.
  python scripts/run_pipeline.py --offline        # synthetic data, no internet
  python scripts/run_pipeline.py                  # real Yahoo Finance data
  python scripts/run_pipeline.py --until D        # stop after phase D
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.agents.workflow import Supervisor  # noqa: E402
from capstone.config import load_config  # noqa: E402
from capstone.logger import Logger  # noqa: E402


def main():
    logger = Logger("pipeline_runner", "pipeline_runner.log")
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use synthetic data")
    ap.add_argument("--until", default="H", choices=list("ABCDEFGH"))
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logger.info(f"Started (offline={a.offline}, until={a.until})")
    try:
        sup = Supervisor(load_config(a.config), offline=a.offline)
        report = sup.run_all(a.until)
    except Exception as error:
        logger.error("Pipeline runner failed", error)
        raise
    failed = [f"{result.agent} (phase {result.phase})" for result in sup.results
              if result.status == "failed"]
    if failed:
        logger.error(f"Completed with failed agents: {failed}")
    else:
        logger.info("Completed")
    for r in sup.results:
        print(f"[{r.status.upper():7}] {r.agent:24} phase {r.phase}  {r.summary}")
        for w in r.warnings:
            print(f"          ! {w}")
    for f in sup.flags:
        print("FLAG:", f)
    print("Report:", report)


if __name__ == "__main__":
    main()
