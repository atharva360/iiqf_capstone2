import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data.clean import build_panel  # noqa: E402
from capstone.logger import Logger  # noqa: E402
from capstone.data.synthetic import make_synthetic_frames  # noqa: E402


_test_logger = Logger("test_runner", "test_runner.log")


def pytest_sessionstart(session):
    _test_logger.info("Test run started")


def pytest_runtest_logreport(report):
    if report.failed:
        crash = getattr(report.longrepr, "reprcrash", None)
        if crash:
            _test_logger.test_error(
                f"Test failed: {report.nodeid}", crash.path, crash.lineno, crash.message
            )
        else:
            _test_logger.error(f"Test failed: {report.nodeid} ({report.when})")
    elif report.when == "call" and report.passed:
        _test_logger.info(f"Test passed: {report.nodeid}")
    elif report.when == "call" and report.skipped:
        _test_logger.info(f"Test skipped: {report.nodeid}")


def pytest_sessionfinish(session, exitstatus):
    _test_logger.info(f"Test run completed (exit status={exitstatus})")


@pytest.fixture(scope="session")
def panel():
    raw, _ = make_synthetic_frames(["A.NS", "B.NS", "C.NS", "D.NS"], "2020-01-01", "2024-12-31")
    _, p, _ = build_panel(raw)
    return p
