"""Small shared file logger for pipeline, agent, and test-runner events."""
from __future__ import annotations

import logging
from pathlib import Path


class Logger:
    """Write concise events to a dedicated file under the project logs directory."""

    ROOT = Path(__file__).resolve().parents[2]
    _instances: dict[Path, logging.Logger] = {}

    def __init__(self, name: str, filename: str):
        self.path = (self.ROOT / "logs" / filename).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path not in self._instances:
            logger = logging.getLogger(f"capstone.file.{self.path}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            handler = logging.FileHandler(self.path, encoding="utf-8")
            handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)s | %(filename)s:%(funcName)s | %(message)s"
            ))
            logger.addHandler(handler)
            self._instances[self.path] = logger
        self._logger = self._instances[self.path]
        self.name = name

    def info(self, message: str) -> None:
        self._logger.info("[%s] %s", self.name, message, stacklevel=2)

    def warning(self, message: str) -> None:
        self._logger.warning("[%s] %s", self.name, message, stacklevel=2)

    def error(self, message: str, error: BaseException | None = None) -> None:
        if error is not None:
            tb = error.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            if tb is not None:
                frame = tb.tb_frame
                source = Path(frame.f_code.co_filename).resolve()
                try:
                    source = source.relative_to(self.ROOT)
                except ValueError:
                    pass
                owner = frame.f_locals.get("self")
                if owner is not None:
                    class_name = type(owner).__name__
                else:
                    owner = frame.f_locals.get("cls")
                    class_name = owner.__name__ if isinstance(owner, type) else None
                method = f"{class_name}.{frame.f_code.co_name}" if class_name else frame.f_code.co_name
                message = (f"{message} | origin {source}:{method} | "
                           f"{type(error).__name__}: {error}")
        self._logger.error("[%s] %s", self.name, message, stacklevel=2)

    def test_error(self, message: str, filename: str, line: int, detail: str = "") -> None:
        """Log a pytest-reported failure whose exception is no longer available."""
        message = f"{message} | origin {filename}:{line}"
        if detail:
            message = f"{message} | {detail}"
        self._logger.error("[%s] %s", self.name, message, stacklevel=2)

    def close(self) -> None:
        for handler in self._logger.handlers[:]:
            self._logger.removeHandler(handler)
            handler.close()
        self._instances.pop(self.path, None)
