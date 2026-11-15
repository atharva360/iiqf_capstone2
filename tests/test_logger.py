from capstone.logger import Logger


def test_logger_writes_events_and_exception_origin(tmp_path):
    logger = Logger("test_component", str(tmp_path / "component.log"))
    logger.info("Started")

    class FailingComponent:
        def fail(self):
            raise ValueError("invalid input")

    try:
        FailingComponent().fail()
    except ValueError as error:
        logger.error("Failed", error)

    contents = logger.path.read_text(encoding="utf-8")
    assert "INFO" in contents and "Started" in contents
    assert "ERROR" in contents and "test_logger.py:FailingComponent.fail" in contents
    assert "ValueError: invalid input" in contents
    logger.close()
