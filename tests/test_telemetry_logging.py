"""Python logging is bridged to the OpenTelemetry LoggerProvider, each record exported once."""

from __future__ import annotations

import logging

import pytest
from opentelemetry._logs import get_logger_provider, set_logger_provider
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

from tuft.telemetry import provider


try:  # opentelemetry-sdk >= 1.39
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
except ImportError:
    from opentelemetry.sdk._logs.export import (
        InMemoryLogExporter as InMemoryLogRecordExporter,  # type: ignore[attr-defined]
    )


@pytest.fixture
def exported_logs():
    """Collect what reaches the global LoggerProvider; undo the logging integration afterwards."""
    exporter = InMemoryLogRecordExporter()
    logger_provider = get_logger_provider()
    if not isinstance(logger_provider, LoggerProvider):
        logger_provider = LoggerProvider()
        set_logger_provider(logger_provider)
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))

    root = logging.getLogger()
    handlers_before = list(root.handlers)
    yield exporter
    LoggingInstrumentor().uninstrument()
    for handler in root.handlers[:]:
        if handler not in handlers_before:
            root.removeHandler(handler)
    exporter.shutdown()


def test_python_logs_are_exported_once(exported_logs):
    provider._configure_logging_integration()

    logging.getLogger("tuft.test_telemetry_logging").warning("checkpoint saved")

    bodies = [log.log_record.body for log in exported_logs.get_finished_logs()]
    assert bodies.count("checkpoint saved") == 1
