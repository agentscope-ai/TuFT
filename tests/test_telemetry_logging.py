"""Python logging is bridged to the OpenTelemetry LoggerProvider, each record exported once."""

from __future__ import annotations

import logging

import pytest
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.util._once import Once

from tuft.telemetry import provider


try:  # opentelemetry-api >= 1.46 keeps the global LoggerProvider here
    from opentelemetry.logs import _internal as _logs_internal
except ImportError:
    from opentelemetry._logs import _internal as _logs_internal  # type: ignore[no-redef]

try:  # opentelemetry-sdk >= 1.39
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
except ImportError:
    from opentelemetry.sdk._logs.export import (
        InMemoryLogExporter as InMemoryLogRecordExporter,  # type: ignore[attr-defined]
    )


@pytest.fixture
def exported_logs(monkeypatch):
    """Collect what reaches the global LoggerProvider; restore the globals afterwards.

    The provider is swapped in for this test only, so a later init_telemetry() in the same
    process can still install its own. It has to be the global one: since
    opentelemetry-instrumentation-logging 0.61b0 the instrumentor's handler exports there.
    """
    exporter = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    monkeypatch.setattr(_logs_internal, "_LOGGER_PROVIDER", logger_provider)
    monkeypatch.setattr(_logs_internal, "_LOGGER_PROVIDER_SET_ONCE", Once())

    root = logging.getLogger()
    handlers_before = list(root.handlers)
    yield exporter
    LoggingInstrumentor().uninstrument()
    for handler in root.handlers[:]:
        if handler not in handlers_before:
            root.removeHandler(handler)
    logger_provider.shutdown()


def test_python_logs_are_exported_once(exported_logs):
    provider._configure_logging_integration()

    logging.getLogger("tuft.test_telemetry_logging").warning("checkpoint saved")

    bodies = [log.log_record.body for log in exported_logs.get_finished_logs()]
    assert bodies.count("checkpoint saved") == 1
