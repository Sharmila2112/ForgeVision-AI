import json
import logging
import sys

from app.core.logging import JsonFormatter


def _record(message: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="forgevision.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_formatter_emits_single_line_json_with_structured_fields() -> None:
    line = JsonFormatter().format(_record("inspection stored", inspection_id=42))

    assert "\n" not in line
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "forgevision.test"
    assert payload["message"] == "inspection stored"
    assert payload["inspection_id"] == 42
    assert payload["timestamp"].endswith("+00:00")


def test_standard_attributes_are_not_duplicated_into_payload() -> None:
    payload = json.loads(JsonFormatter().format(_record("plain")))

    assert set(payload) == {"timestamp", "level", "logger", "message"}


def test_exception_info_is_included() -> None:
    try:
        raise ValueError("bad threshold")
    except ValueError:
        exc_info = sys.exc_info()

    record = _record("failed")
    record.exc_info = exc_info
    payload = json.loads(JsonFormatter().format(record))

    assert "ValueError: bad threshold" in payload["exception"]
