"""Polite-use configuration read from the gitignored ``.env`` at checkout root.

odessa_tool has no settings file, so odessa_mcp owns config persistence. The
contact is operator input stored only in the gitignored ``.env``
(``ODESSA_CONTACT``); it is never auto-filled from account data. A missing or
empty contact yields ``contact == ""``, the refusal signal the tool layer
consumes to make no live network request.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ENV_VAR = "ODESSA_CONTACT"
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

DEFAULT_REQUEST_DELAY_SECONDS = 1.0
DEFAULT_MAX_REQUESTS = 100


@dataclass
class Config:
    """Per-call polite-use settings; ``contact == ""`` means refuse live work."""

    contact: str = ""
    request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS
    max_requests: int = DEFAULT_MAX_REQUESTS


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse simple ``KEY=VALUE`` dotenv lines; a missing file reads as empty."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, _, value = stripped.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_config() -> Config:
    """Return the polite-use settings, reading the contact from the repo ``.env``."""
    values = _read_dotenv(ENV_PATH)
    return Config(
        contact=values.get(ENV_VAR, ""),
        request_delay_seconds=DEFAULT_REQUEST_DELAY_SECONDS,
        max_requests=DEFAULT_MAX_REQUESTS,
    )
