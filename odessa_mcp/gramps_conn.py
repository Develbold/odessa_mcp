"""Gramps Web connection config and the SQLite-only backend guard.

The connection values (base URL, credentials, target tree UUID) are operator
input stored only in the gitignored checkout-root ``.env`` — the same
runtime-only file the polite-use contact uses. Nothing here is ever written to
a tracked file, and an empty URL is the explicit "unconfigured" signal every
transmit route refuses on.

The target tree must be SQLite. Gramps' legacy BSDDB backend corrupts easily
and cannot support concurrent users, so :func:`assert_sqlite_tree` refuses any
tree whose reported backend is not ``sqlite`` instead of converting it
silently (SC7).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# One dotenv grammar for the checkout: the polite-use contact and the Gramps
# connection are both runtime-only state in the same gitignored file.
from odessa_mcp.config import _read_dotenv

#: The gitignored runtime config, anchored to the checkout so a server started
#: from any working directory still reads the operator's only config file.
CONFIG_PATH = Path(__file__).resolve().parents[1] / ".env"

URL_VAR = "GRAMPS_URL"
USERNAME_VAR = "GRAMPS_USERNAME"
PASSWORD_VAR = "GRAMPS_PASSWORD"
TREE_UUID_VAR = "GRAMPS_TREE_UUID"

SQLITE_BACKEND = "sqlite"
BSDDB_BACKEND = "bsddb"

REQUEST_TIMEOUT_SECONDS = 15.0


class GrampsConnectionError(RuntimeError):
    """A Gramps Web request could not be completed."""


class GrampsBackendError(RuntimeError):
    """The target tree is unconfigured, unknown, or not on SQLite."""


@dataclass(frozen=True)
class GrampsConnection:
    """Connection settings for the one local Gramps Web instance."""

    url: str
    username: str
    password: str
    tree_uuid: str


def load_gramps_connection() -> GrampsConnection:
    """Load the connection from the gitignored checkout-root ``.env``.

    Missing keys read as empty strings; an empty ``url`` means the connection
    is unconfigured and no route may transmit.
    """
    values = _read_dotenv(CONFIG_PATH)
    return GrampsConnection(
        url=values.get(URL_VAR, "").strip(),
        username=values.get(USERNAME_VAR, "").strip(),
        password=values.get(PASSWORD_VAR, ""),
        tree_uuid=values.get(TREE_UUID_VAR, "").strip(),
    )


def assert_sqlite_backend(metadata: Mapping[str, Any]) -> None:
    """Refuse a tree whose reported backend is not SQLite.

    ``GET /api/metadata/`` reports the on-disk backend as ``database.type``;
    ``database.id`` is the open handle's backend id and is used as a fallback.
    A legacy BSDDB tree is refused with a message naming the backend, never
    converted in place.
    """
    database = metadata.get("database")
    if not isinstance(database, Mapping):
        raise GrampsBackendError(
            "the Gramps metadata did not report a database section; the tree "
            "backend cannot be verified, so transmission is refused"
        )
    backend = database.get("type") or database.get("id")
    if not isinstance(backend, str) or not backend:
        raise GrampsBackendError(
            "the Gramps metadata did not report a tree backend; the tree "
            "backend cannot be verified, so transmission is refused"
        )
    if backend.lower() == SQLITE_BACKEND:
        return
    if backend.lower() == BSDDB_BACKEND:
        raise GrampsBackendError(
            "the target Gramps tree uses the BSDDB backend; BSDDB corrupts "
            "easily and is refused — exchange the tree to SQLite, never "
            "silently convert it in place"
        )
    raise GrampsBackendError(
        f"the target Gramps tree backend {backend!r} is not SQLite; only a "
        "SQLite tree is accepted"
    )


def assert_sqlite_tree(conn: GrampsConnection) -> None:
    """Raise unless the configured Gramps tree is on the SQLite backend."""
    if not conn.url.strip():
        raise GrampsBackendError(
            "the Gramps connection is unconfigured (empty URL); the target "
            "tree backend cannot be verified"
        )
    assert_sqlite_backend(_fetch_tree_metadata(conn))


def _fetch_tree_metadata(conn: GrampsConnection) -> dict[str, Any]:
    """Authenticate against the instance and read ``GET /api/metadata/``."""
    base = conn.url.rstrip("/")
    token_response = _request_json(
        "POST",
        f"{base}/api/token/",
        payload={"username": conn.username, "password": conn.password},
    )
    access_token = token_response.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise GrampsConnectionError("Gramps Web returned no access token")
    return _request_json("GET", f"{base}/api/metadata/", token=access_token)


def _request_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Issue one JSON request, mapping transport failures to a clear error.

    Only the URL is named in failures; credentials and tokens never reach a
    message or a log line.
    """
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            body = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise GrampsConnectionError(
            f"Gramps Web request to {url} failed: {error}"
        ) from error

    try:
        decoded = json.loads(body)
    except json.JSONDecodeError as error:
        raise GrampsConnectionError(
            f"Gramps Web returned a non-JSON response at {url}"
        ) from error
    if not isinstance(decoded, dict):
        raise GrampsConnectionError(
            f"Gramps Web returned an unexpected payload at {url}"
        )
    return decoded
