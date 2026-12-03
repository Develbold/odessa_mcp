"""Disclosure/confirmation gate for live odessa3.org requests.

This is the MCP-layer equivalent of odessa_tool's terminal robots.txt
confirmation: the caller reads the disclosure, and a live crawl may start only
when ``is_confirmed`` matches the one-shot token issued for that run. Tokens are
persisted under the gitignored ``.odessa_state/`` directory, never held only in
memory, so consent for one run cannot be reused by a second run or survive a
stdio server restart. Only the server's disk state can authorize a request,
which enforces the refusal server-side and without any client capability (N1).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

from odessa_mcp.config import DEFAULT_MAX_REQUESTS, DEFAULT_REQUEST_DELAY_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = REPO_ROOT / ".odessa_state"
TOKEN_DIR = STATE_DIR / "confirm"

TOOL_VERSION = "0.1"


def _user_agent(contact: str) -> str:
    """Return the descriptive User-Agent; an empty contact is called out."""
    if contact:
        return f"odessa_mcp/{TOOL_VERSION} (genealogy research; contact: {contact})"
    return (
        f"odessa_mcp/{TOOL_VERSION} "
        "(genealogy research; contact: not configured - live requests are refused)"
    )


def disclosure(contact: str) -> str:
    """Return the robots.txt-style disclosure the caller must accept per run."""
    delay_seconds = f"{DEFAULT_REQUEST_DELAY_SECONDS:g}"
    return f"""\
odessa3.org robots.txt disclosure
================================

odessa3.org/robots.txt asks automated clients not to read /collections/, where
every document and search result needed for genealogical work lives. This
server proceeds anyway on the basis of low-volume, manually directed personal
genealogical research - not indexing, mirroring, or redistribution.

Before any live request, the run must be confirmed with its one-shot token.
Every request identifies itself with this User-Agent, naming a real contact:

    {_user_agent(contact)}

Requests are spaced by at least {delay_seconds} s, and a run is bounded at
{DEFAULT_MAX_REQUESTS} requests - enough to finish one person's extraction
across all collections without bulk harvesting.
"""


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _token_path(run_id: str) -> Path:
    """Map any run id to one stable file name inside the token directory."""
    return TOKEN_DIR / f"{_token_digest(run_id)}.json"


def issue_confirm_token(run_id: str) -> str:
    """Write a fresh one-shot confirm token bound to ``run_id`` and return it."""
    token = secrets.token_urlsafe(32)
    record = {"run_id": run_id, "token_sha256": _token_digest(token)}

    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    path = _token_path(run_id)
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(json.dumps(record), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return token


def is_confirmed(run_id: str, token: str) -> bool:
    """Consume and accept only the matching unconsumed token for ``run_id``."""
    path = _token_path(run_id)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(record, dict) or record.get("run_id") != run_id:
        return False
    stored_digest = record.get("token_sha256")
    if not isinstance(stored_digest, str):
        return False
    if not hmac.compare_digest(stored_digest, _token_digest(token)):
        return False

    try:
        path.unlink()
    except FileNotFoundError:
        # Another caller consumed the token between the read and the delete.
        return False
    return True
