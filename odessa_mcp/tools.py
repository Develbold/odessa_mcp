"""Short MCP extraction tools bound to one persisted ``run_id``.

The crawl is a long, 1-second-throttled operation: running it inside a single
``tools/call`` would let a client's ~60 s cancellation discard the result. So
the surface is four short calls — ``disclose`` issues the per-run disclosure,
run id, and one-shot confirm token; ``extract_start`` validates the gate and
the contact, starts ONE bounded crawl (the engine's never-truncate budget
bounds it) off the event loop, and returns at once; ``extract_status`` reads
the persisted run state; ``extract_result`` returns the serializer's flat
sourced facts. The engine persists progress, documents, and request accounting
incrementally to its gitignored sidecar while the run advances.

No live request can start without a non-empty contact and a valid unconsumed
token (N1/E5/E6). A concurrent start never stacks a second crawl: it returns a
structured ``busy`` result (E8). Budget exhaustion is recorded and returned as
a loud structured guard, never as a silently truncated fact set (E7/N4). Run
state, including quotation-bearing results, lives only under the gitignored
``.odessa_state/`` tree; the server log carries only run ids, URLs, and counts
(N3).
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import re
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from odessa_tool.http_client import RequestBudgetExceeded

from odessa_mcp.config import Config, load_config
from odessa_mcp.crawl import build_crawl_config, run_crawl_offload, sidecar_path
from odessa_mcp.gate import disclosure, is_confirmed, issue_confirm_token
from odessa_mcp.serializer import collection_statuses, serialize_result

logger = logging.getLogger("odessa_mcp.tools")

#: Anchored to the checkout, like the crawl engine and the gate: a server
#: started from any working directory keeps quotation-bearing results inside
#: the gitignored tree (SC6/N3).
STATE_ROOT = Path(__file__).resolve().parents[1] / ".odessa_state" / "tool_runs"

#: One crawl slot shared by every server process on this checkout. The
#: in-process asyncio gate cannot see a second stdio launch, so the slot is an
#: advisory file lock under the gitignored state tree; the worker holds it for
#: the whole crawl and a second process gets the structured busy result.
LOCK_PATH = Path(__file__).resolve().parents[1] / ".odessa_state" / "crawl-slot.lock"

STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUS_INTERRUPTED = "interrupted"
STATUS_UNKNOWN = "unknown"
STATUS_BUSY = "busy"
STATUS_REFUSED = "refused"

ERROR_CONTACT_REQUIRED = "contact_required"
ERROR_INVALID_TOKEN = "invalid_token"
ERROR_INVALID_RUN_ID = "invalid_run_id"
ERROR_RUN_ACTIVE = "run_active"
ERROR_RUN_UNKNOWN = "run_unknown"
ERROR_RUN_INCOMPLETE = "run_incomplete"
ERROR_BUDGET_EXHAUSTED = "budget_exhausted"
ERROR_CRAWL_FAILED = "crawl_failed"
ERROR_SERIALIZE_FAILED = "serialize_failed"


class ToolService:
    """The four short tools over one crawl slot and the disk-backed gate."""

    def __init__(self, config_loader: Callable[[], Config] = load_config) -> None:
        self._load_config = config_loader
        self._lock = asyncio.Lock()
        self._active: dict[str, asyncio.Task[None]] = {}

    async def disclose(self) -> str:
        """Return the disclosure, a fresh run id, and its one-shot token."""
        config = self._load_config()
        run_id = f"run-{secrets.token_hex(8)}"
        token = issue_confirm_token(run_id)
        logger.info("disclose run=%s", run_id)
        return _dump(
            {
                "disclosure": disclosure(config.contact),
                "run_id": run_id,
                "confirm_token": token,
            }
        )

    async def extract_start(
        self,
        given_name: str,
        surname: str,
        run_id: str,
        confirm_token: str,
    ) -> str:
        """Validate the gate and contact, then start one bounded crawl run.

        Returns immediately with ``status == "running"``; the crawl continues
        off the event loop and persists itself as it advances. A refused call
        makes no live request.
        """
        if not _safe_run_id(run_id):
            return _refused(
                run_id,
                ERROR_INVALID_RUN_ID,
                "run_id must contain at least one path-safe character",
            )

        config = self._load_config()
        if not config.contact.strip():
            logger.info("extract_refused run=%s reason=contact_required", run_id)
            return _refused(
                run_id,
                ERROR_CONTACT_REQUIRED,
                "ODESSA_CONTACT is missing or empty: refusing to crawl without a "
                "contact; no request was made",
            )

        async with self._lock:
            self._prune()
            if self._active:
                return _busy(run_id)
            slot = _try_acquire_crawl_slot()
            if slot is None:
                return _busy(run_id)
            if not is_confirmed(run_id, confirm_token):
                _release_crawl_slot(slot)
                logger.info("extract_refused run=%s reason=invalid_token", run_id)
                return _refused(
                    run_id,
                    ERROR_INVALID_TOKEN,
                    "the (run_id, confirm_token) binding is invalid, already "
                    "used, or expired; call disclose again",
                )

            try:
                _write_state(
                    run_id,
                    {
                        "run_id": run_id,
                        "status": STATUS_RUNNING,
                        "request_count": 0,
                        "result": None,
                    },
                )
                self._active[run_id] = asyncio.create_task(
                    self._run(run_id, given_name, surname, config, slot)
                )
            except BaseException:
                _release_crawl_slot(slot)
                raise

        logger.info("extract_start run=%s", run_id)
        return _dump(
            {"run_id": run_id, "status": STATUS_RUNNING, "request_count": 0}
        )

    async def extract_status(self, run_id: str) -> str:
        """Report the persisted status and request count of one run."""
        state = self._state(run_id)
        if state is None:
            return _dump(
                {
                    "run_id": run_id,
                    "status": STATUS_UNKNOWN,
                    "request_count": 0,
                }
            )

        status = state.get("status", STATUS_UNKNOWN)
        request_count = int(state.get("request_count", 0))
        terminal, persisted_count, _ = _sidecar_summary(run_id)
        if status == STATUS_RUNNING:
            if terminal == "failed":
                status = STATUS_FAILED
            elif terminal == "interrupted":
                status = STATUS_INTERRUPTED
            elif terminal == "finished" and not self._is_active(run_id):
                # The engine finished but no serializer is alive to persist
                # the result (a crash or restart in that window). Report the
                # dead run honestly instead of "running" forever.
                status = STATUS_INTERRUPTED
            elif not self._is_active(run_id):
                status = STATUS_INTERRUPTED
            if status == STATUS_RUNNING:
                request_count = max(request_count, persisted_count)
        if status in {STATUS_FAILED, STATUS_INTERRUPTED}:
            request_count = max(request_count, persisted_count)

        logger.info(
            "extract_status run=%s status=%s requests=%d",
            run_id,
            status,
            request_count,
        )
        return _dump(
            {
                "run_id": run_id,
                "status": status,
                "request_count": request_count,
            }
        )

    async def extract_result(self, run_id: str) -> str:
        """Return the completed run's flat sourced fact set, or a loud error."""
        state = self._state(run_id)
        if state is None:
            return _dump(
                {
                    "run_id": run_id,
                    "status": STATUS_UNKNOWN,
                    "request_count": 0,
                    "error": {
                        "code": ERROR_RUN_UNKNOWN,
                        "message": "no persisted state exists for this run_id",
                    },
                }
            )

        result = state.get("result")
        if state.get("status") == STATUS_COMPLETE and isinstance(result, dict):
            logger.info(
                "extract_result run=%s facts=%d requests=%d",
                run_id,
                len(result.get("facts", [])),
                int(state.get("request_count", 0)),
            )
            return _dump(result)

        current = json.loads(await self.extract_status(run_id))
        error = state.get("error")
        if not isinstance(error, dict):
            error = {
                "code": ERROR_RUN_INCOMPLETE,
                "message": "the run has not produced a complete fact set; "
                "poll extract_status before requesting the result",
            }
        return _dump(
            {
                "run_id": run_id,
                "status": current["status"],
                "request_count": current["request_count"],
                "error": error,
            }
        )

    async def _run(
        self,
        run_id: str,
        given_name: str,
        surname: str,
        config: Config,
        slot: IO[str],
    ) -> None:
        """The background crawl body: run, serialize, persist the result."""
        document_texts: dict[str, str] = {}
        try:
            try:
                crawl_config = build_crawl_config(
                    given_name,
                    surname,
                    contact=config.contact,
                    max_requests=config.max_requests,
                    request_delay_seconds=config.request_delay_seconds,
                )
                graph, request_count = await run_crawl_offload(
                    crawl_config, document_texts, run_id
                )
            except asyncio.CancelledError:
                self._fail(
                    run_id,
                    STATUS_INTERRUPTED,
                    "interrupted",
                    "the run was cancelled before it completed; its persisted "
                    "progress is recoverable from the gitignored run sidecar",
                    request_count=_persisted_request_count(run_id),
                )
                raise
            except RequestBudgetExceeded:
                self._fail(
                    run_id,
                    STATUS_FAILED,
                    ERROR_BUDGET_EXHAUSTED,
                    "request budget exhausted: the crawl stopped as a loud "
                    "guard, not as a completed extraction; no partial fact set "
                    "is returned",
                    request_count=_persisted_request_count(run_id),
                )
                return
            except Exception as error:  # noqa: BLE001 - map any crawl failure loudly
                self._fail(
                    run_id,
                    STATUS_FAILED,
                    ERROR_CRAWL_FAILED,
                    f"the crawl failed with {type(error).__name__}; no fact "
                    "set was produced",
                    request_count=_persisted_request_count(run_id),
                )
                return

            try:
                _, _, records = _sidecar_summary(run_id)
                result = serialize_result(
                    graph,
                    request_count,
                    run_id,
                    collection_statuses(records),
                )
                _write_state(
                    run_id,
                    {
                        "run_id": run_id,
                        "status": STATUS_COMPLETE,
                        "request_count": request_count,
                        "result": result,
                    },
                )
            except Exception as error:  # noqa: BLE001 - a dead run must say so
                self._fail(
                    run_id,
                    STATUS_FAILED,
                    ERROR_SERIALIZE_FAILED,
                    f"the completed crawl could not be serialized "
                    f"({type(error).__name__}); no fact set was produced",
                    request_count=request_count,
                )
                return

            for url in document_texts:
                logger.info("extract_document run=%s url=%s", run_id, url)
            logger.info(
                "extract_complete run=%s requests=%d facts=%d documents=%d",
                run_id,
                request_count,
                len(result["facts"]),
                len(document_texts),
            )
        finally:
            _release_crawl_slot(slot)

    def _fail(
        self,
        run_id: str,
        status: str,
        code: str,
        message: str,
        request_count: int | None = None,
    ) -> None:
        state = self._state(run_id) or {}
        _write_state(
            run_id,
            {
                "run_id": run_id,
                "status": status,
                "request_count": (
                    request_count
                    if request_count is not None
                    else int(state.get("request_count", 0))
                ),
                "result": None,
                "error": {"code": code, "message": message},
            },
        )
        logger.info("extract_failed run=%s error=%s", run_id, code)

    def _prune(self) -> None:
        for run_id, task in list(self._active.items()):
            if task.done():
                del self._active[run_id]

    def _is_active(self, run_id: str) -> bool:
        task = self._active.get(run_id)
        return task is not None and not task.done()

    def _state(self, run_id: str) -> dict[str, Any] | None:
        if not _safe_run_id(run_id):
            return None
        return _read_state(run_id)


def _dump(payload: dict[str, Any]) -> str:
    """Serialize a tool response; non-ASCII quotations stay as characters."""
    return json.dumps(payload, ensure_ascii=False)


def _busy(run_id: str) -> str:
    logger.info("extract_busy run=%s", run_id)
    return _dump(
        {
            "run_id": run_id,
            "status": STATUS_BUSY,
            "request_count": 0,
            "error": {
                "code": ERROR_RUN_ACTIVE,
                "message": "another extraction run is active; retry after it "
                "completes",
            },
        }
    )


def _try_acquire_crawl_slot() -> IO[str] | None:
    """Take the checkout-wide crawl slot, or None when another process holds it.

    The lock lives under the anchored gitignored state tree so every stdio
    server process on this checkout races the same slot. The returned handle
    owns the lock until :func:`_release_crawl_slot`; closing it releases.
    """
    path = LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _release_crawl_slot(handle: IO[str]) -> None:
    """Release the checkout-wide crawl slot held by ``handle``."""
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _refused(run_id: str, code: str, message: str) -> str:
    return _dump(
        {
            "run_id": run_id,
            "status": STATUS_REFUSED,
            "request_count": 0,
            "error": {"code": code, "message": message},
        }
    )


def _safe_run_id(run_id: str) -> str:
    """Map any run id to one path-safe file name, as the engine does."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_id or "").strip("._")


def _state_path(run_id: str) -> Path:
    return STATE_ROOT / f"{_safe_run_id(run_id)}_state.json"


def _write_state(run_id: str, payload: dict[str, Any]) -> None:
    """Persist one run's state atomically inside the gitignored tree."""
    path = _state_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_state(run_id: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(_state_path(run_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _sidecar_summary(run_id: str) -> tuple[str | None, int, list[dict[str, Any]]]:
    """Read the engine's persisted run sidecar: terminal event, count, records."""
    try:
        path = sidecar_path(run_id)
    except ValueError:
        return None, 0, []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, 0, []

    terminal: str | None = None
    request_count = 0
    records: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        count = record.get("request_count")
        if isinstance(count, int):
            request_count = max(request_count, count)
        event = record.get("event")
        if event in {"finished", "failed", "interrupted"}:
            terminal = event
        elif event == "progress" and isinstance(record.get("message"), str):
            records.append(
                {
                    "event": "progress",
                    "request_count": record.get("request_count"),
                    "message": record["message"],
                }
            )
    return terminal, request_count, records


def _persisted_request_count(run_id: str) -> int:
    return _sidecar_summary(run_id)[1]
