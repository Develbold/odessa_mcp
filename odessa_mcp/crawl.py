"""Off-loop crawl engine with incremental per-run persistence.

``odessa_tool.crawl.run_crawl`` is synchronous: it throttles with
``time.sleep`` and blocks for the whole run. Called directly from an MCP tool
handler it would freeze the stdio server's event loop, so this module hands it
to a worker thread with ``asyncio.to_thread``. A client can cancel the handler
— and kill the server — mid-crawl, which discards the worker thread's
in-memory state: the documents fetched so far and the run's progress. The
per-run sidecar is therefore written as the crawl advances, not only before
``run_crawl_offload`` returns.

A cancelled handler cannot cancel its thread, so the run carries a stop flag
the worker checks at every request boundary; a cancelled crawl therefore ends
instead of spending further site requests, and a later run waits for it.

The sidecar holds complete fetched document text (personal data), so it lives
under ``.odessa_state/``, which the repository's ``.gitignore`` covers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import odessa_tool.crawl
from odessa_tool.config import CrawlConfig
from odessa_tool.graph import PersonGraph
from odessa_tool.tui import CrawlState

# Anchored to the checkout, not the process working directory: an MCP server
# started from an arbitrary cwd must still persist quotation-bearing run state
# inside the gitignored tree, and recovery must find it at one stable path.
RUN_STATE_ROOT = Path(__file__).resolve().parents[1] / ".odessa_state" / "runs"

# A single-person extraction across all 16 collections is not truncated by
# the budget: the task pins the floor at 44 requests, and the honest
# worst-case run is 43 live requests (form discovery + 2 per category +
# at most ``max_docs_per_person`` documents). 100 clears the floor with room
# for odessa_tool's deliberately soft overshoot; exhaustion stays a loud
# guard, never the expected end of a run (INV-04).
NEVER_TRUNCATE_MAX_REQUESTS = 100
MIN_NEVER_TRUNCATE_REQUESTS = 44
MIN_REQUEST_DELAY_SECONDS = 1.0

_FINISHED_RE = re.compile(r"Crawl finished:.*?\b(\d+) requests used")
_DEPTH_RE = re.compile(r"^\[depth (\d+)\]")

# The per-category search outcome the sidecar records for every run. Narrowed
# runs get a "Searching N of M categories" line from odessa_tool, but an
# all-collections run (``categories=[]``) emits no such line: its only category
# enumeration is the live ``CrawlState.phase`` the engine maintains while
# searching. The writer therefore derives each category's outcome from that
# phase plus the search's own response/failure line, and persists it as a
# machine-readable progress message. Progress is the sidecar record shape the
# tools-side reader retains, so the outcome reaches the serializer.
CATEGORY_OUTCOME_PREFIX = "  Category outcome: "
CATEGORY_SEARCHED = "searched"
CATEGORY_UNFETCHABLE = "unfetchable"

_SEARCH_RESPONSE_PREFIX = "    -> "
_SEARCH_FAILED_PREFIX = "    Request failed for "

# One crawl at a time, process-wide. A cancelled handler leaves its worker
# thread alive until the stop flag reaches a request boundary, so a retry must
# wait for that orphan instead of crawling beside it — the polite-use veto
# against parallel calls that stack overshoots. The worker thread holds the
# slot for the whole crawl and releases it when it exits.
_RUN_SLOT = threading.Lock()

# How long a waiting worker sleeps between checks of the stop flag while a
# previous crawl still holds the slot.
_SLOT_POLL_SECONDS = 0.05


class _CrawlStopRequested(Exception):
    """Stop the worker thread at its next request boundary.

    ``asyncio.to_thread`` cannot cancel its thread. Only the caller's
    cancellation sets the stop flag, so the awaited future has already been
    cancelled by the time this reaches the worker's body.
    """


def _acquire_run_slot(stop: threading.Event) -> bool:
    """Take the crawl slot; False once this run has been stopped while waiting."""
    while not stop.is_set():
        if _RUN_SLOT.acquire(timeout=_SLOT_POLL_SECONDS):
            if stop.is_set():
                _RUN_SLOT.release()
                return False
            return True
    return False


def build_crawl_config(
    given_name: str,
    surname: str,
    *,
    contact: str,
    max_requests: int = NEVER_TRUNCATE_MAX_REQUESTS,
    request_delay_seconds: float = MIN_REQUEST_DELAY_SECONDS,
) -> CrawlConfig:
    """Build the per-call config that never truncates one person's extraction.

    The contact is required and never supplied here; the caller takes it from
    the operator-owned configuration. ``categories`` is left empty so every
    collection the site offers is searched, and the budget is the never-
    truncate value rather than odessa_tool's smaller safety default.
    """
    config = CrawlConfig(
        given_name=given_name,
        surname=surname,
        max_requests=max_requests,
        request_delay_seconds=request_delay_seconds,
        contact=contact,
        categories=[],
    )
    _validate_polite_config(config)
    return config


def sidecar_path(run_id: str) -> Path:
    """Return the gitignored per-run sidecar path for ``run_id``."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id or "").strip("._")
    if not safe:
        raise ValueError("run_id must contain at least one path-safe character")
    return RUN_STATE_ROOT / f"{safe}_sidecar.jsonl"


def _validate_polite_config(config: CrawlConfig) -> None:
    """Refuse a config that would undercut the polite-use or completeness bound.

    Every refusal happens before a worker thread starts, so an unusable
    config can never issue a request.
    """
    if not config.contact or not config.contact.strip():
        raise ValueError(
            "contact is required: refusing to crawl without a non-empty "
            "contact; no request was made"
        )
    if config.request_delay_seconds < MIN_REQUEST_DELAY_SECONDS:
        raise ValueError(
            f"request_delay_seconds must be at least {MIN_REQUEST_DELAY_SECONDS}, "
            f"got {config.request_delay_seconds}"
        )
    if config.max_requests < MIN_NEVER_TRUNCATE_REQUESTS:
        raise ValueError(
            f"max_requests must be at least {MIN_NEVER_TRUNCATE_REQUESTS} so a "
            f"single-person extraction is never truncated, got {config.max_requests}"
        )
    if config.categories:
        raise ValueError(
            "categories must be empty so all collections are searched, got "
            f"{config.categories}"
        )


def _session_request_count(state: CrawlState) -> int:
    session = state.session
    return getattr(session, "request_count", 0) if session is not None else 0


class _RunSidecar:
    """Append-only JSONL sidecar for one run, flushed after every event."""

    def __init__(self, path: Path) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._documents = 0
        self._request_count = 0
        self._finished_count: int | None = None
        self._search_category: str | None = None
        self._search_status: str | None = None
        self._category_outcomes: dict[str, str] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")

    def start(self, config: CrawlConfig) -> None:
        with self._lock:
            self._append(
                {
                    "event": "start",
                    "max_requests": config.max_requests,
                    "request_delay_seconds": config.request_delay_seconds,
                    "categories": list(config.categories),
                    "contact_present": bool(config.contact.strip()),
                }
            )

    def observe(self, levelno: int, message: str, state: CrawlState) -> None:
        """Record one crawl log line and the live request count behind it."""
        match = _FINISHED_RE.search(message)
        with self._lock:
            if self._closed:
                return
            self._request_count = max(
                self._request_count, _session_request_count(state)
            )
            if match is not None:
                self._finished_count = int(match.group(1))
            self._track_search_outcome_locked(message, state)
            if levelno < logging.INFO:
                return
            depth = _DEPTH_RE.match(message)
            self._append(
                {
                    "event": "progress",
                    "request_count": self._request_count,
                    "depth": int(depth.group(1)) if depth else None,
                    "message": message,
                }
            )

    def _track_search_outcome_locked(self, message: str, state: CrawlState) -> None:
        """Attribute one log line to the category search the engine is in.

        The success line is DEBUG (``    -> <url> (<status>)``) and the failure
        line is WARNING (``    Request failed for ...``), so both are read
        before the INFO-only progress filter runs. The category name comes
        from the engine's own ``CrawlState.phase``; a category that never
        produced a response or a failure keeps no outcome and stays
        ``unsearched`` downstream.
        """
        phase = getattr(state, "phase", None)
        category = None
        if phase is not None and getattr(phase, "name", "") == "searching":
            category = (getattr(phase, "detail", "") or "").strip() or None
        if category != self._search_category:
            self._finish_search_category_locked()
            self._search_category = category
            self._search_status = None
        if category is None:
            return
        if message.startswith(_SEARCH_RESPONSE_PREFIX):
            if self._search_status is None:
                self._search_status = CATEGORY_SEARCHED
        elif message.startswith(_SEARCH_FAILED_PREFIX):
            self._search_status = CATEGORY_UNFETCHABLE

    def _finish_search_category_locked(self) -> None:
        """Persist the finished category's outcome, never downgrading it.

        Outcomes are per run: a later person's successful search over a
        category already recorded unfetchable must not hide the failure, and
        repeated served passes must not duplicate the record.
        """
        category = self._search_category
        status = self._search_status
        self._search_category = None
        self._search_status = None
        if not category or not status:
            return
        previous = self._category_outcomes.get(category)
        if previous == CATEGORY_UNFETCHABLE or previous == status:
            return
        self._category_outcomes[category] = status
        self._append(
            {
                "event": "progress",
                "request_count": self._request_count,
                "depth": None,
                "message": CATEGORY_OUTCOME_PREFIX
                + json.dumps(
                    {"category": category, "status": status}, ensure_ascii=False
                ),
            }
        )

    def document(self, url: str, text: str, state: CrawlState) -> bool:
        """Record a fetched document; False once the sidecar is frozen."""
        with self._lock:
            if self._closed:
                return False
            self._request_count = max(
                self._request_count, _session_request_count(state)
            )
            self._documents += 1
            self._append(
                {
                    "event": "document",
                    "url": url,
                    "text": text,
                    "request_count": self._request_count,
                }
            )
            return True

    @property
    def finished_count(self) -> int | None:
        with self._lock:
            return self._finished_count

    def finish(self, request_count: int) -> None:
        with self._lock:
            if self._closed:
                return
            self._request_count = max(self._request_count, request_count)
            self._finish_search_category_locked()
            self._append(
                {
                    "event": "finished",
                    "request_count": self._request_count,
                    "documents": self._documents,
                }
            )
            self._close_locked()

    def interrupt(self) -> None:
        """Freeze the sidecar at the interrupt point.

        Cancellation stops the worker at its next request boundary; freezing
        the sidecar now keeps anything it still writes out of the record,
        exactly as a killed server process would.
        """
        with self._lock:
            if self._closed:
                return
            self._finish_search_category_locked()
            self._append(
                {
                    "event": "interrupted",
                    "request_count": self._request_count,
                    "documents": self._documents,
                }
            )
            self._close_locked()

    def fail(self, error: BaseException) -> None:
        with self._lock:
            if self._closed:
                return
            self._finish_search_category_locked()
            self._append(
                {
                    "event": "failed",
                    "request_count": self._request_count,
                    "documents": self._documents,
                    "error_type": type(error).__name__,
                }
            )
            self._close_locked()

    def _append(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()

    def _close_locked(self) -> None:
        self._closed = True
        self._handle.close()


class _PersistingTextStore(dict[str, str]):
    """The crawl's document store, persisted and mirrored on every write.

    ``run_crawl`` writes ``document_texts[url] = text`` as each document is
    fetched; ``dict`` cannot hook that, so the run receives this subclass.
    The caller's dict is the shared reference target and sees the same string
    objects immediately. Once the sidecar is frozen (the caller was
    cancelled), later writes stay inside this store and are discarded; the
    stop signal ends the worker at its next request boundary.
    """

    def __init__(
        self,
        target: dict[str, str],
        sidecar: _RunSidecar,
        state: CrawlState,
    ) -> None:
        super().__init__(target)
        self._target = target
        self._sidecar = sidecar
        self._state = state

    def __setitem__(self, url: str, text: str) -> None:
        super().__setitem__(url, text)
        if self._sidecar.document(url, text, self._state):
            self._target[url] = text


class _CrawlLogHandler(logging.Handler):
    """Feed ``run_crawl``'s log records into the sidecar.

    The handler also carries the run's stop flag: ``PoliteSession`` logs
    ``GET  #N <url>`` / ``POST #N <url>`` immediately before every live
    request, so raising here aborts a cancelled run before that request is
    issued. The records name people and quote rows, so they are never
    forwarded to the server's logger: the sidecar is the private, gitignored
    store, so only INFO and above are persisted.
    """

    def __init__(
        self,
        sidecar: _RunSidecar,
        state: CrawlState,
        stop: threading.Event,
    ) -> None:
        super().__init__(level=logging.DEBUG)
        self._sidecar = sidecar
        self._state = state
        self._stop = stop

    def emit(self, record: logging.LogRecord) -> None:
        if self._stop.is_set():
            raise _CrawlStopRequested("the run was cancelled by its caller")
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        self._sidecar.observe(record.levelno, message, self._state)


async def run_crawl_offload(
    config: CrawlConfig,
    document_texts: dict[str, str],
    run_id: str,
) -> tuple[PersonGraph, int]:
    """Run one crawl off the event loop and persist it as it advances.

    ``document_texts`` is the caller's out-dict: the run fills it with each
    fetched URL's complete text. ``run_id`` keys the gitignored sidecar that
    carries progress, the fetched documents, and the request accounting, so a
    cancelled run leaves recoverable state and stops at its next request
    boundary. Returns the ``PersonGraph`` and the request count reported on
    odessa_tool's ``Crawl finished`` line.
    """
    _validate_polite_config(config)
    if not isinstance(document_texts, dict):
        raise TypeError("document_texts must be the caller's out-dict")

    stop = threading.Event()
    sidecar = _RunSidecar(sidecar_path(run_id))
    sidecar.start(config)
    state = CrawlState()
    store = _PersistingTextStore(document_texts, sidecar, state)
    # DEBUG reaches the handler so its stop check fires at every request
    # boundary; the handler persists only INFO and above.
    crawl_log = logging.Logger(f"odessa_tool.crawl.{run_id}", level=logging.DEBUG)
    crawl_log.propagate = False
    handler = _CrawlLogHandler(sidecar, state, stop)

    def crawl() -> PersonGraph:
        """Worker body: take the single crawl slot, then crawl until it ends."""
        acquired = False
        attached = False
        try:
            acquired = _acquire_run_slot(stop)
            if not acquired:
                raise _CrawlStopRequested("the run was cancelled before it started")
            crawl_log.addHandler(handler)
            attached = True
            return odessa_tool.crawl.run_crawl(config, crawl_log, state, store)
        finally:
            # Detach here, in the worker: a cancelled caller cannot wait for
            # the orphan, and the stop check only lives while the handler does.
            if attached:
                crawl_log.removeHandler(handler)
                handler.close()
            if acquired:
                _RUN_SLOT.release()

    try:
        graph = await asyncio.to_thread(crawl)
    except asyncio.CancelledError:
        stop.set()
        sidecar.interrupt()
        raise
    except Exception as error:
        sidecar.fail(error)
        raise
    else:
        captured = sidecar.finished_count
        request_count = (
            captured if captured is not None else _session_request_count(state)
        )
        sidecar.finish(request_count)
        return graph, request_count
