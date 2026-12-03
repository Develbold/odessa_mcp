"""SC1/N5 seam regression: the nine imports and four scraped log formats.

``odessa_mcp`` consumes ``odessa_tool`` in-process through a partial seam: nine
imported symbols plus four log formats whose emitted text the wrapper scrapes
to derive match status, collection status, and the request count. Three of the
four formats never fire in this wrapper's all-collections path, so a pin move
that reformats them would pass the rest of the consumer suite while silently
corrupting real runs.

This module pins the seam against the real engine at the re-pinned v0.3.0:
each format is produced by the engine's own code (a real replay crawl and the
real ``run_search``/``fetch_document`` functions), never by a hand-built
string, and then fed through the wrapper's own derivations. The transport is
refused at the socket boundary, so the suite stays offline. All names, URLs,
and contacts are synthetic (INV-05).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
import requests
from odessa_tool.cache_store import cache_key, write_entry
from odessa_tool.config import ODESSA_CATEGORIES, ODESSA_SEARCH_PAGE, CrawlConfig
from odessa_tool.crawl import run_crawl
from odessa_tool.graph import PersonGraph
from odessa_tool.http_client import RequestBudgetExceeded
from odessa_tool.models import STATEMENT_FIELDS, Person, statement_value_text
from odessa_tool.normalization import canonical_place, load_variant_table
from odessa_tool.site import fetch_document, parse_search_form, run_search
from odessa_tool.tui import CrawlState, Phase

from odessa_mcp import crawl as wrapper_crawl
from odessa_mcp import serializer

CATEGORY = "Bessarabian Collection"
CATEGORY_VALUE = "v1"
SUBJECT_GIVEN = "Anna"
SUBJECT_SURNAME = "Beispiel"
SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"
DOCUMENT_URL = "https://example.invalid/fixtures/seam-document.txt"

# A real ODESSA search page shape: one text input and a category select. The
# engine's own parser supplies the field names and category map.
SEARCH_FORM_HTML = (
    '<html><body><form action="/search" method="post">'
    '<input type="text" name="query">'
    '<select name="db">'
    f'<option value="{CATEGORY_VALUE}">{CATEGORY}</option>'
    "</select>"
    '<input type="submit" value="Search">'
    "</form></body></html>"
)
EMPTY_RESULTS_HTML = "<html><body><p>Synthetic empty result page.</p></body></html>"


def _cache_entry(url: str, text: str) -> dict[str, Any]:
    return {
        "status_code": 200,
        "url": url,
        "text": text,
        "headers": {"Content-Type": "text/html; charset=utf-8"},
        "request": {},
    }


def _refuse_live_request(self: Any, method: str, url: str, *args: Any, **kwargs: Any) -> None:
    """Transport sentinel: a cache miss must fail loudly, never open a socket."""
    raise RuntimeError(f"live network disabled in the seam regression: {method} {url}")


class _CapturingHandler(logging.Handler):
    """Capture the engine's log lines and forward them to the run sidecar."""

    def __init__(self, sidecar: Any | None = None, state: CrawlState | None = None) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []
        self._sidecar = sidecar
        self._state = state

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        self.messages.append(message)
        if self._sidecar is not None and self._state is not None:
            self._sidecar.observe(record.levelno, message, self._state)


def _seeded_cache(cache_dir: Path) -> None:
    """Seed the engine's own cache keys for the form and both name orders."""
    form = parse_search_form(SEARCH_FORM_HTML)
    write_entry(
        cache_dir,
        cache_key("GET", ODESSA_SEARCH_PAGE, None, None),
        _cache_entry(ODESSA_SEARCH_PAGE, SEARCH_FORM_HTML),
    )
    for query in (f"{SUBJECT_GIVEN} {SUBJECT_SURNAME}", f"{SUBJECT_SURNAME} {SUBJECT_GIVEN}"):
        data = {
            form["query_field_name"]: query,
            form["category_field_name"]: CATEGORY_VALUE,
        }
        write_entry(
            cache_dir,
            cache_key("POST", form["action_url"], None, data),
            _cache_entry(form["action_url"], EMPTY_RESULTS_HTML),
        )


def _sidecar_records(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _statuses(records: list[dict[str, Any]]) -> dict[str, str]:
    return {
        entry["name"]: entry["status"]
        for entry in serializer.collection_statuses(records)
    }


class _Response:
    """The response surface ``run_search`` reads from a successful search."""

    def __init__(self, url: str, text: str) -> None:
        self.url = url
        self.status_code = 200
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _SearchSession:
    """Search transport for one ``run_search`` call (success or failure)."""

    search_context: dict[str, Any] | None = None

    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error

    def post(self, url: str, **kwargs: Any) -> _Response:
        if self._error is not None:
            raise self._error
        return _Response(url, EMPTY_RESULTS_HTML)

    def get(self, url: str, **kwargs: Any) -> _Response:
        if self._error is not None:
            raise self._error
        return _Response(url, EMPTY_RESULTS_HTML)


class _DocumentSession:
    """Document transport for one ``fetch_document`` call."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def get(self, url: str, **kwargs: Any) -> None:
        raise self._error


def test_nine_seam_imports_resolve() -> None:
    """Every consumed import exists as the wrapper uses it."""
    assert callable(run_crawl)
    assert CrawlConfig is not None
    assert ODESSA_CATEGORIES
    assert PersonGraph is not None
    assert CrawlState is not None
    assert issubclass(RequestBudgetExceeded, Exception)
    assert STATEMENT_FIELDS
    assert Person is not None
    assert callable(statement_value_text)
    assert callable(canonical_place)


def test_real_crawl_emits_success_and_finished_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real replay crawl produces both live lines the wrapper scrapes."""
    monkeypatch.setattr(requests.Session, "request", _refuse_live_request)
    cache_dir = tmp_path / "cache"
    _seeded_cache(cache_dir)

    sidecar = wrapper_crawl._RunSidecar(tmp_path / "seam_sidecar.jsonl")
    state = CrawlState()
    handler = _CapturingHandler(sidecar, state)
    logger = logging.Logger("seam.replay", level=logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)

    config = CrawlConfig(
        given_name=SUBJECT_GIVEN,
        surname=SUBJECT_SURNAME,
        categories=[CATEGORY],
        contact=SYNTHETIC_CONTACT,
        request_delay_seconds=1.0,
        cache_dir=cache_dir,
        output_dir=tmp_path / "results",
    )
    try:
        graph = run_crawl(config, logger, state, {})
    finally:
        logger.removeHandler(handler)

    responses = [line for line in handler.messages if line.startswith(wrapper_crawl._SEARCH_RESPONSE_PREFIX)]
    assert responses, "the real engine emitted no per-category success line"
    form = parse_search_form(SEARCH_FORM_HTML)
    assert responses[-1] == f"    -> {form['action_url']} (200)"

    finished = sidecar.finished_count
    assert finished == state.session.request_count == 0
    finished_lines = [line for line in handler.messages if line.startswith("Crawl finished:")]
    assert finished_lines[-1] == (
        f"Crawl finished: {len(list(graph.people()))} people, "
        f"{len(list(graph.relationships()))} relationships, "
        f"{state.session.request_count} requests used "
        f"({state.session.cache_hit_count} served from cache)."
    )

    sidecar.finish(state.session.request_count)
    records = _sidecar_records(tmp_path / "seam_sidecar.jsonl")
    assert _statuses(records)[CATEGORY] == serializer.COLLECTION_SEARCHED


def test_real_search_failure_format_reaches_wrapper(tmp_path: Path) -> None:
    """The engine's failed-search warning still classifies as unfetchable."""
    handler = _CapturingHandler()
    logger = logging.Logger("seam.failure", level=logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)

    form = parse_search_form(SEARCH_FORM_HTML)
    session = _SearchSession(error=RuntimeError("offline"))
    name = f"{SUBJECT_GIVEN} {SUBJECT_SURNAME}"
    try:
        assert run_search(
            session,
            form,
            name,
            CATEGORY,
            CATEGORY_VALUE,
            logger,
        ) == []
    finally:
        logger.removeHandler(handler)

    message = handler.messages[-1]
    assert message == f"    Request failed for {name!r} / {CATEGORY}: offline"
    assert message.startswith(wrapper_crawl._SEARCH_FAILED_PREFIX)

    sidecar = wrapper_crawl._RunSidecar(tmp_path / "failure_sidecar.jsonl")
    state = CrawlState()
    state.phase = Phase("searching", 1, 1, CATEGORY)
    sidecar.observe(logging.WARNING, message, state)
    sidecar.finish(0)
    records = _sidecar_records(tmp_path / "failure_sidecar.jsonl")
    assert _statuses(records)[CATEGORY] == serializer.COLLECTION_UNFETCHABLE


def test_real_failed_document_format_is_hit_evidence() -> None:
    """The engine's failed-document warning is the only hit trace it leaves."""
    handler = _CapturingHandler()
    logger = logging.Logger("seam.document", level=logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)

    try:
        assert fetch_document(_DocumentSession(RuntimeError("offline")), DOCUMENT_URL, logger) is None
    finally:
        logger.removeHandler(handler)

    message = handler.messages[-1]
    assert message == f"    Failed to fetch document {DOCUMENT_URL}: offline"
    assert serializer._FAILED_DOCUMENT_MARKER in message

    graph = PersonGraph()
    graph.get_or_create_person(SUBJECT_GIVEN, SUBJECT_SURNAME, load_variant_table(), 0)
    search_record = {"event": "progress", "message": f"Searching 1 of 1 categories: {CATEGORY}"}
    failed_document = {"event": "progress", "message": message}

    search_only = serializer.serialize_result(graph, 0, "seam", run_records=[search_record])
    assert search_only["match_status"] == serializer.NO_MATCH
    hit_evidence = serializer.serialize_result(
        graph, 0, "seam", run_records=[search_record, failed_document]
    )
    assert hit_evidence["match_status"] == serializer.MATCHED
