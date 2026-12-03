"""The crawl engine: loop liveness, incremental sidecar, honest request count.

Every test that runs the engine replaces ``odessa_tool.crawl.run_crawl`` with a
synthetic, offline crawl body. Nothing in this module opens a socket, and the
tests that patch the crawl assert the synthetic body actually ran.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable

import odessa_tool.crawl
import pytest
from odessa_tool.config import CrawlConfig
from odessa_tool.graph import PersonGraph
from odessa_tool.tui import Phase

import odessa_mcp.crawl as crawl_engine
from odessa_mcp.crawl import (
    build_crawl_config,
    run_crawl_offload,
    sidecar_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_CONTACT = "researcher@example.invalid"
DOC_URL_A = "https://example.invalid/collections/doc-a.html"
DOC_URL_B = "https://example.invalid/collections/doc-b.html"
DOC_TEXT_A = "Synthetic row: Anna Beispiel, born 1871 in Beispielsdorf."
DOC_TEXT_B = "Synthetic row: Anna Beispiel, died 1943 in Beispielsdorf."


class _CountingSession:
    """The narrow slice of ``PoliteSession`` the incremental accounting reads."""

    def __init__(self) -> None:
        self.request_count = 0

    def spend(self, count: int = 1) -> None:
        self.request_count += count


def _config() -> CrawlConfig:
    return build_crawl_config(
        "Anna", "Beispiel", contact=SYNTHETIC_CONTACT
    )


@pytest.fixture
def run_state_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the anchored run-state root at a throwaway directory."""
    root = tmp_path / "state" / "runs"
    monkeypatch.setattr(crawl_engine, "RUN_STATE_ROOT", root)
    return root


def _records(run_id: str) -> list[dict[str, Any]]:
    path = sidecar_path(run_id)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _events(records: list[dict[str, Any]], event: str) -> list[dict[str, Any]]:
    return [record for record in records if record["event"] == event]


def _install_synthetic(
    monkeypatch: pytest.MonkeyPatch,
    crawl: Callable[..., PersonGraph],
    calls: list[str] | None = None,
) -> None:
    if calls is not None:
        original = crawl

        def recorded(*args: Any, **kwargs: Any) -> PersonGraph:
            calls.append("called")
            return original(*args, **kwargs)

        monkeypatch.setattr(odessa_tool.crawl, "run_crawl", recorded)
    else:
        monkeypatch.setattr(odessa_tool.crawl, "run_crawl", crawl)


def test_run_crawl_offload_keeps_the_event_loop_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    worker_thread: list[int] = []
    ticks = {"count": 0}

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        worker_thread.append(threading.get_ident())
        state.session = _CountingSession()
        state.session.spend()
        document_texts[DOC_URL_A] = DOC_TEXT_A
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        time.sleep(0.2)  # the real crawl's blocking throttle, in miniature
        logger.info(
            "Crawl finished: 0 people, 0 relationships, %d requests used "
            "(0 served from cache).",
            state.session.request_count,
        )
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    document_texts: dict[str, str] = {}

    async def scenario() -> tuple[PersonGraph, int]:
        async def heartbeat() -> None:
            while True:
                ticks["count"] += 1
                await asyncio.sleep(0.01)

        beat = asyncio.create_task(heartbeat())
        try:
            return await run_crawl_offload(_config(), document_texts, "offload")
        finally:
            beat.cancel()
            with suppress(asyncio.CancelledError):
                await beat

    graph, request_count = asyncio.run(scenario())

    assert isinstance(graph, PersonGraph)
    assert request_count == 1
    assert worker_thread and worker_thread[0] != threading.get_ident()
    # A crawl blocking the event loop would leave this at ~2 (before and
    # after the sleep); a live loop ticks through the whole 0.2 s.
    assert ticks["count"] >= 5
    assert document_texts == {DOC_URL_A: DOC_TEXT_A}


def test_persists_documents_progress_and_requests_incrementally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    reached = threading.Event()
    release = threading.Event()

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        logger.info(
            "Starting crawl from Synthetic Person (tree search depth 0, "
            "5 generations up, 1 extra parent-cell hop(s), request budget 100)"
        )
        state.session.spend()
        document_texts[DOC_URL_A] = DOC_TEXT_A
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        reached.set()
        if not release.wait(5):
            raise AssertionError("the test never released the synthetic crawl")
        state.session.spend()
        document_texts[DOC_URL_B] = DOC_TEXT_B
        logger.info("[depth 0] Searching for Synthetic Relative (tier: collateral)")
        logger.info(
            "Crawl finished: 1 people, 0 relationships, %d requests used "
            "(0 served from cache).",
            state.session.request_count,
        )
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    document_texts: dict[str, str] = {}

    async def scenario() -> tuple[
        list[dict[str, Any]], dict[str, str], tuple[PersonGraph, int]
    ]:
        task = asyncio.create_task(
            run_crawl_offload(_config(), document_texts, "incremental")
        )
        assert await asyncio.to_thread(reached.wait, 5), "the synthetic crawl never ran"
        mid_run = _records("incremental")
        mid_run_documents = dict(document_texts)
        release.set()
        return mid_run, mid_run_documents, await task

    mid_run, mid_run_documents, (graph, request_count) = asyncio.run(scenario())

    # Mid-run, before the crawl returned, the sidecar already carries the
    # start line, the fetched document, and the spent request.
    assert mid_run, "no sidecar was written during the crawl"
    assert mid_run[0]["event"] == "start"
    assert _events(mid_run, "document") == [
        {
            "event": "document",
            "url": DOC_URL_A,
            "text": DOC_TEXT_A,
            "request_count": 1,
        }
    ]
    mid_progress = _events(mid_run, "progress")
    assert mid_progress and mid_progress[-1]["request_count"] == 1
    assert _events(mid_run, "finished") == []
    assert mid_run_documents == {DOC_URL_A: DOC_TEXT_A}

    # After completion the returned graph and count come from the same run,
    # and the remaining document and the final accounting are on disk.
    assert isinstance(graph, PersonGraph)
    assert request_count == 2
    assert document_texts == {DOC_URL_A: DOC_TEXT_A, DOC_URL_B: DOC_TEXT_B}
    records = _records("incremental")
    documents = _events(records, "document")
    assert [record["url"] for record in documents] == [DOC_URL_A, DOC_URL_B]
    assert [record["text"] for record in documents] == [DOC_TEXT_A, DOC_TEXT_B]
    finished = _events(records, "finished")
    assert len(finished) == 1
    assert finished[0]["request_count"] == 2
    assert finished[0]["documents"] == 2


def test_request_count_is_captured_from_the_finished_logger_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        # Deliberately disagree with the live session count: the logger line
        # is the reported contract, not the in-memory session attribute.
        state.session.spend(3)
        logger.info(
            "Crawl finished: 1 people, 0 relationships, 9 requests used "
            "(4 served from cache)."
        )
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    graph, request_count = asyncio.run(
        run_crawl_offload(_config(), {}, "captured-count")
    )

    assert isinstance(graph, PersonGraph)
    assert request_count == 9
    finished = _events(_records("captured-count"), "finished")
    assert len(finished) == 1
    assert finished[0]["request_count"] == 9


def test_sidecar_records_a_search_outcome_for_every_searched_category(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    """An all-collections run persists per-category search outcomes.

    ``categories=[]`` makes odessa_tool search the whole discovered map, but
    it logs no "Searching N of M categories" line on that path. The engine's
    live phase observer is the only category enumeration left, so the sidecar
    must derive each category's outcome from it: the run's own enumeration,
    not a reference-list assumption. Repeated passes over the same category
    do not duplicate an outcome.
    """
    monkeypatch.chdir(tmp_path)

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()

        def pass_one() -> None:
            state.phase = Phase("searching", 1, 2, "Bessarabian Collection")
            logger.debug("POST (cached) %s", DOC_URL_A)
            logger.debug("    -> %s (%s)", DOC_URL_A, 200)
            state.phase = Phase("searching", 2, 2, "Cemetery Records")
            logger.debug("POST (cached) %s", DOC_URL_A)
            logger.warning(
                "    Request failed for %r / %s: %s",
                "Anna Beispiel",
                "Cemetery Records",
                "synthetic offline",
            )

        pass_one()
        # A second searched person walks the same categories again; the
        # outcomes are per run, so they must not be recorded twice.
        pass_one()
        logger.info(
            "Crawl finished: 0 people, 0 relationships, 0 requests used "
            "(0 served from cache)."
        )
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    asyncio.run(run_crawl_offload(_config(), {}, "search-outcomes"))

    records = _records("search-outcomes")
    outcomes = [
        record
        for record in records
        if record["event"] == "progress"
        and record.get("message", "").startswith(
            crawl_engine.CATEGORY_OUTCOME_PREFIX
        )
    ]
    assert [record["message"] for record in outcomes] == [
        crawl_engine.CATEGORY_OUTCOME_PREFIX
        + json.dumps(
            {"category": "Bessarabian Collection", "status": "searched"},
            ensure_ascii=False,
        ),
        crawl_engine.CATEGORY_OUTCOME_PREFIX
        + json.dumps(
            {"category": "Cemetery Records", "status": "unfetchable"},
            ensure_ascii=False,
        ),
    ]


def test_request_count_falls_back_to_the_live_session_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    """A run whose finished line is missing still reports its true count."""

    monkeypatch.chdir(tmp_path)

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        state.session.spend(4)
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    graph, request_count = asyncio.run(
        run_crawl_offload(_config(), {}, "no-finished-line")
    )

    assert isinstance(graph, PersonGraph)
    assert request_count == 4
    finished = _events(_records("no-finished-line"), "finished")
    assert len(finished) == 1
    assert finished[0]["request_count"] == 4


def test_a_failing_crawl_is_recorded_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        state.session.spend(2)
        document_texts[DOC_URL_A] = DOC_TEXT_A
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        raise RuntimeError("synthetic crawl failure")

    _install_synthetic(monkeypatch, synthetic)

    with pytest.raises(RuntimeError, match="synthetic crawl failure"):
        asyncio.run(run_crawl_offload(_config(), {}, "failed-crawl"))

    records = _records("failed-crawl")
    failed = _events(records, "failed")
    assert len(failed) == 1
    assert failed[0]["error_type"] == "RuntimeError"
    assert failed[0]["request_count"] == 2
    assert records[-1]["event"] == "failed"
    assert _events(records, "finished") == []
    assert _events(records, "document")[0]["url"] == DOC_URL_A


def test_sidecar_path_cannot_escape_the_state_directory(
    run_state_root: Path,
) -> None:
    path = sidecar_path("../../etc/passwd")

    assert path.parent == run_state_root
    assert ".." not in path.parts
    assert path.name.endswith("_sidecar.jsonl")

    with pytest.raises(ValueError, match="run_id"):
        sidecar_path("/")


def test_interruption_leaves_recoverable_state_without_double_spending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    reached = threading.Event()
    release = threading.Event()

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        logger.info("Starting crawl from Synthetic Person (tree search depth 0)")
        state.session.spend()
        document_texts[DOC_URL_A] = DOC_TEXT_A
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        reached.set()
        if not release.wait(5):
            raise AssertionError("the test never released the synthetic crawl")
        # The caller is already cancelled; this is the orphaned worker thread
        # still running, exactly as it would after a client disconnect.
        state.session.spend()
        document_texts[DOC_URL_B] = DOC_TEXT_B
        logger.info(
            "Crawl finished: 1 people, 0 relationships, %d requests used "
            "(0 served from cache).",
            state.session.request_count,
        )
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)
    document_texts: dict[str, str] = {}

    async def scenario() -> None:
        task = asyncio.create_task(
            run_crawl_offload(_config(), document_texts, "interrupted")
        )
        assert await asyncio.to_thread(reached.wait, 5), "the synthetic crawl never ran"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Let the orphaned worker thread finish before the executor shutdown
        # waits for it; its later writes must not reach the frozen sidecar.
        release.set()

    asyncio.run(scenario())

    records = _records("interrupted")
    interrupted = _events(records, "interrupted")
    assert len(interrupted) == 1, "the interruption was not recorded exactly once"
    assert interrupted[0]["request_count"] == 1
    assert interrupted[0]["documents"] == 1
    assert records[-1]["event"] == "interrupted"
    assert _events(records, "finished") == []

    # Recovery has the document and its progress; the second (post-cancel)
    # request and document were never persisted and never mirrored.
    assert _events(records, "document") == [
        {
            "event": "document",
            "url": DOC_URL_A,
            "text": DOC_TEXT_A,
            "request_count": 1,
        }
    ]
    progress = _events(records, "progress")
    assert progress and max(record["request_count"] for record in progress) == 1
    assert document_texts == {DOC_URL_A: DOC_TEXT_A}
    assert all(record.get("url") != DOC_URL_B for record in records)


def test_build_crawl_config_never_truncates_a_single_person_extraction() -> None:
    config = _config()

    assert isinstance(config, CrawlConfig)
    assert config.max_requests == 100
    assert config.max_requests >= 44
    assert config.request_delay_seconds == 1.0
    assert config.contact == SYNTHETIC_CONTACT
    assert config.categories == []


def test_offload_refuses_an_unusable_config_before_any_crawl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_state_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[str] = []
    _install_synthetic(monkeypatch, lambda *args, **kwargs: PersonGraph(), calls)

    empty_contact = CrawlConfig(
        given_name="Anna", surname="Beispiel", contact="", categories=[]
    )
    with pytest.raises(ValueError, match="contact"):
        asyncio.run(run_crawl_offload(empty_contact, {}, "no-contact"))

    starved_budget = CrawlConfig(
        given_name="Anna",
        surname="Beispiel",
        contact=SYNTHETIC_CONTACT,
        max_requests=43,
        categories=[],
    )
    with pytest.raises(ValueError, match="max_requests"):
        asyncio.run(run_crawl_offload(starved_budget, {}, "starved"))

    rushed_delay = CrawlConfig(
        given_name="Anna",
        surname="Beispiel",
        contact=SYNTHETIC_CONTACT,
        request_delay_seconds=0.1,
        categories=[],
    )
    with pytest.raises(ValueError, match="request_delay_seconds"):
        asyncio.run(run_crawl_offload(rushed_delay, {}, "rushed"))

    narrowed = CrawlConfig(
        given_name="Anna",
        surname="Beispiel",
        contact=SYNTHETIC_CONTACT,
        categories=["Bessarabian Collection"],
    )
    with pytest.raises(ValueError, match="categories"):
        asyncio.run(run_crawl_offload(narrowed, {}, "narrowed"))

    assert calls == [], "a refused config still reached the crawl"
    assert not sidecar_path("no-contact").exists()
    assert not sidecar_path("starved").exists()
    assert not sidecar_path("rushed").exists()
    assert not sidecar_path("narrowed").exists()


def test_cancel_stops_the_worker_from_issuing_further_site_requests(
    monkeypatch: pytest.MonkeyPatch, run_state_root: Path
) -> None:
    """A cancelled run stops at its next request boundary, not at run end.

    The synthetic body mirrors ``PoliteSession.get``/``post``: the engine logs
    the request line immediately before the call that reaches the site. After
    the caller cancels, the orphaned worker must abort at that boundary
    instead of spending further live requests.
    """
    reached = threading.Event()
    proceed = threading.Event()
    exited = threading.Event()
    requests: list[str] = []

    def synthetic(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        state.session = _CountingSession()
        try:
            for index in range(1, 4):
                logger.debug("GET  #%d %s", index, DOC_URL_A)
                requests.append(DOC_URL_A)  # the site request itself
                state.session.spend()
                if index == 1:
                    reached.set()
                    if not proceed.wait(5):
                        raise AssertionError("the test never released the crawl")
        finally:
            exited.set()
        return PersonGraph()

    _install_synthetic(monkeypatch, synthetic)

    async def scenario() -> None:
        task = asyncio.create_task(
            run_crawl_offload(_config(), {}, "cancel-stops")
        )
        assert await asyncio.to_thread(reached.wait, 5), "the synthetic crawl never ran"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The cancel signal is set; only now may the orphan reach its next
        # request boundary, where it must stop instead of issuing a request.
        proceed.set()

    asyncio.run(scenario())

    assert exited.wait(5), "the orphaned worker thread never stopped"
    assert requests == [DOC_URL_A], (
        "the cancelled worker issued a further live site request"
    )


def test_a_second_run_never_overlaps_a_live_cancelled_orphan(
    monkeypatch: pytest.MonkeyPatch, run_state_root: Path
) -> None:
    """The retry starts only after the orphan exited: no stacked overshoot."""
    reached = threading.Event()
    first_exited = threading.Event()
    active = {"count": 0, "max": 0}
    sequence: list[str] = []
    lock = threading.Lock()

    def enter(label: str) -> None:
        with lock:
            active["count"] += 1
            active["max"] = max(active["max"], active["count"])
            sequence.append(f"enter:{label}")

    def leave(label: str) -> None:
        with lock:
            active["count"] -= 1
            sequence.append(f"exit:{label}")

    def first(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        enter("first")
        state.session = _CountingSession()
        try:
            logger.debug("GET  #1 %s", DOC_URL_A)
            state.session.spend()
            reached.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                logger.debug("waiting between requests")
                time.sleep(0.02)
        finally:
            leave("first")
            first_exited.set()
        return PersonGraph()

    def second(
        config: CrawlConfig,
        logger: Any,
        state: Any,
        document_texts: dict[str, str],
    ) -> PersonGraph:
        enter("second")
        state.session = _CountingSession()
        try:
            logger.debug("GET  #1 %s", DOC_URL_B)
            state.session.spend()
            document_texts[DOC_URL_B] = DOC_TEXT_B
            logger.info(
                "Crawl finished: 0 people, 0 relationships, %d requests used "
                "(0 served from cache).",
                state.session.request_count,
            )
        finally:
            leave("second")
        return PersonGraph()

    def dispatch(*args: Any, **kwargs: Any) -> PersonGraph:
        logger = args[1]
        if logger.name.endswith(".orphan-first"):
            return first(*args, **kwargs)
        return second(*args, **kwargs)

    _install_synthetic(monkeypatch, dispatch)

    async def scenario() -> tuple[PersonGraph, int]:
        first_task = asyncio.create_task(
            run_crawl_offload(_config(), {}, "orphan-first")
        )
        assert await asyncio.to_thread(reached.wait, 5), "the first crawl never ran"
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task
        # Retry immediately, without waiting for the orphan: it must wait.
        return await run_crawl_offload(_config(), {}, "orphan-second")

    graph, request_count = asyncio.run(scenario())

    assert isinstance(graph, PersonGraph)
    assert request_count == 1
    assert first_exited.is_set(), "the first crawl never stopped"
    assert active["max"] == 1, f"two crawls ran at once: {sequence}"
    assert sequence.index("exit:first") < sequence.index("enter:second")


def test_sidecar_path_is_anchored_to_the_checkout_and_gitignored_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run state follows the checkout, not the process working directory."""
    state_dir = REPO_ROOT / ".odessa_state" / "runs"
    anchored = sidecar_path("anchored-check")

    assert crawl_engine.RUN_STATE_ROOT.is_absolute()
    assert crawl_engine.RUN_STATE_ROOT == state_dir

    monkeypatch.chdir(tmp_path)
    from_outside = sidecar_path("anchored-check")

    assert from_outside == anchored, "the sidecar path moved with the cwd"
    assert from_outside.is_relative_to(state_dir)
    assert not from_outside.is_relative_to(tmp_path)

    result = subprocess.run(
        ["git", "check-ignore", "--quiet", str(from_outside.resolve())],
        cwd=REPO_ROOT,
        capture_output=True,
    )

    assert result.returncode == 0, (
        f"{from_outside} is not gitignored; quotation text must never be tracked"
    )
