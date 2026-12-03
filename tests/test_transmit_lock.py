"""SC7/E6 transmit lock: blocking wait, explicit status, never auto-break.

Two real processes prove the second writer waits on the slot and cannot enter
the write section concurrently. The remaining cases use throwaway lock paths
with synthetic state. Nothing here needs Docker or a live Gramps tree.
"""

from __future__ import annotations

import json
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import odessa_mcp.transmit_lock as transmit_lock
from odessa_mcp.transmit_lock import (
    STATUS_ACQUIRED,
    STATUS_TIMED_OUT,
    STATUS_WAITING,
    acquire_transmit_lock,
    release_transmit_lock,
)


@pytest.fixture
def lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the transmit slot to a throwaway path for one test."""
    path = tmp_path / ".odessa_state" / "transmit-slot.lock"
    monkeypatch.setattr(transmit_lock, "LOCK_PATH", path)
    return path


def _waiting_writer(
    lock_path: str, log_path: str, started: Any, result_path: str
) -> None:
    """Second process: block on the slot, then write once it is granted."""
    transmit_lock.LOCK_PATH = Path(lock_path)
    started.set()
    begin = time.monotonic()
    lock = acquire_transmit_lock(timeout=10)
    waited = time.monotonic() - begin
    try:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"child {lock.status} {waited:.3f}\n")
    finally:
        release_transmit_lock(lock)
    Path(result_path).write_text(
        json.dumps({"status": lock.status, "waited": waited}), encoding="utf-8"
    )


def test_free_slot_is_acquired_without_waiting(lock_path: Path) -> None:
    lock = acquire_transmit_lock(timeout=5)

    try:
        assert lock.status == STATUS_ACQUIRED
        assert lock.held
        assert lock.waited_seconds == 0.0
        assert lock_path.exists()
    finally:
        release_transmit_lock(lock)

    assert not lock.held
    assert lock_path.exists()


def test_held_slot_blocks_then_reports_waiting(lock_path: Path) -> None:
    holder = acquire_transmit_lock(timeout=None)
    releaser = threading.Thread(
        target=lambda: (time.sleep(0.3), release_transmit_lock(holder))
    )
    releaser.start()

    second = acquire_transmit_lock(timeout=5)
    releaser.join(timeout=5)

    try:
        assert second.status == STATUS_WAITING
        assert second.held
        assert second.waited_seconds >= 0.2
    finally:
        release_transmit_lock(second)


def test_held_slot_times_out_without_breaking_the_holder(lock_path: Path) -> None:
    holder = acquire_transmit_lock(timeout=None)

    try:
        started = time.monotonic()
        attempt = acquire_transmit_lock(timeout=0.3)
        elapsed = time.monotonic() - started

        assert attempt.status == STATUS_TIMED_OUT
        assert not attempt.held
        assert attempt.waited_seconds >= 0.25
        assert elapsed >= 0.25
        assert lock_path.exists()

        # The holder still owns the slot: a further attempt still times out.
        again = acquire_transmit_lock(timeout=0.1)
        assert again.status == STATUS_TIMED_OUT
        assert not again.held
    finally:
        release_transmit_lock(holder)

    after = acquire_transmit_lock(timeout=0.1)
    try:
        assert after.status == STATUS_ACQUIRED
        assert after.held
    finally:
        release_transmit_lock(after)


def test_second_process_waits_and_cannot_enter_the_write_section(
    lock_path: Path, tmp_path: Path
) -> None:
    log_path = tmp_path / "write-section.log"
    result_path = tmp_path / "second-process.json"
    context = multiprocessing.get_context("fork")
    started = context.Event()

    holder = acquire_transmit_lock(timeout=None)
    process: Any = None
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("parent acquired\n")

        process = context.Process(
            target=_waiting_writer,
            args=(str(lock_path), str(log_path), started, str(result_path)),
        )
        process.start()

        assert started.wait(timeout=5)
        time.sleep(0.5)
        # While the parent holds the slot the child is alive but has not
        # entered the write section.
        assert process.is_alive()
        assert log_path.read_text(encoding="utf-8") == "parent acquired\n"

        with open(log_path, "a", encoding="utf-8") as log:
            log.write("parent wrote\n")
    finally:
        release_transmit_lock(holder)
        if process is not None:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    assert process is not None
    assert process.exitcode == 0

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "parent acquired"
    assert lines[1] == "parent wrote"
    assert lines[2].startswith("child waiting ")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == STATUS_WAITING
    assert result["waited"] >= 0.1
    assert lock_path.exists()
