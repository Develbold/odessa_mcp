"""Cross-process transmit lock: one writer per tree, waiting instead of breaking.

Gramps trees are single-writer; the SQLite backend rejects concurrent writers
and the 6.0.1+ two-phase metadata write can race and corrupt. Transmissions
therefore serialize on one advisory ``fcntl`` lock held for the whole write
section — the same gitignored-slot pattern the crawl uses. Acquisition BLOCKS
on a held slot (E6): a second process waits, records that it waited, and only
enters the write section after the holder releases. A held lock is never
auto-broken: no unlink, no ``LOCK_UN`` on another process's descriptor, and no
``--force-unlock`` equivalent.
"""

from __future__ import annotations

import fcntl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

#: One transmit slot shared by every process on this checkout. The slot lives
#: under the anchored gitignored state tree so the lock file itself is never
#: tracked and every stdio server process races the same inode.
LOCK_PATH = Path(__file__).resolve().parents[1] / ".odessa_state" / "transmit-slot.lock"

STATUS_ACQUIRED = "acquired"
STATUS_WAITING = "waiting"
STATUS_TIMED_OUT = "timed_out"

_POLL_INTERVAL_SECONDS = 0.05


@dataclass
class TransmitLock:
    """One acquisition attempt's outcome over the transmit slot.

    ``status`` records how the slot was obtained: ``acquired`` when it was
    free, ``waiting`` when another writer held it and this acquisition blocked
    until release, ``timed_out`` when it never freed in time. Use :attr:`held`
    — not the status string — to decide whether the write section may run.
    """

    status: str
    path: Path
    waited_seconds: float = 0.0
    _handle: IO[str] | None = field(default=None, repr=False)

    @property
    def held(self) -> bool:
        """Whether this object owns the slot and may enter the write section."""
        return self._handle is not None


def acquire_transmit_lock(timeout: float | None = None) -> TransmitLock:
    """Take the transmit slot, waiting for a held slot instead of refusing.

    ``timeout=None`` blocks until the slot frees. A finite timeout blocks up
    to that many seconds and returns a ``timed_out`` lock — never a broken
    holder — when the slot is still held. A held lock is only ever waited on.
    """
    path = LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    started = time.monotonic()
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            waited_seconds = _wait_for_slot(handle, timeout, started)
            if waited_seconds is None:
                handle.close()
                return TransmitLock(
                    status=STATUS_TIMED_OUT,
                    path=path,
                    waited_seconds=time.monotonic() - started,
                )
            return TransmitLock(
                status=STATUS_WAITING,
                path=path,
                waited_seconds=waited_seconds,
                _handle=handle,
            )
        return TransmitLock(status=STATUS_ACQUIRED, path=path, _handle=handle)
    except BaseException:
        handle.close()
        raise


def release_transmit_lock(lock: TransmitLock) -> None:
    """Release a held transmit slot; a lock that is not held is a no-op."""
    handle = lock._handle
    if handle is None:
        return
    lock._handle = None
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _wait_for_slot(
    handle: IO[str], timeout: float | None, started: float
) -> float | None:
    """Block for the slot; return the wait in seconds or ``None`` on timeout."""
    if timeout is None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return time.monotonic() - started

    deadline = started + max(timeout, 0.0)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(_POLL_INTERVAL_SECONDS, remaining))
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        return time.monotonic() - started
