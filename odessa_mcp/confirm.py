"""The confirmation veto and its durable one-shot receipts.

No transmission may happen without an explicit confirmation. The confirmation
is the plan's deterministic ``transmission_id`` — a digest of the canonical
fact set plus the configured target tree UUID — so a caller cannot invent a
fresh key to bypass idempotence, and both transmit routes resolve the same id
for the same facts and tree.

The gate is a one-shot. It records a **pending** receipt under the gitignored
state tree, calls the route's transport while holding the cross-process
transmit lock, and records an **applied** receipt only after the transport
returns. A re-issue (same process, a fresh gate instance, a separate process,
or the other route) finds the applied receipt and reports ``already_applied``
without calling the transport again. An interrupted write leaves an
``interrupted`` receipt; a re-issue refuses until the operator has verified the
tree and explicitly removed that receipt — the gate never guesses whether a
partial write landed.

The dry-run is a separate function. :func:`propose_transmission` describes the
changes and the id to confirm, writes no receipt, and is never itself an
authorization.

A route binds its transport to the plan with
:func:`odessa_mcp.mapping.with_transport` (or passes it as ``apply``), so the
gate itself brackets the actual write between the two receipts. The gate owns
the transmit lock for that whole section; a route must not hold the lock
around this call.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from odessa_mcp.gramps_conn import load_gramps_connection
from odessa_mcp.mapping import (
    FACT_FIELDS,
    FactRecord,
    GrampsPlan,
    canonical_facts,
)
from odessa_mcp.transmit_lock import acquire_transmit_lock, release_transmit_lock

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = REPO_ROOT / ".odessa_state"
RECEIPT_DIR = STATE_DIR / "transmit-receipts"

TRANSMISSION_ID_VERSION = 1
RECEIPT_SCHEMA_VERSION = 1

STATUS_APPLIED = "applied"
STATUS_ALREADY_APPLIED = "already_applied"
STATUS_REFUSED = "refused"
STATUS_ZERO_RECORDS = "zero_records"
STATUS_INCOMPLETE = "incomplete"
STATUS_NO_TRANSPORT = "no_transport"
STATUS_BUSY = "busy"

RECEIPT_PENDING = "pending"
RECEIPT_APPLIED = "applied"
RECEIPT_INTERRUPTED = "interrupted"
RECEIPT_CORRUPT = "corrupt"

REASON_MISSING_CONFIRMATION = "the explicit confirmation is missing"
REASON_MISMATCHED_CONFIRMATION = (
    "the confirmation does not match the plan's transmission_id"
)
REASON_ZERO_RECORDS = (
    "the fact set is empty; this is a zero-record no-op and nothing was written"
)
REASON_NO_TRANSPORT = (
    "no transport was supplied; the gate does not record an applied "
    "transmission without the write"
)
REASON_BUSY = "the transmit slot is held; no write was made"


class TransmissionUnconfigured(RuntimeError):
    """The target Gramps tree UUID is not configured, so no id can be bound."""


@dataclass(frozen=True)
class ProposedChange:
    """One object the dry-run would create, with the facts that justify it."""

    object_kind: str
    object_id: str
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    """A dry-run description of a transmission; never an application."""

    transmission_id: str
    tree_uuid: str
    fact_count: int
    changes: tuple[ProposedChange, ...]
    zero_records: bool
    applied: bool = False


@dataclass(frozen=True)
class ConfirmResult:
    """The outcome of one confirmation attempt.

    ``applied`` means the transmission exists in the tree: true for both this
    call's ``applied`` and a re-issue's ``already_applied``. ``wrote`` is true
    only when this call invoked the transport.
    """

    status: str
    transmission_id: str
    fact_count: int
    applied: bool
    wrote: bool
    reason: str = ""
    apply_result: Any = field(default=None, repr=False, compare=False)


def transmission_id(facts: list[FactRecord], tree_uuid: str) -> str:
    """The deterministic transmission identity: canonical facts + target tree.

    The fact order and identical duplicates do not affect the id; any change
    to a fact field or to the target tree does. The id is the value the
    operator confirms explicitly.
    """
    target = _require_tree_uuid(tree_uuid)
    canonical = canonical_facts(facts)
    payload = {
        "version": TRANSMISSION_ID_VERSION,
        "tree_uuid": target,
        "facts": [[record[key] for key in FACT_FIELDS] for record in canonical],
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"txn-{digest}"


def propose_transmission(plan: GrampsPlan) -> Proposal:
    """Describe the changes and id without applying, writing, or confirming."""
    target = _target_tree_uuid()
    identity = transmission_id(list(plan.facts), target)
    return Proposal(
        transmission_id=identity,
        tree_uuid=target,
        fact_count=len(plan.facts),
        changes=_proposed_changes(plan),
        zero_records=not plan.facts,
    )


def confirm_transmission(
    plan: GrampsPlan,
    confirmation: str,
    *,
    apply: Callable[[GrampsPlan], Any] | None = None,
) -> ConfirmResult:
    """Apply one confirmed transmission exactly once.

    ``confirmation`` must equal the plan's deterministic ``transmission_id``.
    ``apply`` is the route's transport, or the transport bound onto the plan
    with :func:`odessa_mcp.mapping.with_transport`; the gate calls it while
    holding the transmit lock, between the pending and applied receipts. Do not
    hold the transmit lock around this call — the gate owns it for the whole
    write section. The transport must raise when the write did not complete; a
    normal return is recorded as applied.

    Returns ``refused`` before touching the receipt store for a missing or
    mismatched confirmation, ``zero_records`` for an empty fact set (N6),
    ``no_transport`` when no write callback is bound, ``busy`` when the
    transmit slot cannot be held, ``already_applied`` for a re-issue,
    ``incomplete`` when a pending or interrupted receipt needs operator
    recovery, and ``applied`` after a successful transport call.
    """
    target = _target_tree_uuid()
    identity = transmission_id(list(plan.facts), target)
    fact_count = len(plan.facts)

    if not isinstance(confirmation, str) or not confirmation.strip():
        return _result(
            STATUS_REFUSED, identity, fact_count, REASON_MISSING_CONFIRMATION
        )
    if confirmation.strip() != identity:
        return _result(
            STATUS_REFUSED, identity, fact_count, REASON_MISMATCHED_CONFIRMATION
        )
    if fact_count == 0:
        return _result(STATUS_ZERO_RECORDS, identity, fact_count, REASON_ZERO_RECORDS)

    lock = acquire_transmit_lock(timeout=None)
    if not lock.held:
        return _result(STATUS_BUSY, identity, fact_count, REASON_BUSY)
    try:
        existing = _read_receipt(identity)
        if existing is not None:
            status = existing.get("status")
            if status in {RECEIPT_APPLIED, RECEIPT_PENDING, RECEIPT_INTERRUPTED} and (
                existing.get("tree_uuid") != target
                or existing.get("fact_count") != fact_count
            ):
                return _result(
                    STATUS_INCOMPLETE,
                    identity,
                    fact_count,
                    "the receipt does not match this plan's target tree and "
                    "fact count; verify the tree and remove the receipt before "
                    "re-issuing",
                )
            if status == RECEIPT_APPLIED:
                return ConfirmResult(
                    status=STATUS_ALREADY_APPLIED,
                    transmission_id=identity,
                    fact_count=fact_count,
                    applied=True,
                    wrote=False,
                    reason="receipt is applied",
                )
            return _result(
                STATUS_INCOMPLETE,
                identity,
                fact_count,
                _incomplete_reason(status),
            )

        transport = apply if apply is not None else plan.apply
        if transport is None:
            return _result(
                STATUS_NO_TRANSPORT, identity, fact_count, REASON_NO_TRANSPORT
            )
        if not callable(transport):
            raise TypeError("apply must be the route's transport callable")

        _write_receipt(identity, target, fact_count, RECEIPT_PENDING)
        try:
            apply_result = transport(plan)
        except Exception as error:
            _write_receipt(
                identity,
                target,
                fact_count,
                RECEIPT_INTERRUPTED,
                error_type=type(error).__name__,
            )
            raise
        _write_receipt(identity, target, fact_count, RECEIPT_APPLIED)
        return ConfirmResult(
            status=STATUS_APPLIED,
            transmission_id=identity,
            fact_count=fact_count,
            applied=True,
            wrote=True,
            apply_result=apply_result,
        )
    finally:
        release_transmit_lock(lock)


def receipt_path(identity: str) -> Path:
    """The receipt file for one transmission id (gitignored runtime state)."""
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return RECEIPT_DIR / f"{digest}.json"


def _result(
    status: str, identity: str, fact_count: int, reason: str
) -> ConfirmResult:
    return ConfirmResult(
        status=status,
        transmission_id=identity,
        fact_count=fact_count,
        applied=False,
        wrote=False,
        reason=reason,
    )


def _incomplete_reason(status: object) -> str:
    if status == RECEIPT_PENDING:
        detail = "a pending receipt exists"
    elif status == RECEIPT_INTERRUPTED:
        detail = "a prior write was interrupted"
    else:
        detail = "the receipt is unreadable"
    return (
        f"{detail}; verify the target tree and remove the receipt before "
        "re-issuing this transmission"
    )


def _target_tree_uuid() -> str:
    return _require_tree_uuid(load_gramps_connection().tree_uuid)


def _require_tree_uuid(tree_uuid: object) -> str:
    if not isinstance(tree_uuid, str) or not tree_uuid.strip():
        raise TransmissionUnconfigured(
            "the Gramps target tree UUID is not configured; a transmission "
            "cannot be bound to a tree"
        )
    return tree_uuid.strip()


def _read_receipt(identity: str) -> dict[str, Any] | None:
    """Read one receipt; a corrupt record is unsafe and blocks the write."""
    try:
        text = receipt_path(identity).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return {"status": RECEIPT_CORRUPT}
    if (
        not isinstance(record, dict)
        or record.get("transmission_id") != identity
        or record.get("status")
        not in {RECEIPT_PENDING, RECEIPT_APPLIED, RECEIPT_INTERRUPTED}
    ):
        return {"status": RECEIPT_CORRUPT}
    return record


def _write_receipt(
    identity: str,
    tree_uuid: str,
    fact_count: int,
    status: str,
    *,
    error_type: str = "",
) -> None:
    """Durably write one receipt; no fact content is ever stored."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    existing = _read_receipt(identity)
    record: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "transmission_id": identity,
        "tree_uuid": tree_uuid,
        "fact_count": fact_count,
        "status": status,
        "created_at": (existing or {}).get("created_at", now),
        "updated_at": now,
        "pid": os.getpid(),
    }
    if error_type:
        record["error_type"] = error_type

    RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    path = receipt_path(identity)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(RECEIPT_DIR)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _proposed_changes(plan: GrampsPlan) -> tuple[ProposedChange, ...]:
    changes = [
        ProposedChange("person", person.object_id, person.citation_fact_ids)
        for person in plan.people
    ]
    changes.extend(
        ProposedChange("family", family.object_id, family.citation_fact_ids)
        for family in plan.families
    )
    changes.extend(
        ProposedChange("event", event.object_id, event.citation_fact_ids)
        for event in plan.events
    )
    changes.extend(
        ProposedChange("source", source.document_url, source.fact_ids)
        for source in plan.sources
    )
    return tuple(
        sorted(changes, key=lambda change: (change.object_kind, change.object_id))
    )
