"""SC6 confirmation gate: explicit confirmation, durable receipts, dry-run.

A transmission runs only through :func:`confirm_transmission` with a
confirmation that equals the plan's deterministic ``transmission_id`` — the
canonical fact set plus the configured target tree UUID. The gate is a
one-shot: it records a durable pending receipt under the gitignored state tree,
runs the transport callback inside the transmit lock, then records the applied
receipt. A re-issue from a fresh gate instance or a separate process finds the
applied receipt and does not write again. An interrupted write leaves an
interrupted receipt; a re-issue refuses until the operator verifies the tree
and removes that receipt explicitly. The dry-run proposal never writes a
receipt and never acts as confirmation.

Subjects are long-dead public figures from the sanctioned pool; facts and
quotations are synthetic (C2/C3, N10).
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import odessa_mcp.confirm as confirm
import odessa_mcp.transmit_lock as transmit_lock
from odessa_mcp.gramps_conn import GrampsConnection
from odessa_mcp.mapping import map_fact_set, with_transport

REPO_ROOT = Path(__file__).resolve().parents[1]
TREE = "00000000-0000-4000-8000-00000000a007"
OTHER_TREE = "00000000-0000-4000-8000-00000000b008"

DOC_A = "https://documents.example.invalid/sample/one"
DOC_B = "https://documents.example.invalid/sample/two"
QUOTE_A = "  Beispielzeile: Müller — „1874“\nZweite Zeile:\tOdessa  \n"
QUOTE_B = "Musterzeile B: *geb. 1874*; Ort: Odessa\n"


def _fact(
    fact_id: str = "P1/birth_year",
    person_id: str = "P1",
    field: str = "birth_year",
    value: str = "1874",
    document_url: str = DOC_A,
    quotation: str = QUOTE_A,
    note: str = "",
) -> dict[str, str]:
    return {
        "fact_id": fact_id,
        "person_id": person_id,
        "field": field,
        "value": value,
        "document_url": document_url,
        "quotation": quotation,
        "note": note,
    }


FACTS = [
    _fact(),
    _fact(
        fact_id="P1/birth_place",
        field="birth_place",
        value="Odessa",
        document_url=DOC_B,
        quotation=QUOTE_B,
    ),
]


@pytest.fixture
def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Redirect the receipt store and transmit slot to throwaway paths."""
    receipt_dir = tmp_path / "state" / "transmit-receipts"
    lock_path = tmp_path / "state" / "transmit-slot.lock"
    monkeypatch.setattr(confirm, "RECEIPT_DIR", receipt_dir)
    monkeypatch.setattr(transmit_lock, "LOCK_PATH", lock_path)
    monkeypatch.setattr(
        confirm,
        "load_gramps_connection",
        lambda: GrampsConnection("http://gramps.invalid", "synthetic", "p", TREE),
    )
    return SimpleNamespace(receipt_dir=receipt_dir, lock_path=lock_path)


def _plan(facts: list[dict[str, str]] | None = None):
    return map_fact_set(FACTS if facts is None else facts)


def _receipt_files(receipt_dir: Path) -> list[Path]:
    if not receipt_dir.exists():
        return []
    return sorted(receipt_dir.glob("*.json"))


def _write_receipt(path: Path, transmission_id: str, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "transmission_id": transmission_id,
                "tree_uuid": TREE,
                "fact_count": len(FACTS),
                "status": status,
                "created_at": "2026-12-01T00:00:00+00:00",
                "updated_at": "2026-12-01T00:00:00+00:00",
                "pid": 1,
            }
        ),
        encoding="utf-8",
    )


# --- deterministic transmission identity -----------------------------------


def test_transmission_id_is_deterministic_and_fact_order_independent() -> None:
    first = confirm.transmission_id(FACTS, TREE)

    assert first == confirm.transmission_id(list(reversed(FACTS)), TREE)
    assert first == confirm.transmission_id(FACTS, TREE)
    assert first.startswith("txn-")


def test_transmission_id_is_bound_to_the_target_tree() -> None:
    assert confirm.transmission_id(FACTS, TREE) != confirm.transmission_id(
        FACTS, OTHER_TREE
    )
    assert confirm.transmission_id(FACTS, f"  {TREE}  ") == confirm.transmission_id(
        FACTS, TREE
    )


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("fact_id", "P1/other"),
        ("person_id", "P2"),
        ("field", "death_year"),
        ("value", "1875"),
        ("document_url", DOC_B),
        ("quotation", QUOTE_B),
        ("note", "different note"),
    ],
)
def test_transmission_id_changes_with_any_fact_field(
    field: str, replacement: str
) -> None:
    changed = [dict(fact) for fact in FACTS]
    changed[0][field] = replacement

    assert confirm.transmission_id(changed, TREE) != confirm.transmission_id(
        FACTS, TREE
    )


def test_empty_fact_set_has_a_deterministic_identity() -> None:
    assert confirm.transmission_id([], TREE) == confirm.transmission_id([], TREE)
    assert confirm.transmission_id([], TREE) != confirm.transmission_id(FACTS, TREE)


# --- dry-run ---------------------------------------------------------------


def test_propose_lists_the_changes_without_applying_or_recording_a_receipt(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    expected = confirm.transmission_id(FACTS, TREE)

    proposal = confirm.propose_transmission(plan)

    assert proposal.transmission_id == expected
    assert proposal.tree_uuid == TREE
    assert proposal.fact_count == len(FACTS)
    assert proposal.zero_records is False
    assert proposal.applied is False
    assert proposal.changes
    assert {change.object_kind for change in proposal.changes} >= {"person", "event"}
    assert _receipt_files(gate.receipt_dir) == []


def test_propose_never_authorizes_a_write(gate: SimpleNamespace) -> None:
    plan = _plan()
    proposal = confirm.propose_transmission(plan)
    writes: list[object] = []

    missing = confirm.confirm_transmission(
        plan, "", apply=lambda written: writes.append(written)
    )
    mismatched = confirm.confirm_transmission(
        plan,
        proposal.transmission_id + "-not-it",
        apply=lambda written: writes.append(written),
    )

    assert missing.status == confirm.STATUS_REFUSED
    assert mismatched.status == confirm.STATUS_REFUSED
    assert writes == []
    assert _receipt_files(gate.receipt_dir) == []


def test_propose_on_an_empty_fact_set_reports_zero_records(
    gate: SimpleNamespace,
) -> None:
    proposal = confirm.propose_transmission(map_fact_set([]))

    assert proposal.zero_records is True
    assert proposal.fact_count == 0
    assert proposal.changes == ()
    assert _receipt_files(gate.receipt_dir) == []


# --- explicit confirmation -------------------------------------------------


def test_missing_confirmation_refuses_before_any_write(gate: SimpleNamespace) -> None:
    plan = _plan()
    writes: list[object] = []

    for confirmation in ("", "   ", None):
        result = confirm.confirm_transmission(
            plan, confirmation, apply=lambda written: writes.append(written)
        )
        assert result.status == confirm.STATUS_REFUSED
        assert result.reason
        assert result.applied is False
        assert result.wrote is False

    assert writes == []
    assert _receipt_files(gate.receipt_dir) == []


def test_mismatched_confirmation_refuses_before_any_write(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan,
        confirm.transmission_id(FACTS, OTHER_TREE),
        apply=lambda written: writes.append(written),
    )

    assert result.status == confirm.STATUS_REFUSED
    assert "match" in result.reason
    assert result.applied is False
    assert writes == []
    assert _receipt_files(gate.receipt_dir) == []


def test_valid_confirmation_applies_once_and_records_the_applied_receipt(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_APPLIED
    assert result.applied is True
    assert result.wrote is True
    assert result.transmission_id == transmission_id
    assert writes == [plan]

    receipt = json.loads(
        confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "applied"
    assert receipt["transmission_id"] == transmission_id
    assert receipt["tree_uuid"] == TREE
    assert receipt["fact_count"] == len(FACTS)


def test_pending_receipt_is_recorded_before_the_transport_runs(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    observed: list[str] = []

    def transport(_plan) -> None:
        receipt = json.loads(
            confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
        )
        observed.append(receipt["status"])

    result = confirm.confirm_transmission(plan, transmission_id, apply=transport)

    assert result.status == confirm.STATUS_APPLIED
    assert observed == ["pending"]


# --- idempotence: the applied receipt is durable ---------------------------


def test_reissue_in_the_same_process_does_not_write_again(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[object] = []

    first = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )
    second = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert first.status == confirm.STATUS_APPLIED
    assert second.status == confirm.STATUS_ALREADY_APPLIED
    assert second.applied is True
    assert second.wrote is False
    assert writes == [plan]


def test_reissue_in_a_fresh_gate_instance_does_not_write_again(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[object] = []
    confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    importlib.reload(confirm)
    monkeypatch.setattr(confirm, "RECEIPT_DIR", gate.receipt_dir)
    monkeypatch.setattr(
        confirm,
        "load_gramps_connection",
        lambda: GrampsConnection("http://gramps.invalid", "synthetic", "p", TREE),
    )

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_ALREADY_APPLIED
    assert writes == [plan]


CHILD_SCRIPT = """
import json
import sys
import time
from pathlib import Path

from odessa_mcp.gramps_conn import GrampsConnection
import odessa_mcp.confirm as confirm
import odessa_mcp.transmit_lock as transmit_lock
from odessa_mcp.mapping import map_fact_set

config = json.loads(sys.argv[1])
confirm.RECEIPT_DIR = Path(config["receipt_dir"])
transmit_lock.LOCK_PATH = Path(config["lock_path"])
confirm.load_gramps_connection = lambda: GrampsConnection(
    "http://gramps.invalid", "synthetic", "p", config["tree_uuid"]
)
plan = map_fact_set(config["facts"])

start_file = Path(config["start_file"])
deadline = time.monotonic() + 15
while not start_file.exists():
    if time.monotonic() > deadline:
        raise SystemExit("timed out waiting for the start file")
    time.sleep(0.01)


def transport(_plan):
    with open(config["write_log"], "a", encoding="utf-8") as log:
        log.write(config["label"] + "\\n")
    if config["sleep_seconds"]:
        time.sleep(config["sleep_seconds"])


result = confirm.confirm_transmission(
    plan, config["confirmation"], apply=transport
)
Path(config["result_path"]).write_text(
    json.dumps(
        {
            "status": result.status,
            "applied": result.applied,
            "wrote": result.wrote,
        }
    ),
    encoding="utf-8",
)
"""


def _start_child(
    tmp_path: Path,
    gate: SimpleNamespace,
    confirmation: str,
    label: str,
    *,
    start_file: Path,
    sleep_seconds: float = 0.0,
) -> tuple[subprocess.Popen[str], Path]:
    write_log = tmp_path / "writes.log"
    result_path = tmp_path / f"result-{label}.json"
    config = {
        "receipt_dir": str(gate.receipt_dir),
        "lock_path": str(gate.lock_path),
        "tree_uuid": TREE,
        "facts": FACTS,
        "confirmation": confirmation,
        "write_log": str(write_log),
        "result_path": str(result_path),
        "start_file": str(start_file),
        "label": label,
        "sleep_seconds": sleep_seconds,
    }
    process = subprocess.Popen(
        [sys.executable, "-c", CHILD_SCRIPT, json.dumps(config)],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return process, result_path


def _finish_child(
    process: subprocess.Popen[str], result_path: Path
) -> dict[str, object]:
    stdout, stderr = process.communicate(timeout=30)
    assert process.returncode == 0, f"child failed: {stdout}\n{stderr}"
    assert stdout == ""
    assert stderr == ""
    return json.loads(result_path.read_text(encoding="utf-8"))


def test_reissue_from_a_separate_process_does_not_write_again(
    gate: SimpleNamespace, tmp_path: Path
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[object] = []
    confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    start_file = tmp_path / "go"
    start_file.write_text("go", encoding="utf-8")
    process, result_path = _start_child(
        tmp_path, gate, transmission_id, "child", start_file=start_file
    )
    result = _finish_child(process, result_path)

    assert result["status"] == confirm.STATUS_ALREADY_APPLIED
    assert result["applied"] is True
    assert result["wrote"] is False
    assert (tmp_path / "writes.log").exists() is False
    assert writes == [plan]


def test_two_concurrent_processes_apply_the_transmission_once(
    gate: SimpleNamespace, tmp_path: Path
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)
    start_file = tmp_path / "go"
    first, first_result = _start_child(
        tmp_path,
        gate,
        transmission_id,
        "first",
        start_file=start_file,
        sleep_seconds=0.4,
    )
    second, second_result = _start_child(
        tmp_path,
        gate,
        transmission_id,
        "second",
        start_file=start_file,
        sleep_seconds=0.4,
    )
    start_file.write_text("go", encoding="utf-8")

    results = [_finish_child(first, first_result), _finish_child(second, second_result)]

    assert sorted(result["status"] for result in results) == [
        confirm.STATUS_ALREADY_APPLIED,
        confirm.STATUS_APPLIED,
    ]
    assert [result["wrote"] for result in results].count(True) == 1
    lines = (tmp_path / "writes.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_reissue_without_a_bound_transport_still_reports_already_applied(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    confirm.confirm_transmission(plan, transmission_id, apply=lambda written: None)

    fresh_plan = _plan()
    result = confirm.confirm_transmission(fresh_plan, transmission_id)

    assert result.status == confirm.STATUS_ALREADY_APPLIED
    assert result.applied is True
    assert result.wrote is False


def test_two_argument_contract_applies_when_the_route_binds_its_transport(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[object] = []
    bound = with_transport(plan, lambda written: writes.append(written))

    first = confirm.confirm_transmission(bound, transmission_id)
    second = confirm.confirm_transmission(bound, transmission_id)

    assert first.status == confirm.STATUS_APPLIED
    assert first.wrote is True
    assert second.status == confirm.STATUS_ALREADY_APPLIED
    assert second.wrote is False
    assert len(writes) == 1


def test_the_scormave_route_shares_the_direct_routes_receipt(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    direct_writes: list[object] = []
    scormave_writes: list[object] = []

    direct = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: direct_writes.append(written)
    )
    scormave = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: scormave_writes.append(written)
    )

    assert direct.status == confirm.STATUS_APPLIED
    assert scormave.status == confirm.STATUS_ALREADY_APPLIED
    assert direct_writes == [plan]
    assert scormave_writes == []


# --- interrupted writes and recovery ---------------------------------------


def test_interrupted_write_is_not_retried_until_the_receipt_is_removed(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    writes: list[str] = []

    def failing(_plan) -> None:
        writes.append("first")
        raise RuntimeError("transport exploded")

    with pytest.raises(RuntimeError, match="transport exploded"):
        confirm.confirm_transmission(plan, transmission_id, apply=failing)

    receipt = json.loads(
        confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "interrupted"
    assert receipt["error_type"] == "RuntimeError"

    retry = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append("retry")
    )
    assert retry.status == confirm.STATUS_INCOMPLETE
    assert retry.applied is False
    assert writes == ["first"]

    # Recovery is explicit operator action: verify the tree, remove the
    # interrupted receipt, then re-issue the confirmed transmission.
    confirm.receipt_path(transmission_id).unlink()
    recovered = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append("recovered")
    )
    assert recovered.status == confirm.STATUS_APPLIED
    assert writes == ["first", "recovered"]


def test_preexisting_pending_receipt_blocks_a_write(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    _write_receipt(confirm.receipt_path(transmission_id), transmission_id, "pending")
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_INCOMPLETE
    assert result.applied is False
    assert writes == []


def test_receipt_for_a_different_plan_metadata_blocks_a_write(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    path = confirm.receipt_path(transmission_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "transmission_id": transmission_id,
                "tree_uuid": OTHER_TREE,
                "fact_count": len(FACTS),
                "status": "applied",
            }
        ),
        encoding="utf-8",
    )
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_INCOMPLETE
    assert writes == []


def test_corrupt_receipt_blocks_a_write(
    gate: SimpleNamespace,
) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    path = confirm.receipt_path(transmission_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_INCOMPLETE
    assert result.reason
    assert writes == []


# --- empty fact set and unconfigured tree ----------------------------------


def test_confirmed_empty_fact_set_is_a_zero_record_report(
    gate: SimpleNamespace,
) -> None:
    plan = map_fact_set([])
    transmission_id = confirm.transmission_id([], TREE)
    writes: list[object] = []

    result = confirm.confirm_transmission(
        plan, transmission_id, apply=lambda written: writes.append(written)
    )

    assert result.status == confirm.STATUS_ZERO_RECORDS
    assert result.applied is False
    assert result.fact_count == 0
    assert result.reason
    assert writes == []
    assert _receipt_files(gate.receipt_dir) == []


def test_unconfirmed_empty_fact_set_is_still_refused(
    gate: SimpleNamespace,
) -> None:
    result = confirm.confirm_transmission(map_fact_set([]), "", apply=None)

    assert result.status == confirm.STATUS_REFUSED
    assert _receipt_files(gate.receipt_dir) == []


def test_unconfigured_tree_refuses_to_propose_or_confirm(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        confirm,
        "load_gramps_connection",
        lambda: GrampsConnection("", "", "", ""),
    )
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)

    with pytest.raises(confirm.TransmissionUnconfigured):
        confirm.propose_transmission(plan)
    with pytest.raises(confirm.TransmissionUnconfigured):
        confirm.confirm_transmission(plan, transmission_id, apply=None)


# --- receipt storage -------------------------------------------------------


def test_receipts_live_under_the_gitignored_state_tree() -> None:
    assert confirm.RECEIPT_DIR.is_relative_to(REPO_ROOT / ".odessa_state")
    ignored = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert ".odessa_state/" in ignored

def test_receipt_does_not_store_fact_content(gate: SimpleNamespace) -> None:
    plan = _plan()
    transmission_id = confirm.transmission_id(FACTS, TREE)
    confirm.confirm_transmission(plan, transmission_id, apply=lambda written: None)

    stored = confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    for secret in (QUOTE_A, DOC_A, "P1/birth_year", "1874", "Odessa"):
        assert secret not in stored
