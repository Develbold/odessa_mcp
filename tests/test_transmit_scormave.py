"""SC5/E9: transmit confirmed facts through the Scormave MCP-client route.

The route is an MCP client of Scormave/gramps-web-mcp (pinned >= 2.3.1). These
tests run it offline against a stub MCP server that speaks the real protocol
over stdio and records every ``create_records`` call, so the route's transport
is exercised end to end without a Gramps Web instance, Docker, or network.

What the suite pins: a transmission runs only through the confirmation gate
(no confirmation, no server process); the mapped records carry their citations,
the byte-exact quotation, and the document URL; the records are created through
the server's own write tool inside the gate's lock and receipts; a re-issue from
a fresh gate instance, a separate process, or the direct route reuses the same
transmission id and cannot write again (E9); and the server's read-only default,
version pin, and elicitation dialogs are honored, never bypassed.

Subjects are long-dead public figures from the sanctioned pool; every fact and
quotation is synthetic (C2/C3, N10).
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp import StdioServerParameters

import odessa_mcp.confirm as confirm
import odessa_mcp.transmit_lock as transmit_lock
import odessa_mcp.transmit_scormave as transmit_scormave
from odessa_mcp.gramps_conn import GrampsConnection
from odessa_mcp.mapping import map_fact_set

REPO_ROOT = Path(__file__).resolve().parents[1]
TREE = "00000000-0000-4000-8000-00000000a009"

DOC_A = "https://documents.example.invalid/sample/one"
DOC_B = "https://documents.example.invalid/sample/two"
DOC_C = "https://documents.example.invalid/sample/three"

# Deliberately awkward bytes: leading/trailing spaces, tabs, newlines, quotes,
# umlauts and an em dash. The route copies a quotation verbatim.
QUOTE_A = "  Beispielzeile: Müller — „1874“\nZweite Zeile:\tOdessa  \n"
QUOTE_B = "Musterzeile B: *geb. Odessa*; Randnotiz #12\n"
QUOTE_C = "Musterzeile C: cop. 1900;\tTrauzeuge: #7\n"

NAMES = {"P1": "Karl Stumpp"}


def _fact(
    fact_id: str,
    field: str,
    value: str,
    *,
    person_id: str = "P1",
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
    _fact("P1/birth_year", "birth_year", "1874"),
    _fact(
        "P1/birth_place",
        "birth_place",
        "Odessa",
        document_url=DOC_B,
        quotation=QUOTE_B,
    ),
    _fact("P1/sex", "sex", "male"),
    _fact(
        "P1/spouse",
        "spouse",
        "Anna Stumpp",
        document_url=DOC_C,
        quotation=QUOTE_C,
    ),
    _fact(
        "P1/parent-child",
        "parent-child",
        "Otto Stumpp",
        document_url=DOC_C,
        quotation=QUOTE_C,
        note="entry 12",
    ),
    _fact(
        "marriage/P1/P4/marriage_year",
        "marriage_year",
        "1900",
        document_url=DOC_C,
        quotation=QUOTE_C,
    ),
    _fact(
        "marriage/P1/P4/marriage_place",
        "marriage_place",
        "Odessa",
        document_url=DOC_C,
        quotation=QUOTE_C,
    ),
]

STUB_SERVER = '''
"""A stub Scormave/gramps-web-mcp surface that speaks MCP over stdio."""

import hashlib
import json
import os

from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel

LOG = os.environ.get("STUB_LOG", "")
PER_CALL_CAP = 50


def _log(payload):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\\n")


class Confirmation(BaseModel):
    confirm: bool


server = MCPServer(
    name="gramps-web-mcp",
    version=os.environ.get("STUB_VERSION", "2.3.1"),
)


async def create_records(
    ctx: Context,
    sources: list[dict] | None = None,
    notes: list[dict] | None = None,
    citations: list[dict] | None = None,
    events: list[dict] | None = None,
    people: list[dict] | None = None,
    families: list[dict] | None = None,
) -> str:
    """Stub create_records; unregistered when STUB_READ_ONLY is set."""
    if os.environ.get("STUB_READ_ONLY") == "1":
        raise ValueError("create_records is not published in read-only mode")
    groups = {
        "sources": sources or [],
        "notes": notes or [],
        "citations": citations or [],
        "events": events or [],
        "people": people or [],
        "families": families or [],
    }
    total = sum(len(records) for records in groups.values())
    if total > PER_CALL_CAP:
        raise ValueError(
            f"the stub received {total} records in one call; "
            f"cap is {PER_CALL_CAP}"
        )
    raw = {kind: list(records) for kind, records in groups.items()}
    elicited = None
    if os.environ.get("STUB_ELICIT") == "1":
        answer = await ctx.elicit("Create the records?", schema=Confirmation)
        elicited = answer.action
        if answer.action != "accept" or not getattr(answer, "data", None):
            _log(
                {
                    "tool": "create_records",
                    "arguments": raw,
                    "elicited": elicited,
                    "created": False,
                    "assigned": [],
                }
            )
            return f"type: Transaction\\naction: {answer.action}\\n\\nnothing changed"

    assigned = []
    lines = ["type: Transaction", f"action: created", f"records: {total}", ""]
    counters = {
        "sources": "S",
        "notes": "N",
        "citations": "C",
        "events": "E",
        "people": "I",
        "families": "F",
    }
    for kind, records in groups.items():
        for index, record in enumerate(records):
            key = record.get("key", "")
            handle = hashlib.sha1(f"{kind}:{key}".encode("utf-8")).hexdigest()
            label = f"{counters[kind]}{index + 1:04d}"
            assigned.append({"type": kind, "key": key, "handle": handle})
            lines.append(
                f"Item: stub — handle: {handle} | gramps_id: {label} "
                f"| key: {key}"
            )
    _log(
        {
            "tool": "create_records",
            "arguments": raw,
            "elicited": elicited,
            "created": True,
            "assigned": assigned,
        }
    )
    return "\\n".join(lines)


if os.environ.get("STUB_READ_ONLY") != "1":
    server.add_tool(create_records, name="create_records")


@server.tool()
def search(query: str) -> str:
    return "no matches"


if __name__ == "__main__":
    server.run("stdio")
'''


@pytest.fixture
def stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A throwaway receipt store, slot, connection, and stub server factory."""
    script = tmp_path / "scormave_stub.py"
    script.write_text(STUB_SERVER, encoding="utf-8")
    log = tmp_path / "stub-calls.jsonl"
    receipt_dir = tmp_path / "state" / "transmit-receipts"
    lock_path = tmp_path / "state" / "transmit-slot.lock"
    connection = GrampsConnection(
        "http://gramps.invalid", "synthetic", "p", TREE
    )

    monkeypatch.setattr(confirm, "RECEIPT_DIR", receipt_dir)
    monkeypatch.setattr(transmit_lock, "LOCK_PATH", lock_path)
    monkeypatch.setattr(confirm, "load_gramps_connection", lambda: connection)
    monkeypatch.setattr(
        transmit_scormave, "load_gramps_connection", lambda: connection
    )
    sqlite_checks: list[GrampsConnection] = []
    monkeypatch.setattr(
        transmit_scormave,
        "assert_sqlite_tree",
        lambda checked: sqlite_checks.append(checked),
    )

    def make_server(
        *,
        version: str = "2.3.1",
        read_only: bool = False,
        elicit: bool = False,
    ) -> StdioServerParameters:
        env = {"STUB_LOG": str(log), "STUB_VERSION": version}
        if read_only:
            env["STUB_READ_ONLY"] = "1"
        if elicit:
            env["STUB_ELICIT"] = "1"
        return StdioServerParameters(
            command=sys.executable, args=[str(script)], env=env
        )

    return SimpleNamespace(
        script=script,
        log=log,
        receipt_dir=receipt_dir,
        lock_path=lock_path,
        make_server=make_server,
        sqlite_checks=sqlite_checks,
    )


def _calls(stub: SimpleNamespace) -> list[dict[str, object]]:
    if not stub.log.exists():
        return []
    return [
        json.loads(line)
        for line in stub.log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _records(calls: list[dict[str, object]], phase: str) -> list[dict]:
    records: list[dict] = []
    for call in calls:
        records.extend(call["arguments"].get(phase) or [])
    return records


def _handles(calls: list[dict[str, object]], phase: str) -> set[str]:
    return {
        record["handle"]
        for call in calls
        for record in call["assigned"]
        if record["type"] == phase
    }


def _route(
    stub: SimpleNamespace,
    *,
    names: dict[str, str] | None = None,
    **server_options: object,
) -> transmit_scormave.ScormaveRoute:
    return transmit_scormave.ScormaveRoute(
        stub.make_server(**server_options),
        names=NAMES if names is None else names,
    )


def _receipt_transmission_id(stub: SimpleNamespace) -> str:
    receipts = sorted(stub.receipt_dir.glob("*.json"))
    assert len(receipts) == 1
    return json.loads(receipts[0].read_text(encoding="utf-8"))[
        "transmission_id"
    ]


# --- the gate precedes every write ----------------------------------------


def test_the_route_has_no_public_write_path() -> None:
    assert [
        name
        for name in dir(transmit_scormave.ScormaveRoute)
        if not name.startswith("_")
    ] == ["transmit"]


def test_a_transmission_without_confirmation_never_launches_the_server(
    stub: SimpleNamespace,
) -> None:
    route = _route(stub)
    transmission_id = confirm.transmission_id(FACTS, TREE)

    missing = route.transmit(FACTS, "")
    mismatched = route.transmit(FACTS, transmission_id + "-not-it")

    assert missing.status == confirm.STATUS_REFUSED
    assert mismatched.status == confirm.STATUS_REFUSED
    assert _calls(stub) == []
    assert list(stub.receipt_dir.glob("*.json")) == []


def test_a_dry_run_names_the_transmission_id_without_a_write(
    stub: SimpleNamespace,
) -> None:
    proposal = confirm.propose_transmission(map_fact_set(FACTS))

    assert proposal.transmission_id == confirm.transmission_id(FACTS, TREE)
    assert proposal.fact_count == len(FACTS)
    assert proposal.applied is False
    assert _calls(stub) == []
    assert list(stub.receipt_dir.glob("*.json")) == []


# --- the confirmed transmission -------------------------------------------


def test_confirmed_transmission_creates_the_mapped_records_with_citations(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)

    result = _route(stub).transmit(FACTS, transmission_id)

    assert result.status == confirm.STATUS_APPLIED
    assert result.wrote is True
    assert result.transmission_id == transmission_id
    assert stub.sqlite_checks and stub.sqlite_checks[0].tree_uuid == TREE

    calls = _calls(stub)
    assert calls
    assert {call["tool"] for call in calls} == {"create_records"}
    assert all(
        sum(len(records) for records in call["arguments"].values()) <= 50
        for call in calls
    )
    observed_phases = [
        phase
        for call in calls
        for phase, records in call["arguments"].items()
        if records
    ]
    assert observed_phases == [
        "sources",
        "notes",
        "citations",
        "events",
        "people",
        "families",
    ]
    assert result.apply_result.record_counts == {
        "sources": 3,
        "notes": 1,
        "citations": len(FACTS),
        "events": 2,
        "people": 1,
        "families": 3,
    }

    sources = _records(calls, "sources")
    assert {(record["title"], record["pubinfo"]) for record in sources} == {
        (DOC_A, DOC_A),
        (DOC_B, DOC_B),
        (DOC_C, DOC_C),
    }
    source_handles = _handles(calls, "sources")

    citations = _records(calls, "citations")
    assert len(citations) == len(FACTS)
    assert {record["page"] for record in citations} >= {
        QUOTE_A,
        QUOTE_B,
        QUOTE_C,
    }
    assert all(record["sourceHandle"] in source_handles for record in citations)
    note_handles = _handles(calls, "notes")
    notes = _records(calls, "notes")
    assert [record["text"] for record in notes] == ["entry 12"]
    assert {
        handle
        for record in citations
        for handle in record.get("noteHandles", [])
    } == note_handles

    events = _records(calls, "events")
    assert {(record["eventType"], record.get("date")) for record in events} == {
        ("Birth", "1874"),
        ("Marriage", "1900"),
    }
    event_handles = _handles(calls, "events")
    citation_handles = _handles(calls, "citations")
    for event in events:
        assert set(event["citationHandles"]) <= citation_handles

    people = _records(calls, "people")
    assert len(people) == 1
    person = people[0]
    assert person["primaryName"] == "Karl Stumpp"
    assert person["gender"] == "Male"
    assert set(person["eventRefs"]) <= event_handles
    assert set(person["citationHandles"]) <= citation_handles

    families = _records(calls, "families")
    assert len(families) == 3
    assert [family.get("relationshipType") for family in families].count(
        "Married"
    ) == 1
    assert all(
        family["fatherHandle"] in _handles(calls, "people")
        for family in families
    )
    assert all(
        set(family["citationHandles"]) <= citation_handles
        for family in families
    )
    family_attributes = [
        attribute
        for family in families
        for attribute in family.get("attributes", [])
    ]
    assert {"type": "spouse", "value": "Anna Stumpp"} in family_attributes
    assert {"type": "child", "value": "Otto Stumpp"} in family_attributes


# --- one-shot receipts: fresh instance, separate process, other route ------


def test_reissue_in_a_fresh_gate_instance_does_not_write_again(
    stub: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)
    first = _route(stub).transmit(FACTS, transmission_id)
    calls_after_first = len(_calls(stub))
    assert first.status == confirm.STATUS_APPLIED

    importlib.reload(confirm)
    importlib.reload(transmit_scormave)
    monkeypatch.setattr(confirm, "RECEIPT_DIR", stub.receipt_dir)
    connection = GrampsConnection(
        "http://gramps.invalid", "synthetic", "p", TREE
    )
    monkeypatch.setattr(confirm, "load_gramps_connection", lambda: connection)
    monkeypatch.setattr(
        transmit_scormave, "load_gramps_connection", lambda: connection
    )
    monkeypatch.setattr(
        transmit_scormave, "assert_sqlite_tree", lambda checked: None
    )

    unstartable = StdioServerParameters(
        command=str(tmp_path / "no-such-scormave-binary"), args=[]
    )
    second = transmit_scormave.ScormaveRoute(
        unstartable, names=NAMES
    ).transmit(FACTS, transmission_id)

    assert second.status == confirm.STATUS_ALREADY_APPLIED
    assert second.applied is True
    assert second.wrote is False
    assert len(_calls(stub)) == calls_after_first


CHILD_SCRIPT = """
import json
import sys
from pathlib import Path

from mcp import StdioServerParameters

import odessa_mcp.confirm as confirm
import odessa_mcp.transmit_lock as transmit_lock
import odessa_mcp.transmit_scormave as transmit_scormave
from odessa_mcp.gramps_conn import GrampsConnection

config = json.loads(sys.argv[1])
connection = GrampsConnection(
    "http://gramps.invalid", "synthetic", "p", config["tree_uuid"]
)
confirm.RECEIPT_DIR = Path(config["receipt_dir"])
transmit_lock.LOCK_PATH = Path(config["lock_path"])
confirm.load_gramps_connection = lambda: connection
transmit_scormave.load_gramps_connection = lambda: connection
transmit_scormave.assert_sqlite_tree = lambda checked: None

route = transmit_scormave.ScormaveRoute(
    StdioServerParameters(command=config["server_command"], args=[]),
    names=config["names"],
)
result = route.transmit(config["facts"], config["confirmation"])
Path(config["result_path"]).write_text(
    json.dumps(
        {
            "status": result.status,
            "applied": result.applied,
            "wrote": result.wrote,
            "transmission_id": result.transmission_id,
        }
    ),
    encoding="utf-8",
)
"""


def test_reissue_from_a_separate_process_does_not_write_again(
    stub: SimpleNamespace, tmp_path: Path
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)
    assert _route(stub).transmit(FACTS, transmission_id).status == (
        confirm.STATUS_APPLIED
    )
    calls_after_first = len(_calls(stub))

    result_path = tmp_path / "child-result.json"
    config = {
        "receipt_dir": str(stub.receipt_dir),
        "lock_path": str(stub.lock_path),
        "tree_uuid": TREE,
        "facts": FACTS,
        "confirmation": transmission_id,
        "names": NAMES,
        "server_command": str(tmp_path / "no-such-scormave-binary"),
        "result_path": str(result_path),
    }
    completed = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT, json.dumps(config)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert completed.stderr == ""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == confirm.STATUS_ALREADY_APPLIED
    assert result["applied"] is True
    assert result["wrote"] is False
    assert result["transmission_id"] == transmission_id
    assert len(_calls(stub)) == calls_after_first


def test_a_direct_route_receipt_blocks_the_scormave_route(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)
    plan = map_fact_set(FACTS)
    direct_writes: list[object] = []

    direct = confirm.confirm_transmission(
        plan, transmission_id, apply=direct_writes.append
    )
    scormave = _route(stub).transmit(FACTS, transmission_id)

    assert direct.status == confirm.STATUS_APPLIED
    assert scormave.status == confirm.STATUS_ALREADY_APPLIED
    assert scormave.wrote is False
    assert direct_writes == [plan]
    assert _calls(stub) == []


def test_a_scormave_receipt_blocks_the_direct_route(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)
    assert _route(stub).transmit(FACTS, transmission_id).status == (
        confirm.STATUS_APPLIED
    )
    plan = map_fact_set(FACTS)
    direct_writes: list[object] = []

    direct = confirm.confirm_transmission(
        plan, transmission_id, apply=direct_writes.append
    )

    assert direct.status == confirm.STATUS_ALREADY_APPLIED
    assert direct.wrote is False
    assert direct_writes == []
    assert _receipt_transmission_id(stub) == transmission_id


# --- the third-party safeguards are honored, not bypassed -----------------


def test_a_server_older_than_the_pinned_release_is_refused_before_any_write(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)

    with pytest.raises(transmit_scormave.ScormaveVersionError) as raised:
        _route(stub, version="2.3.0").transmit(FACTS, transmission_id)

    assert "2.3.1" in str(raised.value)
    assert _calls(stub) == []
    assert json.loads(
        confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    )["status"] == "interrupted"


def test_a_read_only_server_is_refused_and_its_default_kept(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)

    with pytest.raises(transmit_scormave.ScormaveReadOnlyError) as raised:
        _route(stub, read_only=True).transmit(FACTS, transmission_id)

    assert "read-only" in str(raised.value)
    assert _calls(stub) == []
    assert json.loads(
        confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    )["status"] == "interrupted"


def test_a_third_party_confirmation_dialog_is_declined_not_accepted(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)

    with pytest.raises(transmit_scormave.ScormaveWriteError) as raised:
        _route(stub, elicit=True).transmit(FACTS, transmission_id)

    assert "decline" in str(raised.value)
    calls = _calls(stub)
    assert len(calls) == 1
    assert calls[0]["elicited"] == "decline"
    assert calls[0]["created"] is False
    assert json.loads(
        confirm.receipt_path(transmission_id).read_text(encoding="utf-8")
    )["status"] == "interrupted"


def test_a_missing_person_name_fails_closed_before_any_write(
    stub: SimpleNamespace,
) -> None:
    transmission_id = confirm.transmission_id(FACTS, TREE)

    with pytest.raises(transmit_scormave.ScormavePlanError) as raised:
        _route(stub, names={}).transmit(FACTS, transmission_id)

    assert "P1" in str(raised.value)
    assert "name" in str(raised.value)
    assert _calls(stub) == []


def test_create_calls_respect_the_servers_fifty_record_cap(
    stub: SimpleNamespace,
) -> None:
    facts = [
        _fact(f"P1/note_{index}", "note", f"value {index}")
        for index in range(130)
    ]
    transmission_id = confirm.transmission_id(facts, TREE)

    result = _route(stub).transmit(facts, transmission_id)

    assert result.status == confirm.STATUS_APPLIED
    citation_calls = [
        call
        for call in _calls(stub)
        if call["arguments"].get("citations")
    ]
    assert len(citation_calls) == 3
    assert [len(call["arguments"]["citations"]) for call in citation_calls] == [
        50,
        50,
        30,
    ]
    assert len(_records(_calls(stub), "citations")) == 130


# --- configuration ---------------------------------------------------------


def test_the_loader_reads_the_gitignored_env_and_never_disables_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "GRAMPS_MCP_COMMAND=/usr/bin/gramps-web-mcp",
                "GRAMPS_MCP_ARGS=--transport stdio --tree 'single tree'",
                "GRAMPS_URL=http://127.0.0.1:5055/",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    connection = GrampsConnection(
        "http://127.0.0.1:5055", "synthetic", "secret", TREE
    )
    monkeypatch.setattr(transmit_scormave, "CONFIG_PATH", env_path)
    monkeypatch.setattr(
        transmit_scormave, "load_gramps_connection", lambda: connection
    )

    parameters = transmit_scormave.load_scormave_server()

    assert parameters.command == "/usr/bin/gramps-web-mcp"
    assert parameters.args == ["--transport", "stdio", "--tree", "single tree"]
    assert parameters.env == {
        "GRAMPS_API_URL": "http://127.0.0.1:5055",
        "GRAMPS_USERNAME": "synthetic",
        "GRAMPS_PASSWORD": "secret",
        "GRAMPS_TREE_ID": TREE,
    }
    assert "GRAMPS_READ_ONLY" not in parameters.env


def test_the_loader_refuses_an_unconfigured_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("GRAMPS_URL=http://127.0.0.1:5055\n", encoding="utf-8")
    monkeypatch.setattr(transmit_scormave, "CONFIG_PATH", env_path)

    with pytest.raises(transmit_scormave.ScormaveUnconfigured) as raised:
        transmit_scormave.load_scormave_server()

    assert "GRAMPS_MCP_COMMAND" in str(raised.value)
