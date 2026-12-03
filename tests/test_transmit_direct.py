"""SC4 direct gramps-webapi route: confirmed writes and the zero-record no-op.

The route transmits a sourced fact set through the Gramps Web REST write surface
only after an explicit confirmation bound to the plan's deterministic
``transmission_id``; the confirmation gate owns the transmit lock and the
durable one-shot receipt, so a re-issue cannot double-write. A dry run proposes
and stops. A matched-but-uncited result (an empty fact list) is an explicit
zero-record no-op, never an error and never a silent success (E4, held out
here).

The HTTP layer is exercised against a recording transport and a stubbed request
method, so the whole suite runs offline; the live tree round-trip is env-gated
for the operator at ship. Subjects are the sanctioned long-dead public-figure
pool and the payloads carry person ids only — the flat fact contract has no name
field — with synthetic example quotations (C2/C3, N10).
"""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import odessa_mcp.confirm as confirm
import odessa_mcp.transmit as transmit
import odessa_mcp.transmit_lock as transmit_lock
from odessa_mcp.gramps_conn import (
    GrampsBackendError,
    GrampsConnection,
    assert_sqlite_tree,
    load_gramps_connection,
)
from odessa_mcp.mapping import map_fact_set

TREE = "00000000-0000-4000-8000-00000000a008"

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


#: Life, marriage, and relationship facts for one synthetic subject, so every
#: object kind the mapping produces is exercised by one transmission. ``P1``
#: stands for a long-dead public figure from the sanctioned pool
#: (``docs/test_subjects.md`` in the member checkout); no personal name enters
#: the payload, because the flat fact contract has no name field.
FACTS = [
    _fact(fact_id="P1/birth_year", field="birth_year", value="1874"),
    _fact(
        fact_id="P1/birth_place",
        field="birth_place",
        value="Odessa",
        document_url=DOC_B,
        quotation=QUOTE_B,
    ),
    _fact(fact_id="P1/death_year", field="death_year", value="1942"),
    _fact(
        fact_id="marriage/stable-a/stable-b/marriage_year",
        field="marriage_year",
        value="1898",
        document_url=DOC_B,
        quotation=QUOTE_B,
    ),
    _fact(
        fact_id="rel/spouse/P1/P2/abc",
        field="spouse",
        value="Musterfrau",
    ),
    _fact(
        fact_id="rel/parent-child/P1/P3/def",
        field="parent-child",
        value="Mustermann",
    ),
    _fact(fact_id="P1/sex", field="sex", value="M"),
]


class RecordingAPI:
    """Offline stand-in for :class:`transmit.GrampsWebAPI`."""

    def __init__(
        self, connection: GrampsConnection, *, report: int | None = None
    ) -> None:
        self.connection = connection
        self._report = report
        self.posted: list[list[dict[str, Any]]] = []

    def post_objects(self, objects: Any) -> list[dict[str, Any]]:
        payload = [dict(obj) for obj in objects]
        self.posted.append(payload)
        count = len(payload) if self._report is None else self._report
        return [
            {
                "type": "add",
                "_class": obj["_class"],
                "handle": obj["handle"],
                "old": None,
                "new": None,
            }
            for obj in payload[:count]
        ]


def _connected() -> GrampsConnection:
    return GrampsConnection("http://gramps.invalid", "synthetic", "password", TREE)


@pytest.fixture
def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Redirect receipts and the transmit slot; configure the target tree."""
    receipt_dir = tmp_path / "state" / "transmit-receipts"
    monkeypatch.setattr(confirm, "RECEIPT_DIR", receipt_dir)
    monkeypatch.setattr(transmit_lock, "LOCK_PATH", tmp_path / "state" / "slot.lock")
    connection = _connected()
    monkeypatch.setattr(transmit, "load_gramps_connection", lambda: connection)
    monkeypatch.setattr(confirm, "load_gramps_connection", lambda: connection)
    monkeypatch.setattr(transmit, "assert_sqlite_tree", lambda _conn: None)
    return SimpleNamespace(receipt_dir=receipt_dir, connection=connection)


def _receipts(receipt_dir: Path) -> list[Path]:
    if not receipt_dir.exists():
        return []
    return sorted(receipt_dir.glob("*.json"))


def _transmission_id() -> str:
    return confirm.transmission_id(FACTS, TREE)


def _objects_by_handle(objects: Any) -> dict[str, dict[str, Any]]:
    return {obj["handle"]: obj for obj in objects}


# --- E4: the matched-but-uncited result is a reported zero-record no-op ------


def test_matched_but_uncited_result_is_a_reported_zero_record_no_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confirm, "RECEIPT_DIR", tmp_path / "receipts")

    def unexpected() -> GrampsConnection:
        raise AssertionError("a zero-record no-op must not read the connection")

    monkeypatch.setattr(transmit, "load_gramps_connection", unexpected)

    result = transmit.transmit_direct([])

    assert isinstance(result, transmit.DirectResult)
    assert result.status == "zero_records"
    assert result.record_count == 0
    assert "no-op" in result.detail
    assert "0 records" in result.detail
    assert "nothing" in result.detail
    assert result.wrote is False
    assert result.applied is False
    assert _receipts(tmp_path / "receipts") == []


def test_zero_record_no_op_holds_for_a_dry_run_and_a_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confirm, "RECEIPT_DIR", tmp_path / "receipts")

    for dry_run in (True, False):
        result = transmit.transmit_direct(
            [], confirmation="anything", dry_run=dry_run
        )
        assert result.status == "zero_records"
        assert result.record_count == 0
        assert result.wrote is False
        assert result.transmission_id == ""

    assert _receipts(tmp_path / "receipts") == []


# --- unconfigured connection ------------------------------------------------


def test_unconfigured_url_refuses_to_transmit(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        transmit,
        "load_gramps_connection",
        lambda: GrampsConnection("", "", "", TREE),
    )

    with pytest.raises(transmit.DirectRouteUnconfigured, match="unconfigured"):
        transmit.transmit_direct(FACTS, confirmation=_transmission_id())

    assert _receipts(gate.receipt_dir) == []


def test_unconfigured_tree_refuses_to_transmit(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        transmit,
        "load_gramps_connection",
        lambda: GrampsConnection("http://gramps.invalid", "synthetic", "p", ""),
    )

    with pytest.raises(transmit.DirectRouteUnconfigured, match="tree UUID"):
        transmit.transmit_direct(FACTS, dry_run=True)

    assert _receipts(gate.receipt_dir) == []


# --- the confirmation gate precedes every write -----------------------------


def test_missing_confirmation_refuses_before_any_write(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection)

    result = transmit.transmit_direct(FACTS, confirmation="", api=api)

    assert result.status == "refused"
    assert result.wrote is False
    assert result.applied is False
    assert result.transmission_id == _transmission_id()
    assert api.posted == []
    assert _receipts(gate.receipt_dir) == []


def test_mismatched_confirmation_refuses_before_any_write(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection)

    result = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id() + "-not-it", api=api
    )

    assert result.status == "refused"
    assert "match" in result.detail
    assert api.posted == []
    assert _receipts(gate.receipt_dir) == []


def test_valid_confirmation_writes_the_plan_once(gate: SimpleNamespace) -> None:
    api = RecordingAPI(gate.connection)

    result = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id(), api=api
    )

    assert result.status == "applied"
    assert result.wrote is True
    assert result.applied is True
    assert result.record_count == len(FACTS)
    assert result.transmission_id == _transmission_id()
    assert result.outcome is not None
    assert result.outcome.object_count == len(api.posted[0])
    assert "transmitted" in result.detail
    assert len(api.posted) == 1
    assert api.posted[0] == list(transmit.build_objects(map_fact_set(FACTS)))
    receipt = json.loads(
        confirm.receipt_path(_transmission_id()).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "applied"


def test_reissued_confirmed_transmission_is_applied_once(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection)

    first = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id(), api=api
    )
    second = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id(), api=api
    )

    assert first.status == "applied"
    assert second.status == "already_applied"
    assert second.applied is True
    assert second.wrote is False
    assert len(api.posted) == 1


def test_interrupted_write_is_not_retried_until_the_receipt_is_removed(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection, report=0)

    with pytest.raises(transmit.DirectRouteError, match="incomplete"):
        transmit.transmit_direct(FACTS, confirmation=_transmission_id(), api=api)

    receipt = json.loads(
        confirm.receipt_path(_transmission_id()).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "interrupted"

    retry = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id(), api=RecordingAPI(gate.connection)
    )
    assert retry.status == "incomplete"
    assert retry.wrote is False
    assert len(api.posted) == 1


# --- dry run ----------------------------------------------------------------


def test_dry_run_proposes_without_writing_or_recording(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection)

    result = transmit.transmit_direct(FACTS, dry_run=True, api=api)

    assert result.status == "proposed"
    assert result.proposal is not None
    assert result.proposal.applied is False
    assert result.proposal.zero_records is False
    assert result.proposal.transmission_id == _transmission_id()
    assert result.proposal.changes
    assert result.wrote is False
    assert "nothing was written" in result.detail
    assert api.posted == []
    assert _receipts(gate.receipt_dir) == []


def test_dry_run_never_applies_even_with_a_valid_confirmation(
    gate: SimpleNamespace,
) -> None:
    api = RecordingAPI(gate.connection)

    result = transmit.transmit_direct(
        FACTS, confirmation=_transmission_id(), dry_run=True, api=api
    )

    assert result.status == "proposed"
    assert result.wrote is False
    assert api.posted == []
    assert _receipts(gate.receipt_dir) == []


def test_dry_run_does_not_contact_the_tree(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(_conn: GrampsConnection) -> None:
        raise AssertionError("a dry run must not contact the tree")

    monkeypatch.setattr(transmit, "assert_sqlite_tree", unexpected)

    assert transmit.transmit_direct(FACTS, dry_run=True).status == "proposed"


# --- write integrity --------------------------------------------------------


def test_the_bsddb_guard_runs_before_the_write(
    gate: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = RecordingAPI(gate.connection)

    def bsddb(_conn: GrampsConnection) -> None:
        raise GrampsBackendError("the target tree uses the BSDDB backend")

    monkeypatch.setattr(transmit, "assert_sqlite_tree", bsddb)

    with pytest.raises(GrampsBackendError, match="BSDDB"):
        transmit.transmit_direct(FACTS, confirmation=_transmission_id(), api=api)

    assert api.posted == []
    receipt = json.loads(
        confirm.receipt_path(_transmission_id()).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "interrupted"


def test_an_uncited_plan_object_is_refused_before_the_write(
    gate: SimpleNamespace,
) -> None:
    plan = map_fact_set(FACTS)
    uncited = dataclasses.replace(plan.people[0], citation_fact_ids=())
    api = RecordingAPI(gate.connection)

    with pytest.raises(transmit.DirectRouteError, match="citation"):
        transmit.api_transport(api)(dataclasses.replace(plan, people=(uncited,)))

    assert api.posted == []


def test_an_assertion_without_its_citation_is_refused() -> None:
    plan = map_fact_set(FACTS)
    person = plan.people[0]
    orphaned = dataclasses.replace(
        person,
        assertions=(dataclasses.replace(person.assertions[0], fact_id="missing"),),
    )
    plan = dataclasses.replace(plan, people=(orphaned,))

    with pytest.raises(transmit.DirectRouteError, match="missing"):
        transmit.build_objects(plan)


def test_the_transport_refuses_an_empty_plan(gate: SimpleNamespace) -> None:
    api = RecordingAPI(gate.connection)

    with pytest.raises(transmit.DirectRouteError, match="nothing to write"):
        transmit.api_transport(api)(map_fact_set([]))

    assert api.posted == []


# --- the batch that the route writes ---------------------------------------


def test_the_batch_is_ordered_so_dependencies_exist_first() -> None:
    objects = transmit.build_objects(map_fact_set(FACTS))
    classes = [obj["_class"] for obj in objects]

    first_citation = classes.index("Citation")
    first_event = classes.index("Event")
    first_person = classes.index("Person")
    first_family = classes.index("Family")

    assert set(classes[:first_citation]) == {"Source"}
    assert set(classes[first_citation:first_event]) == {"Citation"}
    assert set(classes[first_event:first_person]) == {"Event"}
    assert set(classes[first_person:first_family]) == {"Person"}
    assert set(classes[first_family:]) == {"Family"}
    assert first_citation < first_event < first_person < first_family


def test_plan_handles_are_reused_and_the_batch_is_deterministic() -> None:
    plan = map_fact_set(FACTS)
    objects = transmit.build_objects(plan)
    expected = {
        obj.handle
        for obj in (
            *plan.sources,
            *plan.citations,
            *plan.events,
            *plan.people,
            *plan.families,
        )
    }

    assert {obj["handle"] for obj in objects} == expected
    assert len(objects) == len(expected)
    assert objects == transmit.build_objects(map_fact_set(list(reversed(FACTS))))


def test_citations_carry_the_byte_exact_quotation_and_its_source_url() -> None:
    plan = map_fact_set(FACTS)
    objects = _objects_by_handle(transmit.build_objects(plan))
    source_handles = {source.handle for source in plan.sources}

    for citation in plan.citations:
        written = objects[citation.handle]
        assert written["_class"] == "Citation"
        assert written["page"] == citation.quotation
        assert written["source_handle"] in source_handles

    for source in plan.sources:
        written = objects[source.handle]
        assert written["_class"] == "Source"
        assert written["pubinfo"] == source.document_url


def test_every_written_object_carries_the_citations_that_justify_it() -> None:
    plan = map_fact_set(FACTS)
    objects = transmit.build_objects(plan)
    citation_handles = {citation.handle for citation in plan.citations}

    for obj in objects:
        if obj["_class"] in {"Person", "Family", "Event"}:
            assert obj["citation_list"], obj["handle"]
            assert set(obj["citation_list"]) <= citation_handles


def test_person_and_family_objects_carry_their_planned_citations() -> None:
    plan = map_fact_set(FACTS)
    objects = _objects_by_handle(transmit.build_objects(plan))
    citations = {citation.fact_id: citation.handle for citation in plan.citations}

    person = plan.people[0]
    assert objects[person.handle]["citation_list"] == [
        citations[fact_id] for fact_id in person.citation_fact_ids
    ]
    for family in plan.families:
        assert objects[family.handle]["citation_list"] == [
            citations[fact_id] for fact_id in family.citation_fact_ids
        ]


def test_assertions_are_written_as_attributes_citing_their_own_fact() -> None:
    plan = map_fact_set(FACTS)
    objects = _objects_by_handle(transmit.build_objects(plan))
    citations = {citation.fact_id: citation.handle for citation in plan.citations}

    birth = next(event for event in plan.events if event.event_type == "birth")
    attributes = {
        attribute["type"]: attribute
        for attribute in objects[birth.handle]["attribute_list"]
    }
    assert set(attributes) == {"birth_year", "birth_place"}
    for assertion in birth.assertions:
        written = attributes[assertion.field]
        assert written["value"] == assertion.value
        assert written["citation_list"] == [citations[assertion.fact_id]]
        assert written["_class"] == "Attribute"

    person = plan.people[0]
    person_fields = {
        attribute["type"] for attribute in objects[person.handle]["attribute_list"]
    }
    assert person_fields == {"sex"}


def test_events_use_the_gramps_event_types_and_reference_their_subjects() -> None:
    plan = map_fact_set(FACTS)
    objects = _objects_by_handle(transmit.build_objects(plan))

    written_types = {objects[event.handle]["type"] for event in plan.events}
    assert written_types == {"Birth", "Death", "Marriage"}

    person = plan.people[0]
    expected_refs = {event.handle for event in plan.events if event.person_id}
    assert {ref["ref"] for ref in objects[person.handle]["event_ref_list"]} == (
        expected_refs
    )

    marriage_family = next(
        family for family in plan.families if family.event_ids
    )
    marriage_event = next(
        event for event in plan.events if event.event_type == "marriage"
    )
    assert objects[marriage_family.handle]["event_ref_list"] == [
        {"_class": "EventRef", "ref": marriage_event.handle}
    ]


def test_a_fact_note_is_preserved_on_its_citation() -> None:
    facts = [_fact(note="Randnotiz ohne Personenbezug")]
    plan = map_fact_set(facts)
    objects = _objects_by_handle(transmit.build_objects(plan))

    citation = plan.citations[0]
    attribute = objects[citation.handle]["attribute_list"][0]
    assert attribute["type"] == "odessa_note"
    assert attribute["value"] == "Randnotiz ohne Personenbezug"
    assert attribute["_class"] == "SrcAttribute"


def test_objects_are_refused_when_an_event_reference_is_missing() -> None:
    plan = map_fact_set(FACTS)
    person = dataclasses.replace(plan.people[0], event_ids=("event:missing:birth",))
    plan = dataclasses.replace(plan, people=(person,))

    with pytest.raises(transmit.DirectRouteError, match="unknown event"):
        transmit.build_objects(plan)


# --- the REST client --------------------------------------------------------


def test_the_client_authenticates_once_and_posts_with_the_token() -> None:
    api = transmit.GrampsWebAPI(_connected())
    calls: list[tuple[str, str, Any, Any]] = []

    def request(
        method: str, path: str, *, payload: Any = None, token: Any = None
    ) -> Any:
        calls.append((method, path, payload, token))
        if path == transmit.TOKEN_PATH:
            return {"access_token": "token-1"}
        return []

    api._request = request  # type: ignore[method-assign]

    api.post_objects([{"_class": "Source", "handle": "h1"}])
    api.post_objects([{"_class": "Source", "handle": "h2"}])

    assert [call[1] for call in calls] == [
        transmit.TOKEN_PATH,
        transmit.OBJECTS_PATH,
        transmit.OBJECTS_PATH,
    ]
    assert calls[0][2] == {"username": "synthetic", "password": "password"}
    assert calls[1][3] == calls[2][3] == "token-1"


def test_the_client_refuses_an_empty_post() -> None:
    api = transmit.GrampsWebAPI(_connected())
    calls: list[str] = []

    def request(*args: Any, **kwargs: Any) -> None:
        calls.append("called")

    api._request = request  # type: ignore[method-assign]

    with pytest.raises(transmit.DirectRouteError, match="empty"):
        api.post_objects([])

    assert calls == []


def test_the_client_refuses_a_token_response_without_a_token() -> None:
    api = transmit.GrampsWebAPI(_connected())

    def request(*args: Any, **kwargs: Any) -> dict[str, bool]:
        return {"unexpected": True}

    api._request = request  # type: ignore[method-assign]

    with pytest.raises(transmit.DirectRouteError, match="access token"):
        api.post_objects([{"_class": "Source", "handle": "h1"}])


def test_transport_failures_name_the_url_but_never_the_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(request: Any, timeout: Any = None) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", unavailable)
    api = transmit.GrampsWebAPI(_connected())

    with pytest.raises(transmit.DirectRouteError) as info:
        api.post_objects([{"_class": "Source", "handle": "h1"}])

    message = str(info.value)
    assert "http://gramps.invalid/api/token/" in message
    assert "connection refused" in message
    assert "password" not in message


# --- live tree round-trip (operator-run at ship) ----------------------------


def _live_token(connection: GrampsConnection) -> str:
    base = connection.url.rstrip("/")
    data = json.dumps(
        {"username": connection.username, "password": connection.password}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/api/token/",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read())["access_token"]


def _delete_plan_objects(connection: GrampsConnection, plan: Any) -> None:
    """Remove the synthetic objects this test transmitted, dependents first."""
    try:
        token = _live_token(connection)
    except (OSError, KeyError):
        return
    base = connection.url.rstrip("/")
    ordered = [
        ("families", obj.handle) for obj in plan.families
    ] + [("people", obj.handle) for obj in plan.people] + [
        ("events", obj.handle) for obj in plan.events
    ] + [("citations", obj.handle) for obj in plan.citations] + [
        ("sources", obj.handle) for obj in plan.sources
    ]
    for collection, handle in ordered:
        request = urllib.request.Request(
            f"{base}/api/{collection}/{urllib.parse.quote(handle, safe='')}",
            headers={"Authorization": f"Bearer {token}"},
            method="DELETE",
        )
        try:
            with urllib.request.urlopen(request, timeout=15):
                pass
        except urllib.error.HTTPError:
            continue


@pytest.mark.skipif(
    os.environ.get("ODESSA_GRAMPS_LIVE_TESTS") != "1",
    reason="set ODESSA_GRAMPS_LIVE_TESTS=1 to transmit into the provisioned tree",
)
def test_a_confirmed_transmission_is_verifiable_in_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = load_gramps_connection()
    if not connection.url.strip() or not connection.tree_uuid.strip():
        pytest.skip("the Gramps Web connection is unconfigured; this is operator-run")
    assert_sqlite_tree(connection)
    monkeypatch.setattr(confirm, "RECEIPT_DIR", tmp_path / "transmit-receipts")
    monkeypatch.setattr(transmit_lock, "LOCK_PATH", tmp_path / "transmit-slot.lock")

    facts = [
        _fact(fact_id="P1/birth_year", field="birth_year", value="1874"),
        _fact(
            fact_id="P1/birth_place",
            field="birth_place",
            value="Odessa",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
    ]
    plan = map_fact_set(facts)
    transmission_id = confirm.transmission_id(facts, connection.tree_uuid)
    api = transmit.GrampsWebAPI(connection)

    try:
        result = transmit.transmit_direct(
            facts, confirmation=transmission_id, api=api
        )

        assert result.status == "applied"
        assert result.wrote is True
        assert result.transmission_id == transmission_id

        for citation in plan.citations:
            stored = api.get_object("citations", citation.handle)
            assert stored["page"] == citation.quotation
        for source in plan.sources:
            stored_source = api.get_object("sources", source.handle)
            assert stored_source["pubinfo"] == source.document_url
        person = plan.people[0]
        stored_person = api.get_object("people", person.handle)
        assert {citation.handle for citation in plan.citations} <= set(
            stored_person["citation_list"]
        )
    finally:
        _delete_plan_objects(connection, plan)
