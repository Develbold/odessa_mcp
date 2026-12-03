"""SC8 mapping: per-fact document URL and byte-exact quotation on every object.

The mapping consumes the serializer's flat fact records and produces the
Gramps plan the transmit routes write: people, families, events, one source per
document, and one citation per fact. Provenance is per fact, never per object —
two facts for one person from two documents stay two citations with their own
URLs and quotations, and every object is backed by at least one cited fact
(N9). A fact stripped of its quotation or URL is refused, never asserted
silently.

Subjects are long-dead public figures from the sanctioned pool
(`docs/test_subjects.md` in the member checkout); quotations are synthetic
example lines, not real document rows (C2/C3, N10).
"""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.error
import urllib.parse
import urllib.request

import pytest

from odessa_mcp import gramps_conn
from odessa_mcp.mapping import (
    MappingError,
    map_fact_set,
)

DOC_A = "https://documents.example.invalid/sample/one"
DOC_B = "https://documents.example.invalid/sample/two"

# Deliberately awkward bytes: leading/trailing spaces, tabs, newlines, quotes,
# umlauts and an em dash. A quotation is copied verbatim, never normalized.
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


def _object_citation_ids(plan) -> dict[str, set[str]]:
    """Map every plan object id to the fact ids its citations back it with."""
    return {
        obj.object_id: set(obj.citation_fact_ids)
        for obj in (*plan.people, *plan.families, *plan.events)
    }


def test_every_fact_gets_its_own_citation_with_verbatim_provenance() -> None:
    facts = [
        _fact(fact_id="P1/birth_year"),
        _fact(
            fact_id="P1/birth_place",
            field="birth_place",
            value="Odessa",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
        _fact(
            fact_id="P2/death_year",
            person_id="P2",
            field="death_year",
            value="1942",
        ),
    ]

    plan = map_fact_set(facts)

    citations = {citation.fact_id: citation for citation in plan.citations}
    assert set(citations) == {fact["fact_id"] for fact in facts}
    for fact in facts:
        citation = citations[fact["fact_id"]]
        assert citation.document_url == fact["document_url"]
        assert citation.quotation == fact["quotation"]
        assert citation.field == fact["field"]
        assert citation.value == fact["value"]
        assert citation.note == fact["note"]


def test_one_object_carries_multiple_citations_from_different_documents() -> None:
    facts = [
        _fact(fact_id="P1/birth_year", field="birth_year", document_url=DOC_A),
        _fact(
            fact_id="P1/birth_place",
            field="birth_place",
            value="Odessa",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
    ]

    plan = map_fact_set(facts)

    birth_events = [event for event in plan.events if event.event_type == "birth"]
    assert len(birth_events) == 1
    event = birth_events[0]
    assert set(event.citation_fact_ids) == {"P1/birth_year", "P1/birth_place"}

    event_citations = [
        citation for citation in plan.citations if citation.object_id == event.object_id
    ]
    assert len(event_citations) == 2
    assert {citation.document_url for citation in event_citations} == {DOC_A, DOC_B}
    assert {citation.quotation for citation in event_citations} == {QUOTE_A, QUOTE_B}
    assert {citation.field for citation in event_citations} == {
        "birth_year",
        "birth_place",
    }


def test_a_person_keeps_each_fact_to_citation_association_across_documents() -> None:
    facts = [
        _fact(fact_id="P1/sex", field="sex", value="M", document_url=DOC_A),
        _fact(
            fact_id="P1/sibling",
            field="sibling",
            value="Christian Fiess",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
    ]

    plan = map_fact_set(facts)

    person = plan.people[0]
    assert set(person.citation_fact_ids) == {"P1/sex", "P1/sibling"}
    citations = {
        citation.fact_id: citation
        for citation in plan.citations
        if citation.object_id == person.object_id
    }
    assert citations["P1/sex"].document_url == DOC_A
    assert citations["P1/sex"].quotation == QUOTE_A
    assert citations["P1/sibling"].document_url == DOC_B
    assert citations["P1/sibling"].quotation == QUOTE_B


def test_marriage_facts_from_two_documents_stay_per_fact_on_one_family() -> None:
    facts = [
        _fact(
            fact_id="marriage/stable-a/stable-b/marriage_year",
            field="marriage_year",
            value="1898",
            document_url=DOC_A,
        ),
        _fact(
            fact_id="marriage/stable-a/stable-b/marriage_place",
            field="marriage_place",
            value="Sarata",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
    ]

    plan = map_fact_set(facts)

    assert len(plan.families) == 1
    family = plan.families[0]
    assert set(family.citation_fact_ids) == {
        "marriage/stable-a/stable-b/marriage_year",
        "marriage/stable-a/stable-b/marriage_place",
    }
    marriage_events = [event for event in plan.events if event.event_type == "marriage"]
    assert len(marriage_events) == 1
    assert marriage_events[0].family_id == family.object_id
    family_citations = {citation.fact_id: citation for citation in plan.citations}
    year = family_citations["marriage/stable-a/stable-b/marriage_year"]
    place = family_citations["marriage/stable-a/stable-b/marriage_place"]
    assert year.document_url == DOC_A
    assert place.quotation == QUOTE_B


def test_no_object_is_asserted_without_a_citation() -> None:
    facts = [
        _fact(fact_id="P1/birth_year", field="birth_year"),
        _fact(
            fact_id="P1/sex",
            field="sex",
            value="M",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
        _fact(fact_id="P1/death_year", field="death_year", value="1942"),
        _fact(
            fact_id="P1/emigration_destination",
            field="emigration_destination",
            value="Bessarabien",
        ),
        _fact(
            fact_id="rel/parent-child/P1/P2/abc",
            field="parent-child",
            value="Karl Stumpp",
            document_url=DOC_B,
            quotation=QUOTE_B,
        ),
        _fact(
            fact_id="rel/spouse/P1/P3/def",
            field="spouse",
            value="Christian Fiess",
        ),
        _fact(fact_id="P1/unknown_field", field="unknown_field", value="x"),
    ]

    plan = map_fact_set(facts)

    fact_ids = {fact["fact_id"] for fact in facts}
    assert len(plan.citations) == len(fact_ids)
    assert {citation.fact_id for citation in plan.citations} == fact_ids

    for object_id, citation_ids in _object_citation_ids(plan).items():
        assert citation_ids, f"{object_id} is asserted without a citation"
        assert citation_ids <= fact_ids

    object_ids = set(_object_citation_ids(plan))
    for citation in plan.citations:
        assert citation.object_id in object_ids
        assert citation.fact_id in _object_citation_ids(plan)[citation.object_id]


def test_plan_sources_are_one_per_document_and_cited() -> None:
    facts = [
        _fact(fact_id="P1/birth_year", document_url=DOC_A),
        _fact(fact_id="P1/birth_place", field="birth_place", document_url=DOC_B),
        _fact(fact_id="P2/death_year", person_id="P2", document_url=DOC_A),
    ]

    plan = map_fact_set(facts)

    sources = {source.document_url: source for source in plan.sources}
    assert set(sources) == {DOC_A, DOC_B}
    assert set(sources[DOC_A].fact_ids) == {"P1/birth_year", "P2/death_year"}
    assert set(sources[DOC_B].fact_ids) == {"P1/birth_place"}

    by_fact = {citation.fact_id: citation for citation in plan.citations}
    for fact in facts:
        citation = by_fact[fact["fact_id"]]
        assert citation.source_handle == sources[fact["document_url"]].handle


def test_fact_without_a_document_url_is_refused() -> None:
    with pytest.raises(MappingError, match="document_url"):
        map_fact_set([_fact(document_url="")])


def test_fact_without_a_quotation_is_refused() -> None:
    with pytest.raises(MappingError, match="quotation"):
        map_fact_set([_fact(quotation="")])


def test_fact_without_a_value_is_refused() -> None:
    with pytest.raises(MappingError, match="value"):
        map_fact_set([_fact(value="")])


def test_fact_without_a_field_is_refused() -> None:
    with pytest.raises(MappingError, match="field"):
        map_fact_set([_fact(field="")])


def test_fact_without_an_identity_is_refused() -> None:
    with pytest.raises(MappingError, match="fact_id"):
        map_fact_set([_fact(fact_id="")])
    with pytest.raises(MappingError, match="person_id"):
        map_fact_set([_fact(person_id="")])


def test_fact_missing_a_record_field_is_refused() -> None:
    incomplete = _fact()
    del incomplete["quotation"]

    with pytest.raises(MappingError, match="quotation"):
        map_fact_set([incomplete])


def test_fact_with_a_non_string_field_is_refused() -> None:
    malformed = _fact()
    malformed["value"] = 1874  # type: ignore[typeddict-item]

    with pytest.raises(MappingError, match="string"):
        map_fact_set([malformed])


def test_fact_with_an_unknown_record_field_is_refused() -> None:
    malformed = _fact()
    malformed["extra"] = "unexpected"  # type: ignore[typeddict-unknown-key]

    with pytest.raises(MappingError, match="unknown"):
        map_fact_set([malformed])


def test_conflicting_duplicate_fact_identity_is_refused() -> None:
    with pytest.raises(MappingError, match="conflict"):
        map_fact_set([_fact(value="1874"), _fact(value="1875")])


def test_identical_duplicate_facts_collapse_to_one_citation() -> None:
    plan = map_fact_set([_fact(), _fact()])

    assert len(plan.citations) == 1
    assert len(plan.facts) == 1


def test_mapping_is_order_independent() -> None:
    facts = [
        _fact(fact_id="P1/birth_year"),
        _fact(fact_id="P1/birth_place", field="birth_place", document_url=DOC_B),
        _fact(fact_id="P2/death_year", person_id="P2", field="death_year"),
        _fact(
            fact_id="rel/parent-child/P1/P2/abc",
            field="parent-child",
            value="Karl Stumpp",
        ),
    ]

    assert map_fact_set(facts) == map_fact_set(list(reversed(facts)))


def test_serializer_field_families_map_to_people_events_and_families() -> None:
    facts = [
        _fact(fact_id="P1/birth_year", field="birth_year"),
        _fact(fact_id="P1/death_year", field="death_year", value="1942"),
        _fact(
            fact_id="P1/emigration_destination",
            field="emigration_destination",
            value="Bessarabien",
        ),
        _fact(fact_id="P1/sex", field="sex", value="M"),
        _fact(
            fact_id="rel/parent-child/P1/P2/abc",
            field="parent-child",
            value="Karl Stumpp",
        ),
        _fact(fact_id="rel/spouse/P1/P3/def", field="spouse", value="Christian Fiess"),
        _fact(fact_id="P1/sibling", field="sibling", value="Christian Fiess"),
        _fact(fact_id="P1/unknown", field="unknown", value="kept"),
    ]

    plan = map_fact_set(facts)

    assert {person.person_id for person in plan.people} == {"P1"}
    assert {event.event_type for event in plan.events} == {
        "birth",
        "death",
        "emigration",
    }
    assert {family.partner_person_ids for family in plan.families} == {("P1",)}

    person = plan.people[0]
    person_fields = {assertion.field for assertion in person.assertions}
    assert "sex" in person_fields
    assert "sibling" in person_fields
    assert "unknown" in person_fields
    assert "birth_year" not in person_fields


def test_empty_fact_set_maps_to_an_empty_plan() -> None:
    plan = map_fact_set([])

    assert plan.people == ()
    assert plan.families == ()
    assert plan.events == ()
    assert plan.sources == ()
    assert plan.citations == ()
    assert plan.facts == ()


def test_quotation_survives_a_plan_json_round_trip_byte_exact() -> None:
    plan = map_fact_set(
        [_fact(fact_id="P1/birth_year"), _fact(fact_id="P1/birth_place")]
    )

    payload = json.dumps(dataclasses.asdict(plan), ensure_ascii=False)
    decoded = json.loads(payload)
    quotations = [citation["quotation"] for citation in decoded["citations"]]

    assert quotations
    for quotation in quotations:
        assert quotation in {QUOTE_A, QUOTE_B}


# --- E7: the map-and-tree round-trip, operator-run against T006's tree ------


def _http(
    method: str,
    url: str,
    payload: dict[str, object] | None = None,
    token: str | None = None,
) -> object:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read()[:500]
        raise AssertionError(
            f"{method} {url} failed: {error.code} {detail!r}"
        ) from error
    return json.loads(body) if body else None


def _live_token(conn: gramps_conn.GrampsConnection) -> tuple[str, str]:
    base = conn.url.rstrip("/")
    token_response = _http(
        "POST",
        f"{base}/api/token/",
        {"username": conn.username, "password": conn.password},
    )
    assert isinstance(token_response, dict)
    access_token = token_response.get("access_token")
    assert isinstance(access_token, str) and access_token
    return base, access_token


@pytest.mark.skipif(
    os.environ.get("ODESSA_GRAMPS_LIVE_TESTS") != "1",
    reason="set ODESSA_GRAMPS_LIVE_TESTS=1 to run the E7 tree round-trip",
)
def test_quotation_survives_the_gramps_tree_round_trip_byte_exact() -> None:
    conn = gramps_conn.load_gramps_connection()
    if not conn.url.strip() or not conn.tree_uuid.strip():
        pytest.skip("the Gramps Web connection is unconfigured; this is operator-run")
    gramps_conn.assert_sqlite_tree(conn)

    fact = _fact(
        fact_id="P1/birth_year",
        field="birth_year",
        value="1874",
        document_url=DOC_A,
        quotation=QUOTE_A,
    )
    plan = map_fact_set([fact])
    source = plan.sources[0]
    citation = plan.citations[0]
    person = plan.people[0]
    base, token = _live_token(conn)

    created: list[tuple[str, str]] = []
    try:
        _http(
            "POST",
            f"{base}/api/sources/",
            {
                "_class": "Source",
                "handle": source.handle,
                "title": "Synthetic example source",
                "pubinfo": fact["document_url"],
            },
            token,
        )
        created.append(("sources", source.handle))
        _http(
            "POST",
            f"{base}/api/citations/",
            {
                "_class": "Citation",
                "handle": citation.handle,
                "source_handle": source.handle,
                "page": fact["quotation"],
                "confidence": 4,
            },
            token,
        )
        created.append(("citations", citation.handle))
        _http(
            "POST",
            f"{base}/api/people/",
            {
                "_class": "Person",
                "handle": person.handle,
                "primary_name": {
                    "_class": "Name",
                    "first_name": "Karl",
                    "surname_list": [
                        {"_class": "Surname", "surname": "Stumpp", "primary": True}
                    ],
                    "type": "Birth Name",
                },
                "citation_list": [citation.handle],
            },
            token,
        )
        created.append(("people", person.handle))

        fetched = _http(
            "GET",
            (
                f"{base}/api/citations/{urllib.parse.quote(citation.handle)}"
                "?extend=source_handle"
            ),
            token=token,
        )
        assert isinstance(fetched, dict)
        assert fetched["page"] == fact["quotation"]
        assert fetched["page"] == citation.quotation
        extended = fetched["extended"]
        assert extended["source"]["pubinfo"] == fact["document_url"]

        person_fetched = _http(
            "GET", f"{base}/api/people/{urllib.parse.quote(person.handle)}", token=token
        )
        assert isinstance(person_fetched, dict)
        assert citation.handle in person_fetched["citation_list"]
    finally:
        for kind, handle in reversed(created):
            _http(
                "DELETE",
                f"{base}/api/{kind}/{urllib.parse.quote(handle)}",
                token=token,
            )
