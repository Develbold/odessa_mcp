"""The PersonGraph serializer: flat quotation-first facts and honest states.

Every fact the serializer returns is one flat record carrying its quotation and
document URL (N2), a name whose searched categories produced no hit is an
explicit ``no_match`` result rather than an error (E1), same-named different
people stay separate identities (E2), and a collection whose search could not
be fetched is NAMED with its status instead of silently dropping facts (E13).
Fixtures are synthetic, and the run-outcome fixtures use the engine's own
persisted sidecar record grammar (``start`` / ``progress`` / ``document`` /
``finished``) so the match-status tests observe the shape a real run leaves.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from odessa_tool.config import ODESSA_CATEGORIES
from odessa_tool.graph import PersonGraph
from odessa_tool.models import DeathContext, Evidence, FactSource, Relationship
from odessa_tool.normalization import load_variant_table

from odessa_mcp import crawl as crawl_engine
from odessa_mcp.serializer import (
    COLLECTION_NAMES,
    collection_statuses,
    serialize_facts,
    serialize_result,
)

URL_BIRTH = "https://example.invalid/collections/bess/anna-birth.txt"
URL_FAMILY = "https://example.invalid/collections/families/anna-family.txt"
URL_CHURCH = "https://example.invalid/collections/church/anna-marriage.txt"
URL_CENSUS = "https://example.invalid/collections/census/unrelated-census.txt"

QUOTE_BIRTH = "Anna Beispiel, geboren 1871 in Klein Bärenthal."
QUOTE_FAMILY = "Vater: Johann Beispiel; Geschwister: Marie Beispiel."
QUOTE_CHURCH = "Getraut 1895 in Klein Bärenthal."
QUOTE_CENSUS = "Haushalt 12: Weber, Michael; Weber, Katharina."


def _source(url: str, text: str, note: str = "") -> FactSource:
    return FactSource(document_url=url, evidence_text=text, note=note)


def _root_only_graph(given: str = "Anna", surname: str = "Beispiel") -> PersonGraph:
    """The graph a real zero-hit run leaves: the root identity, no facts.

    The pinned engine creates the root person before its first search and no
    post-crawl pass drops a person, so an unknown name still serializes a
    graph holding that root. This is the engine-true no-match shape.
    """
    graph = PersonGraph()
    graph.get_or_create_person(given, surname, load_variant_table(), 0)
    return graph


def _sidecar_records(
    *,
    documents: Iterable[tuple[str, str]] = (),
    failed_documents: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """One run's persisted sidecar records in the engine's own grammar.

    ``odessa_mcp/crawl.py`` writes exactly these events: ``start``, one
    ``progress`` record per INFO log line (the category-selection line and
    each person search), one ``document`` record per fetched hit document,
    and ``finished``. A hit whose document fetch fails leaves only its
    WARNING progress line. No per-category hit count is persisted.
    """
    records: list[dict[str, Any]] = [
        {
            "event": "start",
            "max_requests": 100,
            "request_delay_seconds": 1.0,
            "categories": [],
            "contact_present": True,
        },
        {
            "event": "progress",
            "request_count": 2,
            "depth": 0,
            "message": "[depth 0] Searching for Anna Beispiel (tier: root)",
        },
        {
            "event": "progress",
            "request_count": 3,
            "depth": None,
            "message": (
                "Searching 16 of 16 categories: " + ", ".join(ODESSA_CATEGORIES)
            ),
        },
    ]
    count = 3
    documents = list(documents)
    for url, text in documents:
        count += 1
        records.append(
            {"event": "document", "url": url, "text": text, "request_count": count}
        )
    for url in failed_documents:
        count += 1
        records.append(
            {
                "event": "progress",
                "request_count": count,
                "depth": 0,
                "message": (
                    f"    Failed to fetch document {url}: synthetic timeout"
                ),
            }
        )
    records.append(
        {"event": "finished", "request_count": count, "documents": len(documents)}
    )
    return records


def _write_sidecar(run_id: str, records: Iterable[dict[str, Any]]) -> None:
    """Persist one run's records at the engine's anchored sidecar path."""
    path = crawl_engine.sidecar_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _full_graph() -> PersonGraph:
    """One subject with vitals, parents, a sibling, a spouse, and a marriage."""
    variant_table = load_variant_table()
    graph = PersonGraph()
    anna = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    father = graph.get_or_create_person("Johann", "Beispiel", variant_table, 0)
    sibling = graph.get_or_create_person("Marie", "Beispiel", variant_table, 0)
    spouse = graph.get_or_create_person("Karl", "Beispiel", variant_table, 0)

    graph.merge_person_attrs(
        anna.id,
        birth_year="1871",
        birth_place="Klein Bärenthal",
        death_year="1943",
        death_place="Klein Bärenthal",
        sex="f",
        emigration_destination="Kanada",
        fact_sources={
            "birth_year": _source(URL_BIRTH, QUOTE_BIRTH),
            "birth_place": _source(URL_BIRTH, QUOTE_BIRTH),
            "death_year": _source(URL_BIRTH, QUOTE_BIRTH),
            "death_place": _source(URL_BIRTH, QUOTE_BIRTH),
            "sex": _source(URL_BIRTH, QUOTE_BIRTH),
            "emigration_destination": _source(URL_BIRTH, QUOTE_BIRTH),
        },
    )
    graph.merge_person_attrs(
        anna.id,
        death_context=DeathContext("World War I", "killed", "1918"),
        fact_sources={
            "death_context": _source(URL_BIRTH, QUOTE_BIRTH, "war-death remark"),
        },
    )
    graph.add_relationship(
        Relationship(
            type="parent-child",
            person_a=father.id,
            person_b=anna.id,
            confidence=0.9,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name="Anna Beispiel",
                category="Family Histories",
                snippet_text=QUOTE_FAMILY,
                pattern_name="family_sheet_father",
            ),
        )
    )
    graph.add_relationship(
        Relationship(
            type="sibling",
            person_a=anna.id,
            person_b=sibling.id,
            confidence=0.8,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name="Anna Beispiel",
                category="Family Histories",
                snippet_text=QUOTE_FAMILY,
                pattern_name="family_sheet_sibling",
            ),
        )
    )
    graph.add_relationship(
        Relationship(
            type="spouse",
            person_a=anna.id,
            person_b=spouse.id,
            confidence=0.8,
            evidence=Evidence(
                document_url=URL_CHURCH,
                search_name="Anna Beispiel",
                category="Church Records",
                snippet_text=QUOTE_CHURCH,
                pattern_name="register_spouse",
            ),
        )
    )
    graph.record_marriage(
        anna.id,
        spouse.id,
        "1895",
        "Klein Bärenthal",
        {
            "marriage_year": _source(URL_CHURCH, QUOTE_CHURCH),
            "marriage_place": _source(URL_CHURCH, QUOTE_CHURCH),
        },
    )
    return graph


def test_flat_fact_records_carry_the_contracted_shape() -> None:
    records = serialize_facts(_full_graph())

    assert records
    for record in records:
        assert set(record) == {
            "fact_id",
            "person_id",
            "field",
            "value",
            "document_url",
            "quotation",
            "note",
        }
        assert all(isinstance(value, str) for value in record.values())
        assert record["fact_id"]
        assert record["person_id"]
        assert record["field"]
        assert record["document_url"]
        assert record["quotation"]


def test_complete_fact_set_covers_vitals_relationships_and_marriages() -> None:
    graph = _full_graph()
    records = serialize_facts(graph)
    fields = {record["field"] for record in records}

    assert {
        "birth_year",
        "birth_place",
        "death_year",
        "death_place",
        "death_context",
        "emigration_destination",
    } <= fields
    assert {"parent-child", "sibling", "spouse"} <= fields
    assert {"marriage_year", "marriage_place"} <= fields

    # Parents, siblings, and children are all relationship facts: odessa_tool
    # orients a parent-child edge parent -> child, so the parent's fact names
    # the child as its value, while the sibling and spouse edges name the other
    # endpoint from the subject's side.
    people = {person.display_name(): person for person in graph.people()}
    parent = next(r for r in records if r["field"] == "parent-child")
    assert parent["person_id"] == people["Johann Beispiel"].id
    assert parent["value"] == "Anna Beispiel"
    values = {record["value"] for record in records}
    assert {"Anna Beispiel", "Marie Beispiel", "Karl Beispiel"} <= values


def test_a_name_with_zero_search_hits_is_an_explicit_no_match() -> None:
    # The real engine leaves the root person and no hit documents; the
    # sidecar's searched categories carry no hit record at all.
    graph = _root_only_graph()
    records = _sidecar_records()

    result = serialize_result(
        graph,
        request_count=43,
        run_id="run-no-hits",
        collections=collection_statuses(records),
        run_records=records,
    )

    assert result["match_status"] == "no_match"
    assert result["facts"] == []
    assert result["run_id"] == "run-no-hits"
    assert result["request_count"] == 43
    # The no-matches result still names every searched collection (E1/E13).
    assert len(result["collections"]) == 16
    assert {status["status"] for status in result["collections"]} == {"searched"}


def test_a_hit_whose_document_has_no_citable_text_is_still_a_match() -> None:
    graph = _root_only_graph()
    records = _sidecar_records(documents=[(URL_CENSUS, QUOTE_CENSUS)])

    result = serialize_result(
        graph,
        request_count=44,
        run_id="run-hit-uncited",
        collections=collection_statuses(records),
        run_records=records,
    )

    assert result["match_status"] == "matched"
    assert result["facts"] == []


def test_a_hit_whose_document_fetch_failed_is_still_a_match() -> None:
    # A hit exists as soon as the search returns it; the fetch failure is a
    # named unfetchable document, not evidence that nobody matched.
    graph = _root_only_graph()
    records = _sidecar_records(failed_documents=[URL_CENSUS])

    result = serialize_result(
        graph,
        request_count=44,
        run_id="run-hit-fetch-failed",
        run_records=records,
    )

    assert result["match_status"] == "matched"
    assert result["facts"] == []


def test_the_persisted_sidecar_records_drive_the_match_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The serializer reads the engine's own sidecar for the run, so the
    # production path (which passes no records) sees the same evidence.
    monkeypatch.setattr(crawl_engine, "RUN_STATE_ROOT", tmp_path / "runs")
    _write_sidecar("run-persisted", _sidecar_records())

    result = serialize_result(
        _root_only_graph(), request_count=43, run_id="run-persisted"
    )

    assert result["match_status"] == "no_match"
    assert result["facts"] == []


def test_the_persisted_sidecar_hit_backs_a_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(crawl_engine, "RUN_STATE_ROOT", tmp_path / "runs")
    _write_sidecar(
        "run-persisted-hit",
        _sidecar_records(documents=[(URL_CENSUS, QUOTE_CENSUS)]),
    )

    result = serialize_result(
        _root_only_graph(), request_count=44, run_id="run-persisted-hit"
    )

    assert result["match_status"] == "matched"
    assert result["facts"] == []


def test_a_run_with_no_persisted_search_record_keeps_the_crawled_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without a sidecar the run's search phase cannot be classified; the
    # crawled identity remains the only outcome evidence, never a no_match.
    monkeypatch.setattr(crawl_engine, "RUN_STATE_ROOT", tmp_path / "missing")

    result = serialize_result(
        _root_only_graph(), request_count=8, run_id="run-no-sidecar"
    )

    assert result["match_status"] == "matched"
    assert result["facts"] == []


def test_canonicalized_place_values_keep_the_stated_spelling() -> None:
    variant_table = load_variant_table()
    graph = PersonGraph()
    anna = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    spouse = graph.get_or_create_person("Karl", "Beispiel", variant_table, 0)
    birth_quote = "Anna Beispiel, geboren 1871 in Neu Arzis."
    death_quote = "gestorben 1943 in Neu Arzis."
    marriage_quote = "Getraut 1895 in Neu Arzis."

    graph.merge_person_attrs(
        anna.id,
        birth_place="Neu Arzis",
        death_place="Neu Arzis",
        fact_sources={
            "birth_place": _source(URL_BIRTH, birth_quote),
            "death_place": _source(URL_BIRTH, death_quote),
        },
    )
    graph.record_marriage(
        anna.id,
        spouse.id,
        "1895",
        "Neu Arzis",
        {"marriage_place": _source(URL_CHURCH, marriage_quote)},
    )

    # The pinned graph stores and compares the curated canonical spelling.
    assert anna.birth_place == "Neu Arcis"
    assert anna.death_place == "Neu Arcis"

    by_field = {record["field"]: record for record in serialize_facts(graph)}

    assert by_field["birth_place"]["value"] == "Neu Arzis"
    assert by_field["birth_place"]["quotation"] == birth_quote
    assert by_field["death_place"]["value"] == "Neu Arzis"
    assert by_field["death_place"]["quotation"] == death_quote
    assert by_field["marriage_place"]["value"] == "Neu Arzis"
    assert by_field["marriage_place"]["quotation"] == marriage_quote


def test_same_named_people_stay_separate_identities() -> None:
    variant_table = load_variant_table()
    graph = PersonGraph()
    older = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    younger = graph.get_or_create_person(
        "Anna", "Beispiel", variant_table, 0, identity_suffix="born-1875"
    )
    graph.merge_person_attrs(
        older.id,
        birth_year="1871",
        fact_sources={"birth_year": _source(URL_BIRTH, QUOTE_BIRTH)},
    )
    graph.merge_person_attrs(
        younger.id,
        birth_year="1875",
        fact_sources={"birth_year": _source(URL_BIRTH, QUOTE_BIRTH)},
    )

    records = serialize_facts(graph)
    birth_records = [r for r in records if r["field"] == "birth_year"]

    assert {r["person_id"] for r in birth_records} == {older.id, younger.id}
    assert {r["value"] for r in birth_records} == {"1871", "1875"}
    assert len({r["fact_id"] for r in birth_records}) == 2


def test_every_fact_carries_its_quotation_and_document_url() -> None:
    records = serialize_facts(_full_graph())

    for record in records:
        assert record["quotation"].strip(), record
        assert record["document_url"].startswith("https://"), record


def test_a_value_without_source_text_is_not_returned_as_an_unsourced_fact() -> None:
    variant_table = load_variant_table()
    graph = PersonGraph()
    person = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    graph.merge_person_attrs(person.id, birth_year="1871")  # no FactSource
    graph.merge_person_attrs(
        person.id,
        death_year="1943",
        fact_sources={"death_year": _source(URL_BIRTH, QUOTE_BIRTH)},
    )

    records = serialize_facts(graph)

    assert [record["field"] for record in records] == ["death_year"]
    assert records[0]["value"] == "1943"


def test_collection_status_names_every_reference_collection() -> None:
    statuses = collection_statuses([])

    assert [status["name"] for status in statuses] == list(COLLECTION_NAMES)
    assert COLLECTION_NAMES == tuple(ODESSA_CATEGORIES)
    assert len(statuses) == 16
    # No search outcome was recorded, so nothing may be called searched.
    assert {status["status"] for status in statuses} == {"unsearched"}


def test_unfetchable_collection_is_named_with_its_status() -> None:
    messages = [
        "  Categories found: 16",
        "Searching 16 of 16 categories: "
        + ", ".join(ODESSA_CATEGORIES),
        "    Request failed for 'Anna Beispiel' / Cemetery Records: "
        "synthetic connection refused",
    ]

    statuses = collection_statuses(messages)
    by_name = {status["name"]: status["status"] for status in statuses}

    assert by_name["Cemetery Records"] == "unfetchable"
    assert by_name["Bessarabian Collection"] == "searched"
    assert len(statuses) == 16


def test_a_partial_search_outcome_leaves_the_rest_unsearched() -> None:
    records = [
        {
            "event": "progress",
            "request_count": 3,
            "message": "Searching 2 of 16 categories: Bessarabian Collection, "
            "Cemetery Records",
        },
    ]

    statuses = collection_statuses(records)
    by_name = {status["name"]: status["status"] for status in statuses}

    assert by_name["Bessarabian Collection"] == "searched"
    assert by_name["Cemetery Records"] == "searched"
    assert by_name["Family Histories"] == "unsearched"
    assert by_name["Church Records"] == "unsearched"


def test_a_failed_collection_name_containing_a_colon_is_not_truncated() -> None:
    messages = [
        "Searching 2 of 2 categories: Special: Records, Cemetery Records",
        "    Request failed for 'Anna Beispiel' / Special: Records: offline",
    ]

    statuses = collection_statuses(messages)
    by_name = {status["name"]: status["status"] for status in statuses}

    assert by_name["Special: Records"] == "unfetchable"
    assert by_name["Cemetery Records"] == "searched"
    assert by_name["Bessarabian Collection"] == "unsearched"


def _outcome(name: str, status: str) -> dict[str, Any]:
    """One engine-persisted per-category search-outcome record."""
    return {
        "event": "progress",
        "request_count": 3,
        "message": crawl_engine.CATEGORY_OUTCOME_PREFIX
        + json.dumps({"category": name, "status": status}, ensure_ascii=False),
    }


def test_engine_recorded_outcomes_name_a_fully_served_all_collections_run() -> None:
    """An all-collections run reports every searched category as ``searched``.

    With ``categories=[]`` the engine never emits the narrowed-run
    "Searching N of M categories" line; the sidecar's per-category outcome
    records are the served evidence. Without them the reference collections
    would stay conservatively ``unsearched`` and a fully served run would
    misreport as degraded.
    """
    records = [
        record
        for record in _sidecar_records()
        if not (
            record.get("event") == "progress"
            and record.get("message", "").startswith("Searching ")
        )
    ]
    records[-1:-1] = [_outcome(name, "searched") for name in ODESSA_CATEGORIES]

    statuses = collection_statuses(records)

    assert [status["name"] for status in statuses] == list(COLLECTION_NAMES)
    assert {status["status"] for status in statuses} == {"searched"}
    result = serialize_result(
        _root_only_graph(),
        request_count=3,
        run_id="run-all-collections",
        collections=statuses,
        run_records=records,
    )
    # The outcome records are search evidence too: a searched all-collections
    # run with no hit records is a true no-match, never an assumed match.
    assert result["match_status"] == "no_match"


def test_an_unfetchable_outcome_wins_over_a_searched_outcome() -> None:
    """One failed search names the collection unfetchable for the run."""
    records = [
        _outcome("Bessarabian Collection", "searched"),
        _outcome("Cemetery Records", "searched"),
        _outcome("Cemetery Records", "unfetchable"),
    ]

    by_name = {
        status["name"]: status["status"]
        for status in collection_statuses(records)
    }

    assert by_name["Cemetery Records"] == "unfetchable"
    assert by_name["Bessarabian Collection"] == "searched"
    assert by_name["Family Histories"] == "unsearched"


def test_result_envelope_has_the_contracted_shape() -> None:
    result = serialize_result(
        _full_graph(), request_count=9, run_id="run-shape"
    )

    assert set(result) == {
        "run_id",
        "request_count",
        "match_status",
        "collections",
        "facts",
    }
    assert result["run_id"] == "run-shape"
    assert result["request_count"] == 9
    assert result["match_status"] == "matched"
    assert result["collections"]
    assert result["facts"]


def test_fact_ids_follow_odessa_tools_stable_grammar() -> None:
    graph = _full_graph()
    people = {person.id: person for person in graph.people()}
    records = serialize_facts(graph)

    for record in records:
        if record["field"] in {
            "birth_year",
            "birth_place",
            "death_year",
            "death_place",
            "sex",
            "death_context",
            "emigration_destination",
        }:
            stable_id = graph.person_stable_id(people[record["person_id"]])
            assert record["fact_id"] == f"{stable_id}/{record['field']}"
        elif record["field"] in {"marriage_year", "marriage_place"}:
            assert record["fact_id"].startswith("marriage/")
        else:
            assert record["fact_id"].startswith(f"rel/{record['field']}/")


def test_result_is_json_serializable_without_losing_unicode() -> None:
    result = serialize_result(_full_graph(), 4, "run-json")

    serialized = json.dumps(result, ensure_ascii=False)

    assert "Bärenthal" in serialized
    assert "\\u" not in serialized
    assert json.loads(serialized)["match_status"] == "matched"


@pytest.mark.parametrize("run_id", ["run-1", "run/with spaces", "ümlaut-run"])
def test_any_contract_safe_run_id_round_trips(run_id: str) -> None:
    result = serialize_result(_full_graph(), 1, run_id)

    assert result["run_id"] == run_id
