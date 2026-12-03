"""E4 (held-out): deterministic order — persons, then relationships, then events.

The serializer walks the crawled ``PersonGraph`` in the order it yields people,
relationships, and recorded marriages. Nothing is sorted, sampled, or reordered
by the MCP layer, so an identical cache-replayed rerun produces a byte-identical
response. Fixtures are synthetic and offline.
"""

from __future__ import annotations

import json

from odessa_tool.graph import PersonGraph
from odessa_tool.models import Evidence, FactSource, Relationship
from odessa_tool.normalization import load_variant_table

from odessa_mcp.serializer import serialize_facts, serialize_result

URL_A = "https://example.invalid/collections/bess/a.txt"
URL_B = "https://example.invalid/collections/families/b.txt"
QUOTE = "Anna Beispiel, geboren 1871 in Klein Bärenthal."

PERSON_FIELDS = {
    "birth_year",
    "birth_place",
    "death_year",
    "death_place",
    "death_context",
    "emigration_destination",
}


def _build_graph() -> PersonGraph:
    """Build the same graph on every call, in one fixed arrival order."""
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
        emigration_destination="Kanada",
        fact_sources={
            field: FactSource(document_url=URL_A, evidence_text=QUOTE)
            for field in (
                "birth_year",
                "birth_place",
                "death_year",
                "emigration_destination",
            )
        },
    )
    graph.merge_person_attrs(
        father.id,
        birth_year="1840",
        fact_sources={"birth_year": FactSource(document_url=URL_A, evidence_text=QUOTE)},
    )

    graph.add_relationship(
        Relationship(
            type="parent-child",
            person_a=father.id,
            person_b=anna.id,
            confidence=0.9,
            evidence=Evidence(
                document_url=URL_B,
                search_name="Anna Beispiel",
                category="Family Histories",
                snippet_text="Vater: Johann Beispiel",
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
                document_url=URL_B,
                search_name="Anna Beispiel",
                category="Family Histories",
                snippet_text="Geschwister: Marie Beispiel",
                pattern_name="family_sheet_sibling",
            ),
        )
    )
    graph.record_marriage(
        anna.id,
        spouse.id,
        "1895",
        "Klein Bärenthal",
        {
            "marriage_year": FactSource(document_url=URL_A, evidence_text=QUOTE),
            "marriage_place": FactSource(document_url=URL_A, evidence_text=QUOTE),
        },
    )
    return graph


def _phase(record: dict[str, str]) -> int:
    if record["field"] in PERSON_FIELDS:
        return 0
    if record["field"] in {"marriage_year", "marriage_place"}:
        return 2
    return 1


def test_facts_are_ordered_persons_then_relationships_then_events() -> None:
    records = serialize_facts(_build_graph())
    phases = [_phase(record) for record in records]

    assert phases == sorted(phases)
    assert set(phases) == {0, 1, 2}


def test_person_facts_follow_the_graph_people_order() -> None:
    graph = _build_graph()
    records = [r for r in serialize_facts(graph) if _phase(r) == 0]

    people_order = [person.id for person in graph.people()]
    seen = []
    for record in records:
        if not seen or seen[-1] != record["person_id"]:
            seen.append(record["person_id"])

    # A person's facts are contiguous, in the graph's own people order, and
    # within a person the model's statement-field order is preserved.
    assert seen == [person_id for person_id in people_order if person_id in seen]
    anna_id = list(graph.people())[0].id
    anna_fields = [r["field"] for r in records if r["person_id"] == anna_id]
    assert anna_fields == [
        "birth_year",
        "birth_place",
        "death_year",
        "emigration_destination",
    ]


def test_relationship_facts_follow_the_graph_relationship_order() -> None:
    graph = _build_graph()
    records = [r for r in serialize_facts(graph) if _phase(r) == 1]
    edge_order = [
        (rel.type, rel.person_a, rel.person_b) for rel in graph.relationships()
    ]

    assert [(r["field"], r["person_id"]) for r in records] == [
        (rel_type, person_a) for rel_type, person_a, _ in edge_order
    ]


def test_marriage_events_follow_the_graph_recorded_marriage_order() -> None:
    graph = _build_graph()
    records = [r for r in serialize_facts(graph) if _phase(r) == 2]

    assert [(r["field"], r["value"]) for r in records] == [
        ("marriage_year", "1895"),
        ("marriage_place", "Klein Bärenthal"),
    ]


def test_serializing_the_same_graph_twice_is_byte_identical() -> None:
    graph = _build_graph()

    first = json.dumps(serialize_result(graph, 7, "run-order"), ensure_ascii=False)
    second = json.dumps(serialize_result(graph, 7, "run-order"), ensure_ascii=False)

    assert first == second


def test_identical_cache_replayed_reruns_produce_identical_order() -> None:
    first = json.dumps(
        serialize_result(_build_graph(), 7, "run-replay"), ensure_ascii=False
    )
    replayed = json.dumps(
        serialize_result(_build_graph(), 7, "run-replay"), ensure_ascii=False
    )

    assert first == replayed
    assert [record["fact_id"] for record in json.loads(first)["facts"]] == [
        record["fact_id"] for record in json.loads(replayed)["facts"]
    ]
