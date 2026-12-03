"""E3 (held-out): quotations and values are byte-exact; the MCP layer re-encodes nothing.

The fetched document text is synthetic but deliberately hostile to encoding:
umlauts, ß, mixed case, repeated spaces, tabs, and a long passage. The
serializer must copy odessa_tool's ``FactSource.evidence_text`` /
``Evidence.snippet_text`` verbatim into the flat record and the JSON response
must keep the characters themselves rather than escape them.
"""

from __future__ import annotations

import json

from odessa_tool.graph import PersonGraph
from odessa_tool.models import Evidence, FactSource, Relationship
from odessa_tool.normalization import load_variant_table

from odessa_mcp.serializer import serialize_facts, serialize_result

DOC_URL = "https://example.invalid/collections/bess/anna-byte.txt"
DOC_TEXT = (
    "Kirchenbuch  Nr.  17\n"
    "Anna  Beispiel,  geboren 1871 in Klein  Bärenthal,\n"
    "Großherzogtum Baden;  gestorben 1943 in Klein  Bärenthal.\n"
    "Vater:  Johann  Beispiel.\tMutter:  Maria  Beispiel.\n"
)
# Exact substrings of the fetched document, whitespace and all.
QUOTE_BIRTH = "Anna  Beispiel,  geboren 1871 in Klein  Bärenthal,"
QUOTE_DEATH = "gestorben 1943 in Klein  Bärenthal."
QUOTE_FATHER = "Vater:  Johann  Beispiel."


def _graph() -> PersonGraph:
    variant_table = load_variant_table()
    graph = PersonGraph()
    anna = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    father = graph.get_or_create_person("Johann", "Beispiel", variant_table, 0)

    birth = FactSource(document_url=DOC_URL, evidence_text=QUOTE_BIRTH)
    death = FactSource(document_url=DOC_URL, evidence_text=QUOTE_DEATH)
    graph.merge_person_attrs(
        anna.id,
        birth_year="1871",
        birth_place="Klein  Bärenthal",
        death_year="1943",
        death_place="Klein  Bärenthal",
        fact_sources={
            "birth_year": birth,
            "birth_place": birth,
            "death_year": death,
            "death_place": death,
        },
    )
    graph.add_relationship(
        Relationship(
            type="parent-child",
            person_a=father.id,
            person_b=anna.id,
            confidence=0.9,
            evidence=Evidence(
                document_url=DOC_URL,
                search_name="Anna Beispiel",
                category="Church Records",
                snippet_text=QUOTE_FATHER,
                pattern_name="register_father",
            ),
        )
    )
    return graph


def test_every_quotation_is_an_exact_substring_of_the_fetched_document() -> None:
    records = serialize_facts(_graph())

    assert records
    for record in records:
        assert record["quotation"] in DOC_TEXT, record
        assert record["quotation"] == record["quotation"].encode("utf-8").decode(
            "utf-8"
        )


def test_person_fact_quotations_are_byte_identical() -> None:
    by_field = {r["field"]: r for r in serialize_facts(_graph())}

    assert by_field["birth_year"]["quotation"] == QUOTE_BIRTH
    assert by_field["birth_place"]["quotation"] == QUOTE_BIRTH
    assert by_field["death_year"]["quotation"] == QUOTE_DEATH
    assert by_field["death_place"]["quotation"] == QUOTE_DEATH
    assert by_field["birth_year"]["quotation"].encode("utf-8") == QUOTE_BIRTH.encode(
        "utf-8"
    )


def test_relationship_quotation_is_byte_identical_to_the_evidence_snippet() -> None:
    relationship = next(
        r for r in serialize_facts(_graph()) if r["field"] == "parent-child"
    )

    assert relationship["quotation"] == QUOTE_FATHER
    assert relationship["quotation"].encode("utf-8") == QUOTE_FATHER.encode("utf-8")


def test_values_preserve_case_whitespace_and_umlauts() -> None:
    by_field = {r["field"]: r for r in serialize_facts(_graph())}

    # odessa_tool's stored value is copied verbatim: the repeated space is not
    # collapsed and the umlaut is not decomposed or replaced.
    assert by_field["birth_place"]["value"] == "Klein  Bärenthal"
    assert by_field["birth_place"]["value"].encode("utf-8") == (
        "Klein  Bärenthal".encode("utf-8")
    )


def test_the_serialized_response_keeps_characters_instead_of_escaping_them() -> None:
    result = serialize_result(_graph(), request_count=3, run_id="run-bytes")

    serialized = json.dumps(result, ensure_ascii=False)

    assert "Bärenthal" in serialized
    assert "\\u00e4" not in serialized
    assert "\\u00df" not in serialized
    parsed = json.loads(serialized)
    quotations = [record["quotation"] for record in parsed["facts"]]
    assert QUOTE_BIRTH in quotations
    assert QUOTE_DEATH in quotations
    assert QUOTE_FATHER in quotations


def test_a_long_quotation_is_never_truncated() -> None:
    variant_table = load_variant_table()
    graph = PersonGraph()
    person = graph.get_or_create_person("Anna", "Beispiel", variant_table, 0)
    long_quote = (
        "Familienblatt: Anna Beispiel, geboren 1871 in Klein Bärenthal; "
        + " ".join(f"Zeile {index} mit  doppelten  Leerzeichen" for index in range(60))
        + " ENDE"
    )
    assert len(long_quote) > 2000
    graph.merge_person_attrs(
        person.id,
        birth_year="1871",
        fact_sources={
            "birth_year": FactSource(document_url=DOC_URL, evidence_text=long_quote)
        },
    )

    record = serialize_facts(graph)[0]

    assert record["quotation"] == long_quote
    assert len(record["quotation"]) == len(long_quote)
