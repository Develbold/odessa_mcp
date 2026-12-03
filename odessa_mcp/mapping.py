"""Flat fact records -> the Gramps objects a transmit route writes.

The MCP fact contract is deliberately per-fact: every record carries its own
``document_url`` and the byte-exact quotation it was read from. Gramps stores
provenance on citations, so the mapping never collapses a person's facts into
one object-level citation: each fact becomes one :class:`Citation` whose
``object_id`` names the person, family, or event it supports. When several
facts for one object come from different documents, the object keeps several
citations and each still points at its own URL and quotation (SC8/N9).

A fact stripped of its document URL or quotation is refused instead of being
asserted silently, and a conflicting duplicate ``fact_id`` is refused instead
of arbitrarily choosing one reading. The plan is deterministic: facts are
canonicalized and every collection is sorted, so the same fact set maps to an
equal plan and the confirmation gate can hash it into one transmission id.

The quotation string is never normalized: it is copied byte-for-byte from the
record into the citation, and a route writes that exact string into Gramps.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypedDict

#: The serializer's flat fact shape. Every value is a string; the quotation
#: and document URL are the provenance, never optional.
class FactRecord(TypedDict):
    fact_id: str
    person_id: str
    field: str
    value: str
    document_url: str
    quotation: str
    note: str


#: Canonical field order for the transmission identity's serialization.
FACT_FIELDS: tuple[str, ...] = (
    "fact_id",
    "person_id",
    "field",
    "value",
    "document_url",
    "quotation",
    "note",
)

BIRTH_FIELDS = frozenset({"birth_year", "birth_place"})
DEATH_FIELDS = frozenset({"death_year", "death_place", "death_context"})
MARRIAGE_FIELDS = frozenset({"marriage_year", "marriage_place"})
EMIGRATION_FIELD = "emigration_destination"
PARENT_CHILD_FIELD = "parent-child"
SPOUSE_FIELD = "spouse"
SIBLING_FIELD = "sibling"

OBJECT_KIND_PERSON = "person"
OBJECT_KIND_FAMILY = "family"
OBJECT_KIND_EVENT = "event"


class MappingError(ValueError):
    """A fact record cannot be mapped without losing or inventing provenance."""


@dataclass(frozen=True)
class Assertion:
    """One claim carried by an object, tied back to the fact that stated it."""

    field: str
    value: str
    fact_id: str


@dataclass(frozen=True)
class PersonObject:
    """One Gramps person, with the assertions and objects citing it.

    The flat fact contract carries no name field, so the plan asserts a person
    by the odessa ``person_id`` only; a name is never invented from a
    relationship's display value.
    """

    object_id: str
    handle: str
    person_id: str
    assertions: tuple[Assertion, ...] = ()
    event_ids: tuple[str, ...] = ()
    family_ids: tuple[str, ...] = ()
    citation_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EventObject:
    """A birth, death, emigration, or marriage event in the plan."""

    object_id: str
    handle: str
    event_type: str
    person_id: str | None
    family_id: str | None
    assertions: tuple[Assertion, ...] = ()
    citation_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilyObject:
    """A family formed by marriage, spouse, or parent-child facts."""

    object_id: str
    handle: str
    partner_person_ids: tuple[str, ...] = ()
    partner_stable_ids: tuple[str, ...] = ()
    partner_names: tuple[str, ...] = ()
    child_names: tuple[str, ...] = ()
    assertions: tuple[Assertion, ...] = ()
    event_ids: tuple[str, ...] = ()
    citation_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceDocument:
    """One Gramps source per odessa document URL."""

    document_url: str
    handle: str
    fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Citation:
    """One fact's provenance, attached to the object the fact asserts."""

    fact_id: str
    object_kind: str
    object_id: str
    field: str
    value: str
    document_url: str
    quotation: str
    note: str
    source_handle: str
    handle: str


@dataclass(frozen=True)
class GrampsPlan:
    """Everything a route needs to write one confirmed transmission.

    ``apply`` is the route's transport callback, bound by :func:`with_transport`
    so the contracted two-argument gate call can bracket the write. It is not
    part of the plan's identity or equality.
    """

    people: tuple[PersonObject, ...] = ()
    families: tuple[FamilyObject, ...] = ()
    events: tuple[EventObject, ...] = ()
    sources: tuple[SourceDocument, ...] = ()
    citations: tuple[Citation, ...] = ()
    facts: tuple[FactRecord, ...] = ()
    apply: Callable[["GrampsPlan"], Any] | None = field(
        default=None, repr=False, compare=False
    )


def with_transport(
    plan: GrampsPlan, transport: Callable[[GrampsPlan], Any]
) -> GrampsPlan:
    """Bind a route's transport to the plan for the gate's two-argument call.

    The mapping itself is transport-free; a route that wants
    ``confirm_transmission(plan, confirmation)`` to write must bind its
    transport here first. The gate holds the transmit lock while calling it.
    """
    if not callable(transport):
        raise TypeError("the plan transport must be callable")
    return replace(plan, apply=transport)


@dataclass
class _PersonBuilder:
    person_id: str
    assertions: list[Assertion] = field(default_factory=list)
    event_ids: set[str] = field(default_factory=set)
    family_ids: set[str] = field(default_factory=set)
    citation_fact_ids: set[str] = field(default_factory=set)


@dataclass
class _EventBuilder:
    event_type: str
    person_id: str | None
    family_id: str | None
    assertions: list[Assertion] = field(default_factory=list)
    citation_fact_ids: set[str] = field(default_factory=set)


@dataclass
class _FamilyBuilder:
    partner_person_ids: set[str] = field(default_factory=set)
    partner_stable_ids: set[str] = field(default_factory=set)
    partner_names: set[str] = field(default_factory=set)
    child_names: set[str] = field(default_factory=set)
    assertions: list[Assertion] = field(default_factory=list)
    event_ids: set[str] = field(default_factory=set)
    citation_fact_ids: set[str] = field(default_factory=set)


def map_fact_set(facts: Iterable[FactRecord]) -> GrampsPlan:
    """Map one sourced fact set to the deterministic Gramps plan.

    Every fact must carry a document URL and a non-empty quotation; an
    incomplete record raises :class:`MappingError` rather than being dropped or
    asserted without provenance. The result is a pure function of the fact set:
    the same records in any order produce an equal plan.
    """
    canonical = canonical_facts(facts)
    people: dict[str, _PersonBuilder] = {}
    events: dict[str, _EventBuilder] = {}
    families: dict[str, _FamilyBuilder] = {}
    sources: dict[str, set[str]] = {}
    citations: list[Citation] = []

    for fact in canonical:
        person = people.setdefault(fact["person_id"], _PersonBuilder(fact["person_id"]))
        object_kind, object_id = _place_fact(fact, person, events, families)
        citations.append(_citation(fact, object_kind, object_id))
        sources.setdefault(fact["document_url"], set()).add(fact["fact_id"])
        _citation_ids(object_kind, object_id, people, events, families).add(
            fact["fact_id"]
        )

    _propagate_citations(people, events, families)

    return GrampsPlan(
        people=tuple(_person_object(builder) for _, builder in sorted(people.items())),
        families=tuple(
            _family_object(object_id, builder)
            for object_id, builder in sorted(families.items())
        ),
        events=tuple(
            _event_object(object_id, builder)
            for object_id, builder in sorted(events.items())
        ),
        sources=tuple(
            SourceDocument(
                document_url=url,
                handle=_handle("source", url),
                fact_ids=tuple(sorted(fact_ids)),
            )
            for url, fact_ids in sorted(sources.items())
        ),
        citations=tuple(
            sorted(
                citations,
                key=lambda item: (item.object_kind, item.object_id, item.fact_id),
            )
        ),
        facts=tuple(canonical),
    )


def canonical_facts(facts: Iterable[FactRecord]) -> list[FactRecord]:
    """Validate, de-duplicate, and sort a fact set into its canonical form.

    Identical duplicate records collapse (they add no provenance). Two records
    sharing a ``fact_id`` but disagreeing on any field are a conflict: a fact
    identity cannot name two readings.
    """
    canonical: dict[str, FactRecord] = {}
    for raw in facts:
        record = _validated_fact(raw)
        existing = canonical.get(record["fact_id"])
        if existing is None:
            canonical[record["fact_id"]] = record
        elif existing != record:
            raise MappingError(
                f"conflicting facts share the fact_id {record['fact_id']!r}; "
                "one fact identity cannot carry two readings"
            )
    return [canonical[fact_id] for fact_id in sorted(canonical)]


def _validated_fact(raw: Any) -> FactRecord:
    """Return one fact unchanged, or raise when it cannot be asserted safely."""
    if not isinstance(raw, Mapping):
        raise MappingError(f"a fact record must be a mapping, not {type(raw).__name__}")

    missing = [key for key in FACT_FIELDS if key not in raw]
    if missing:
        raise MappingError(f"a fact record is missing {', '.join(missing)}")
    extra = [key for key in raw if key not in FACT_FIELDS]
    if extra:
        raise MappingError(
            f"a fact record carries unknown fields {', '.join(sorted(extra))}"
        )

    for key in FACT_FIELDS:
        if not isinstance(raw[key], str):
            raise MappingError(f"the fact field {key!r} must be a string")

    if not raw["fact_id"].strip():
        raise MappingError("a fact record has no fact_id")
    if not raw["person_id"].strip():
        raise MappingError("a fact record has no person_id")
    if not raw["field"].strip():
        raise MappingError("a fact record has no field")
    if not raw["value"].strip():
        raise MappingError(f"the fact {raw['fact_id']!r} has no value")
    if not raw["document_url"].strip():
        raise MappingError(
            f"the fact {raw['fact_id']!r} has no document_url; "
            "an assertion without its document is refused"
        )
    if not raw["quotation"].strip():
        raise MappingError(
            f"the fact {raw['fact_id']!r} has no quotation; "
            "an assertion without its source text is refused"
        )

    return {key: raw[key] for key in FACT_FIELDS}  # type: ignore[return-value]


def _place_fact(
    fact: FactRecord,
    person: _PersonBuilder,
    events: dict[str, _EventBuilder],
    families: dict[str, _FamilyBuilder],
) -> tuple[str, str]:
    """Attach one fact to the most specific object and return its identity."""
    field_name = fact["field"]

    if field_name in MARRIAGE_FIELDS:
        family_id, stable_ids = _marriage_family_id(fact)
        family = families.setdefault(family_id, _FamilyBuilder())
        family.partner_person_ids.add(fact["person_id"])
        family.partner_stable_ids.update(stable_ids)
        event_id = f"{OBJECT_KIND_EVENT}:{family_id}:marriage"
        family.event_ids.add(event_id)
        event = events.setdefault(
            event_id,
            _EventBuilder(
                event_type="marriage", person_id=None, family_id=family_id
            ),
        )
        event.assertions.append(_assertion(fact))
        return OBJECT_KIND_EVENT, event_id

    if field_name in BIRTH_FIELDS:
        return _vital_fact(fact, person, events, "birth")
    if field_name in DEATH_FIELDS:
        return _vital_fact(fact, person, events, "death")
    if field_name == EMIGRATION_FIELD:
        return _vital_fact(fact, person, events, "emigration")

    if field_name == PARENT_CHILD_FIELD:
        family_id = f"{OBJECT_KIND_FAMILY}:{PARENT_CHILD_FIELD}:{fact['person_id']}"
        family = families.setdefault(family_id, _FamilyBuilder())
        family.partner_person_ids.add(fact["person_id"])
        family.child_names.add(fact["value"])
        family.assertions.append(_assertion(fact))
        person.family_ids.add(family_id)
        return OBJECT_KIND_FAMILY, family_id

    if field_name == SPOUSE_FIELD:
        family_id = f"{OBJECT_KIND_FAMILY}:{SPOUSE_FIELD}:{fact['person_id']}"
        family = families.setdefault(family_id, _FamilyBuilder())
        family.partner_person_ids.add(fact["person_id"])
        family.partner_names.add(fact["value"])
        family.assertions.append(_assertion(fact))
        person.family_ids.add(family_id)
        return OBJECT_KIND_FAMILY, family_id

    if field_name == SIBLING_FIELD:
        person.assertions.append(_assertion(fact))
        return OBJECT_KIND_PERSON, f"{OBJECT_KIND_PERSON}:{fact['person_id']}"

    # Sex and any field the pinned serializer adds later stay on the person as
    # cited attributes instead of being dropped.
    person.assertions.append(_assertion(fact))
    return OBJECT_KIND_PERSON, f"{OBJECT_KIND_PERSON}:{fact['person_id']}"


def _vital_fact(
    fact: FactRecord,
    person: _PersonBuilder,
    events: dict[str, _EventBuilder],
    event_type: str,
) -> tuple[str, str]:
    """Attach a birth/death/emigration fact to its subject's event."""
    event_id = f"{OBJECT_KIND_EVENT}:{fact['person_id']}:{event_type}"
    event = events.setdefault(
        event_id,
        _EventBuilder(
            event_type=event_type, person_id=fact["person_id"], family_id=None
        ),
    )
    event.assertions.append(_assertion(fact))
    person.event_ids.add(event_id)
    return OBJECT_KIND_EVENT, event_id


def _marriage_family_id(fact: FactRecord) -> tuple[str, tuple[str, ...]]:
    """Derive the couple's stable family id from a serializer marriage fact.

    The serializer names marriage facts ``marriage/<stable_a>/<stable_b>/<field>``.
    A caller-supplied id outside that shape still maps, keyed by its subject,
    rather than being dropped.
    """
    parts = fact["fact_id"].split("/")
    if len(parts) >= 4 and parts[0] == "marriage":
        couple = (parts[1], parts[2])
        return f"{OBJECT_KIND_FAMILY}:marriage:{couple[0]}:{couple[1]}", couple
    return (
        f"{OBJECT_KIND_FAMILY}:marriage:{fact['person_id']}",
        (),
    )


def _assertion(fact: FactRecord) -> Assertion:
    return Assertion(field=fact["field"], value=fact["value"], fact_id=fact["fact_id"])


def _citation(fact: FactRecord, object_kind: str, object_id: str) -> Citation:
    return Citation(
        fact_id=fact["fact_id"],
        object_kind=object_kind,
        object_id=object_id,
        field=fact["field"],
        value=fact["value"],
        document_url=fact["document_url"],
        quotation=fact["quotation"],
        note=fact["note"],
        source_handle=_handle("source", fact["document_url"]),
        handle=_handle("citation", fact["fact_id"]),
    )


def _citation_ids(
    object_kind: str,
    object_id: str,
    people: dict[str, _PersonBuilder],
    events: dict[str, _EventBuilder],
    families: dict[str, _FamilyBuilder],
) -> set[str]:
    """The citation-id set owned by one plan object."""
    if object_kind == OBJECT_KIND_PERSON:
        return people[object_id.split(":", 1)[1]].citation_fact_ids
    if object_kind == OBJECT_KIND_EVENT:
        return events[object_id].citation_fact_ids
    return families[object_id].citation_fact_ids


def _propagate_citations(
    people: dict[str, _PersonBuilder],
    events: dict[str, _EventBuilder],
    families: dict[str, _FamilyBuilder],
) -> None:
    """Let structural objects inherit the facts that justify their existence.

    A person is asserted by its events and families; a family is asserted by
    its events (a marriage event carries the year/place assertions). A route
    can therefore refuse any object whose ``citation_fact_ids`` is empty.
    """
    for event in events.values():
        if event.family_id is not None:
            families[event.family_id].citation_fact_ids.update(event.citation_fact_ids)
        if event.person_id is not None:
            people[event.person_id].citation_fact_ids.update(event.citation_fact_ids)
    for family in families.values():
        for person_id in family.partner_person_ids:
            people[person_id].citation_fact_ids.update(family.citation_fact_ids)


def _person_object(builder: _PersonBuilder) -> PersonObject:
    object_id = f"{OBJECT_KIND_PERSON}:{builder.person_id}"
    return PersonObject(
        object_id=object_id,
        handle=_handle(OBJECT_KIND_PERSON, builder.person_id),
        person_id=builder.person_id,
        assertions=tuple(
            sorted(builder.assertions, key=lambda item: (item.field, item.fact_id))
        ),
        event_ids=tuple(sorted(builder.event_ids)),
        family_ids=tuple(sorted(builder.family_ids)),
        citation_fact_ids=tuple(sorted(builder.citation_fact_ids)),
    )


def _event_object(object_id: str, builder: _EventBuilder) -> EventObject:
    return EventObject(
        object_id=object_id,
        handle=_handle(OBJECT_KIND_EVENT, object_id),
        event_type=builder.event_type,
        person_id=builder.person_id,
        family_id=builder.family_id,
        assertions=tuple(
            sorted(builder.assertions, key=lambda item: (item.field, item.fact_id))
        ),
        citation_fact_ids=tuple(sorted(builder.citation_fact_ids)),
    )


def _family_object(object_id: str, builder: _FamilyBuilder) -> FamilyObject:
    return FamilyObject(
        object_id=object_id,
        handle=_handle(OBJECT_KIND_FAMILY, object_id),
        partner_person_ids=tuple(sorted(builder.partner_person_ids)),
        partner_stable_ids=tuple(sorted(builder.partner_stable_ids)),
        partner_names=tuple(sorted(builder.partner_names)),
        child_names=tuple(sorted(builder.child_names)),
        assertions=tuple(
            sorted(builder.assertions, key=lambda item: (item.field, item.fact_id))
        ),
        event_ids=tuple(sorted(builder.event_ids)),
        citation_fact_ids=tuple(sorted(builder.citation_fact_ids)),
    )


def _handle(kind: str, key: str) -> str:
    """A deterministic Gramps handle for one plan object."""
    digest = hashlib.sha256(f"{kind}\x00{key}".encode("utf-8")).hexdigest()
    return f"odessa-{kind}-{digest[:32]}"
