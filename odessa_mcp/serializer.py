"""PersonGraph -> one flat, quotation-first fact record per fact.

The MCP fact contract is deliberately flat: every record names its subject
(``person_id``), the field, the raw stated value, the document URL, and the
quoted passage the value was read from. Nothing here re-encodes, normalizes,
truncates, or drops a quotation: the strings are odessa_tool's own
``FactSource.evidence_text`` / ``Evidence.snippet_text``, copied verbatim (E3).

Order is the crawled graph's own order -- people, then relationship edges, then
recorded marriages -- so an identical replay serializes byte-identically (E4).
A run whose searched categories produced no hit serializes as an explicit
``no_match`` result, not an error (E1); the status keys on the run's persisted
search evidence, because the engine creates its root person before the first
search and never drops one, so graph population can never prove a match.
Distinct ``Person`` nodes keep distinct ``person_id`` values even when their
names collide (E2); and a collection whose search could not be fetched is named
with an ``unfetchable`` status instead of silently dropping its facts, and a
collection the run never attempted is named ``unsearched`` rather than assumed
``searched`` (E13).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from odessa_tool.config import ODESSA_CATEGORIES
from odessa_tool.graph import PersonGraph
from odessa_tool.models import STATEMENT_FIELDS, Person, statement_value_text
from odessa_tool.normalization import canonical_place

from odessa_mcp.crawl import (
    CATEGORY_OUTCOME_PREFIX,
    CATEGORY_SEARCHED,
    CATEGORY_UNFETCHABLE,
    sidecar_path,
)

#: odessa_tool's reference list of the site's 16 data collections. A run
#: actually searches the categories discovered from the live search form
#: (``categories=[]``, no narrowing); this list is the stable display-name
#: currency the result reports and the tests compare against.
COLLECTION_NAMES: tuple[str, ...] = tuple(ODESSA_CATEGORIES)

COLLECTION_SEARCHED = CATEGORY_SEARCHED
COLLECTION_UNFETCHABLE = CATEGORY_UNFETCHABLE
COLLECTION_UNSEARCHED = "unsearched"

MATCHED = "matched"
NO_MATCH = "no_match"

# The pinned engine's per-category run records are exactly two lines from
# odessa_tool/site.py, persisted verbatim in the gitignored sidecar:
#   "Searching %d of %d categories: %s"  (select_categories, before the loop)
#   "    Request failed for %r / %s: %s"  (run_search, a failed category search)
# No structured per-category event exists in this engine version, so these
# records are the source rather than any default assumption.
_SEARCHING_RE = re.compile(r"Searching \d+ of \d+ categories: (?P<names>.+)")
_FAILED_MARKER = "Request failed for "

# A hit leaves two possible persisted traces, both from the crawl loop: the
# ``document`` sidecar event written for every fetched hit document, and
# odessa_tool/site.py's "    Failed to fetch document %s: %s" warning for a hit
# whose document could not be fetched. Neither the results page nor a
# per-category hit count is persisted, so these are the hit evidence.
_DOCUMENT_EVENT = "document"
_FAILED_DOCUMENT_MARKER = "Failed to fetch document "

#: Place values are stored under odessa_tool's curated canonical spelling, but
#: E3 requires the document's stated spelling. A stated place is recovered from
#: the byte-exact evidence row: every word span whose canonical form equals the
#: stored value is the place as the document wrote it.
_PLACE_FIELDS = frozenset({"birth_place", "death_place"})
_MAX_PLACE_WORDS = 5
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def serialize_result(
    graph: PersonGraph,
    request_count: int,
    run_id: str,
    collections: Iterable[Mapping[str, str]] | None = None,
    run_records: Iterable[str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialize one completed run into the contracted MCP result envelope.

    ``match_status`` keys on the run's persisted search evidence, never on
    graph population: the engine creates the root person before its first
    search and no post-crawl pass drops one, so a root node proves nothing
    about whether the name matched. ``run_records`` is the sidecar record
    stream the caller already holds; when omitted, the same gitignored
    sidecar is read for ``run_id``.
    """
    facts = serialize_facts(graph)
    records = (
        list(run_records)
        if run_records is not None
        else _persisted_run_records(run_id)
    )
    return {
        "run_id": run_id,
        "request_count": int(request_count),
        "match_status": _match_status(graph, records),
        "collections": (
            list(collections) if collections is not None else collection_statuses(())
        ),
        "facts": facts,
    }


def _match_status(
    graph: PersonGraph,
    run_records: Iterable[str | Mapping[str, Any]],
) -> str:
    """Classify the run's search outcome from its persisted sidecar records.

    A searched run matched when at least one hit record exists: the crawl
    loop persists a ``document`` record for every fetched hit document, and a
    hit whose document fetch fails leaves its ``Failed to fetch document``
    progress line. Zero hit records across the searched categories is a true
    site no-match (E1), even though the engine always leaves its root person.
    A hit-backed match whose facts all lacked citable text stays ``matched``
    with an empty fact list -- the fact filter never changes this status.

    Two cases the search records cannot decide: a graph with no person holds
    no identity that could have matched, and a sidecar with no category
    search record cannot say the name was searched at all -- there the
    crawled graph is the only outcome evidence left.
    """
    records = list(run_records)
    if not any(True for _ in graph.people()):
        return NO_MATCH
    if not any(_search_recorded(record) for record in records):
        return MATCHED
    return MATCHED if any(_hit_recorded(record) for record in records) else NO_MATCH


def _search_recorded(record: str | Mapping[str, Any]) -> bool:
    """Whether one record shows the run's category search phase ran."""
    message = _record_message(record)
    if not message:
        return False
    return bool(
        _SEARCHING_RE.search(message) or _category_outcome(message) is not None
    )


def _hit_recorded(record: str | Mapping[str, Any]) -> bool:
    """Whether one record is the engine's persisted evidence of a search hit."""
    if isinstance(record, Mapping) and record.get("event") == _DOCUMENT_EVENT:
        return True
    message = _record_message(record)
    return bool(message and _FAILED_DOCUMENT_MARKER in message)


def _persisted_run_records(run_id: str) -> list[dict[str, Any]]:
    """Read the engine's gitignored sidecar for ``run_id``.

    An absent sidecar means the run persisted no search evidence at all; a
    present but corrupt one raises rather than silently under-reporting the
    run's hits, since a lost hit record would turn a match into ``no_match``.
    """
    try:
        text = sidecar_path(run_id).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            records.append(record)
    return records


def serialize_facts(graph: PersonGraph) -> list[dict[str, str]]:
    """Return every sourced fact, in persons -> relationships -> events order."""
    records: list[dict[str, str]] = []
    for person in graph.people():
        records.extend(_person_facts(graph, person))
    for relationship in graph.relationships():
        record = _relationship_fact(graph, relationship)
        if record is not None:
            records.append(record)
    for person_a, person_b, year, place, sources in graph.recorded_marriages():
        records.extend(
            _marriage_facts(graph, person_a, person_b, year, place, sources)
        )
    return records


def _person_facts(graph: PersonGraph, person: Person) -> list[dict[str, str]]:
    """One record per sourced derived value, in the statement-field order."""
    stable_id = graph.person_stable_id(person)
    records: list[dict[str, str]] = []

    for field in STATEMENT_FIELDS:
        statement = person.winner_statement(field)
        value = (
            statement.value_text()
            if statement is not None
            else statement_value_text(getattr(person, field, None) or "")
        )
        if not value:
            continue
        document_url, quotation, note = _citation(
            statement.evidence if statement is not None else (),
            person.fact_provenance.get(field),
            statement.document_url if statement is not None else "",
        )
        if not document_url or not quotation:
            # N2: a fact stripped of its quotation or URL is never returned.
            continue
        if field in _PLACE_FIELDS:
            evidence_texts = [quotation]
            if statement is not None:
                evidence_texts.extend(
                    source.evidence_text for source in statement.evidence
                )
            value = _stated_place(value, evidence_texts)
        records.append(
            {
                "fact_id": f"{stable_id}/{field}",
                "person_id": person.id,
                "field": field,
                "value": value,
                "document_url": document_url,
                "quotation": quotation,
                "note": note,
            }
        )
    return records


def _stated_place(canonical: str, texts: Iterable[str]) -> str:
    """Recover a place's stated spelling from the document's own evidence text.

    ``PersonGraph`` stores a curated place under its canonical display
    spelling (``Neu Arzis`` -> ``Neu Arcis``), so the stored value alone is
    not the document's bytes. Every evidence row that stated the claim is
    scanned for the word span whose canonical form equals that stored value;
    the span is returned exactly as the document wrote it. When no evidence
    carries the place, the canonical value is the honest fallback.
    """
    if not canonical:
        return canonical
    for text in texts:
        if not text:
            continue
        found = _stated_place_span(canonical, text)
        if found is not None:
            return found
    return canonical


def _stated_place_span(canonical: str, text: str) -> str | None:
    """The first word span in ``text`` that canonicalizes to ``canonical``."""
    words = list(_WORD_RE.finditer(text))
    for start_index in range(len(words)):
        limit = min(start_index + _MAX_PLACE_WORDS, len(words))
        for end_index in range(start_index, limit):
            span = text[words[start_index].start() : words[end_index].end()]
            if canonical_place(span) == canonical:
                return span
    return None


def _citation(
    evidence: Iterable[Any],
    provenance: Any,
    statement_url: str,
) -> tuple[str, str, str]:
    """Pick the citation for one claim: winning provenance, else first row."""
    if provenance is not None:
        url = getattr(provenance, "document_url", "") or ""
        text = getattr(provenance, "evidence_text", "") or ""
        if url and text:
            return url, text, getattr(provenance, "note", "") or ""
    for source in evidence:
        url = getattr(source, "document_url", "") or ""
        text = getattr(source, "evidence_text", "") or ""
        if url and text:
            return url, text, getattr(source, "note", "") or ""
    return statement_url, "", ""


def _relationship_fact(graph: PersonGraph, relationship: Any) -> dict[str, str] | None:
    """One flat record per typed edge, sourced from its evidence snippet."""
    evidence = relationship.evidence
    if not evidence.document_url or not evidence.snippet_text:
        return None
    person_a = graph.get_person(relationship.person_a)
    person_b = graph.get_person(relationship.person_b)
    digest = hashlib.sha1(
        f"{evidence.document_url}|{evidence.pattern_name}".encode("utf-8")
    ).hexdigest()[:12]
    return {
        "fact_id": (
            f"rel/{relationship.type}/"
            f"{graph.person_stable_id(person_a)}/"
            f"{graph.person_stable_id(person_b)}/{digest}"
        ),
        "person_id": person_a.id,
        "field": relationship.type,
        "value": person_b.display_name(),
        "document_url": evidence.document_url,
        "quotation": evidence.snippet_text,
        "note": evidence.note or "",
    }


def _marriage_facts(
    graph: PersonGraph,
    person_a: str,
    person_b: str,
    year: str | None,
    place: str | None,
    sources: Mapping[str, Any],
) -> list[dict[str, str]]:
    """The sourced year and place facts of one recorded marriage event."""
    stable_a, stable_b = sorted(
        (
            graph.person_stable_id(graph.get_person(person_a)),
            graph.person_stable_id(graph.get_person(person_b)),
        )
    )
    records: list[dict[str, str]] = []
    for field, value in (("marriage_year", year), ("marriage_place", place)):
        source = sources.get(field)
        if not value or source is None:
            continue
        url = getattr(source, "document_url", "") or ""
        quotation = getattr(source, "evidence_text", "") or ""
        if not url or not quotation:
            continue
        if field == "marriage_place":
            value = _stated_place(value, [quotation])
        records.append(
            {
                "fact_id": f"marriage/{stable_a}/{stable_b}/{field}",
                "person_id": person_a,
                "field": field,
                "value": value,
                "document_url": url,
                "quotation": quotation,
                "note": getattr(source, "note", "") or "",
            }
        )
    return records


def collection_statuses(
    run_records: Iterable[str | Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Name every collection and its outcome from the run's search records.

    The sidecar's per-category outcome records are the primary served
    evidence: the engine writes one for every category it actually searched on
    both the narrowed and the all-collections path (``CATEGORY_OUTCOME_PREFIX``
    in ``odessa_mcp.crawl``). The narrowed-run ``Searching N of M categories``
    line and the failure messages remain supported, so older records and
    message-only fixtures still classify.

    A reference collection absent from every record was never searched and
    stays ``unsearched`` instead of being assumed ``searched``. A failed
    search names its collection ``unfetchable`` so the agent can decide
    whether to retry (E13). Discovered names outside the reference list are
    kept too, so a site-side rename is visible rather than dropped.

    Accepts either the sidecar's progress records (``{"event": "progress",
    "message": ...}``) or their message strings, so the caller can pass the
    persisted run records directly.
    """
    attempted: list[str] = []
    failed: list[str] = []
    outcomes: dict[str, str] = {}
    for record in run_records:
        message = _record_message(record)
        if not message:
            continue
        outcome = _category_outcome(message)
        if outcome is not None:
            name, status = outcome
            if status == COLLECTION_UNFETCHABLE:
                outcomes[name] = status
            elif outcomes.get(name) != COLLECTION_UNFETCHABLE:
                outcomes[name] = status
            continue
        found = _SEARCHING_RE.search(message)
        if found:
            for name in found.group("names").split(","):
                cleaned = name.strip()
                if cleaned and cleaned not in attempted:
                    attempted.append(cleaned)
        failed_name = _failed_category(message, attempted)
        if failed_name and failed_name not in failed:
            failed.append(failed_name)

    names = list(COLLECTION_NAMES)
    for name in [*attempted, *failed, *outcomes]:
        if name not in names:
            names.append(name)

    def status_for(name: str) -> str:
        if name in failed or outcomes.get(name) == COLLECTION_UNFETCHABLE:
            return COLLECTION_UNFETCHABLE
        if name in attempted or outcomes.get(name) == COLLECTION_SEARCHED:
            return COLLECTION_SEARCHED
        return COLLECTION_UNSEARCHED

    return [{"name": name, "status": status_for(name)} for name in names]


def _category_outcome(message: str) -> tuple[str, str] | None:
    """The (category, status) a persisted per-category outcome names, if any."""
    if not message.startswith(CATEGORY_OUTCOME_PREFIX):
        return None
    try:
        payload = json.loads(message[len(CATEGORY_OUTCOME_PREFIX) :])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    category = payload.get("category")
    status = payload.get("status")
    if not isinstance(category, str) or not category.strip():
        return None
    if status not in {COLLECTION_SEARCHED, COLLECTION_UNFETCHABLE}:
        return None
    return category.strip(), status


def _record_message(record: str | Mapping[str, Any]) -> str:
    """The search text carried by one sidecar record (or a bare message)."""
    if isinstance(record, str):
        return record
    if not isinstance(record, Mapping):
        return ""
    message = record.get("message")
    return message if isinstance(message, str) else ""


def _failed_category(message: str, attempted: Iterable[str]) -> str | None:
    """The collection a failed search record names, if any.

    A category display name may itself contain ``: ``, so the known attempted
    names are matched longest-first before falling back to the first ``: ``
    separator. This keeps a renamed/odd collection visible instead of
    truncating it at its first colon.
    """
    if _FAILED_MARKER not in message:
        return None
    _, separator, tail = message.partition(" / ")
    if not separator:
        return None
    for name in sorted(attempted, key=len, reverse=True):
        if tail.startswith(name) and tail[len(name) :].startswith(":"):
            return name
    category, separator, _ = tail.partition(": ")
    return category.strip() if separator and category.strip() else None
