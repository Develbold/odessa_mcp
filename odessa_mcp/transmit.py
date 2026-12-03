"""Direct gramps-webapi transmit route: confirmed, receipted REST writes.

The direct route is the Gramps Web REST write surface of the one provisioned
instance (``docs/gramps-provisioning.md``), never desktop Gramps or
``gramps.gen``. One transmission is one ``POST /api/objects/`` batch — the
gramps-webapi endpoint that adds a list of Person/Family/Event/Source/Citation
objects inside a single database transaction — built from the transport-free
plan :func:`odessa_mcp.mapping.map_fact_set` produces. Each citation's ``page``
is the fact's byte-exact quotation and its source's ``pubinfo`` is the odessa
document URL, so the provenance survives the write; each object's
``citation_list`` names the citations that justify it, and nothing is written
without one.

Nothing here writes unattended. :func:`transmit_direct` is either a dry run
(proposes and stops) or a confirmed transmission handed to
:func:`odessa_mcp.confirm.confirm_transmission`, which owns the confirmation
veto, the cross-process transmit lock, and the durable one-shot receipt. The
route never takes the lock itself, never auto-confirms, and has no ``--yes`` or
``--force-unlock`` equivalent.

A matched-but-uncited extraction is an empty fact list. That is a reported
no-op naming zero records: nothing is proposed, confirmed, or written, and it
is not an error (E4/N6). The report is returned before the connection config is
read, so the no-op holds even on an unconfigured host.

Family roles are not asserted. The flat fact contract names a couple's partners
and a family's children but not which partner is the father or mother, so a
family is written with its cited marriage/spouse/child attributes and its
marriage event, and ``father_handle``/``mother_handle`` stay unset rather than
being guessed.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from odessa_mcp.confirm import (
    STATUS_ALREADY_APPLIED,
    STATUS_APPLIED,
    STATUS_ZERO_RECORDS,
    ConfirmResult,
    Proposal,
    confirm_transmission,
    propose_transmission,
)
from odessa_mcp.gramps_conn import (
    GrampsConnection,
    assert_sqlite_tree,
    load_gramps_connection,
)
from odessa_mcp.mapping import (
    Assertion,
    Citation,
    EventObject,
    FactRecord,
    FamilyObject,
    GrampsPlan,
    PersonObject,
    SourceDocument,
    map_fact_set,
    with_transport,
)

#: The batch add endpoint; it commits the whole transmission in one DbTxn.
OBJECTS_PATH = "/api/objects/"
TOKEN_PATH = "/api/token/"

REQUEST_TIMEOUT_SECONDS = 15.0

#: A direct excerpt from the source document is high confidence in Gramps terms.
CITATION_CONFIDENCE = 4

#: Gramps event type XML strings for the mapping's lower-case fact event kinds.
EVENT_TYPES = {
    "birth": "Birth",
    "death": "Death",
    "emigration": "Emigration",
    "marriage": "Marriage",
}

#: An applied dry run; the only status this module adds to the gate's vocabulary.
STATUS_PROPOSED = "proposed"


class DirectRouteError(RuntimeError):
    """The direct gramps-webapi route could not complete a transmission."""


class DirectRouteUnconfigured(DirectRouteError):
    """The Gramps Web connection is unconfigured, so nothing may transmit."""


@dataclass(frozen=True)
class WriteOutcome:
    """What one batch write put into the tree."""

    object_count: int
    kind_counts: tuple[tuple[str, int], ...]
    added_count: int


@dataclass(frozen=True)
class DirectResult:
    """The route's answer: a proposal, a no-op, or the gate's confirm result.

    ``record_count`` is the number of canonical facts the caller supplied, so a
    zero-record report names zero even though no plan object was built.
    ``wrote`` is true only when this call performed the REST write; ``applied``
    also covers a re-issue whose durable receipt shows an earlier write.
    """

    status: str
    record_count: int
    transmission_id: str = ""
    wrote: bool = False
    applied: bool = False
    detail: str = ""
    proposal: Proposal | None = None
    outcome: WriteOutcome | None = None


def transmit_direct(
    facts: Iterable[FactRecord],
    *,
    confirmation: str = "",
    dry_run: bool = False,
    api: "GrampsWebAPI | None" = None,
) -> DirectResult:
    """Propose (dry run) or apply one fact set through the direct route.

    An empty fact set is reported as a zero-record no-op before any config is
    read. Otherwise the connection must be configured, the plan is proposed
    (the dry run stops there), and a write runs only through
    :func:`confirm_transmission` with the caller's explicit ``confirmation``.
    ``api`` overrides the REST client for embedding and offline tests.
    """
    plan = map_fact_set(facts)
    if not plan.facts:
        return DirectResult(
            status=STATUS_ZERO_RECORDS,
            record_count=0,
            detail=(
                "no-op: matched but uncited, 0 records; nothing was proposed, "
                "confirmed, or written"
            ),
        )

    connection = load_gramps_connection()
    _require_configured(connection)
    proposal = propose_transmission(plan)
    record_count = len(plan.facts)

    if dry_run:
        return DirectResult(
            status=STATUS_PROPOSED,
            record_count=record_count,
            transmission_id=proposal.transmission_id,
            detail=(
                f"dry run: {record_count} records proposed as "
                f"{proposal.transmission_id}; nothing was written"
            ),
            proposal=proposal,
        )

    client = api if api is not None else GrampsWebAPI(connection)
    bound = with_transport(plan, api_transport(client))
    result = confirm_transmission(bound, confirmation)
    outcome = result.apply_result
    return DirectResult(
        status=result.status,
        record_count=result.fact_count,
        transmission_id=result.transmission_id,
        wrote=result.wrote,
        applied=result.applied,
        detail=_confirm_detail(result),
        outcome=outcome if isinstance(outcome, WriteOutcome) else None,
    )


def build_objects(plan: GrampsPlan) -> tuple[dict[str, Any], ...]:
    """The one ``POST /api/objects/`` batch for a plan, dependencies first.

    Sources precede the citations that name them, events precede the person and
    family event references, people precede the families whose add updates the
    members' family lists, and every payload carries the citations that justify
    it. An object or assertion without a citation is refused here, at the write
    boundary, instead of being asserted silently (N9).
    """
    citations_by_fact = {citation.fact_id: citation for citation in plan.citations}
    if len(citations_by_fact) != len(plan.citations):
        raise DirectRouteError("the plan carries duplicate citation fact ids")
    event_handles = {event.object_id: event.handle for event in plan.events}

    objects: list[dict[str, Any]] = []
    objects.extend(_source_object(source) for source in plan.sources)
    objects.extend(_citation_object(citation) for citation in plan.citations)
    objects.extend(
        _event_object(event, citations_by_fact) for event in plan.events
    )
    objects.extend(
        _person_object(person, citations_by_fact, event_handles)
        for person in plan.people
    )
    objects.extend(
        _family_object(family, citations_by_fact, event_handles)
        for family in plan.families
    )
    return tuple(objects)


def api_transport(api: "GrampsWebAPI") -> Callable[[GrampsPlan], WriteOutcome]:
    """Bind one plan's live REST write as the confirmation gate's transport.

    The gate calls this while holding the transmit lock, between the pending and
    applied receipts. Every failure raises, so the gate records an interrupted
    transmission instead of an applied one.
    """

    def transport(plan: GrampsPlan) -> WriteOutcome:
        assert_sqlite_tree(api.connection)
        objects = build_objects(plan)
        if not objects:
            raise DirectRouteError(
                "the plan mapped no Gramps objects; nothing to write"
            )
        response = api.post_objects(objects)
        _verify_write(response, objects)
        return WriteOutcome(
            object_count=len(objects),
            kind_counts=tuple(
                sorted(Counter(obj["_class"] for obj in objects).items())
            ),
            added_count=len(objects),
        )

    return transport


class GrampsWebAPI:
    """Authenticated client for the gramps-webapi object write surface.

    Only the batch add a transmission performs and a readback by handle are
    exposed: every product write goes through the confirmation gate, so there is
    deliberately no update or delete method here.
    """

    def __init__(
        self,
        connection: GrampsConnection,
        *,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self._connection = connection
        self._timeout = timeout
        self._token: str | None = None

    @property
    def connection(self) -> GrampsConnection:
        """The connection this client writes through."""
        return self._connection

    def post_objects(self, objects: Sequence[Mapping[str, Any]]) -> Any:
        """Add the whole object batch in one transaction."""
        payload = [dict(obj) for obj in objects]
        if not payload:
            raise DirectRouteError("refusing to POST an empty object list")
        return self._request(
            "POST", OBJECTS_PATH, payload=payload, token=self._authenticate()
        )

    def get_object(self, collection: str, handle: str) -> dict[str, Any]:
        """Read one written object back, for verifying a transmission."""
        path = f"/api/{collection}/{urllib.parse.quote(handle, safe='')}"
        response = self._request("GET", path, token=self._authenticate())
        if not isinstance(response, dict):
            raise DirectRouteError(f"GET {path} returned an unexpected payload")
        return response

    def _authenticate(self) -> str:
        """Return the bearer token, authenticating once per client."""
        if self._token is not None:
            return self._token
        response = self._request(
            "POST",
            TOKEN_PATH,
            payload={
                "username": self._connection.username,
                "password": self._connection.password,
            },
        )
        token = response.get("access_token") if isinstance(response, Mapping) else None
        if not isinstance(token, str) or not token:
            raise DirectRouteError("the Gramps Web instance returned no access token")
        self._token = token
        return token

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Any = None,
        token: str | None = None,
    ) -> Any:
        """Issue one JSON request; failures name the URL, never the credentials."""
        url = self._connection.url.rstrip("/") + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"

        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read()[:300].decode("utf-8", "replace")
            raise DirectRouteError(
                f"{method} {url} failed: {error.code} {detail}"
            ) from error
        except (urllib.error.URLError, OSError) as error:
            raise DirectRouteError(f"{method} {url} failed: {error}") from error

        if not body:
            return None
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise DirectRouteError(
                f"{method} {url} returned a non-JSON response"
            ) from error


def _require_configured(connection: GrampsConnection) -> None:
    """Refuse a route call with no URL or target tree configured."""
    if not connection.url.strip():
        raise DirectRouteUnconfigured(
            "the Gramps connection is unconfigured (empty URL); the direct "
            "route refuses to transmit"
        )
    if not connection.tree_uuid.strip():
        raise DirectRouteUnconfigured(
            "the Gramps target tree UUID is unconfigured; the direct route "
            "refuses to transmit"
        )


def _confirm_detail(result: ConfirmResult) -> str:
    if result.status == STATUS_APPLIED:
        outcome = result.apply_result
        written = outcome.object_count if isinstance(outcome, WriteOutcome) else 0
        return (
            f"transmitted {result.fact_count} records as "
            f"{result.transmission_id} ({written} Gramps objects)"
        )
    if result.status == STATUS_ALREADY_APPLIED:
        return (
            f"the receipt for {result.transmission_id} is already applied; "
            "no write was made"
        )
    return result.reason or result.status


def _verify_write(response: Any, objects: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a write whose transaction report does not match the batch."""
    if not isinstance(response, list):
        raise DirectRouteError(
            "the Gramps Web write did not return a transaction list"
        )
    added = {
        entry.get("handle")
        for entry in response
        if isinstance(entry, Mapping) and entry.get("type") == "add"
    }
    expected = {obj["handle"] for obj in objects}
    if added != expected:
        raise DirectRouteError(
            f"the Gramps Web write reported {len(added)} added objects for "
            f"{len(expected)} submitted; the transmission is incomplete"
        )


def _source_object(source: SourceDocument) -> dict[str, Any]:
    return {
        "_class": "Source",
        "handle": source.handle,
        "title": source.document_url,
        "pubinfo": source.document_url,
    }


def _citation_object(citation: Citation) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "_class": "Citation",
        "handle": citation.handle,
        "source_handle": citation.source_handle,
        "page": citation.quotation,
        "confidence": CITATION_CONFIDENCE,
    }
    if citation.note.strip():
        obj["attribute_list"] = [
            {
                "_class": "SrcAttribute",
                "type": "odessa_note",
                "value": citation.note,
            }
        ]
    return obj


def _event_object(
    event: EventObject, citations_by_fact: Mapping[str, Citation]
) -> dict[str, Any]:
    event_type = EVENT_TYPES.get(event.event_type)
    if event_type is None:
        raise DirectRouteError(
            f"the plan event {event.object_id!r} has the unknown type "
            f"{event.event_type!r}"
        )
    return {
        "_class": "Event",
        "handle": event.handle,
        "type": event_type,
        "attribute_list": _attributes(event.assertions, citations_by_fact),
        "citation_list": _citation_handles(
            event.object_id, event.citation_fact_ids, citations_by_fact
        ),
    }


def _person_object(
    person: PersonObject,
    citations_by_fact: Mapping[str, Citation],
    event_handles: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "_class": "Person",
        "handle": person.handle,
        "attribute_list": _attributes(person.assertions, citations_by_fact),
        "citation_list": _citation_handles(
            person.object_id, person.citation_fact_ids, citations_by_fact
        ),
        "event_ref_list": [
            {
                "_class": "EventRef",
                "ref": _event_handle(event_id, event_handles, person.object_id),
            }
            for event_id in person.event_ids
        ],
    }


def _family_object(
    family: FamilyObject,
    citations_by_fact: Mapping[str, Citation],
    event_handles: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "_class": "Family",
        "handle": family.handle,
        "attribute_list": _attributes(family.assertions, citations_by_fact),
        "citation_list": _citation_handles(
            family.object_id, family.citation_fact_ids, citations_by_fact
        ),
        "event_ref_list": [
            {
                "_class": "EventRef",
                "ref": _event_handle(event_id, event_handles, family.object_id),
            }
            for event_id in family.event_ids
        ],
    }


def _attributes(
    assertions: Sequence[Assertion], citations_by_fact: Mapping[str, Citation]
) -> list[dict[str, Any]]:
    """Write each assertion as one Gramps attribute citing its own fact."""
    attributes = []
    for assertion in assertions:
        citation = citations_by_fact.get(assertion.fact_id)
        if citation is None:
            raise DirectRouteError(
                f"the assertion {assertion.fact_id!r} has no citation; "
                "nothing is asserted without its document"
            )
        attributes.append(
            {
                "_class": "Attribute",
                "type": assertion.field,
                "value": assertion.value,
                "citation_list": [citation.handle],
            }
        )
    return attributes


def _citation_handles(
    object_id: str,
    fact_ids: Sequence[str],
    citations_by_fact: Mapping[str, Citation],
) -> list[str]:
    handles = []
    for fact_id in fact_ids:
        citation = citations_by_fact.get(fact_id)
        if citation is None:
            raise DirectRouteError(
                f"the plan object {object_id!r} cites the unknown fact {fact_id!r}"
            )
        handles.append(citation.handle)
    if not handles:
        raise DirectRouteError(
            f"the plan object {object_id!r} is asserted without a citation; "
            "the write is refused"
        )
    return handles


def _event_handle(
    event_id: str, event_handles: Mapping[str, str], object_id: str
) -> str:
    handle = event_handles.get(event_id)
    if handle is None:
        raise DirectRouteError(
            f"the plan object {object_id!r} references the unknown event {event_id!r}"
        )
    return handle
