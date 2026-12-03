"""The interop transmit route: odessa_mcp drives Scormave/gramps-web-mcp.

The direct route writes the gramps-webapi REST surface itself; this route is the
"buy" half of the milestone. odessa_mcp is an MCP client of
Scormave/gramps-web-mcp (>= 2.3.1, the release line that fixed the update-tool
data-loss regression) and lets that server write the same SQLite tree.

The route differs from the direct one only in its transport. It maps the same
fact set with :func:`odessa_mcp.mapping.map_fact_set` and hands every write to
:func:`odessa_mcp.confirm.confirm_transmission`, so the plan's deterministic
``transmission_id`` is the confirmation, the cross-process transmit lock is
held around the whole write section, and the durable receipts make a re-issue
(same process, a fresh gate instance, a separate process, or the direct route)
report ``already_applied`` instead of writing again.

Three third-party safeguards are honored, never bypassed:

* The server's read-only default. The client never sets ``GRAMPS_READ_ONLY``;
  it reads the published tool surface and refuses when ``create_records`` is
  not advertised, naming read-only mode instead of probing for a hidden write
  tool.
* Its version pin. A server older than 2.3.1, or one that reports no
  comparable version, is refused before the first write: the earlier
  ``update_*`` tools could drop stored data, so an unverified write surface
  must not receive facts.
* Its elicitation. Scormave asks the user, through MCP elicitation, before some
  changes. This client declares an elicitation handler that never accepts on
  its own: every dialog is declined, so a third-party write tool can never be
  fired unattended. The odessa confirmation gate is the only authorization,
  and it runs before the transport is called at all.

Records are created with the server's ``create_records`` tool in the order the
server documents (sources before citations, then events, people, and families),
in calls of at most 50 records — that tool's per-call cap. A link to a record
created by an earlier call uses the handle the server returns; the route fails
closed when the server does not report one. A refused or failed call leaves the
gate's receipt ``interrupted``: the operator verifies the tree and removes that
receipt before re-issuing, exactly as on the direct route.

A person created through Scormave needs a primary name, while the flat fact
contract carries no name field and odessa_mcp never invents one. The route
therefore takes an explicit ``person_id -> display name`` mapping and refuses,
before any write, when a person in the plan has no name.
"""

from __future__ import annotations

import asyncio
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from mcp import Client, StdioServerParameters
from mcp import types as mcp_types

from odessa_mcp import gramps_conn
from odessa_mcp.config import _read_dotenv
from odessa_mcp.confirm import ConfirmResult, confirm_transmission
from odessa_mcp.gramps_conn import assert_sqlite_tree, load_gramps_connection
from odessa_mcp.mapping import (
    EventObject,
    FamilyObject,
    GrampsPlan,
    PersonObject,
    map_fact_set,
    with_transport,
)

#: The pinned interop target: the release line that fixed the update-tool
#: data-loss regression (Scormave issue #5). Older write surfaces are refused.
MIN_SERVER_VERSION: tuple[int, int, int] = (2, 3, 1)
MIN_SERVER_VERSION_TEXT = "2.3.1"

#: The one write tool this route drives. It saves a whole register entry's
#: records in one transaction and caps a call at 50 records.
WRITE_TOOL = "create_records"
MAX_RECORDS_PER_CALL = 50

#: A write can wait on Gramps Web's own SQLite pacing and mutation gate.
DEFAULT_READ_TIMEOUT_SECONDS = 120.0

#: The gitignored checkout ``.env`` keys that say how to launch the server.
COMMAND_VAR = "GRAMPS_MCP_COMMAND"
ARGS_VAR = "GRAMPS_MCP_ARGS"

#: The same runtime-only config file the Gramps connection reads.
CONFIG_PATH = gramps_conn.CONFIG_PATH

#: The order records are created in: every link points at an earlier phase.
_PHASES: tuple[str, ...] = (
    "sources",
    "notes",
    "citations",
    "events",
    "people",
    "families",
)

_KEY_PREFIX = {
    "sources": "s",
    "notes": "n",
    "citations": "c",
    "events": "e",
    "people": "p",
    "families": "f",
}

#: The Gramps event type for each mapped plan event type.
_EVENT_TYPES = {
    "birth": "Birth",
    "death": "Death",
    "marriage": "Marriage",
    "emigration": "Emigration",
}

#: The assertion field that carries an event's date.
_DATE_FIELDS = {
    "birth": "birth_year",
    "death": "death_year",
    "marriage": "marriage_year",
}

_GENDER_VALUES = {"male": "Male", "m": "Male", "female": "Female", "f": "Female"}

_VERSION_RE = re.compile(r"^\s*(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)")
_ACTION_RE = re.compile(r"^\s*action:\s*(?P<action>[A-Za-z_-]+)\s*$", re.MULTILINE)
_HANDLE_RE = re.compile(
    r"handle:\s*(?P<handle>[^\s|]+)[^\n]*?\|\s*key:\s*(?P<key>[A-Za-z0-9_-]+)"
)
_PLACEHOLDER = "#"

#: The record arguments that carry ``#key`` links, per phase.
_LINK_FIELDS: dict[str, tuple[str, ...]] = {
    "citations": ("sourceHandle", "noteHandles"),
    "events": ("citationHandles",),
    "people": ("eventRefs", "citationHandles"),
    "families": (
        "fatherHandle",
        "motherHandle",
        "eventRefs",
        "citationHandles",
    ),
}

#: The Gramps parent link for each mapped gender.
_PARENT_ROLES = {"Male": "fatherHandle", "Female": "motherHandle"}


class ScormaveError(RuntimeError):
    """The interop route could not complete a transmission."""


class ScormaveUnconfigured(ScormaveError):
    """The server launch command or the Gramps connection is not configured."""


class ScormaveSurfaceError(ScormaveError):
    """The connected server does not offer the verified write surface."""


class ScormaveVersionError(ScormaveSurfaceError):
    """The connected server is older than the pinned 2.3.1 release line."""


class ScormaveReadOnlyError(ScormaveSurfaceError):
    """The server publishes only read tools, so its read-only default stands."""


class ScormavePlanError(ScormaveError, ValueError):
    """The plan cannot be expressed through the server without inventing data."""


class ScormaveWriteError(ScormaveError):
    """A write call was refused or did not report a created record."""


@dataclass(frozen=True)
class CreatedRecord:
    """One record the server reported creating, by its planned key."""

    record_type: str
    key: str
    handle: str


@dataclass(frozen=True)
class ScormaveWriteReceipt:
    """What one confirmed transmission wrote through the Scormave server.

    The created handles are the records' identities in the tree, so an
    operator can read each one back to verify the transmission.
    """

    server_version: str
    created: tuple[CreatedRecord, ...]
    elicitation_requests: int = 0

    @property
    def record_counts(self) -> dict[str, int]:
        """Created records per type, in the route's phase order."""
        counts = {phase: 0 for phase in _PHASES}
        for record in self.created:
            counts[record.record_type] += 1
        return counts


@dataclass(frozen=True)
class _Payload:
    """Every record one transmission creates, keyed by the phase that writes it."""

    records: Mapping[str, tuple[dict[str, Any], ...]]


def load_scormave_server() -> StdioServerParameters:
    """Build the stdio launch parameters from the gitignored checkout ``.env``.

    ``GRAMPS_MCP_COMMAND`` is the server executable (for example the container
    runtime or the release binary) and ``GRAMPS_MCP_ARGS`` its shell-quoted
    arguments. The Gramps connection values are passed as the server's own
    environment so the one provisioned tree serves both routes.

    ``GRAMPS_READ_ONLY`` is deliberately never set here: the server's read-only
    default belongs to the operator, and the route refuses rather than
    disabling it.
    """
    values = _read_dotenv(CONFIG_PATH)
    command = values.get(COMMAND_VAR, "").strip()
    if not command:
        raise ScormaveUnconfigured(
            f"the Scormave MCP server is not configured; set {COMMAND_VAR} (and "
            f"optionally {ARGS_VAR}) in the gitignored checkout .env"
        )
    connection = load_gramps_connection()
    if not connection.url.strip():
        raise ScormaveUnconfigured(
            "the Gramps connection is unconfigured (empty URL); the Scormave "
            "route has no tree to drive"
        )
    return StdioServerParameters(
        command=command,
        args=shlex.split(values.get(ARGS_VAR, "")),
        env={
            "GRAMPS_API_URL": connection.url.rstrip("/"),
            "GRAMPS_USERNAME": connection.username,
            "GRAMPS_PASSWORD": connection.password,
            "GRAMPS_TREE_ID": connection.tree_uuid,
        },
    )


class ScormaveRoute:
    """The Scormave MCP-client transport for one confirmation gate.

    ``transmit`` is the only public write path: it maps the facts, binds this
    route's transport to the plan, and calls the gate, which owns the transmit
    lock and both receipts. The transport itself is private, so nothing in this
    module can fire a third-party write tool outside the gate.
    """

    def __init__(
        self,
        server: StdioServerParameters,
        *,
        names: Mapping[str, str],
        read_timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
    ) -> None:
        self._server = server
        self._names = dict(names)
        self._read_timeout_seconds = read_timeout_seconds

    def transmit(
        self, facts: Iterable[Mapping[str, str]], confirmation: str
    ) -> ConfirmResult:
        """Apply one explicitly confirmed fact set through the Scormave route.

        A missing or mismatched confirmation is refused by the gate before the
        server is even launched, and a re-issue returns ``already_applied``
        without a write. This call takes the transmit lock itself; do not hold
        it around this method.
        """
        plan = map_fact_set([dict(fact) for fact in facts])
        return confirm_transmission(with_transport(plan, self._apply), confirmation)

    def _apply(self, plan: GrampsPlan) -> ScormaveWriteReceipt:
        """The gate's transport: build the records, then drive the server."""
        payload = _build_payload(plan, self._names)
        assert_sqlite_tree(load_gramps_connection())
        return _run_client(
            self._server, payload, self._read_timeout_seconds
        )


def transmit_via_scormave(
    facts: Iterable[Mapping[str, str]],
    confirmation: str,
    *,
    names: Mapping[str, str],
    server: StdioServerParameters | None = None,
    read_timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
) -> ConfirmResult:
    """Transmit one confirmed fact set through a configured Scormave server."""
    route = ScormaveRoute(
        server if server is not None else load_scormave_server(),
        names=names,
        read_timeout_seconds=read_timeout_seconds,
    )
    return route.transmit(facts, confirmation)


@dataclass
class _DecliningElicitation:
    """Answer every third-party dialog with a decline, never with consent."""

    requests: int = 0

    async def __call__(
        self, context: Any, params: Any
    ) -> mcp_types.ElicitResult:
        self.requests += 1
        return mcp_types.ElicitResult(action="decline")


def _run_client(
    server: StdioServerParameters,
    payload: _Payload,
    read_timeout_seconds: float,
) -> ScormaveWriteReceipt:
    """Drive the async MCP client on a private event loop.

    The gate calls its transport synchronously and may itself run inside the
    server's event loop, so the client always gets a fresh loop in a worker
    thread. The subprocess transport is fully shut down before this returns.
    """
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="scormave-transmit"
    ) as pool:
        future = pool.submit(
            lambda: asyncio.run(_write(server, payload, read_timeout_seconds))
        )
        return future.result()


async def _write(
    server: StdioServerParameters,
    payload: _Payload,
    read_timeout_seconds: float,
) -> ScormaveWriteReceipt:
    """Connect, verify the surface, create the records, then shut down.

    A route error is carried past the client's clean shutdown instead of being
    re-raised inside it, so callers and the gate see the route's own exception.
    """
    elicitation = _DecliningElicitation()
    client = Client(
        server,
        mode="legacy",
        read_timeout_seconds=read_timeout_seconds,
        elicitation_callback=elicitation,
    )
    async with client as connected:
        failure: Exception | None = None
        try:
            receipt = await _transmit_records(
                connected, payload, elicitation
            )
        except Exception as error:
            # Raising inside the body makes anyio re-raise it wrapped in an
            # ExceptionGroup on teardown; carry the real error past the clean
            # shutdown so callers see the route's own failure.
            failure = error
        else:
            return receipt
    assert failure is not None
    raise failure


async def _transmit_records(
    client: Client,
    payload: _Payload,
    elicitation: _DecliningElicitation,
) -> ScormaveWriteReceipt:
    """Verify the surface, then create the records phase by phase."""
    version = _require_supported_version(client.server_info)
    await _require_write_surface(client)
    handles: dict[str, str] = {}
    created: list[CreatedRecord] = []
    for phase in _PHASES:
        for chunk in _chunks(payload.records.get(phase, ()), MAX_RECORDS_PER_CALL):
            arguments = {
                phase: [
                    _resolved_record(record, phase, handles)
                    for record in chunk
                ]
            }
            text = await _call_write(client, arguments, phase)
            created.extend(_record_handles(text, phase, chunk, handles))
    return ScormaveWriteReceipt(
        server_version=version,
        created=tuple(created),
        elicitation_requests=elicitation.requests,
    )


async def _require_write_surface(client: Client) -> None:
    """Raise unless the server publishes the verified write tool."""
    names: set[str] = set()
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        names.update(tool.name for tool in page.tools)
        cursor = page.next_cursor
        if cursor is None:
            break
    if WRITE_TOOL not in names:
        raise ScormaveReadOnlyError(
            f"the MCP server does not publish {WRITE_TOOL!r}; it is in its "
            "read-only mode (GRAMPS_READ_ONLY) or its write surface is not "
            "available, so no write was attempted — odessa_mcp does not change "
            "the server's read-only setting"
        )


async def _call_write(
    client: Client, arguments: dict[str, Any], phase: str
) -> str:
    """Make one create call and return the server's text reply."""
    result = await client.call_tool(WRITE_TOOL, arguments)
    if result.is_error:
        raise ScormaveWriteError(
            f"the {WRITE_TOOL} call for {phase} returned an error; the "
            "transmission is not recorded as applied"
        )
    texts = [
        block.text
        for block in result.content
        if isinstance(block, mcp_types.TextContent)
    ]
    if not texts:
        raise ScormaveWriteError(
            f"the {WRITE_TOOL} call for {phase} returned no text reply, so the "
            "created records cannot be verified"
        )
    return "\n".join(texts)


def _require_supported_version(
    info: mcp_types.Implementation | None,
) -> str:
    """Return the reported version, or refuse an unverifiable/old server."""
    version = (info.version if info is not None else "") or ""
    parsed = _parse_version(version)
    if parsed is None:
        raise ScormaveVersionError(
            f"the MCP server did not report a comparable version ({version!r}); "
            f"Scormave/gramps-web-mcp {MIN_SERVER_VERSION_TEXT} or newer cannot "
            "be verified, so no write was attempted"
        )
    if parsed < MIN_SERVER_VERSION:
        raise ScormaveVersionError(
            f"the MCP server reports version {version}; "
            f"Scormave/gramps-web-mcp {MIN_SERVER_VERSION_TEXT} or newer is "
            "required because earlier write tools could drop stored data"
        )
    return version


def _parse_version(version: str) -> tuple[int, int, int] | None:
    match = _VERSION_RE.match(version)
    if match is None:
        return None
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _record_handles(
    text: str,
    phase: str,
    chunk: list[dict[str, Any]],
    handles: dict[str, str],
) -> list[CreatedRecord]:
    """Read the created handles by key, or fail closed when one is missing."""
    action = _ACTION_RE.search(text)
    if action is None or action.group("action") != "created":
        reported = action.group("action") if action is not None else "unreported"
        raise ScormaveWriteError(
            f"the {WRITE_TOOL} call for {phase} did not create the records "
            f"(action: {reported}); nothing is recorded as applied"
        )
    reported = {
        key: handle for handle, key in _HANDLE_RE.findall(text)
    }
    created: list[CreatedRecord] = []
    for record in chunk:
        key = record["key"]
        handle = reported.get(key)
        if not handle:
            raise ScormaveWriteError(
                f"the {WRITE_TOOL} call for {phase} did not report a handle for "
                f"record {key!r}; a later link cannot be guessed"
            )
        handles[key] = handle
        created.append(CreatedRecord(record_type=phase, key=key, handle=handle))
    return created


def _build_payload(plan: GrampsPlan, names: Mapping[str, str]) -> _Payload:
    """Translate the plan into the server's create-record arguments.

    Keys are deterministic (``<type letter><index>``) and references use the
    server's ``#key`` placeholder until the referenced record exists.
    """
    _require_names(plan, names)
    source_keys = {
        source.document_url: f"{_KEY_PREFIX['sources']}{index}"
        for index, source in enumerate(plan.sources)
    }
    citation_keys = {
        citation.fact_id: f"{_KEY_PREFIX['citations']}{index}"
        for index, citation in enumerate(plan.citations)
    }
    event_keys = {
        event.object_id: f"{_KEY_PREFIX['events']}{index}"
        for index, event in enumerate(plan.events)
    }
    person_keys = {
        person.person_id: f"{_KEY_PREFIX['people']}{index}"
        for index, person in enumerate(plan.people)
    }
    family_keys = {
        family.object_id: f"{_KEY_PREFIX['families']}{index}"
        for index, family in enumerate(plan.families)
    }
    genders = {
        person.person_id: _gender(person) for person in plan.people
    }

    notes: list[dict[str, Any]] = []
    note_keys: dict[str, str] = {}
    for citation in plan.citations:
        if citation.note.strip():
            key = f"{_KEY_PREFIX['notes']}{len(notes)}"
            note_keys[citation.fact_id] = key
            notes.append({"key": key, "text": citation.note})

    sources = [
        {"key": key, "title": document_url, "pubinfo": document_url}
        for document_url, key in source_keys.items()
    ]

    citations: list[dict[str, Any]] = []
    for citation in plan.citations:
        source_key = source_keys.get(citation.document_url)
        if source_key is None:
            raise ScormavePlanError(
                f"the fact {citation.fact_id!r} cites a document without a "
                "mapped source; refusing to assert it without its document"
            )
        record: dict[str, Any] = {
            "key": citation_keys[citation.fact_id],
            "sourceHandle": f"{_PLACEHOLDER}{source_key}",
            "page": citation.quotation,
        }
        note_key = note_keys.get(citation.fact_id)
        if note_key is not None:
            record["noteHandles"] = [f"{_PLACEHOLDER}{note_key}"]
        citations.append(record)

    events = [
        _event_record(event, event_keys, citation_keys) for event in plan.events
    ]

    people = [
        _person_record(
            person, names, genders, person_keys, event_keys, citation_keys
        )
        for person in plan.people
    ]

    families = [
        _family_record(
            family,
            plan,
            genders,
            family_keys,
            person_keys,
            event_keys,
            citation_keys,
        )
        for family in plan.families
    ]

    return _Payload(
        records={
            "sources": tuple(sources),
            "notes": tuple(notes),
            "citations": tuple(citations),
            "events": tuple(events),
            "people": tuple(people),
            "families": tuple(families),
        }
    )


def _event_record(
    event: EventObject,
    event_keys: Mapping[str, str],
    citation_keys: Mapping[str, str],
) -> dict[str, Any]:
    event_type = _EVENT_TYPES.get(event.event_type)
    if event_type is None:
        raise ScormavePlanError(
            f"the event {event.object_id!r} has no Gramps event type the "
            "Scormave surface accepts"
        )
    record: dict[str, Any] = {
        "key": event_keys[event.object_id],
        "eventType": event_type,
    }
    date_field = _DATE_FIELDS.get(event.event_type)
    dates: set[str] = set()
    attributes: list[dict[str, str]] = []
    for assertion in event.assertions:
        if assertion.field == date_field:
            dates.add(assertion.value)
        else:
            attributes.append(
                {"type": assertion.field, "value": assertion.value}
            )
    if len(dates) > 1:
        raise ScormavePlanError(
            f"the event {event.object_id!r} carries conflicting dates; the "
            "route does not choose one reading"
        )
    if dates:
        record["date"] = dates.pop()
    if attributes:
        record["attributes"] = attributes
    record["citationHandles"] = _citation_links(
        event.object_id, event.citation_fact_ids, citation_keys
    )
    return record


def _person_record(
    person: PersonObject,
    names: Mapping[str, str],
    genders: Mapping[str, str | None],
    person_keys: Mapping[str, str],
    event_keys: Mapping[str, str],
    citation_keys: Mapping[str, str],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "key": person_keys[person.person_id],
        "primaryName": names[person.person_id],
    }
    gender = genders.get(person.person_id)
    if gender is not None:
        record["gender"] = gender
    event_refs = [
        f"{_PLACEHOLDER}{_event_key(event_keys, event_id)}"
        for event_id in person.event_ids
    ]
    if event_refs:
        record["eventRefs"] = event_refs
    record["citationHandles"] = _citation_links(
        person.object_id, person.citation_fact_ids, citation_keys
    )
    attributes = [
        {"type": assertion.field, "value": assertion.value}
        for assertion in person.assertions
        if not (assertion.field == "sex" and gender is not None)
    ]
    if attributes:
        record["attributes"] = attributes
    return record


def _family_record(
    family: FamilyObject,
    plan: GrampsPlan,
    genders: Mapping[str, str | None],
    family_keys: Mapping[str, str],
    person_keys: Mapping[str, str],
    event_keys: Mapping[str, str],
    citation_keys: Mapping[str, str],
) -> dict[str, Any]:
    record: dict[str, Any] = {"key": family_keys[family.object_id]}
    if any(
        event.family_id == family.object_id and event.event_type == "marriage"
        for event in plan.events
    ):
        record["relationshipType"] = "Married"
    for partner_id in family.partner_person_ids:
        person_key = person_keys.get(partner_id)
        if person_key is None:
            raise ScormavePlanError(
                f"the family {family.object_id!r} names a partner with no "
                "mapped person; refusing to create an unresolvable link"
            )
        role = _PARENT_ROLES.get(genders.get(partner_id) or "")
        if role is not None:
            record[role] = f"{_PLACEHOLDER}{person_key}"
    event_refs = [
        f"{_PLACEHOLDER}{_event_key(event_keys, event_id)}"
        for event_id in family.event_ids
    ]
    if event_refs:
        record["eventRefs"] = event_refs
    record["citationHandles"] = _citation_links(
        family.object_id, family.citation_fact_ids, citation_keys
    )
    attributes = [
        {"type": "spouse", "value": name} for name in family.partner_names
    ]
    attributes.extend(
        {"type": "child", "value": name} for name in family.child_names
    )
    if attributes:
        record["attributes"] = attributes
    return record


def _gender(person: PersonObject) -> str | None:
    """Map the plan's ``sex`` assertion onto Gramps' gender vocabulary."""
    for assertion in person.assertions:
        if assertion.field == "sex":
            return _GENDER_VALUES.get(assertion.value.strip().lower())
    return None


def _citation_links(
    object_id: str,
    fact_ids: Iterable[str],
    citation_keys: Mapping[str, str],
) -> list[str]:
    """The ``#citation`` links for one object, refusing a citation-less object."""
    links: list[str] = []
    for fact_id in fact_ids:
        key = citation_keys.get(fact_id)
        if key is None:
            raise ScormavePlanError(
                f"the object {object_id!r} is asserted by fact {fact_id!r} "
                "without a mapped citation; refusing to assert it silently"
            )
        links.append(f"{_PLACEHOLDER}{key}")
    if not links:
        raise ScormavePlanError(
            f"the object {object_id!r} has no citation; refusing to assert it "
            "silently"
        )
    return links


def _event_key(event_keys: Mapping[str, str], event_id: str) -> str:
    key = event_keys.get(event_id)
    if key is None:
        raise ScormavePlanError(
            f"the event {event_id!r} is referenced but not in the plan"
        )
    return key


def _require_names(plan: GrampsPlan, names: Mapping[str, str]) -> None:
    missing = [
        person.person_id
        for person in plan.people
        if not str(names.get(person.person_id, "")).strip()
    ]
    if missing:
        raise ScormavePlanError(
            "the Scormave server creates a person only with a primary name, "
            "and the fact set carries no name field; supply a name for: "
            + ", ".join(sorted(missing))
        )


def _resolved_record(
    record: dict[str, Any], phase: str, handles: Mapping[str, str]
) -> dict[str, Any]:
    """Return one record with its link fields resolved to created handles.

    Only the server's link arguments are rewritten; a fact's quotation, name,
    or attribute value may itself begin with ``#`` and is never mistaken for a
    record reference.
    """
    resolved = dict(record)
    for field in _LINK_FIELDS.get(phase, ()):
        if field in resolved:
            resolved[field] = _resolve_links(resolved[field], handles)
    return resolved


def _resolve_links(
    value: Any, handles: Mapping[str, str]
) -> Any:
    """Replace every ``#key`` placeholder with the handle it was given."""
    if isinstance(value, str):
        if not value.startswith(_PLACEHOLDER):
            return value
        key = value[len(_PLACEHOLDER) :]
        handle = handles.get(key)
        if handle is None:
            raise ScormavePlanError(
                f"the record link {key!r} has no created handle"
            )
        return handle
    if isinstance(value, list):
        return [_resolve_links(item, handles) for item in value]
    if isinstance(value, dict):
        return {
            name: _resolve_links(item, handles)
            for name, item in value.items()
        }
    return value


def _chunks(
    records: Iterable[dict[str, Any]], size: int
) -> Iterator[list[dict[str, Any]]]:
    chunk: list[dict[str, Any]] = []
    for record in records:
        chunk.append(record)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
