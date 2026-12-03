"""SC2 extract-surface proof at the re-pinned children-fix commit.

The gap T011 closes on the consumer side: the wrapper must ship the engine
commit that carries the children-discovery fix (the member feature-branch head
whose merge-base with v0.3.0 is exactly ``3b6093f``), and the public
``extract_start``/``extract_result`` surface must reach surname-less
family-sheet child rows as individuals through the fix's terminal direct-search
subjects -- no pre-seeded subjects and no prior run state.

Two proofs live here:

* the offline replay drives the real stdio server over a synthetic cache,
  seeded only with committed synthetic fixture bytes, so every request the
  crawl makes is served by the cache and the transport sentinel proves the
  suite stayed offline. It searches cold by a child's own name and also pins
  the fix's beyond-hop terminal child search;
* the live signoff is env-gated and loads the operator's ``case-001`` from the
  gitignored ``verification-fixtures.json`` by repo-root path and case id only.
  It records the C8 acceptance route: a cold parent-route crawl at the landed
  pin reaches both case-001 child rows as individuals. Each row is bound to a
  *distinct* result individual by runtime identity -- the individual's recorded
  name, birth year, and lineage to a parent whose own birth facts match the
  fixture's recorded father, corroborated by a stated place or death year --
  never by birth-year grouping, so an unrelated same-year person cannot stand
  in for a child. The evidence line is name-free -- no name, year, place, or
  URL is ever copied into this file, any tracked artifact, or the captured line
  (C2/C3, N3). The cold child-own-name live route is not satisfiable at this
  pin and re-slices to the follow-up roadmap entry (C8), so it is not asserted
  here.

The re-pin target is additionally pinned structurally: the engine's
``CrawlConfig.search_family_sheet_children`` defaults on, which only the fix
commit has.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from odessa_tool.cache_store import cache_key, write_entry
from odessa_tool.config import ODESSA_CATEGORIES, ODESSA_SEARCH_PAGE
from odessa_tool.normalization import canonical_place
from odessa_tool.site import parse_search_form

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_live_e2e import LAUNCHER_SOURCE as LIVE_LAUNCHER_SOURCE  # noqa: E402
from test_replay_acceptance import (  # noqa: E402
    SEARCH_FORM_HTML,
    _cache_entry,
    _call,
    _no_network_attempts,
    _poll,
    _results_page,
    _server_params,
    _written_launcher,
)

from odessa_mcp.crawl import (  # noqa: E402
    NEVER_TRUNCATE_MAX_REQUESTS,
    MIN_REQUEST_DELAY_SECONDS,
    build_crawl_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"
SYNTHETIC_FORM = "Family group sheet extract, Wittenberg (R. Beispiel)"

# ===========================================================================
# Synthetic corpus (INV-05): one family whose child rows are written
# name-only, the shape the real family sheets use. All names, places, dates,
# and URLs are synthetic; every URL is example.invalid.
# ===========================================================================

COLD_CHILD = ("Otto", "Beispiel")
SIBLING = ("Anna", "Beispiel")
FATHER = ("Jakob", "Beispiel")
MOTHER = ("Maria", "Dornbrunn")
SPOUSE = ("Karl", "Keller")
FAR_CHILD = ("Hedwig", "Keller")

PARENT_SHEET_URL = "https://example.invalid/fixtures/beispiel-family-sheet.txt"
ANNA_SHEET_URL = "https://example.invalid/fixtures/beispiel-marriage-sheet.txt"
KARL_SHEET_URL = "https://example.invalid/fixtures/keller-family-sheet.txt"
HEDWIG_SHEET_URL = "https://example.invalid/fixtures/keller-hedwig-sheet.txt"

PARENT_SHEET = (
    f"{SYNTHETIC_FORM}\n"
    "\n"
    "husband:   Beispiel       Jakob        1 Jan 1840 Wittenberg   d. 11 Nov 1910 in Wittenberg\n"
    "wife:      Dornbrunn      Maria        3 Mar 1845 Wittenberg\n"
    "children:                  Anna         5 Apr 1872 Wittenberg\n"
    "                           Otto         12 Jul 1875 Wittenberg\n"
)
ANNA_SHEET = (
    f"{SYNTHETIC_FORM}\n"
    "\n"
    "husband:   Keller         Karl         2 Feb 1868 Wittenberg\n"
    "wife:      Beispiel       Anna         5 Apr 1872 Wittenberg   "
    "m. 27 Jan 1895 in Wittenberg, d. 13 Jun 1943 in Wittenberg\n"
)
# A collateral's sheet. Its name-only child row is the entry the children fix
# exists for: the child is a descendant of the second wife, not of the cold
# subject's ancestor line, so the ancestor-anchored downward sweep never
# reaches her and the ordinary hop gate refuses depth + 1. The second wife
# herself is never searched, so she stays a recorded relative only.
KARL_SHEET = (
    f"{SYNTHETIC_FORM}\n"
    "\n"
    "husband:   Keller         Karl         2 Feb 1868 Wittenberg\n"
    "wife:      Vogt           Berta        1 Jan 1870 Wittenberg\n"
    "children:                  Hedwig       1 Jan 1900 Wittenberg\n"
)
# Only this document states the far child's death, so finding it proves her
# own search ran rather than that a parent's sheet supplied the row.
HEDWIG_SHEET = (
    f"{SYNTHETIC_FORM}\n"
    "\n"
    "wife:      Keller         Hedwig       1 Jan 1900 Wittenberg   "
    "d. 2 Feb 1918 in Wittenberg\n"
)

DOCUMENTS = {
    PARENT_SHEET_URL: PARENT_SHEET,
    ANNA_SHEET_URL: ANNA_SHEET,
    KARL_SHEET_URL: KARL_SHEET,
    HEDWIG_SHEET_URL: HEDWIG_SHEET,
}

# The document each by-name search returns, in the one served collection.
# Every other collection answers with a successful synthetic empty page.
SERVED_COLLECTION = "Bessarabian Collection"
HITS = {
    COLD_CHILD: (PARENT_SHEET_URL,),
    SIBLING: (ANNA_SHEET_URL,),
    FATHER: (PARENT_SHEET_URL,),
    MOTHER: (PARENT_SHEET_URL,),
    SPOUSE: (KARL_SHEET_URL,),
    FAR_CHILD: (HEDWIG_SHEET_URL,),
}

# HITS is keyed by (given, surname); the cache needs the both-order queries.
SEARCHED_NAMES = tuple(HITS)


def _seed_cache(cache_dir: Path) -> None:
    """Write the synthetic replay cache from the engine's own key formula."""
    form = parse_search_form(SEARCH_FORM_HTML)
    write_entry(
        cache_dir,
        cache_key("GET", ODESSA_SEARCH_PAGE, None, None),
        _cache_entry(ODESSA_SEARCH_PAGE, SEARCH_FORM_HTML),
    )

    for given, surname in SEARCHED_NAMES:
        for query in (f"{given} {surname}", f"{surname} {given}"):
            for display, value in form["category_map"].items():
                data = {
                    form["query_field_name"]: query,
                    form["category_field_name"]: value,
                }
                hits = HITS[(given, surname)] if display == SERVED_COLLECTION else ()
                write_entry(
                    cache_dir,
                    cache_key("POST", form["action_url"], None, data),
                    _cache_entry(form["action_url"], _results_page(hits)),
                )

    for url, text in DOCUMENTS.items():
        write_entry(
            cache_dir,
            cache_key("GET", url, None, None),
            _cache_entry(url, text, content_type="text/plain"),
        )


_YEAR_RE = re.compile(r"\b(\d{4})\b")


def _year(text: str) -> str | None:
    found = _YEAR_RE.search(text or "")
    return found.group(1) if found else None


def _facts_in_year(
    facts: list[dict[str, str]], field: str, year: str
) -> list[dict[str, str]]:
    return [
        fact
        for fact in facts
        if fact["field"] == field and _year(fact["value"]) == year
    ]


def test_extract_config_keeps_the_polite_posture_and_carries_the_children_fix() -> None:
    """The re-pinned engine ships the fix; the wrapper's budget is unchanged."""
    config = build_crawl_config("Synthetic", "Fixture", contact=SYNTHETIC_CONTACT)

    # Only the children-fix commit has this default; the v0.3.0 tag does not.
    assert config.search_family_sheet_children is True
    # N4: the polite-use posture the wrapper has always built is untouched.
    assert config.request_delay_seconds == MIN_REQUEST_DELAY_SECONDS
    assert config.max_requests == NEVER_TRUNCATE_MAX_REQUESTS
    assert config.search_subjects == ()
    assert config.categories == []


def test_cold_search_by_a_childs_own_name_returns_the_child_as_an_individual(
    tmp_path: Path,
) -> None:
    """The cold extract surface reaches the family-sheet child as an individual."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    cache_dir = workdir / ".odessa_cache"
    _seed_cache(cache_dir)

    launcher, env_file, network_log, state_dir = _written_launcher(tmp_path)
    params = _server_params(workdir, launcher, env_file, network_log, state_dir)

    given_name, surname = COLD_CHILD
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with (tmp_path / "server-stderr.txt").open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    disclosed, _ = await _call(session, "disclose", {})
                    outcome["started"], _ = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": given_name,
                            "surname": surname,
                            "run_id": disclosed["run_id"],
                            "confirm_token": disclosed["confirm_token"],
                        },
                    )
                    outcome["status"] = await _poll(session, disclosed["run_id"])
                    outcome["result"], _ = await _call(
                        session, "extract_result", {"run_id": disclosed["run_id"]}
                    )

    asyncio.run(drive())
    _no_network_attempts(network_log)

    assert outcome["started"]["status"] == "running"
    assert outcome["started"]["request_count"] == 0
    assert outcome["status"]["status"] == "complete"

    result = outcome["result"]
    facts = result["facts"]
    assert result["match_status"] == "matched"

    # The searched child is an individual with its own sourced birth facts,
    # read from the family sheet's name-only child row.
    cold_birth = _facts_in_year(facts, "birth_year", "1875")
    assert cold_birth, "the cold child search returned no birth fact for the child"
    assert {fact["document_url"] for fact in cold_birth} == {PARENT_SHEET_URL}
    cold_ids = {fact["person_id"] for fact in cold_birth}

    # The sibling row is an individual too, and a distinct person from the
    # searched child -- "individuals", not one merged family node.
    sibling_birth = _facts_in_year(facts, "birth_year", "1872")
    assert sibling_birth, "the sibling child row never became an individual"
    sibling_ids = {fact["person_id"] for fact in sibling_birth}
    assert cold_ids.isdisjoint(sibling_ids)

    # The re-pinned fix is live at this surface: the sheet visited at the hop
    # budget's limit names a child the ordinary hop gate refuses, and only the
    # fix's terminal search fetches her own document (death stated nowhere
    # else).
    far_death = _facts_in_year(facts, "death_year", "1918")
    assert far_death, "the children fix did not search the beyond-budget child"
    assert {fact["document_url"] for fact in far_death} == {HEDWIG_SHEET_URL}
    assert not ({fact["person_id"] for fact in far_death} & (cold_ids | sibling_ids))

    assert isinstance(result["request_count"], int)
    assert result["request_count"] <= NEVER_TRUNCATE_MAX_REQUESTS
    assert {collection["name"] for collection in result["collections"]} >= set(
        ODESSA_CATEGORIES
    )


# ===========================================================================
# Gated live signoff (C8 parent route): the operator's case-001 fixture,
# referenced by repo-root path and case id only (C2/C3). The captured line
# carries no identity.
# ===========================================================================

FIXTURES_PATH = REPO_ROOT / "verification-fixtures.json"
CASE_ID = "case-001"

LIVE_RUN_DEADLINE_SECONDS = 900
LIVE_POLL_SECONDS = 2.0


@dataclass(frozen=True)
class _ChildBinding:
    """One fixture child row bound to the result individual that is that child.

    ``row`` is the fixture's own child-row index (the case id plus row
    structure is the only fixture reference that may be named). ``signals``
    names the runtime identity facts that matched, so evidence can be counted
    without printing any identity.
    """

    row: int
    person_id: str
    signals: tuple[str, ...]


#: Identity facts every binding needs: the individual's recorded name, its
#: birth year, and a lineage parent (person_a of a ``parent-child`` edge) whose
#: own birth year and place match the fixture row's recorded father.
_REQUIRED_IDENTITY_SIGNALS = frozenset(
    {"name", "birth_year", "father_birth_year", "father_birth_place"}
)

#: At least one independent fact must corroborate the binding. A child row can
#: state a birth place or a death date; either one that agrees with the fixture
#: is a fact a same-year namesake would have to share as well.
_CORROBORATING_IDENTITY_SIGNALS = frozenset({"birth_place", "death_year"})

_EDGE_FIELDS = frozenset({"parent-child", "spouse", "sibling"})
_LINEAGE_FIELD = "parent-child"


def _name_key(text: str) -> tuple[str, ...]:
    """A name's comparison key: order-, case-, and diacritic-insensitive."""
    folded = unicodedata.normalize("NFKD", text or "")
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return tuple(
        sorted(token for token in re.split(r"[^\w]+", folded.casefold()) if token)
    )


def _place_key(text: str) -> str:
    """A place's comparison key under odessa_tool's curated canonical naming."""
    return canonical_place(text or "").casefold().strip()


def _bind_case_children(
    facts: list[dict[str, str]], case: dict[str, Any]
) -> list[_ChildBinding]:
    """Bind each fixture child row to the distinct result individual it is.

    The fixture supplies the expected runtime identity facts; this binds them
    against the fact envelope's own vocabulary. For a ``parent-child`` edge the
    serializer records the parent as ``person_id`` and the child as the
    ``person_b`` stable id inside ``fact_id``, so lineage resolves through the
    same stable ids the person facts carry -- no name is used to point at a
    node, and namesakes stay apart.

    A binding needs every required signal (:data:`_REQUIRED_IDENTITY_SIGNALS`)
    plus one corroborating fact, and a stated fact that contradicts the fixture
    row disqualifies the candidate. Birth-year grouping alone can never bind:
    an unrelated person sharing a year fails the lineage and corroboration
    tests. A row that matches more than one individual is an identity ambiguity
    and refuses rather than guessing.
    """
    people: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    stable_to_person: dict[str, str] = {}
    for fact in facts:
        people[fact["person_id"]][fact["field"]].add(fact["value"])
        if fact["field"] in _EDGE_FIELDS:
            continue
        stable_id = fact["fact_id"].rpartition("/")[0]
        if stable_id:
            stable_to_person[stable_id] = fact["person_id"]

    parents_of: dict[str, set[str]] = defaultdict(set)
    child_names: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for fact in facts:
        if fact["field"] != _LINEAGE_FIELD:
            continue
        parts = fact["fact_id"].split("/")
        if len(parts) < 4 or parts[0] != "rel" or parts[1] != _LINEAGE_FIELD:
            continue
        child = stable_to_person.get(parts[3])
        if child is None:
            continue
        parents_of[child].add(fact["person_id"])
        child_names[child].add(_name_key(fact["value"]))

    def years(person_id: str, field: str) -> set[str]:
        return {
            year
            for value in people.get(person_id, {}).get(field, ())
            if (year := _year(value)) is not None
        }

    def places(person_id: str, field: str) -> set[str]:
        return {
            _place_key(value)
            for value in people.get(person_id, {}).get(field, ())
        }

    bindings: list[_ChildBinding] = []
    for row, individual in enumerate(case.get("individuals", [])):
        want_name = _name_key(str(individual.get("name", "")))
        want_year = _year(str(individual.get("birth_date", "")))
        want_place = _place_key(str(individual.get("birth_place", "")))
        want_death = _year(str(individual.get("death_date", "")))
        father = individual.get("father") or {}
        father_year = _year(str(father.get("birth_date", "")))
        father_place = _place_key(str(father.get("birth_place", "")))
        if not (want_name and want_year and father_year and father_place):
            raise AssertionError(
                f"{CASE_ID} row {row} does not record the identity facts the "
                "binding needs (name, birth year, father birth year and place)"
            )

        candidates: list[_ChildBinding] = []
        for person_id in people:
            if want_name not in child_names.get(person_id, set()):
                continue
            if want_year not in years(person_id, "birth_year"):
                continue
            stated_places = places(person_id, "birth_place")
            if stated_places and want_place not in stated_places:
                continue
            stated_deaths = years(person_id, "death_year")
            if want_death and stated_deaths and want_death not in stated_deaths:
                continue
            lineage = [
                parent
                for parent in parents_of.get(person_id, set())
                if father_year in years(parent, "birth_year")
                and father_place in places(parent, "birth_place")
            ]
            if not lineage:
                continue
            signals = {
                "name",
                "birth_year",
                "father_birth_year",
                "father_birth_place",
            }
            if want_place and want_place in stated_places:
                signals.add("birth_place")
            if want_death and want_death in stated_deaths:
                signals.add("death_year")
            if not signals & _CORROBORATING_IDENTITY_SIGNALS:
                continue
            candidates.append(
                _ChildBinding(
                    row=row, person_id=person_id, signals=tuple(sorted(signals))
                )
            )

        if len(candidates) > 1:
            raise AssertionError(
                f"{CASE_ID} row {row} matches {len(candidates)} result "
                "individuals by identity; refusing an ambiguous binding"
            )
        bindings.extend(candidates)
    return bindings


# The synthetic counterpart of case-001: the committed fixture family, so the
# binding rule is exercised offline against real envelope shapes. Every name,
# place, and URL is synthetic (INV-05).
SYNTHETIC_BINDING_CASE: dict[str, Any] = {
    "case_id": CASE_ID,
    "individuals": [
        {
            "name": f"{SIBLING[0]} {SIBLING[1]}",
            "birth_date": "5 Apr 1872",
            "birth_place": "Wittenberg",
            "father": {
                "given": FATHER[0],
                "surname": FATHER[1],
                "birth_date": "1 Jan 1840",
                "birth_place": "Wittenberg",
            },
        },
        {
            "name": f"{COLD_CHILD[0]} {COLD_CHILD[1]}",
            "birth_date": "12 Jul 1875",
            "birth_place": "Wittenberg",
            "death_date": "2 Feb 1918",
            "father": {
                "given": FATHER[0],
                "surname": FATHER[1],
                "birth_date": "1 Jan 1840",
                "birth_place": "Wittenberg",
            },
        },
    ],
}


def _synthetic_identity_facts() -> list[dict[str, str]]:
    """Serializer-shaped facts for the synthetic family, plus same-year decoys."""
    facts: list[dict[str, str]] = []

    def person(stable_id: str, person_id: str, field: str, value: str) -> None:
        facts.append(
            {
                "fact_id": f"{stable_id}/{field}",
                "person_id": person_id,
                "field": field,
                "value": value,
                "document_url": PARENT_SHEET_URL,
                "quotation": "synthetic row",
                "note": "",
            }
        )

    def lineage(
        parent_stable: str, parent_id: str, child_stable: str, child_name: str
    ) -> None:
        facts.append(
            {
                "fact_id": f"rel/parent-child/{parent_stable}/{child_stable}/synthetic",
                "person_id": parent_id,
                "field": "parent-child",
                "value": child_name,
                "document_url": PARENT_SHEET_URL,
                "quotation": "synthetic row",
                "note": "",
            }
        )

    person("father", "p-father", "birth_year", "1840")
    person("father", "p-father", "birth_place", "Wittenberg")
    person("anna", "p-anna", "birth_year", "1872")
    person("anna", "p-anna", "birth_place", "Wittenberg")
    person("otto", "p-otto", "birth_year", "1875")
    person("otto", "p-otto", "death_year", "1918")
    lineage("father", "p-father", "anna", f"{SIBLING[0]} {SIBLING[1]}")
    lineage("father", "p-father", "otto", f"{COLD_CHILD[0]} {COLD_CHILD[1]}")

    # People the birth years alone would admit: a namesake with no lineage and
    # a same-named child of a father born in a different generation.
    person("namesake", "p-namesake", "birth_year", "1872")
    person("other-father", "p-other-father", "birth_year", "1900")
    person("other-father", "p-other-father", "birth_place", "Wittenberg")
    person("stranger", "p-stranger", "birth_year", "1875")
    lineage(
        "other-father", "p-other-father", "stranger", f"{COLD_CHILD[0]} {COLD_CHILD[1]}"
    )
    return facts


def test_identity_binding_binds_each_row_to_a_distinct_individual() -> None:
    """Each case row binds by name, birth year, father lineage and corroboration."""
    bindings = _bind_case_children(_synthetic_identity_facts(), SYNTHETIC_BINDING_CASE)

    assert [(binding.row, binding.person_id) for binding in bindings] == [
        (0, "p-anna"),
        (1, "p-otto"),
    ]
    assert len({binding.person_id for binding in bindings}) == len(bindings)
    for binding in bindings:
        assert _REQUIRED_IDENTITY_SIGNALS <= set(binding.signals)
        assert _CORROBORATING_IDENTITY_SIGNALS & set(binding.signals)


def test_identity_binding_refuses_a_birth_year_coincidence() -> None:
    """Name, year, and place under an unrelated father never bind a child."""
    facts = [
        dict(
            fact,
            person_id="p-other-father",
            fact_id=fact["fact_id"].replace("/father/", "/other-father/"),
        )
        if fact["field"] == _LINEAGE_FIELD and "/father/" in fact["fact_id"]
        else fact
        for fact in _synthetic_identity_facts()
    ]

    assert _bind_case_children(facts, SYNTHETIC_BINDING_CASE) == []


def _load_case() -> dict[str, Any]:
    try:
        document = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pytest.skip(
            f"{FIXTURES_PATH.name} is the operator's gitignored verification "
            "fixture; it is not present in this checkout"
        )
    for case in document.get("cases", []):
        if case.get("case_id") == CASE_ID:
            return case
    raise AssertionError(f"{FIXTURES_PATH.name} carries no {CASE_ID} case")


def test_live_case_001_parent_route_reaches_both_children(tmp_path: Path) -> None:
    """Operator signoff (gated): case-001's children, by a cold parent route."""
    if not os.environ.get("ODESSA_LIVE_TESTS"):
        pytest.skip("Live network test against odessa3.org; set ODESSA_LIVE_TESTS=1.")
    contact = os.environ.get("ODESSA_LIVE_TEST_CONTACT")
    if not contact:
        pytest.skip("Set ODESSA_LIVE_TEST_CONTACT to a real contact string to run this.")

    case = _load_case()
    expectation = case["expect"]

    # C8 acceptance route: the run is a cold crawl rooted at a recorded parent,
    # not at a child's own name. The fixture stores each child's father; the
    # route uses the first recorded one, read here at runtime only.
    parent = case["individuals"][0]["father"]
    given_name, surname = parent["given"], parent["surname"]

    workdir = tmp_path / "run"
    workdir.mkdir()
    scripts = tmp_path / "launcher"
    scripts.mkdir()
    launcher = scripts / "surface_live_server.py"
    launcher.write_text(LIVE_LAUNCHER_SOURCE, encoding="utf-8")
    env_file = tmp_path / "live.env"
    env_file.write_text(f"ODESSA_CONTACT={contact}\n", encoding="utf-8")
    state_dir = tmp_path / "state"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(launcher)],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "ODESSA_MCP_TEST_STATE": str(state_dir),
            "ODESSA_MCP_TEST_ENV": str(env_file),
        },
        cwd=str(workdir),
    )

    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with (tmp_path / "server-stderr.txt").open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    disclosed, _ = await _call(session, "disclose", {})
                    outcome["started"], _ = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": given_name,
                            "surname": surname,
                            "run_id": disclosed["run_id"],
                            "confirm_token": disclosed["confirm_token"],
                        },
                    )
                    loops = int(LIVE_RUN_DEADLINE_SECONDS / LIVE_POLL_SECONDS)
                    status = {"status": "still_running"}
                    for _ in range(loops):
                        status, _ = await _call(
                            session, "extract_status", {"run_id": disclosed["run_id"]}
                        )
                        if status["status"] in {
                            "complete",
                            "failed",
                            "interrupted",
                            "unknown",
                        }:
                            break
                        await asyncio.sleep(LIVE_POLL_SECONDS)
                    outcome["status"] = status
                    outcome["result"], _ = await _call(
                        session, "extract_result", {"run_id": disclosed["run_id"]}
                    )

    asyncio.run(drive())

    assert outcome["started"]["status"] == "running"
    assert outcome["started"]["request_count"] == 0
    assert outcome["status"]["status"] == "complete", (
        "live case-001 run did not complete: "
        f"{outcome['status']['status']} after {outcome['status']['request_count']} requests"
    )

    result = outcome["result"]
    facts = result["facts"]
    assert result["match_status"] == expectation["match_status"]

    # Identity binding, name-free: each fixture child row must be a distinct
    # result individual -- matched by its recorded name, birth year, and
    # lineage to a parent whose own birth facts match the fixture's father,
    # corroborated by a stated place or death year. Birth-year grouping alone
    # can be satisfied by unrelated people, so it never counts as reachability.
    bindings = _bind_case_children(facts, case)
    bound_ids = {binding.person_id for binding in bindings}
    assert {binding.row for binding in bindings} == set(
        range(len(case["individuals"]))
    ), "a recorded case-001 child row never bound to a result individual"
    assert len(bindings) == expectation["individuals"], (
        f"the cold case-001 parent route bound {len(bindings)} child row(s), "
        f"expected {expectation['individuals']}"
    )
    assert len(bound_ids) == len(bindings), (
        "one result individual cannot stand for two case-001 child rows"
    )
    for binding in bindings:
        assert _REQUIRED_IDENTITY_SIGNALS <= set(binding.signals)
        assert _CORROBORATING_IDENTITY_SIGNALS & set(binding.signals)

    # The signoff line is the recorded evidence artifact: case id and counts
    # only, never a name, a year, a place, or a document URL (C2/C3, N3).
    print(
        "SC2 case-001 parent-route signoff: "
        f"match_status={result['match_status']} "
        f"children_bound={len(bindings)}/{len(case['individuals'])} "
        f"identity_signals={sum(len(binding.signals) for binding in bindings)} "
        f"distinct_person_ids={len(bound_ids)}/{len(bindings)} "
        f"facts={len(facts)} "
        f"requests={result['request_count']} "
        f"collections={len(result['collections'])}"
    )

    assert result["request_count"] > 0, "a live run must report its request count"
