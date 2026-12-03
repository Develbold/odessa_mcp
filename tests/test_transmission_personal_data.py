"""SC9 proof: the transmission surface names only sanctioned long-dead figures.

Two halves, in the order a leak would meet them. First, the transmission suite's
subjects are the documented long-dead public figures of the sanctioned pool
(``docs/test_subjects.md`` in the member checkout) -- Stumpp and Fieß -- never a
living research subject (N10). Second, the INV-05 scan over every tracked file
of this repository, read from the index with the operator watchlist, reports
zero hits; the same gate refuses a watchlisted row in a controlled temp repo
while the sanctioned subjects pass (E8). That full-tree proof is watchlist-gated:
it runs wherever operator state exists and otherwise records a loud, named skip,
so the strict proof is operator-run evidence at ship and never a vacuous pass.

The operator watchlist is uncommitted state that this file never prints, copies,
or commits. Failure diagnostics therefore name only file:line and token class --
never the watchlist entry that matched -- and the seeded rows in the temp repo
use the scanner's own synthetic canary, so no real identifier enters this test.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNER_PATH = REPO_ROOT / "scripts" / "scan_personal_data.py"
HOOK_PATH = REPO_ROOT / ".githooks" / "pre-commit"

#: The transmission suite the milestone landed (T007-T009).
TRANSMISSION_TESTS = (
    REPO_ROOT / "tests" / "test_mapping.py",
    REPO_ROOT / "tests" / "test_transmit_direct.py",
    REPO_ROOT / "tests" / "test_transmit_scormave.py",
)

#: Product modules the full-tree scan must cover beyond the tests.
TRANSMISSION_MODULES = (
    "odessa_mcp/mapping.py",
    "odessa_mcp/confirm.py",
    "odessa_mcp/transmit.py",
    "odessa_mcp/transmit_scormave.py",
    "odessa_mcp/gramps_conn.py",
    "odessa_mcp/transmit_lock.py",
    "tests/test_extract_surface.py",
)

#: Capitalized two-word phrases in the transmission tests that are not person
#: names: the Gramps product, its Name type, and a synthetic quotation line.
NON_NAME_PHRASES = frozenset({"gramps web", "birth name", "zweite zeile"})

_PERSON_PAIR = re.compile(r"\b([A-ZÄÖÜ][a-zäöüß]+)\s+([A-ZÄÖÜ][a-zäöüß]+)\b")


def _load_scanner():
    """Load ``scripts/scan_personal_data.py`` by path; it is not a package."""
    assert SCANNER_PATH.is_file(), (
        "the INV-05 scanner must live at scripts/scan_personal_data.py"
    )
    spec = importlib.util.spec_from_file_location("scan_personal_data", SCANNER_PATH)
    assert spec is not None and spec.loader is not None, (
        "scripts/scan_personal_data.py must be importable as a module"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load_scanner()


def _clean_env(ceiling: Path | None = None) -> dict[str, str]:
    """Environment with ambient git and watchlist state cleared for temp repos."""
    env = os.environ.copy()
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    env.pop(scanner.WATCHLIST_ENV, None)
    env.pop("MAKEFLAGS", None)
    env.pop("MFLAGS", None)
    if ceiling is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    return env


def _run(
    argv: list[str], cwd: Path, ceiling: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a command with ambient git and watchlist state cleared."""
    return subprocess.run(
        argv,
        cwd=cwd,
        env=_clean_env(ceiling),
        capture_output=True,
        text=True,
        check=False,
    )


def _person_name_candidates(module: Path) -> set[str]:
    """Every capitalized two-word phrase in one test module's string literals.

    A newly introduced personal name is such a phrase. Checking the surname of
    each candidate against the sanctioned pool means a real living subject
    cannot slip into the transmission suite without failing here, even when it
    never reaches a payload.
    """
    source = module.read_text(encoding="utf-8")
    candidates: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        for match in _PERSON_PAIR.finditer(node.value):
            phrase = match.group(0)
            if phrase.casefold() in NON_NAME_PHRASES:
                continue
            candidates.add(phrase)
    return candidates


def test_transmission_subjects_are_sanctioned_long_dead_public_figures() -> None:
    """N10: the transmission tests name only the documented long-dead pool.

    Stumpp is the established public test subject; Fieß (1910-2001) is the
    other documented pool figure the mapping fixtures name. The given names
    paired with Stumpp are synthetic relatives inside fixtures, so the surname
    rule is the right granularity. Each module's docstring must carry the
    long-dead sanctioned-pool posture, and at least one must cite the member
    checkout's subject documentation.
    """
    sanctioned = {scanner.fold(name) for name in scanner.SANCTIONED_ALLOWLIST}
    assert scanner.fold("Stumpp") in sanctioned, (
        "the canonical long-dead public test subject must be sanctioned"
    )
    assert scanner.fold("Fieß") in sanctioned, (
        "the documented long-dead public figure Christian Fieß (1910-2001) "
        "must be sanctioned, or a watchlist entry for that surname would flag "
        "the transmission fixtures"
    )
    assert scanner.fold("Fiess") == scanner.fold("Fieß"), (
        "the transliterated and diacritic spellings must fold to one token"
    )

    documented = False
    for module in TRANSMISSION_TESTS:
        assert module.is_file(), f"the transmission test module is missing: {module}"
        docstring = ast.get_docstring(ast.parse(module.read_text(encoding="utf-8")))
        assert docstring, f"{module.name} must document its subject posture"
        assert "long-dead" in docstring, (
            f"{module.name} must document that its subjects are long-dead"
        )
        assert "sanctioned" in docstring, (
            f"{module.name} must document the sanctioned subject pool"
        )
        documented = documented or "docs/test_subjects.md" in docstring

        for phrase in sorted(_person_name_candidates(module)):
            surname = phrase.split()[1]
            assert scanner.fold(surname) in sanctioned, (
                f"{module.name} names {phrase!r}, whose surname is outside the "
                "sanctioned long-dead pool: a living research subject cannot be "
                "a transmission fixture (N10)"
            )

    assert documented, (
        "at least one transmission test must cite docs/test_subjects.md, the "
        "documented long-dead subject pool"
    )


def test_tracked_tree_at_head_scans_clean_under_the_operator_watchlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The strict full-tree proof: every indexed file, zero watchlist hits.

    ``scan_tree`` enumerates ``git ls-files`` and reads each file's INDEXED
    content, so this is the tracked tree rather than a possibly-clean working
    copy. The proof is watchlist-gated: it executes whenever the operator
    watchlist is resolvable (``PERSONAL_DATA_WATCHLIST``, else the repository
    root's default path), and where no operator state can exist -- a fresh
    sidecar -- it records a loud, explicitly named skip instead of passing
    vacuously or failing. The strict proof itself is operator-run evidence at
    ship. Diagnostics stay name-free (file:line + token class) so a failure
    never echoes the operator watchlist.
    """
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    try:
        watchlist = scanner.load_watchlist()
    except scanner.WatchlistError as exc:
        pytest.skip(
            "strict full-tree proof requires operator watchlist state; operator "
            "evidence is recorded at ship — no watchlist could be resolved: "
            f"{exc}",
            allow_module_level=False,
        )

    hits = scanner.scan_tree(watchlist)
    summary = ", ".join(
        f"{hit.source}:{hit.line} ({hit.token_class})" for hit in hits
    )
    assert hits == [], (
        "the tracked tree at HEAD carries watched-personal-data hits "
        f"(paths and token classes only): {summary}"
    )

    tracked = scanner.tree_files()
    assert tracked, "the scan enumerated no tracked files"
    assert any(path.startswith("tests/") for path in tracked), (
        "the scanned tree must include the tests, where fixtures live"
    )
    assert any(path.startswith("scripts/") for path in tracked), (
        "the scanned tree must include the scanner's own scripts/"
    )
    for path in TRANSMISSION_MODULES:
        assert path in tracked, (
            f"{path} must be tracked so the full-tree proof covers it"
        )


def test_watchlisted_real_person_rows_are_refused_but_sanctioned_subjects_pass(
    tmp_path: Path,
) -> None:
    """E8 at the scanner API: the watched row is reported; sanctioned rows are not.

    The watchlist deliberately carries both the synthetic pool-external canary
    and the sanctioned surnames, so suppression is proved to be the allowlist
    at work rather than the names being absent from the watchlist.
    """
    canary = scanner.SELF_TEST_CANARY
    watchlist = scanner.parse_watchlist(
        f"uni:{canary}\nuni:stumpp\nuni:fiess\n"
    )

    rows = tmp_path / "rows.txt"
    rows.write_text(
        f"{canary.capitalize()}, Jakob  3 Jan 1901\n"
        "Stumpp, Karl  12 Mai 1896\n"
        "Fiess, Christian  1910\n",
        encoding="utf-8",
    )
    hits = scanner.scan_file(rows, watchlist)
    assert any(
        hit.token_class == "uni" and scanner.fold(hit.display) == scanner.fold(canary)
        for hit in hits
    ), f"a watchlisted pool-external surname must be reported; hits were {hits!r}"
    assert not any(
        scanner.fold(hit.display) in {scanner.fold("Stumpp"), scanner.fold("Fieß")}
        for hit in hits
    ), (
        "sanctioned long-dead public figures must stay permitted even when the "
        f"operator watchlists their surname; hits were {hits!r}"
    )

    # Fail-closed semantics must survive the allowlist extension: no watchlist
    # means no clean result.
    with pytest.raises(scanner.WatchlistError):
        scanner.load_watchlist(tmp_path / "absent_watchlist.txt")


def test_pre_commit_gate_admits_sanctioned_subjects_and_blocks_a_watched_row(
    tmp_path: Path,
) -> None:
    """E8 through the real hook: clean sanctioned rows pass, a watched row fails.

    A controlled temp repo (never the operator checkout) carries the synthetic
    watchlist at the scanner's default path. The tracked file first holds only
    the sanctioned subjects and the gate exits 0; adding the pool-external
    canary makes the same gate refuse and name the hit. This proves the INV-05
    scan runs in the pre-commit path and propagates every non-zero exit.
    """
    assert HOOK_PATH.is_file(), "the tracked pre-commit hook is missing"
    assert HOOK_PATH.parent == REPO_ROOT / ".githooks", (
        "the hook must live in the wired .githooks directory"
    )
    assert HOOK_PATH.stat().st_mode & 0o111, (
        "an unexecutable hook is silently ignored by git"
    )
    hook_text = HOOK_PATH.read_text(encoding="utf-8")
    assert "scan_personal_data.py" in hook_text and "--tree" in hook_text, (
        "the hook must run the INV-05 tree scan"
    )

    canary = scanner.SELF_TEST_CANARY
    repo = tmp_path / "gate_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    watchlist_dir = repo / ".odessa_state"
    watchlist_dir.mkdir()
    (watchlist_dir / "personal_data_watchlist.txt").write_text(
        f"uni:{canary}\nuni:stumpp\nuni:fiess\n", encoding="utf-8"
    )

    rows = repo / "rows.txt"
    rows.write_text(
        "Stumpp, Karl  12 Mai 1896\nFiess, Christian  1910\n", encoding="utf-8"
    )
    added = _run(
        ["git", "-C", str(repo), "add", rows.name], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    admitted = _run([str(HOOK_PATH)], cwd=repo, ceiling=tmp_path)
    assert admitted.returncode == 0, (
        "sanctioned long-dead public figures must pass the pre-commit gate: "
        f"{admitted.stdout}{admitted.stderr}"
    )
    assert "INV-05 personal-data scan clean" in admitted.stderr, admitted.stderr

    rows.write_text(
        "Stumpp, Karl  12 Mai 1896\n"
        f"{canary.capitalize()}, Jakob  3 Jan 1901\n",
        encoding="utf-8",
    )
    added = _run(
        ["git", "-C", str(repo), "add", rows.name], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    blocked = _run([str(HOOK_PATH)], cwd=repo, ceiling=tmp_path)
    assert blocked.returncode != 0, (
        "a watchlisted row in the tracked tree must be refused by the hook"
    )
    assert "BLOCKED by INV-05" in blocked.stderr, blocked.stderr
    assert canary in blocked.stdout + blocked.stderr, (
        "the refusal must name the watched hit, not fail for another reason"
    )
