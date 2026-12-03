"""SC6 gate proof: the INV-05 scan bites, fails closed, and blocks commits.

The scanner (``scripts/scan_personal_data.py``, landed with the scaffold) is
watchlist driven, and that watchlist is deliberately uncommitted operator state:
it carries the real identifiers this gate exists to keep out of the tracked
tree, so committing it would defeat itself. Every watchlist this file builds is
therefore synthetic -- the scanner's own committed canary constants plus the
sanctioned names (the documented long-dead public test subject and obviously
synthetic fixtures) -- so proving the mechanism never needs operator state and
never commits a real identifier.

Three properties, in the order a leak would meet them: the detector fires on a
seeded pool-external row; the whole tracked tree scans clean under the
sanctioned names; and a commit is never allowed to skip the check, whether the
watchlist is absent (fail closed) or a seeded row is present (blocked).
Quotation artifacts are the other half of SC6: the persisted-copy shapes stay
inside the gitignored paths of ``.gitignore`` (N3/E12).

Hard enforcement (C5) is proved on top: ``make verify-inv05`` exits NONZERO --
never skips -- when the pre-commit hook is unwired or the operator watchlist is
absent, and the ``verify``/``ship`` targets run it unconditionally. The
operator-checkout proof runs fully wherever the operator watchlist resolves and
otherwise records a loud, named skip: the mechanism itself is proved in
controlled temp repos with synthetic state, so a fresh sidecar never needs the
operator watchlist.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import odessa_tool.config
import pytest

from odessa_mcp import crawl as crawl_engine
from odessa_mcp import tools as tools_module

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNER_PATH = REPO_ROOT / "scripts" / "scan_personal_data.py"
HOOK_PATH = REPO_ROOT / ".githooks" / "pre-commit"
MAKEFILE_PATH = REPO_ROOT / "Makefile"


def _load_scanner():
    """Load ``scripts/scan_personal_data.py`` by path; it is not a package."""
    assert SCANNER_PATH.is_file(), (
        "the INV-05 scanner must live at scripts/scan_personal_data.py -- a "
        "moved or renamed script leaves the pre-commit gate toothless"
    )
    spec = importlib.util.spec_from_file_location("scan_personal_data", SCANNER_PATH)
    assert spec is not None and spec.loader is not None, (
        "scripts/scan_personal_data.py must be importable as a module"
    )
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: Python 3.12's dataclass machinery resolves
    # cls.__module__ through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load_scanner()


def _clean_env(ceiling: Path | None = None) -> dict[str, str]:
    """A copy of the environment with ambient git and watchlist state cleared.

    ``GIT_DIR``/``GIT_WORK_TREE`` would redirect the scan away from ``cwd``,
    and an inherited ``PERSONAL_DATA_WATCHLIST`` would shadow the default
    operator path the fail-closed proof depends on.
    """
    env = os.environ.copy()
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    env.pop(scanner.WATCHLIST_ENV, None)
    # A pytest run reached through `make verify` must not leak the outer make's
    # flags into the sub-make proving a temp repo (the jobserver warning alone
    # would pollute the expected-clean test output).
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


def _verify_inv05(
    repo: Path, *, makefile: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the landed INV-05 enablement check against ``repo``.

    ``-C`` selects the repository under proof; ``-f`` points make at this
    checkout's Makefile so a controlled temp repo exercises the real recipe
    without carrying its own build file. A ``ceiling`` keeps git from escaping
    a temp repo into the surrounding checkout.
    """
    argv = ["make", "-C", str(repo)]
    if makefile is not None:
        argv += ["-f", str(makefile)]
    argv.append("verify-inv05")
    return _run(
        argv,
        cwd=repo,
        ceiling=repo.parent if makefile is not None else None,
    )


def _prerequisites(makefile_text: str, target: str) -> list[str]:
    """The prerequisite list of one Makefile rule (recipe text excluded)."""
    for line in makefile_text.splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        name, _, rest = line.partition(":")
        if name.strip() == target:
            return rest.split(";", 1)[0].split()
    raise AssertionError(f"the Makefile has no {target!r} rule")


def _tracked_files() -> list[str]:
    """Every tracked file, read straight from git (the scan's own surface)."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, f"git ls-files failed: {result.stderr!r}"
    return sorted(
        raw.decode("utf-8", "surrogateescape")
        for raw in result.stdout.split(b"\0")
        if raw
    )


def _tracked_text(path: str) -> str:
    """Folded text of one tracked file's INDEXED content.

    Mirrors the scan: an undecodable blob raises instead of contributing an
    empty string, so a non-vacuity assertion can never be satisfied by a file
    the scan itself could not read.
    """
    result = subprocess.run(
        ["git", "cat-file", "blob", f":{path}"],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"git cat-file failed for {path}: {result.stderr!r}"
    )
    return scanner.fold(result.stdout.decode("utf-8"))


def _words(folded_text: str) -> list[str]:
    """Word tokens exactly as the scanner's matcher splits folded lines."""
    return re.findall(r"[a-z0-9_]+", folded_text)


def _tracked_files_containing(token: str) -> list[str]:
    """Tracked files whose folded text carries ``token`` as a whole word."""
    folded = scanner.fold(token)
    offenders: list[str] = []
    for path in _tracked_files():
        if any(word == folded for word in _words(_tracked_text(path))):
            offenders.append(path)
    return offenders


def test_self_test_detects_a_pool_external_canary() -> None:
    """The scanner's own canary proof, run through the real CLI.

    The canary is outside both the synthetic pool and the sanctioned
    allowlist by construction, so a green here means detection is live rather
    than the scan passing because every seeded name was exempt.
    """
    canary = scanner.fold(scanner.SELF_TEST_CANARY)
    assert canary not in {scanner.fold(name) for name in scanner.SYNTHETIC_POOL}, (
        "the self-test canary must stay outside SYNTHETIC_POOL, or the "
        "detection proof would seed a name the tree is allowed to carry"
    )
    assert canary not in {
        scanner.fold(name) for name in scanner.SANCTIONED_ALLOWLIST
    }, "the self-test canary must stay outside SANCTIONED_ALLOWLIST"
    assert not (scanner.SYNTHETIC_POOL & scanner.SANCTIONED_ALLOWLIST), (
        "the synthetic pool and the sanctioned allowlist must stay disjoint"
    )

    result = _run([sys.executable, str(SCANNER_PATH), "--self-test"], cwd=REPO_ROOT)
    assert result.returncode == 0, (
        f"scan --self-test failed: {result.stdout}{result.stderr}"
    )
    assert "self-test: FAIL" not in result.stdout, result.stdout
    assert "seeded pool-external surname is detected (uni)" in result.stdout, (
        "the self-test must prove unigram detection, not just exit zero"
    )
    assert "seeded adjacent bigram identifier is detected (bi)" in result.stdout, (
        "the self-test must prove bigram detection too"
    )
    assert "negative rows produce no hits" in result.stdout, (
        "the self-test must prove sanctioned and pool names stay unreported"
    )


def test_seeded_canary_is_flagged_and_sanctioned_names_are_not(tmp_path: Path) -> None:
    """Detection, at the API the scanner exposes, on seeded temp rows.

    This is the same proof as ``--self-test`` but asserted here so the test
    file itself owns the detection claim: a seeded pool-external row is
    reported (unigram and bigram), while the sanctioned public figure,
    synthetic fixtures, and a whole-word lookalike are not.
    """
    canary = scanner.SELF_TEST_CANARY
    partner = scanner.SELF_TEST_CANARY_PARTNER
    watchlist = scanner.parse_watchlist(
        f"uni:{canary}\n"
        f"bi:{partner}|{canary}\n"
        "uni:stumpp\n"
        "uni:mustermann\n"
    )

    seeded = tmp_path / "seeded_rows.txt"
    seeded.write_text(
        f"{canary.capitalize()}, Jakob  3 Jan 1901\n"
        f"{partner.capitalize()} {canary.capitalize()}  12 Mai 1904\n",
        encoding="utf-8",
    )
    hits = scanner.scan_file(seeded, watchlist)
    assert any(
        hit.token_class == "uni" and scanner.fold(hit.display) == scanner.fold(canary)
        for hit in hits
    ), f"a seeded pool-external surname must be flagged; hits were {hits!r}"
    assert any(hit.token_class == "bi" for hit in hits), (
        f"a seeded adjacent bigram identifier must be flagged; hits were {hits!r}"
    )

    clean = tmp_path / "clean_rows.txt"
    clean.write_text(
        # Whole-word matching: the canary as a substring is not the canary.
        f"{canary.capitalize()}heimer  2 Jan 1900\n"
        # The documented long-dead public test subject, watchlisted on
        # purpose: SANCTIONED_ALLOWLIST must keep it permitted (E12).
        "Stumpp, Karl  12 Mai 1896\n"
        # Obviously synthetic fixture names.
        "Mustermann, Karl  4 Jan 1900\n"
        "Rehberg, Kessler  5 Jan 1900\n",
        encoding="utf-8",
    )
    assert scanner.scan_file(clean, watchlist) == [], (
        "sanctioned and synthetic-pool names, and whole-word lookalikes, must "
        "never be reported -- a false positive here would flood every scan"
    )


def test_complete_tracked_tree_scans_clean(tmp_path: Path) -> None:
    """The full tree after every landing carries no watchlist hits.

    The watchlist is the scanner's sanctioned allowlist, so this is the
    non-vacuous proof: those names really are present in tracked files (the
    public test subject is quoted by name in the E2E test and the planning
    docs) and the scan still reports zero, while the coverage assertions pin
    that all ``git ls-files`` paths were scanned, not one corner of the tree.
    """
    watchlist_file = tmp_path / "synthetic_watchlist.txt"
    watchlist_file.write_text(
        "".join(f"uni:{name}\n" for name in sorted(scanner.SANCTIONED_ALLOWLIST)),
        encoding="utf-8",
    )
    result = _run(
        [
            sys.executable,
            str(SCANNER_PATH),
            "--tree",
            "--watchlist",
            str(watchlist_file),
        ],
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, (
        "the tracked tree carries watchlist hits; run "
        "`python scripts/scan_personal_data.py --tree` for the file:line "
        f"inventory (stdout is never committed): {result.stdout}{result.stderr}"
    )
    assert "tree scan: 0 hit(s) -- clean" in result.stdout, result.stdout

    tracked = _tracked_files()
    assert tracked == scanner.tree_files(), (
        "the scan must enumerate exactly the tracked files git reports"
    )
    assert any(path.startswith("tests/") for path in tracked), (
        "the scanned tree must include the tests, where fixtures live"
    )
    assert any(path.startswith("scripts/") for path in tracked), (
        "the scanned tree must include the scanner's own scripts/"
    )

    # Non-vacuity: the sanctioned public figure occurs in tracked text and was
    # suppressed by the allowlist rather than being absent from the tree.
    subject_hits = _tracked_files_containing("stumpp")
    assert subject_hits, (
        "the sanctioned public test subject must occur in tracked text, or "
        "the zero-hit scan proves nothing about allowlist suppression"
    )

    # The one pool-external token committed among product and test paths is the
    # scanner's canary constant itself; no fixture carries it, so a fixture
    # cannot become a detection miss by hiding a pool-external name. Committed
    # .project/ pipeline artifacts may legitimately quote the token -- the
    # zero-hit scan above still covers them.
    canary_hits = _tracked_files_containing(scanner.SELF_TEST_CANARY)
    assert [path for path in canary_hits if not path.startswith(".project/")] == [
        "scripts/scan_personal_data.py"
    ], (
        "a pool-external canary name must live only in the scanner that "
        "defines it among non-.project/ tracked paths"
    )


def test_tree_scan_reads_the_index_not_the_working_tree(tmp_path: Path) -> None:
    """A staged watchlisted row is scanned after a clean working-tree rewrite.

    The file list comes from the Git index, so the content must come from it
    too. A caller can stage a row and immediately replace the working-tree
    file; reading the working tree here would report a false clean (TOCTOU).
    """
    canary = scanner.SELF_TEST_CANARY
    repo = tmp_path / "staged_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    watchlist_dir = repo / ".odessa_state"
    watchlist_dir.mkdir()
    (watchlist_dir / "personal_data_watchlist.txt").write_text(
        f"uni:{canary}\n", encoding="utf-8"
    )
    staged = repo / "staged_rows.txt"
    staged.write_text(f"{canary.capitalize()}, Jakob  3 Jan 1901\n", encoding="utf-8")
    added = _run(
        ["git", "-C", str(repo), "add", staged.name], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    # The working tree is clean now, but the index still carries the row.
    staged.write_text("a clean working-tree rewrite\n", encoding="utf-8")
    indexed = _run(
        ["git", "-C", str(repo), "show", ":staged_rows.txt"],
        cwd=tmp_path,
        ceiling=tmp_path,
    )
    assert indexed.returncode == 0, indexed.stderr
    assert canary.capitalize() in indexed.stdout, "the staged row must stay in the index"

    result = _run(
        [sys.executable, str(SCANNER_PATH), "--tree"], cwd=repo, ceiling=tmp_path
    )
    assert result.returncode == 1, (
        "the scan must read the indexed content, not the clean working tree: "
        f"{result.stdout}{result.stderr}"
    )
    assert canary in result.stdout, result.stdout


def test_tree_scan_fails_closed_on_indexed_non_utf8_content(tmp_path: Path) -> None:
    """An unscannable indexed file is loud, never a silent clean pass.

    A tracked Latin-1 file can carry a watchlisted row that a UTF-8 scan
    cannot read. The scan must refuse (exit 2) and name the path; the
    pre-commit hook propagates the refusal. Only an explicitly allowlisted
    non-text artifact type may skip (asserted separately).
    """
    canary = scanner.SELF_TEST_CANARY
    repo = tmp_path / "latin1_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    watchlist_dir = repo / ".odessa_state"
    watchlist_dir.mkdir()
    (watchlist_dir / "personal_data_watchlist.txt").write_text(
        f"uni:{canary}\n", encoding="utf-8"
    )
    unscannable = repo / "indexed_rows.txt"
    unscannable.write_bytes(
        f"{canary.capitalize()}, Jakob \xff 3 Jan 1901\n".encode("latin-1")
    )
    added = _run(
        ["git", "-C", str(repo), "add", unscannable.name],
        cwd=tmp_path,
        ceiling=tmp_path,
    )
    assert added.returncode == 0, added.stderr

    result = _run(
        [sys.executable, str(SCANNER_PATH), "--tree"], cwd=repo, ceiling=tmp_path
    )
    assert result.returncode == 2, (
        "an indexed file the scan cannot decode must fail CLOSED (exit 2), "
        f"not exit {result.returncode}: {result.stdout}{result.stderr}"
    )
    assert "fail closed" in result.stderr, result.stderr
    assert "indexed_rows.txt" in result.stderr, (
        f"the refusal must name the unscannable path: {result.stderr}"
    )
    assert "not valid UTF-8" in result.stderr, result.stderr

    blocked = _run([str(HOOK_PATH)], cwd=repo, ceiling=tmp_path)
    assert blocked.returncode != 0, (
        "the pre-commit gate must propagate the fail-closed refusal"
    )
    assert "BLOCKED by INV-05" in blocked.stderr, blocked.stderr


def test_an_allowlisted_non_text_artifact_is_the_only_skip_path(
    tmp_path: Path,
) -> None:
    """A declared non-text artifact type skips loudly; nothing else does.

    The unscannable-file refusal has exactly one exception: a suffix the
    scanner explicitly names as a non-text artifact type. The skip is still
    reported, so it can never masquerade as silence.
    """
    assert ".woff2" in scanner.NON_TEXT_ARTIFACT_SUFFIXES, (
        "the allowlist must name the artifact type this test stages"
    )
    repo = tmp_path / "artifact_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    watchlist_dir = repo / ".odessa_state"
    watchlist_dir.mkdir()
    (watchlist_dir / "personal_data_watchlist.txt").write_text(
        f"uni:{scanner.SELF_TEST_CANARY}\n", encoding="utf-8"
    )
    artifact = repo / "font.woff2"
    artifact.write_bytes(b"wOF2\xff\xfe\x00binary")
    added = _run(
        ["git", "-C", str(repo), "add", artifact.name],
        cwd=tmp_path,
        ceiling=tmp_path,
    )
    assert added.returncode == 0, added.stderr

    result = _run(
        [sys.executable, str(SCANNER_PATH), "--tree"], cwd=repo, ceiling=tmp_path
    )
    assert result.returncode == 0, (
        "an allowlisted non-text artifact type is the one skip path: "
        f"{result.stdout}{result.stderr}"
    )
    assert "tree scan: 0 hit(s) -- clean" in result.stdout, result.stdout
    assert "skipping allowlisted non-text artifact" in result.stderr, result.stderr
    assert "font.woff2" in result.stderr, result.stderr


def test_scan_and_hook_fail_closed_without_a_watchlist(tmp_path: Path) -> None:
    """An absent operator watchlist blocks the scan and every commit.

    A fresh clone carries no watchlist, and the gate must not read that as a
    clean tree: the scan exits non-zero, and the pre-commit hook propagates
    the refusal instead of skipping the check.
    """
    isolated = tmp_path / "no_operator_state"
    isolated.mkdir()
    direct = _run(
        [sys.executable, str(SCANNER_PATH), "--tree"], cwd=isolated, ceiling=tmp_path
    )
    assert direct.returncode == 2, (
        "the tree scan must fail CLOSED (exit 2) when the operator watchlist "
        f"is absent, not exit {direct.returncode}"
    )
    assert "fail closed" in direct.stderr, direct.stderr
    assert "operator watchlist not found" in direct.stderr, direct.stderr

    repo = tmp_path / "clean_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr
    (repo / "clean.txt").write_text(
        "a tracked file with no watchlist row\n", encoding="utf-8"
    )
    added = _run(
        ["git", "-C", str(repo), "add", "clean.txt"], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    blocked = _run([str(HOOK_PATH)], cwd=repo, ceiling=tmp_path)
    assert blocked.returncode != 0, (
        "the pre-commit gate must refuse the commit when the watchlist is "
        "absent -- a skip here lets a clone land unscanned data"
    )
    assert "BLOCKED" in blocked.stderr, blocked.stderr
    assert "fail closed" in blocked.stderr, blocked.stderr


def test_pre_commit_gate_blocks_a_seeded_personal_data_file(tmp_path: Path) -> None:
    """The landed hook, in a temp repo, refuses a watchlisted row.

    The synthetic watchlist sits at the scanner's default operator path
    inside the temp repo, so the default-path resolution is exercised too.
    The seeded row is the scanner's canary, never a real identifier.
    """
    assert HOOK_PATH.is_file(), "the tracked pre-commit hook is missing"
    assert HOOK_PATH.stat().st_mode & 0o111, (
        "an unexecutable hook is silently ignored by git"
    )
    assert HOOK_PATH.read_text(encoding="utf-8").startswith("#!/bin/sh"), (
        "git runs the hook directly; it must be a POSIX sh script"
    )

    canary = scanner.SELF_TEST_CANARY
    repo = tmp_path / "seeded_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    watchlist_dir = repo / ".odessa_state"
    watchlist_dir.mkdir()
    (watchlist_dir / "personal_data_watchlist.txt").write_text(
        f"uni:{canary}\n", encoding="utf-8"
    )
    seeded = repo / "seeded_rows.txt"
    seeded.write_text(
        f"{canary.capitalize()}, Jakob  3 Jan 1901\n", encoding="utf-8"
    )
    added = _run(
        ["git", "-C", str(repo), "add", seeded.name], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    direct = _run(
        [sys.executable, str(SCANNER_PATH), "--tree"], cwd=repo, ceiling=tmp_path
    )
    assert direct.returncode == 1, (
        "a watchlisted row in the tracked tree must exit 1: "
        f"{direct.stdout}{direct.stderr}"
    )
    assert canary in direct.stdout, (
        f"the hit must name the watched token it found: {direct.stdout}"
    )

    blocked = _run([str(HOOK_PATH)], cwd=repo, ceiling=tmp_path)
    assert blocked.returncode != 0, (
        "the pre-commit gate must refuse a tree carrying a watchlisted row"
    )
    assert "BLOCKED by INV-05" in blocked.stderr, blocked.stderr
    assert canary in blocked.stdout + blocked.stderr, (
        "the refusal must name the seeded hit; a bare non-zero exit would "
        "mask a different failure"
    )


def test_quotation_artifacts_stay_inside_gitignored_paths() -> None:
    """Persisted quotations and run state can only live in gitignored paths.

    SC6/N3: quotation passages are personal data. The checked paths and file
    shapes are derived from the engine's own persistence constants -- the
    crawl sidecar, the tools run state and lock, odessa_tool's review export,
    and its HTTP cache -- rather than a parallel test list, so a renamed or
    newly added store cannot drift past this check.
    """
    base = "Rehberg_Wilhelm"
    defaults = odessa_tool.config.CrawlConfig(
        given_name="Synthetic", surname="Fixture"
    )
    output_dir = REPO_ROOT / defaults.output_dir
    cache_dir = REPO_ROOT / defaults.cache_dir

    artifacts = [
        crawl_engine.sidecar_path(base),
        crawl_engine.RUN_STATE_ROOT,
        tools_module._state_path(base),
        tools_module.STATE_ROOT,
        tools_module.LOCK_PATH,
        output_dir / f"{base}_review.json",
        output_dir / f"{base}_review_documents" / "document.json",
        cache_dir / "synthetic-cache-entry.json",
    ]
    for artifact in artifacts:
        assert artifact.is_relative_to(REPO_ROOT), (
            f"{artifact} escaped the checkout; quotation text must stay inside "
            "the gitignored tree"
        )
        ignored = _run(["git", "check-ignore", "-q", str(artifact)], cwd=REPO_ROOT)
        assert ignored.returncode == 0, (
            f"{artifact} is not gitignored -- a persisted quotation could land "
            "in a commit"
        )

    # Gitignored file shapes derived from the engine's own names. A tracked
    # file cannot be protected by .gitignore, so none may already exist.
    artifact_globs = tuple(
        f"*{name.removeprefix(base)}"
        for name in (
            f"{base}_review.json",
            f"{base}_review_verdicts.jsonl",
            f"{base}_review_candidates.jsonl",
            crawl_engine.sidecar_path(base).name,
        )
    )
    state_dir = crawl_engine.RUN_STATE_ROOT.parent
    assert tools_module.STATE_ROOT.is_relative_to(state_dir), (
        "the tools run state must stay inside the crawl engine's state tree"
    )
    artifact_prefixes = tuple(
        f"{path.relative_to(REPO_ROOT).as_posix()}/"
        for path in (state_dir, output_dir, cache_dir)
    )
    offenders = [
        path
        for path in _tracked_files()
        if any(fnmatch.fnmatch(path, glob) for glob in artifact_globs)
        or path.startswith(artifact_prefixes)
    ]
    assert not offenders, (
        "tracked files carry personal-data artifact shapes: " + ", ".join(offenders)
    )


def test_verify_inv05_is_wired_into_the_default_verify_and_ship_paths() -> None:
    """The always-on check sits on the default goal and on ship.

    C5 hard enforcement: ``make verify-inv05`` is the enablement proof, so it
    must run by default rather than behind a target an operator has to
    remember. Shipping must reach it, not just the test suite.
    """
    assert MAKEFILE_PATH.is_file(), (
        "the INV-05 enablement check must live at the repo-root Makefile"
    )
    makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")
    assert "verify-inv05" in _prerequisites(makefile_text, "verify"), (
        "`make verify` must run verify-inv05 -- an unwired hook or absent "
        "watchlist has to fail the default path"
    )
    assert "verify" in _prerequisites(makefile_text, "ship"), (
        "`make ship` must run the default verify path, which carries verify-inv05"
    )
    assert ".DEFAULT_GOAL := verify" in makefile_text, (
        "a bare `make` must be the verify path, not an arbitrary first target"
    )

    dry_run = _run(["make", "-C", str(REPO_ROOT), "--dry-run", "ship"], cwd=REPO_ROOT)
    assert dry_run.returncode == 0, (
        f"`make --dry-run ship` failed: {dry_run.stdout}{dry_run.stderr}"
    )
    assert "core.hooksPath" in dry_run.stdout, (
        "the ship path must reach the hook-wiring half of verify-inv05: "
        f"{dry_run.stdout}"
    )
    assert "uv run pytest" in dry_run.stdout, (
        "the verify path must still run the suite alongside the check"
    )


def test_verify_inv05_proves_the_gate_in_a_controlled_temp_repo(
    tmp_path: Path,
) -> None:
    """Only a wired hook plus a present watchlist is green.

    Both halves are proved in a controlled temp repo with synthetic operator
    state (the scanner's canary), so the mechanism needs no operator watchlist
    and never touches a real identifier. Each missing half must exit NONZERO
    -- never skip -- and the check recovers when the state is repaired.
    """
    canary = scanner.SELF_TEST_CANARY
    repo = tmp_path / "gate_repo"
    repo.mkdir()
    init = _run(["git", "init", "-q", str(repo)], cwd=tmp_path, ceiling=tmp_path)
    assert init.returncode == 0, init.stderr

    hooks_dir = repo / ".githooks"
    hooks_dir.mkdir()
    wired_hook = hooks_dir / "pre-commit"
    shutil.copy2(HOOK_PATH, wired_hook)
    wired_hook.chmod(0o755)

    watchlist = repo / ".odessa_state" / "personal_data_watchlist.txt"
    watchlist.parent.mkdir()
    watchlist.write_text(f"uni:{canary}\n", encoding="utf-8")

    (repo / "clean.txt").write_text(
        "a tracked file with no watchlist row\n", encoding="utf-8"
    )
    added = _run(
        ["git", "-C", str(repo), "add", "clean.txt"], cwd=tmp_path, ceiling=tmp_path
    )
    assert added.returncode == 0, added.stderr

    def configure_hook_wiring(value: str | None) -> None:
        if value is None:
            result = _run(
                ["git", "-C", str(repo), "config", "--unset", "core.hooksPath"],
                cwd=tmp_path,
                ceiling=tmp_path,
            )
            # --unset on an absent key is not a test failure.
            assert result.returncode in (0, 5), result.stderr
            return
        result = _run(
            ["git", "-C", str(repo), "config", "core.hooksPath", value],
            cwd=tmp_path,
            ceiling=tmp_path,
        )
        assert result.returncode == 0, result.stderr

    configure_hook_wiring(".githooks")
    green = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert green.returncode == 0, (
        "a repo with the hook wired to .githooks and a synthetic watchlist must "
        f"pass: {green.stdout}{green.stderr}"
    )
    assert "verify-inv05: OK" in green.stdout, green.stdout
    assert "wired to .githooks" in green.stdout, green.stdout
    assert str(watchlist.relative_to(repo)) in green.stdout, (
        f"the check must name the watchlist it proved: {green.stdout}"
    )

    configure_hook_wiring(None)
    unwired = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert unwired.returncode != 0, (
        "an unwired pre-commit hook must fail the check NONZERO, never skip"
    )
    assert "verify-inv05: OK" not in unwired.stdout, unwired.stdout
    assert "not wired" in unwired.stderr, unwired.stderr
    assert "core.hooksPath" in unwired.stderr, unwired.stderr

    configure_hook_wiring(".githooks")
    watchlist.unlink()
    absent = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert absent.returncode != 0, (
        "an absent operator watchlist must fail the check NONZERO, never skip"
    )
    assert "verify-inv05: OK" not in absent.stdout, absent.stdout
    assert "operator watchlist is absent" in absent.stderr, absent.stderr

    watchlist.write_text("# a comment is not operator state\n\n", encoding="utf-8")
    empty = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert empty.returncode != 0, (
        "a directive-free watchlist fails the scan closed, so the check must "
        "fail too rather than call it enablement"
    )
    assert "carries no directives" in empty.stderr, empty.stderr

    watchlist.write_text(f"uni:{canary}\n", encoding="utf-8")
    wired_hook.chmod(0o644)
    unexecutable = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert unexecutable.returncode != 0, (
        "git silently ignores an unexecutable hook, so a wired-but-dead hook "
        "must fail the check"
    )
    assert "missing or not executable" in unexecutable.stderr, unexecutable.stderr

    wired_hook.chmod(0o755)
    recovered = _verify_inv05(repo, makefile=MAKEFILE_PATH)
    assert recovered.returncode == 0, (
        f"repairing the operator state must turn the check green: {recovered.stderr}"
    )
    assert "verify-inv05: OK" in recovered.stdout, recovered.stdout


def test_operator_state_enforcement_on_the_real_checkout() -> None:
    """The real checkout's enablement is proved wherever operator state exists.

    C5 hard enforcement: on the operator checkout the pre-commit hook must be
    wired to ``.githooks`` and the operator watchlist must exist, so
    ``make verify-inv05`` exits zero; the complete tracked tree must then scan
    clean under that watchlist.

    The proof is watchlist-gated, like the transmission suite's full-tree
    proof: it runs fully when ``scanner.load_watchlist()`` resolves operator
    state (``PERSONAL_DATA_WATCHLIST``, else the checkout's default path) and
    otherwise records a loud, explicitly named skip pointing at the
    operator-run evidence at ship -- never a vacuous pass, never an error. The
    fail-closed mechanism itself is proved unconditionally in the controlled
    temp repos above, so the skip weakens nothing.
    """
    try:
        watchlist = scanner.load_watchlist()
    except scanner.WatchlistError as exc:
        pytest.skip(
            "INV-05 operator-checkout proof requires the uncommitted operator "
            "watchlist (PERSONAL_DATA_WATCHLIST or the checkout default); "
            "operator evidence is recorded at ship — no watchlist could be "
            f"resolved: {exc}",
            allow_module_level=False,
        )

    # Preserve the resolved watchlist for the recipe: _clean_env strips the
    # ambient variable so temp-repo proofs never see operator state.
    env = _clean_env()
    env[scanner.WATCHLIST_ENV] = str(scanner.watchlist_path())
    result = subprocess.run(
        ["make", "verify-inv05"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "INV-05 hard enforcement: the operator checkout must wire the "
        "pre-commit hook to `.githooks` and hold the operator watchlist. "
        f"`make verify-inv05` failed: {result.stdout}{result.stderr}"
    )
    hits = scanner.scan_tree(watchlist)
    assert not hits, (
        f"{len(hits)} watchlist hit(s) across "
        f"{len({hit.source for hit in hits})} tracked file(s)"
    )
