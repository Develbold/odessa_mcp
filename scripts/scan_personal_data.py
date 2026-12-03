"""INV-05 personal-data scanner: watchlist-driven detection, name-free by construction.

INV-05 says tracked files carry no real personal data; real families appear only
as synthetic fixtures of the same shape. This script is the enforcement half of
that invariant. It is watchlist driven: the watchlist itself is uncommitted
operator state (``.odessa_state/`` is gitignored), so the tracked scanner carries
no real names.

Watchlist format (one directive per line, ``#`` starts a comment):

    uni:<token>     distinctive surname -- whole-word match after casefold +
                    diacritic fold (so ``Böff``-style spellings still match).
    bi:<a>|<b>      bigram identifier -- adjacent word pair, order-insensitive,
                    used for common-word surnames that must never be matched as
                    bare unigrams.
    <token>         a bare single-word line is accepted as a ``uni:`` directive,
                    so a minimal watchlist needs no directive prefix.

The watchlist path is ``--watchlist PATH``, else ``$PERSONAL_DATA_WATCHLIST``,
else ``.odessa_state/personal_data_watchlist.txt`` relative to the repository
root the scan runs in (the pre-commit hook changes there before scanning).

Modes:

    --tree          scan every ``git ls-files`` file in the current repository,
                    reading each file's INDEXED content (``git cat-file blob
                    :path``) rather than the working tree, so a staged row
                    cannot hide behind a clean working-tree rewrite. Exits 1 on
                    any hit, and exits 2 when the operator watchlist is absent,
                    unreadable, or carries no directives, or when an indexed
                    file's content cannot be decoded as UTF-8 unless it is an
                    allowlisted non-text artifact type: the scan fails CLOSED,
                    so acceptance can never pass vacuously.
    --self-test     machine-independent detection proof: seeds a pool-external
                    canary row into a temp file, asserts the scanner flags it,
                    and asserts sanctioned/pool names and whole-word lookalikes
                    are not flagged. Needs no operator state; exits 0 on
                    success, 1 on any failed assertion.

Exit codes: 0 = clean; 1 = hits or failed self-test assertions; 2 = usage or
operator-state error (including an absent watchlist). Scan output (file:line +
token class) goes to stdout only; stdout is never committed, so it is safe to
print real hits.

Sanctioned names (the documented long-dead public test subjects, Karl Stumpp
and Christian Fieß, plus obviously synthetic fixture names) live in
SANCTIONED_ALLOWLIST and are never reported as unigram hits. The synthetic pool
is the committed lexicon fixtures draw from; a new pool name is a conscious,
reviewable diff.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Uncommitted operator state; `.odessa_state/` is gitignored in .gitignore.
DEFAULT_WATCHLIST = Path(".odessa_state/personal_data_watchlist.txt")
WATCHLIST_ENV = "PERSONAL_DATA_WATCHLIST"

# Surnames that are sanctioned to appear in tracked files: the documented
# long-dead public test subjects (Karl Stumpp and Christian Fieß from
# docs/test_subjects.md in the member checkout) plus obviously synthetic names.
# Kept lowercase and diacritic-folded; compared after the same folding as
# watchlist tokens.
SANCTIONED_ALLOWLIST = frozenset(
    {
        "stumpp",
        "fiess",
        "widmer",
        "schmidt",
        "baumann",
        "koehler",
        "mustermann",
        "musterfrau",
        "mueller",
        "weber",
    }
)

# The committed synthetic lexicon. Tests' fixtures draw from this pool so a
# real family can never enter under a new invented surname without a conscious
# pool extension -- that friction is the point.
SYNTHETIC_POOL = frozenset({"rehberg", "kessler", "vogt", "adler"})

# The only tracked-file types the tree scan may skip when their indexed bytes
# are not UTF-8 text. The scan fails closed on every other undecodable file, so
# adding a suffix here is a conscious, reviewable widening of that exception;
# the skip itself is always reported on stderr. Document and image types are
# deliberately absent: a scanned record, screenshot, or PDF is exactly the
# leak vector this scan exists to catch, so those must stay fail-closed.
NON_TEXT_ARTIFACT_SUFFIXES = frozenset(
    {
        ".otf",
        ".pyc",
        ".so",
        ".ttf",
        ".woff",
        ".woff2",
    }
)

# The seeded-detection self-test canary: an invented surname that is outside
# SYNTHETIC_POOL and SANCTIONED_ALLOWLIST (so the scanner must flag it) and that
# carries no real-world referent.
SELF_TEST_CANARY = "nebelkranz"
SELF_TEST_CANARY_PARTNER = "quintus"


class WatchlistError(ValueError):
    """Operator watchlist problem: missing, unreadable, or empty."""


class ScanError(RuntimeError):
    """The git surface the tree scan needs is unavailable."""


def fold(text: str) -> str:
    """Casefold + diacritic-fold a string (NFKD, strip combining marks, ß->ss)."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.replace("ß", "ss")


@dataclass(frozen=True)
class Watchlist:
    """Parsed watchlist: folded unigrams and order-insensitive bigram pairs."""

    unigrams: frozenset[str]
    bigrams: frozenset[frozenset[str]]
    unigram_display: dict[str, str]
    bigram_display: dict[frozenset[str], str]

    @property
    def is_empty(self) -> bool:
        return not self.unigrams and not self.bigrams


def parse_watchlist(text: str) -> Watchlist:
    """Parse watchlist directives. Unknown/multi-word lines are skipped loudly."""
    unigrams: dict[str, str] = {}
    bigrams: dict[frozenset[str], str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("uni:"):
            token = fold(line[4:].strip())
            if token:
                unigrams[token] = line[4:].strip()
            else:
                print(f"watchlist:{lineno}: empty uni token ignored", file=sys.stderr)
        elif line.startswith("bi:"):
            parts = [fold(part.strip()) for part in line[3:].split("|")]
            if len(parts) == 2 and all(parts):
                bigrams[frozenset(parts)] = line[3:].strip()
            else:
                print(
                    f"watchlist:{lineno}: malformed bi directive ignored "
                    f"(expected bi:<a>|<b>)",
                    file=sys.stderr,
                )
        elif not any(ch.isspace() for ch in line):
            token = fold(line)
            if token:
                unigrams[token] = line
        else:
            print(
                f"watchlist:{lineno}: unrecognized directive ignored "
                f"(expected uni:<token>, bi:<a>|<b>, or a bare token)",
                file=sys.stderr,
            )
    return Watchlist(
        unigrams=frozenset(unigrams),
        bigrams=frozenset(bigrams),
        unigram_display=unigrams,
        bigram_display=bigrams,
    )


def watchlist_path(explicit: Path | str | None = None) -> Path:
    """Resolve the operator watchlist path: flag, then environment, then default."""
    if explicit is not None:
        return Path(explicit)
    from_env = os.environ.get(WATCHLIST_ENV)
    return Path(from_env) if from_env else DEFAULT_WATCHLIST


def load_watchlist(explicit: Path | str | None = None) -> Watchlist:
    """Load the operator watchlist, failing closed when it is absent or empty.

    Returns a parsed watchlist. Raises ``WatchlistError`` for every operator-
    state problem so the caller can exit non-zero instead of treating an
    unscannable tree as clean.
    """
    path = watchlist_path(explicit)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise WatchlistError(f"operator watchlist not found at {path}") from None
    except UnicodeDecodeError:
        raise WatchlistError(f"operator watchlist is not valid UTF-8: {path}") from None
    except OSError as exc:
        raise WatchlistError(f"operator watchlist unreadable: {path}: {exc}") from None
    watchlist = parse_watchlist(text)
    if watchlist.is_empty:
        raise WatchlistError(f"operator watchlist carries no directives: {path}")
    return watchlist


@dataclass(frozen=True)
class Hit:
    """One watchlist match: where, what matched, and which token class."""

    source: str
    line: int
    token_class: str  # "uni" or "bi"
    display: str  # the watchlist entry as written

    def __str__(self) -> str:
        return f"{self.source}:{self.line}: {self.token_class}:{self.display}"


def _line_hits(line: str, watchlist: Watchlist) -> list[tuple[str, str]]:
    """Return (token_class, display) pairs matched on one line.

    Words are maximal runs of word characters, so punctuation cannot glue a
    surname to itself (``Mueller,`` still matches whole-word rules and
    ``Falk, Anna`` still forms an adjacent bigram pair).
    """
    folded = fold(line)
    words = re.findall(r"[a-z0-9_]+", folded)
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for word in words:
        if word in watchlist.unigrams:
            entry = ("uni", watchlist.unigram_display[word])
            if entry not in seen:
                found.append(entry)
                seen.add(entry)
    for index in range(len(words) - 1):
        pair = frozenset((words[index], words[index + 1]))
        if pair in watchlist.bigrams:
            entry = ("bi", watchlist.bigram_display[pair])
            if entry not in seen:
                found.append(entry)
                seen.add(entry)
    return found


def scan_text(text: str, watchlist: Watchlist, source: str = "<text>") -> list[Hit]:
    """Scan a text blob line by line. Allowlisted surnames are never reported.

    Unigram matches against SANCTIONED_ALLOWLIST are suppressed (sanctioned
    names must not be flagged); bigram matches always report -- a bigram is a
    deliberate two-token identifier the operator chose, never noise.
    """
    hits: list[Hit] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for token_class, display in _line_hits(line, watchlist):
            if token_class == "uni" and fold(display) in SANCTIONED_ALLOWLIST:
                continue
            hits.append(Hit(source=source, line=lineno, token_class=token_class, display=display))
    return hits


def scan_file(path: Path | str, watchlist: Watchlist) -> list[Hit]:
    """Scan one working-tree UTF-8 file (the self-test and direct API path)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"scan: skipping non-UTF-8 file {path}", file=sys.stderr)
        return []
    except OSError as exc:
        print(f"scan: unreadable file {path}: {exc}", file=sys.stderr)
        return []
    return scan_text(text, watchlist, source=str(path))


def scan_indexed_file(path: str, watchlist: Watchlist) -> list[Hit]:
    """Scan one path's INDEXED content, failing closed when it is not text.

    ``tree_files`` lists the index, so the scanner must read the index too:
    the working tree can be rewritten clean while the staged row remains.
    An undecodable blob raises ``ScanError`` naming the path, except for the
    explicitly allowlisted non-text artifact suffixes, whose skip is
    reported. A silent empty hit list is never a clean result.
    """
    if Path(path).suffix.lower() in NON_TEXT_ARTIFACT_SUFFIXES:
        print(f"scan: skipping allowlisted non-text artifact {path}", file=sys.stderr)
        return []
    result = subprocess.run(
        ["git", "cat-file", "blob", f":{path}"], capture_output=True, check=False
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ScanError(
            f"cannot read indexed content for {path}: "
            f"{detail or result.returncode}"
        )
    try:
        text = result.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ScanError(f"indexed file is not valid UTF-8: {path}: {exc}") from None
    return scan_text(text, watchlist, source=path)


def tree_files() -> list[str]:
    """Every tracked file in the current repository (``git ls-files``)."""
    result = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, check=False
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ScanError(f"git ls-files failed: {detail or result.returncode}")
    return sorted(
        raw.decode("utf-8", "surrogateescape")
        for raw in result.stdout.split(b"\0")
        if raw
    )


def scan_tree(watchlist: Watchlist) -> list[Hit]:
    """Scan the tracked index (``--tree`` mode), failing closed on non-text."""
    hits: list[Hit] = []
    for path in tree_files():
        hits.extend(scan_indexed_file(path, watchlist))
    return hits


def self_test() -> bool:
    """Seed a canary row into a temp file and prove detection + non-detection.

    Uses its own synthetic watchlist (``uni:<canary>`` and
    ``bi:<partner>|<canary>``) so the test is machine-independent and never
    depends on operator state. The canary row and all negative rows are
    name-free by construction.
    """
    ok = True

    def check(condition: bool, description: str) -> None:
        nonlocal ok
        status = "ok" if condition else "FAIL"
        print(f"  self-test: {status} -- {description}")
        if not condition:
            ok = False

    watchlist = parse_watchlist(
        f"uni:{SELF_TEST_CANARY}\n"
        # A sanctioned surname deliberately listed on the watchlist: the
        # allowlist must still keep the documented public figure permitted.
        "uni:stumpp\n"
        f"bi:{SELF_TEST_CANARY_PARTNER}|{SELF_TEST_CANARY}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        seeded = Path(tmp) / "seeded.txt"
        # A pool-external canary family row: surname hit, and a bigram hit when
        # the partner given name sits adjacent to it.
        seeded.write_text(
            f"{SELF_TEST_CANARY.capitalize()}, Jakob  3 Jan 1901\n"
            f"{SELF_TEST_CANARY_PARTNER.capitalize()} {SELF_TEST_CANARY.capitalize()}"
            f"  12 Mai 1904\n"
            f"{SELF_TEST_CANARY.capitalize()}, {SELF_TEST_CANARY_PARTNER.capitalize()}"
            f"  5 Mai 1905\n",
            encoding="utf-8",
        )
        hits = scan_file(seeded, watchlist)
        check(
            any(hit.token_class == "uni" for hit in hits),
            "seeded pool-external surname is detected (uni)",
        )
        check(
            any(hit.token_class == "bi" for hit in hits),
            "seeded adjacent bigram identifier is detected (bi)",
        )

        clean = Path(tmp) / "clean.txt"
        clean.write_text(
            # A word merely containing the canary as a substring must not match
            # (whole-word matching).
            f"{SELF_TEST_CANARY.capitalize()}heimer  2 Jan 1900\n"
            # A watchlisted but sanctioned long-dead public figure must not be
            # flagged (SANCTIONED_ALLOWLIST suppression).
            "Stumpp, Karl  12 Mai 1896\n"
            # Sanctioned synthetic names must not be flagged either.
            "Mustermann, Karl  4 Jan 1900\n"
            # The committed synthetic pool is not operator-watchlisted.
            "Rehberg, Kessler  5 Jan 1900\n",
            encoding="utf-8",
        )
        clean_hits = scan_file(clean, watchlist)
        check(not clean_hits, f"negative rows produce no hits (got {clean_hits!r})")
        check(
            not (SYNTHETIC_POOL & SANCTIONED_ALLOWLIST),
            "synthetic pool is disjoint from the sanctioned allowlist",
        )

    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "INV-05 personal-data scanner (watchlist-driven; "
            "see scripts/scan_personal_data.py module docstring)."
        )
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--tree", action="store_true", help="scan every git ls-files tracked file"
    )
    modes.add_argument(
        "--self-test",
        action="store_true",
        help="run the seeded-detection self-test (needs no operator state)",
    )
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=None,
        help=(
            "operator watchlist path (default: $PERSONAL_DATA_WATCHLIST, else "
            f"{DEFAULT_WATCHLIST})"
        ),
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return 0 if self_test() else 1

    try:
        watchlist = load_watchlist(args.watchlist)
    except WatchlistError as exc:
        print(f"BLOCKED (fail closed): {exc}", file=sys.stderr)
        print(
            "The scan cannot run without operator watchlist state; "
            "supply --watchlist or create the default file. Never treat this "
            "as a clean tree.",
            file=sys.stderr,
        )
        return 2

    try:
        hits = scan_tree(watchlist)
    except ScanError as exc:
        print(f"BLOCKED (fail closed): {exc}", file=sys.stderr)
        return 2

    for hit in hits:
        print(hit)
    print(f"tree scan: {len(hits)} hit(s)" + ("" if hits else " -- clean"))
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
