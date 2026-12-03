"""SC4 install invariants: the system Python 3.12.3 with a working odessa_tool.

This is the observable install outcome the whole program depends on: the MCP
server imports odessa_tool in-process, and odessa_tool declares matplotlib
3.8 or newer. ``sys.version_info`` carries five fields (major, minor, micro,
releaselevel, serial), so the interpreter pin is asserted on its first three
fields.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

EXPECTED_PYTHON = (3, 12, 3)
MATPLOTLIB_FLOOR = (3, 8)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _version_pair(version: str) -> tuple[int, int]:
    """Return the (major, minor) pair of a dotted version string."""
    parts = version.split(".")
    return int(parts[0]), int(parts[1])


def test_interpreter_is_system_python_3123() -> None:
    assert sys.version_info[:3] == EXPECTED_PYTHON, (
        f"expected Python {EXPECTED_PYTHON}, got {sys.version_info[:3]} "
        f"at {sys.executable}"
    )


def test_odessa_tool_imports() -> None:
    import odessa_tool  # noqa: F401  (import is the assertion)

    assert odessa_tool.__name__ == "odessa_tool"


def test_matplotlib_satisfies_declared_floor() -> None:
    found = _version_pair(matplotlib.__version__)
    assert found >= MATPLOTLIB_FLOOR, (
        f"odessa_tool declares matplotlib>={MATPLOTLIB_FLOOR[0]}.{MATPLOTLIB_FLOOR[1]}, "
        f"found {matplotlib.__version__}"
    )


def _runtime_contact() -> str | None:
    """The contact from the gitignored .env, or None when this checkout has none.

    The value is never printed or written by this test; it is only searched for
    in tracked content. A fresh verify sidecar carries no .env, so the check is
    skipped there rather than failing on absent operator state.
    """
    env_path = REPO_ROOT / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        if key.strip() == "ODESSA_CONTACT":
            value = value.strip().strip("'\"")
            return value or None
    return None


def test_no_tracked_file_carries_the_contact_value() -> None:
    contact = _runtime_contact()
    if contact is None:
        pytest.skip("no runtime .env contact in this checkout to search for")

    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    offenders: list[str] = []
    needle = contact.encode("utf-8")
    for raw in listed.stdout.split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8", "surrogateescape")
        candidate = REPO_ROOT / path
        if candidate.is_file() and needle in candidate.read_bytes():
            offenders.append(path)
    assert not offenders, (
        "tracked files carry the runtime contact value (value withheld): "
        + ", ".join(offenders)
    )
