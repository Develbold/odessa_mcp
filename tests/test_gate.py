"""SC2 gate: disclosure text and the one-shot, per-run, disk-backed token.

A live request is allowed only after ``is_confirmed`` matches and consumes the
token persisted for that run. Tokens live on disk, so a second run or a stdio
server restart cannot reuse an already-consumed token (E6), and the refusal is
server-side because only the server's disk state can authorize a request (N1).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

import odessa_mcp.gate as gate
from odessa_mcp.config import DEFAULT_MAX_REQUESTS, DEFAULT_REQUEST_DELAY_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"
RUN_ID = "run-0001"


@pytest.fixture
def token_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the gate's token directory to a throwaway path."""
    directory = tmp_path / "state" / "confirm"
    monkeypatch.setattr(gate, "TOKEN_DIR", directory)
    return directory


def _stored_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob("*.json"))


def test_disclosure_names_site_contact_delay_and_request_bound() -> None:
    text = gate.disclosure(SYNTHETIC_CONTACT)

    assert "odessa3.org" in text
    assert "User-Agent" in text
    assert SYNTHETIC_CONTACT in text
    assert f"{DEFAULT_REQUEST_DELAY_SECONDS:g} s" in text
    assert str(DEFAULT_MAX_REQUESTS) in text


def test_disclosure_without_contact_states_live_requests_are_refused() -> None:
    text = gate.disclosure("")

    assert "refus" in text.lower()


def test_issue_writes_one_token_file_under_the_run_state_dir(token_dir: Path) -> None:
    token = gate.issue_confirm_token(RUN_ID)

    assert isinstance(token, str)
    assert token
    files = _stored_files(token_dir)
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8").strip()


def test_issue_gives_each_run_its_own_token_file(token_dir: Path) -> None:
    first = gate.issue_confirm_token("run-a")
    second = gate.issue_confirm_token("run-b")

    assert first != second
    assert len(_stored_files(token_dir)) == 2


def test_matching_token_is_accepted_and_consumed_once(token_dir: Path) -> None:
    token = gate.issue_confirm_token(RUN_ID)

    assert gate.is_confirmed(RUN_ID, token) is True
    assert gate.is_confirmed(RUN_ID, token) is False
    assert _stored_files(token_dir) == []


def test_mismatched_token_is_refused_without_consuming(token_dir: Path) -> None:
    token = gate.issue_confirm_token(RUN_ID)

    assert gate.is_confirmed(RUN_ID, "not-the-issued-token") is False
    assert gate.is_confirmed(RUN_ID, token) is True


def test_unknown_run_is_refused(token_dir: Path) -> None:
    assert gate.is_confirmed("never-issued", "any-token") is False


def test_token_is_bound_to_its_run(token_dir: Path) -> None:
    token = gate.issue_confirm_token("run-a")

    assert gate.is_confirmed("run-b", token) is False
    assert gate.is_confirmed("run-a", token) is True


def test_token_cannot_authorize_a_second_run(token_dir: Path) -> None:
    token = gate.issue_confirm_token("run-a")
    assert gate.is_confirmed("run-a", token) is True

    assert gate.is_confirmed("run-a", token) is False
    assert gate.is_confirmed("run-b", token) is False


def test_unconsumed_token_survives_a_restart(
    token_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = gate.issue_confirm_token(RUN_ID)

    importlib.reload(gate)
    monkeypatch.setattr(gate, "TOKEN_DIR", token_dir)

    assert gate.is_confirmed(RUN_ID, token) is True


def test_consumed_token_stays_refused_after_a_restart(
    token_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = gate.issue_confirm_token(RUN_ID)
    assert gate.is_confirmed(RUN_ID, token) is True

    importlib.reload(gate)
    monkeypatch.setattr(gate, "TOKEN_DIR", token_dir)

    assert gate.is_confirmed(RUN_ID, token) is False


def test_token_state_lives_in_the_gitignored_run_state_directory() -> None:
    assert gate.TOKEN_DIR.is_relative_to(REPO_ROOT / ".odessa_state")

    ignored = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert ".odessa_state/" in ignored


def test_stored_token_file_is_not_the_plaintext_token(token_dir: Path) -> None:
    token = gate.issue_confirm_token(RUN_ID)

    stored = json.loads(_stored_files(token_dir)[0].read_text(encoding="utf-8"))
    assert token not in json.dumps(stored)
