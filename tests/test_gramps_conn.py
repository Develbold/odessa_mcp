"""SC7 connection config and the SQLite-only backend guard (offline, synthetic).

The tracked tests never carry real connection values: the loader is exercised
against a throwaway ``.env`` with synthetic placeholders, and the backend guard
against synthetic ``GET /api/metadata/`` payloads. The live check against a
real Gramps Web instance is operator-run at ship time; nothing here needs
Docker or network access.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import odessa_mcp.gramps_conn as gramps_conn
from odessa_mcp.gramps_conn import (
    GrampsBackendError,
    GrampsConnection,
    assert_sqlite_backend,
    assert_sqlite_tree,
    load_gramps_connection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_URL = "http://127.0.0.1:5055"
SYNTHETIC_USERNAME = "synthetic-user"
SYNTHETIC_PASSWORD = "synthetic-password"
SYNTHETIC_TREE_UUID = "00000000-0000-4000-8000-000000000000"

SQLITE_METADATA = {
    "database": {"id": "sqlite", "name": "odessa-target", "type": "sqlite"}
}


def _write_env(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _connected() -> GrampsConnection:
    return GrampsConnection(
        SYNTHETIC_URL,
        SYNTHETIC_USERNAME,
        SYNTHETIC_PASSWORD,
        SYNTHETIC_TREE_UUID,
    )


def test_connection_config_path_is_the_gitignored_checkout_env() -> None:
    assert Path(gramps_conn.CONFIG_PATH) == REPO_ROOT / ".env"
    ignored = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert ".env" in ignored


def test_load_gramps_connection_reads_url_credentials_and_tree_uuid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _write_env(
        tmp_path / ".env",
        [
            f"GRAMPS_URL={SYNTHETIC_URL}",
            f"GRAMPS_USERNAME={SYNTHETIC_USERNAME}",
            f"GRAMPS_PASSWORD={SYNTHETIC_PASSWORD}",
            f"GRAMPS_TREE_UUID={SYNTHETIC_TREE_UUID}",
        ],
    )
    monkeypatch.setattr(gramps_conn, "CONFIG_PATH", env_path)

    assert load_gramps_connection() == _connected()


def test_loader_accepts_dotenv_quotes_and_export_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _write_env(
        tmp_path / ".env",
        [
            f'export GRAMPS_URL="{SYNTHETIC_URL}"',
            f"GRAMPS_USERNAME='{SYNTHETIC_USERNAME}'",
            f'GRAMPS_PASSWORD="{SYNTHETIC_PASSWORD}"',
            f"GRAMPS_TREE_UUID='{SYNTHETIC_TREE_UUID}'",
        ],
    )
    monkeypatch.setattr(gramps_conn, "CONFIG_PATH", env_path)

    assert load_gramps_connection() == _connected()


def test_missing_config_is_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gramps_conn, "CONFIG_PATH", tmp_path / "absent.env")

    conn = load_gramps_connection()

    assert conn == GrampsConnection("", "", "", "")
    assert conn.url == ""


def test_partial_config_keeps_the_missing_fields_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _write_env(tmp_path / ".env", [f"GRAMPS_URL={SYNTHETIC_URL}"])
    monkeypatch.setattr(gramps_conn, "CONFIG_PATH", env_path)

    conn = load_gramps_connection()

    assert conn.url == SYNTHETIC_URL
    assert conn.username == ""
    assert conn.password == ""
    assert conn.tree_uuid == ""


def test_sqlite_backend_is_accepted() -> None:
    assert assert_sqlite_backend(SQLITE_METADATA) is None


def test_backend_id_is_used_when_type_is_absent() -> None:
    assert assert_sqlite_backend({"database": {"id": "sqlite"}}) is None


def test_bsddb_backend_is_refused() -> None:
    with pytest.raises(GrampsBackendError, match="BSDDB"):
        assert_sqlite_backend({"database": {"id": "bsddb", "type": "bsddb"}})


def test_bsddb_backend_is_refused_via_the_id_fallback() -> None:
    with pytest.raises(GrampsBackendError, match="BSDDB"):
        assert_sqlite_backend({"database": {"id": "bsddb"}})


def test_non_sqlite_backend_is_refused() -> None:
    with pytest.raises(GrampsBackendError, match="not SQLite"):
        assert_sqlite_backend(
            {"database": {"id": "sharedpostgresql", "type": "sharedpostgresql"}}
        )


def test_missing_database_section_is_refused() -> None:
    with pytest.raises(GrampsBackendError, match="database"):
        assert_sqlite_backend({})


def test_missing_backend_value_is_refused() -> None:
    with pytest.raises(GrampsBackendError, match="tree backend"):
        assert_sqlite_backend({"database": {"name": "odessa-target"}})


def test_assert_sqlite_tree_accepts_a_sqlite_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        gramps_conn, "_fetch_tree_metadata", lambda _conn: SQLITE_METADATA
    )

    assert assert_sqlite_tree(_connected()) is None


def test_assert_sqlite_tree_refuses_a_bsddb_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        gramps_conn,
        "_fetch_tree_metadata",
        lambda _conn: {"database": {"id": "bsddb", "type": "bsddb"}},
    )

    with pytest.raises(GrampsBackendError, match="BSDDB"):
        assert_sqlite_tree(_connected())


def test_assert_sqlite_tree_refuses_unconfigured_without_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(_conn: GrampsConnection) -> dict[str, object]:
        raise AssertionError("an unconfigured connection must not make a request")

    monkeypatch.setattr(gramps_conn, "_fetch_tree_metadata", unexpected)

    with pytest.raises(GrampsBackendError, match="unconfigured"):
        assert_sqlite_tree(GrampsConnection("", "", "", ""))
