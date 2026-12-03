"""SC2 config surface: contact from the gitignored .env, polite-use defaults.

The checkout's real ``.env`` is runtime-only operator state. These tests never
carry its value: they exercise the loading mechanism with synthetic values,
assert the refusal signal for a missing or empty contact, and — only when the
gitignored ``.env`` exists in this checkout — compare against it without
printing it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import odessa_mcp.config as config_module
from odessa_mcp.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"


def _dotenv_value(path: Path, key: str) -> str | None:
    """Return the raw (quote-stripped) value for ``key`` in a dotenv file.

    ``None`` means the file or the key is absent; an empty string means the
    key is present with an empty value.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        if name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        return value
    return None


def test_load_config_returns_polite_use_defaults() -> None:
    config = load_config()

    assert isinstance(config, Config)
    assert config.request_delay_seconds == 1.0
    assert config.max_requests == 100
    # The person's full extraction must never be truncated by the budget.
    assert config.max_requests >= 44


def test_configured_dotenv_is_the_checkout_root_env() -> None:
    assert Path(config_module.ENV_PATH) == REPO_ROOT / ".env"


def test_contact_is_read_from_the_configured_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(f"ODESSA_CONTACT={SYNTHETIC_CONTACT}\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "ENV_PATH", env_path)

    config = load_config()

    assert config.contact == SYNTHETIC_CONTACT
    assert config.request_delay_seconds == 1.0
    assert config.max_requests == 100


def test_quoted_contact_is_unquoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(f'ODESSA_CONTACT="{SYNTHETIC_CONTACT}"\n', encoding="utf-8")
    monkeypatch.setattr(config_module, "ENV_PATH", env_path)

    assert load_config().contact == SYNTHETIC_CONTACT


def test_comments_and_blank_lines_are_not_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# ODESSA_CONTACT=commented-out@example.invalid\n"
        "\n"
        f"export ODESSA_CONTACT={SYNTHETIC_CONTACT}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_module, "ENV_PATH", env_path)

    assert load_config().contact == SYNTHETIC_CONTACT


def test_missing_dotenv_yields_empty_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module, "ENV_PATH", tmp_path / "absent.env")

    assert load_config().contact == ""


@pytest.mark.parametrize(
    "line",
    [
        "ODESSA_CONTACT=\n",
        "ODESSA_CONTACT=   \n",
        'ODESSA_CONTACT=""\n',
        "ODESSA_CONTACT=''\n",
    ],
    ids=["bare", "spaces", "double-quoted", "single-quoted"],
)
def test_empty_contact_yields_empty_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(line, encoding="utf-8")
    monkeypatch.setattr(config_module, "ENV_PATH", env_path)

    assert load_config().contact == ""


def test_missing_key_yields_empty_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "SOME_OTHER_SETTING=synthetic\n"
        f"ODESSA_CONTACTS={SYNTHETIC_CONTACT}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_module, "ENV_PATH", env_path)

    assert load_config().contact == ""


def test_contact_is_not_autofilled_from_account_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module, "ENV_PATH", tmp_path / "absent.env")
    monkeypatch.setenv("ODESSA_CONTACT", SYNTHETIC_CONTACT)
    monkeypatch.setenv("USER", "synthetic-user")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "synthetic@example.invalid")

    assert load_config().contact == ""


def test_repo_dotenv_contact_is_loaded_when_present() -> None:
    expected = _dotenv_value(REPO_ROOT / ".env", "ODESSA_CONTACT")
    if expected is None:
        pytest.skip("no gitignored .env in this checkout")

    actual = load_config().contact
    if actual != expected:
        # The runtime value is operator state; never print it in failures.
        raise AssertionError(
            "load_config() did not load the contact from the checkout .env "
            "(value withheld)"
        )
