""".env parsing and precedence."""

from __future__ import annotations

import os

import pytest

from odyssey.config import Config
from odyssey.env import find_env_file, load_env, parse_env


def test_parses_simple_assignments():
    assert parse_env("GEMINI_API_KEY=abc123") == {"GEMINI_API_KEY": "abc123"}


def test_ignores_comments_and_blank_lines():
    text = """
    # a comment
    KEY=value

      # indented comment
    """
    assert parse_env(text) == {"KEY": "value"}


def test_strips_export_prefix():
    assert parse_env("export KEY=value") == {"KEY": "value"}


def test_strips_matching_quotes():
    assert parse_env("KEY='value'")["KEY"] == "value"
    assert parse_env('KEY="value"')["KEY"] == "value"
    # Mismatched quotes are left alone rather than half-stripped.
    assert parse_env("KEY='value\"")["KEY"] == "'value\""


def test_inline_comment_ends_an_unquoted_value():
    assert parse_env("KEY=value # trailing note")["KEY"] == "value"


def test_hash_inside_a_quoted_value_is_kept():
    """API keys can legitimately contain '#'."""
    assert parse_env('KEY="abc#123"')["KEY"] == "abc#123"


def test_hash_without_preceding_space_is_kept():
    assert parse_env("KEY=abc#123")["KEY"] == "abc#123"


def test_empty_value_is_preserved():
    assert parse_env("KEY=") == {"KEY": ""}


def test_value_containing_equals_is_not_split_twice():
    assert parse_env("KEY=a=b=c")["KEY"] == "a=b=c"


def test_malformed_lines_are_skipped():
    assert parse_env("no equals sign here\n=novalue\nGOOD=1") == {"GOOD": "1"}


def test_load_env_sets_missing_variables(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ODYSSEY_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.delenv("ODYSSEY_TEST_KEY", raising=False)

    assert load_env(env_file) == env_file
    assert os.environ["ODYSSEY_TEST_KEY"] == "from-file"


def test_real_environment_wins_by_default(tmp_path, monkeypatch):
    """An exported key must not be silently replaced by a stale .env."""
    env_file = tmp_path / ".env"
    env_file.write_text("ODYSSEY_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("ODYSSEY_TEST_KEY", "from-shell")

    load_env(env_file)
    assert os.environ["ODYSSEY_TEST_KEY"] == "from-shell"


def test_override_forces_the_file_to_win(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ODYSSEY_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("ODYSSEY_TEST_KEY", "from-shell")

    load_env(env_file, override=True)
    assert os.environ["ODYSSEY_TEST_KEY"] == "from-file"


def test_missing_file_is_not_an_error(tmp_path):
    assert load_env(tmp_path / "nope.env") is None


def test_find_env_file_walks_up_from_a_subdirectory(tmp_path):
    (tmp_path / ".env").write_text("K=1\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_env_file(nested) == tmp_path / ".env"


@pytest.mark.parametrize("name", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_config_accepts_either_key_name(monkeypatch, name):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv(name, "sentinel")
    assert Config().model.api_key == "sentinel"


def test_gemini_key_takes_precedence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "google")
    assert Config().model.api_key == "gemini"


def test_no_key_configured_is_none(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert Config().model.api_key is None
