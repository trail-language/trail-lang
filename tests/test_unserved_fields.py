"""A field in the schema that no configured source serves must be caught before the data layer.

`active_schema()` is the union of every installed package's vocabulary; a given `trail.yaml`
serves some subset of it. Referencing a field outside that subset used to pass validation and
die inside polars with `unable to find column "..."`. Discovery now states which fields the
config serves, and the session rejects the rest with the existing E-FIELD-UNSERVED diagnostic.
"""
from __future__ import annotations

import pytest

import trail.schema as schema
from trail.catalog import catalog, describe
from trail.config import DEFAULT_CONFIG
from trail.repl.session import ReplSession
from trail.schema import FieldSpec


@pytest.fixture
def unserved_plugin(monkeypatch):
    """A plugin namespace in the schema that the configured (fixture) source cannot serve."""
    monkeypatch.setattr(schema, "_plugin_fields",
                        lambda: {"macro.gdp": FieldSpec("macro.gdp", "level")})


def test_session_rejects_unserved_field(unserved_plugin):
    result = ReplSession(config=DEFAULT_CONFIG).process_input("macro.gdp")
    assert result.is_error, result.value
    assert "E-FIELD-UNSERVED" in result.message
    assert "unable to find column" not in result.message


def test_session_still_runs_served_fields(unserved_plugin):
    result = ReplSession(config=DEFAULT_CONFIG).process_input("income.revenue")
    assert not result.is_error, result.message
    assert len(result.value) == 48


def test_model_rejects_unserved_field(unserved_plugin):
    result = ReplSession(config=DEFAULT_CONFIG).process_input(
        "model m { export g = macro.gdp }")
    assert result.is_error, result.value
    assert "E-FIELD-UNSERVED" in result.message


def test_catalog_marks_unserved_namespaces(unserved_plugin):
    text = str(catalog(DEFAULT_CONFIG))
    assert "macro" in text          # still discoverable: the vocabulary exists
    assert "served" in text         # ...and the table says how much of it this config answers


def test_field_listing_marks_unserved(unserved_plugin):
    detail = str(describe(("macro",), DEFAULT_CONFIG))
    assert "macro.gdp" in detail
    assert "false" in detail.lower()


def test_session_banner_hint_is_a_served_field(unserved_plugin):
    hint = ReplSession(config=DEFAULT_CONFIG).example_fields()
    assert hint
    assert all(f in ReplSession(config=DEFAULT_CONFIG).available_fields() for f in hint)


# ── CLI: `trail validate --config` is the same check, ahead of the fetch ──────────
def test_validate_config_flags_unserved_field(tmp_path, unserved_plugin):
    from click.testing import CliRunner

    from trail.cli import main

    cfg = tmp_path / "trail.yaml"
    cfg.write_text("sources:\n  fixture:\n    driver: fixture\nprecedence:\n  default: [fixture]\n")
    model = tmp_path / "m.trail"
    model.write_text("model m { export g = macro.gdp }\n")

    bare = CliRunner().invoke(main, ["validate", str(model)])
    assert bare.exit_code == 0, bare.output  # static validation knows the vocabulary, not the config

    scoped = CliRunner().invoke(main, ["validate", str(model), "--config", str(cfg)])
    assert scoped.exit_code == 1, scoped.output
    assert "E-FIELD-UNSERVED" in scoped.output


def test_validate_config_passes_a_served_field(tmp_path, unserved_plugin):
    from click.testing import CliRunner

    from trail.cli import main

    cfg = tmp_path / "trail.yaml"
    cfg.write_text("sources:\n  fixture:\n    driver: fixture\nprecedence:\n  default: [fixture]\n")
    model = tmp_path / "m.trail"
    model.write_text("model m { export g = income.revenue }\n")

    r = CliRunner().invoke(main, ["validate", str(model), "--config", str(cfg)])
    assert r.exit_code == 0, r.output


# ── a bad config is a REPL error, not a traceback ────────────────────────────────
def test_config_failure_is_reported_not_raised(monkeypatch):
    from trail.config import ConfigError

    def boom(*a, **k):
        raise ConfigError("E-TEST-BOOM the source could not load")

    monkeypatch.setattr("trail.repl.session.load_panel_for", boom)
    result = ReplSession(config=DEFAULT_CONFIG).process_input("income.revenue")
    assert result.is_error
    assert "E-TEST-BOOM" in result.message
