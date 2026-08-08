"""sessions.allow_cross_profile_search gates cross-profile session reads.

session_search(profile=...) opens another profile's state.db. That is wanted
for the desktop's @session:<profile>/<id> links, but a profile whose agent
must never read another profile's history (e.g. a shared or family-facing
agent) needs to switch it off. Without the gate, profile isolation is
policy-only.
"""
import pytest

from tools import session_search_tool as sst


def test_gate_defaults_to_allowed(monkeypatch):
    """Absent config, cross-profile reads stay enabled so links keep working."""
    monkeypatch.setattr(sst, "_cross_profile_allowed", lambda: True)
    # No exception from the gate itself; a bogus profile still fails validation.
    with pytest.raises(ValueError) as exc:
        sst._resolve_profile_db("definitely-not-a-real-profile")
    assert "disabled" not in str(exc.value)


def test_gate_blocks_cross_profile_read_when_disabled(monkeypatch):
    """With the setting false, the read is refused before any DB is opened."""
    monkeypatch.setattr(sst, "_cross_profile_allowed", lambda: False)
    with pytest.raises(ValueError) as exc:
        sst._resolve_profile_db("some-other-profile")
    assert "cross-profile session search is disabled" in str(exc.value)


def test_gate_not_consulted_without_a_profile(monkeypatch):
    """No profile argument means the caller's own db — never gated."""
    called = []
    monkeypatch.setattr(sst, "_cross_profile_allowed", lambda: called.append(1) or False)
    assert sst._resolve_profile_db(None) is None
    assert sst._resolve_profile_db("   ") is None
    assert called == [], "gate must not run when no profile was requested"


def test_gate_fails_open_on_config_error(monkeypatch):
    """A broken config must not silently break working @session links."""
    import hermes_cli.config as cfg
    monkeypatch.setattr(cfg, "load_config", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert sst._cross_profile_allowed() is True
