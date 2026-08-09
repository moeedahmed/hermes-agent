"""Behavioural tests for the parked-approval store.

The store exists so an approval tap that lands after its wait expired — or
after a gateway restart — can still be honoured instead of silently dropping
the work.  These tests pin the invariants that make that safe:

* a parked request can be taken exactly once (no double execution),
* a take is scoped to its own session (no resuming into another conversation),
* aged-out and corrupt state degrade to "nothing parked" rather than raising.

``HERMES_HOME`` is redirected to a per-test tempdir by ``tests/conftest.py``,
so every store read/write here lands in isolation.
"""

import json
import time

import pytest

from tools import parked_approvals as pa


def _approval(command="rm -rf /tmp/x", **over):
    data = {
        "command": command,
        "description": "delete a temp tree",
        "pattern_key": "recursive delete",
        "pattern_keys": ["recursive delete"],
    }
    data.update(over)
    return data


# ── parking and taking ──────────────────────────────────────────────────────

def test_parked_request_can_be_taken_back():
    pa.park("sess:a", _approval())

    taken = pa.take("sess:a")

    assert taken is not None
    assert taken["command"] == "rm -rf /tmp/x"
    assert taken["pattern_keys"] == ["recursive delete"]


def test_take_is_single_use():
    """Two taps racing on one parked approval must not both run the command."""
    pa.park("sess:a", _approval())

    first = pa.take("sess:a")
    second = pa.take("sess:a")

    assert first is not None
    assert second is None


def test_take_is_scoped_to_its_own_session():
    """A tap in one conversation must never resume another's work."""
    pa.park("sess:a", _approval("echo a"))

    assert pa.take("sess:b") is None
    # The other session's record is untouched and still available.
    assert (pa.take("sess:a") or {}).get("command") == "echo a"


def test_newest_record_is_taken_first():
    pa.park("sess:a", _approval("first"))
    time.sleep(0.01)
    pa.park("sess:a", _approval("second"))

    assert (pa.take("sess:a") or {}).get("command") == "second"


def test_peek_does_not_consume():
    pa.park("sess:a", _approval("echo a"))

    assert (pa.peek("sess:a") or {}).get("command") == "echo a"
    assert (pa.take("sess:a") or {}).get("command") == "echo a"


def test_request_without_a_command_is_not_parked():
    """Parking an empty request would create a button that approves nothing."""
    assert pa.park("sess:a", _approval(command="")) is None
    assert pa.take("sess:a") is None


# ── expiry, corruption, bounds ──────────────────────────────────────────────

def test_aged_out_record_is_not_returned():
    pa.park("sess:a", _approval())

    path = pa._store_path()
    records = json.loads(path.read_text())
    records[0]["parked_at"] = time.time() - (pa._MAX_AGE_S + 60)
    path.write_text(json.dumps(records))

    assert pa.peek("sess:a") is None
    assert pa.take("sess:a") is None


def test_corrupt_store_degrades_to_empty():
    """A damaged store must not raise into the approval path."""
    pa._store_path().write_text("{ this is not valid json")

    assert pa.take("sess:a") is None
    # And it recovers — a later park still works.
    assert pa.park("sess:a", _approval()) is not None
    assert pa.take("sess:a") is not None


def test_store_is_bounded():
    for i in range(pa._MAX_RECORDS + 25):
        pa.park("sess:a", _approval(f"cmd {i}"))

    records = json.loads(pa._store_path().read_text())
    assert len(records) <= pa._MAX_RECORDS
    # Oldest are dropped first, so the most recent survives.
    assert (pa.peek("sess:a") or {}).get("command") == f"cmd {pa._MAX_RECORDS + 24}"


def test_clear_drops_only_the_target_session():
    pa.park("sess:a", _approval("a"))
    pa.park("sess:b", _approval("b"))

    removed = pa.clear("sess:a")

    assert removed == 1
    assert pa.take("sess:a") is None
    assert (pa.take("sess:b") or {}).get("command") == "b"


# ── approval-id → session routes ────────────────────────────────────────────

def test_route_survives_for_later_lookup():
    """This is what lets a tap resolve its session after a gateway restart."""
    pa.remember_route(4242, "sess:a")

    assert pa.recall_route(4242) == "sess:a"
    # Lookup by the string form of the same id works too — callback payloads
    # arrive as strings on some surfaces.
    assert pa.recall_route("4242") == "sess:a"


def test_forgotten_route_is_gone():
    pa.remember_route(1, "sess:a")
    pa.forget_route(1)

    assert pa.recall_route(1) is None


def test_unknown_route_is_none():
    assert pa.recall_route(999) is None


def test_aged_out_route_is_not_returned():
    pa.remember_route(7, "sess:a")

    path = pa._routes_path()
    routes = json.loads(path.read_text())
    routes["7"]["at"] = time.time() - (pa._MAX_AGE_S + 60)
    path.write_text(json.dumps(routes))

    assert pa.recall_route(7) is None


@pytest.mark.parametrize("bad", [None, ""])
def test_blank_identifiers_are_rejected(bad):
    assert pa.park(bad, _approval()) is None
    assert pa.take(bad) is None
    assert pa.clear(bad) == 0
