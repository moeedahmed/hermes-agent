"""Durable store for approval requests that outlived their wait window.

A gateway approval blocks the agent's execution thread on a
``threading.Event``.  When that wait expires — or the gateway restarts and
takes the thread with it — a button tap that arrives later has nothing left to
resolve.  ``resolve_gateway_approval()`` returns 0, the surface renders
"Approval expired", and the user's answer is silently discarded along with the
work that was waiting on it.

Parking closes that gap.  When a wait expires, the request is written here
instead of being dropped, so a late tap can be recognised, the approval
honoured, and the original work re-dispatched.

The store is a small JSON file under the profile's ``HERMES_HOME``.  Each
profile runs its own gateway against its own ``HERMES_HOME``, so there is a
single writer per file; writes are still atomic (temp + ``os.replace``) so a
crash mid-write cannot truncate the store.

Records are bounded two ways — ``_MAX_AGE_S`` (records older than this are
never returned and are dropped on the next write) and ``_MAX_RECORDS`` (oldest
discarded first).  Neither bound is a security control: an expired parked
record simply falls back to today's behaviour of reporting the approval as
expired.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# A parked approval is a convenience for a human who stepped away, not an
# indefinite standing authorisation.  A week is long enough to cover "I saw it
# on Monday and got to it on Friday" without letting a months-old tap execute
# a command whose context is long gone.
_MAX_AGE_S = 7 * 24 * 3600
_MAX_RECORDS = 200

_FILENAME = "parked_approvals.json"

# Guards read-modify-write cycles within this process.  Cross-process safety
# comes from one-gateway-per-HERMES_HOME plus atomic replace.
_lock = threading.Lock()


def _store_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _FILENAME


def _load(path: Path) -> list[dict]:
    """Read the store.  Any unreadable/corrupt store is treated as empty.

    Losing parked records degrades to today's "approval expired" behaviour, so
    failing soft here is strictly better than raising into the approval path.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        logger.warning("Parked-approval store unreadable (%s); treating as empty", exc)
        return []
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict)]


def _fresh(records: list[dict], now: float) -> list[dict]:
    """Drop aged-out records, then cap to the newest ``_MAX_RECORDS``."""
    live = [r for r in records if now - float(r.get("parked_at") or 0) <= _MAX_AGE_S]
    live.sort(key=lambda r: float(r.get("parked_at") or 0))
    return live[-_MAX_RECORDS:]


def _save(path: Path, records: Any) -> None:
    """Atomically replace a JSON store.  Never raises into the approval path.

    Shared by the parked-record list and the approval-route map — both are
    small JSON documents with identical durability needs.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2)
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("Could not persist parked approvals: %s", exc)
        try:
            os.unlink(tmp)
        except OSError:
            pass


def park(session_key: str, approval_data: dict, *, route: Optional[dict] = None) -> Optional[str]:
    """Persist an approval request whose wait expired.

    *route* carries whatever the surface needs to resume the conversation in
    the right place (chat id, thread id, platform).  It is stored opaquely —
    this module never interprets it.

    Returns the parked record id, or ``None`` if nothing was stored.
    """
    if not session_key:
        return None
    command = (approval_data or {}).get("command") or ""
    if not command:
        # Nothing actionable to resume; parking an empty request would only
        # produce a tap that approves nothing.
        return None

    now = time.time()
    record = {
        "id": uuid.uuid4().hex,
        "session_key": session_key,
        "parked_at": now,
        "command": command,
        "description": (approval_data or {}).get("description") or "",
        "pattern_key": (approval_data or {}).get("pattern_key") or "",
        "pattern_keys": list((approval_data or {}).get("pattern_keys") or []),
        "route": route or {},
    }

    path = _store_path()
    with _lock:
        records = _fresh(_load(path), now)
        records.append(record)
        # Trim after appending — _fresh() caps what was already on disk, so
        # capping before the append would let the store reach _MAX_RECORDS + 1.
        records = records[-_MAX_RECORDS:]
        _save(path, records)

    logger.info(
        "Parked expired approval %s for session %s (command=%.60s)",
        record["id"], session_key, command,
    )
    return record["id"]


def peek(session_key: str) -> Optional[dict]:
    """Return the newest live parked record for *session_key* without removing it."""
    if not session_key:
        return None
    now = time.time()
    with _lock:
        records = _fresh(_load(_store_path()), now)
    matches = [r for r in records if r.get("session_key") == session_key]
    return matches[-1] if matches else None


def take(session_key: str, record_id: Optional[str] = None) -> Optional[dict]:
    """Pop a parked record for *session_key* and return it.

    Without *record_id* the newest live record is taken.  Removal is part of
    the same locked read-modify-write as the lookup, so two taps racing on the
    same parked approval cannot both win and run the command twice.
    """
    if not session_key:
        return None
    now = time.time()
    path = _store_path()
    with _lock:
        records = _fresh(_load(path), now)
        if record_id:
            hit = next(
                (r for r in records
                 if r.get("id") == record_id and r.get("session_key") == session_key),
                None,
            )
        else:
            matches = [r for r in records if r.get("session_key") == session_key]
            hit = matches[-1] if matches else None
        if hit is None:
            return None
        records = [r for r in records if r.get("id") != hit.get("id")]
        _save(path, records)
    logger.info(
        "Took parked approval %s for session %s", hit.get("id"), session_key,
    )
    return hit


# ---------------------------------------------------------------------------
# Approval-id → session-key routes
#
# Surfaces map their own button id back to a session through an in-memory dict
# that a gateway restart empties.  A tap arriving after a restart then fails to
# resolve a session at all and is rejected before the parked lookup is ever
# reached, so the route has to outlive the process for parking to be reachable.
# ---------------------------------------------------------------------------

_ROUTES_FILENAME = "approval_routes.json"


def _routes_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _ROUTES_FILENAME


def _load_routes(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Approval-route store unreadable (%s); treating as empty", exc)
        return {}
    return data if isinstance(data, dict) else {}


def _fresh_routes(routes: dict, now: float) -> dict:
    live = {
        k: v for k, v in routes.items()
        if isinstance(v, dict) and now - float(v.get("at") or 0) <= _MAX_AGE_S
    }
    if len(live) > _MAX_RECORDS:
        newest = sorted(live.items(), key=lambda kv: float(kv[1].get("at") or 0))
        live = dict(newest[-_MAX_RECORDS:])
    return live


def remember_route(approval_id: Any, session_key: str) -> None:
    """Persist ``approval_id → session_key`` so a tap survives a restart."""
    if not session_key or approval_id is None:
        return
    now = time.time()
    path = _routes_path()
    with _lock:
        routes = _fresh_routes(_load_routes(path), now)
        routes[str(approval_id)] = {"session_key": session_key, "at": now}
        _save(path, routes)


def recall_route(approval_id: Any) -> Optional[str]:
    """Return the session key for *approval_id*, or ``None`` if unknown/aged out."""
    if approval_id is None:
        return None
    with _lock:
        routes = _fresh_routes(_load_routes(_routes_path()), time.time())
    entry = routes.get(str(approval_id))
    return (entry or {}).get("session_key") or None


def forget_route(approval_id: Any) -> None:
    """Drop a route once its approval has been resolved."""
    if approval_id is None:
        return
    path = _routes_path()
    with _lock:
        routes = _fresh_routes(_load_routes(path), time.time())
        if routes.pop(str(approval_id), None) is not None:
            _save(path, routes)


def clear(session_key: str) -> int:
    """Drop every parked record for a session.  Returns how many were removed.

    Called on session boundaries (``/new``, ``/reset``) so a stale approval
    from a previous conversation cannot resume into an unrelated one.
    """
    if not session_key:
        return 0
    path = _store_path()
    with _lock:
        records = _fresh(_load(path), time.time())
        keep = [r for r in records if r.get("session_key") != session_key]
        removed = len(records) - len(keep)
        if removed:
            _save(path, keep)
    return removed
