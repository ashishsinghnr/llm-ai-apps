"""
ahp_core.py — Protocol vocabulary shared by server AND client
=============================================================
The whole point of AHP's "Redux-like" design is that BOTH sides run the SAME
pure reducers over the SAME plain-JSON state. So the state shapes, the action
constructors, and the reducers all live here and are imported by both
`server.py` and `client.py`.

State is plain JSON (dicts/lists) because it crosses the wire as JSON and must
round-trip losslessly. Reducers NEVER mutate — they return new dicts.
"""

from __future__ import annotations

from typing import Any

# ── Versioning & capabilities (design requirement #4: forward-compatible) ─────
PROTOCOL_VERSION = 1
CAPABILITIES = {
    "channels": ["root", "session", "chat"],
    "reconciliation": True,   # write-ahead reconciliation supported
    "lazyLoading": True,
}

# ── Channel URIs (the routing key for every message) ──────────────────────────
ROOT_CHANNEL = "ahp-root://"


def session_channel(session_id: str) -> str:
    return f"ahp-session:/{session_id}"


def chat_channel(chat_id: str) -> str:
    return f"ahp-chat:/{chat_id}"


def channel_kind(channel: str) -> str:
    """Classify a channel URI so we can pick the right reducer."""
    if channel == ROOT_CHANNEL:
        return "root"
    if channel.startswith("ahp-session:/"):
        return "session"
    if channel.startswith("ahp-chat:/"):
        return "chat"
    return "unknown"


# ── JSON-RPC 2.0 envelope helpers (same wire format MCP uses) ─────────────────
def command(msg_id: int, method: str, channel: str, **params: Any) -> dict:
    """A request that expects a response. Note the mandatory `channel` in params."""
    return {"jsonrpc": "2.0", "id": msg_id, "method": method,
            "params": {"channel": channel, **params}}


def response(msg_id: int, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def notification(method: str, params: dict) -> dict:
    """A fire-and-forget broadcast (no id). AHP delivers actions this way."""
    return {"jsonrpc": "2.0", "method": method, "params": params}


def action_envelope(channel: str, seq: int, action: dict,
                    origin: str, client_action_id: str | None) -> dict:
    """The authoritative, ordered unit of state change the server broadcasts.

    `seq` is the per-channel monotonic sequence number — it defines the ONE true
    order all clients converge to. `client_action_id` lets the originating client
    recognise the echo of its own optimistic action during reconciliation.
    """
    return {"channel": channel, "seq": seq, "action": action,
            "origin": origin, "clientActionId": client_action_id}


# ── Action constructors (a discriminated union keyed by "type") ───────────────
def session_added(session: dict) -> dict:
    return {"type": "root/sessionAdded", "session": session}


def session_status_changed(session_id: str, status: str) -> dict:
    return {"type": "root/sessionStatusChanged", "id": session_id, "status": status}


def message_appended(author: str, text: str) -> dict:
    return {"type": "chat/messageAppended", "author": author, "text": text}


# ── Initial (empty) state for each channel kind ───────────────────────────────
def initial_state(kind: str) -> dict:
    if kind == "root":
        return {"sessions": []}
    if kind == "chat":
        return {"messages": []}
    if kind == "session":
        return {"status": "idle"}
    return {}


# ── Pure reducers: (state, action) → newState.  NO mutation, NO I/O. ──────────
def _root_reducer(state: dict, action: dict) -> dict:
    t = action.get("type")
    if t == "root/sessionAdded":
        return {**state, "sessions": [*state["sessions"], action["session"]]}
    if t == "root/sessionStatusChanged":
        return {**state, "sessions": [
            {**s, "status": action["status"]} if s["id"] == action["id"] else s
            for s in state["sessions"]
        ]}
    return state


def _chat_reducer(state: dict, action: dict) -> dict:
    if action.get("type") == "chat/messageAppended":
        return {**state, "messages": [
            *state["messages"],
            {"author": action["author"], "text": action["text"]},
        ]}
    return state


def _session_reducer(state: dict, action: dict) -> dict:
    if action.get("type") == "session/statusChanged":
        return {**state, "status": action["status"]}
    return state


_REDUCERS = {"root": _root_reducer, "chat": _chat_reducer, "session": _session_reducer}


def reduce(channel: str, state: dict, action: dict) -> dict:
    """Dispatch to the reducer for `channel`'s kind. Identical on both sides."""
    reducer = _REDUCERS.get(channel_kind(channel))
    return reducer(state, action) if reducer else state


def fold(channel: str, state: dict, actions: list[dict]) -> dict:
    """Apply a list of actions in order (used to replay pending local actions)."""
    for a in actions:
        state = reduce(channel, state, a)
    return state


# ── Pretty-printing for the demo ──────────────────────────────────────────────
def render(channel: str, state: dict) -> str:
    kind = channel_kind(channel)
    if kind == "chat":
        msgs = state.get("messages", [])
        return "[" + ", ".join(f"{m['author']}:{m['text']}" for m in msgs) + "]"
    if kind == "root":
        return "[" + ", ".join(f"{s['id']}({s['status']})" for s in state.get("sessions", [])) + "]"
    return str(state)
