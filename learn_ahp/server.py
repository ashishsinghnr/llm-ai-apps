"""
server.py — The AHP host (authoritative state + broadcaster)
============================================================
Holds the ONE true state tree per channel. Clients never mutate state directly;
they send `dispatch` commands, and the server:
    1. applies the action through the shared reducer,
    2. bumps the channel's monotonic `seq` (defining the canonical order),
    3. broadcasts an ActionEnvelope to every subscriber (including the origin,
       whose echo lets it reconcile its optimistic guess).
"""

from __future__ import annotations

from . import ahp_core as ahp
from .bus import InMemoryBus


class AHPServer:
    def __init__(self, bus: InMemoryBus) -> None:
        self.bus = bus
        # channel -> {"state": dict, "seq": int, "subs": set[str]}
        self.channels: dict[str, dict] = {}
        self._ensure(ahp.ROOT_CHANNEL)

    def _ensure(self, channel: str) -> dict:
        if channel not in self.channels:
            self.channels[channel] = {
                "state": ahp.initial_state(ahp.channel_kind(channel)),
                "seq": 0,
                "subs": set(),
            }
        return self.channels[channel]

    # ── Server-side setup (not a protocol message) ────────────────────────────
    def seed_session(self, session_id: str, chat_id: str, title: str) -> str:
        """Create a session (root state) + its chat channel. Returns chat channel URI."""
        root = self._ensure(ahp.ROOT_CHANNEL)
        root["state"] = ahp.reduce(
            ahp.ROOT_CHANNEL, root["state"],
            ahp.session_added({"id": session_id, "title": title, "status": "idle"}),
        )
        chan = ahp.chat_channel(chat_id)
        self._ensure(chan)
        return chan

    # ── Message handling ──────────────────────────────────────────────────────
    def pump(self) -> None:
        """Process every queued client→server message in arrival order.

        Arrival order is what makes the server authoritative: concurrent edits
        from different clients are serialised here into one canonical sequence.
        """
        for conn_id, msg in self.bus.drain_server():
            self._handle(conn_id, msg)

    def _handle(self, conn_id: str, msg: dict) -> None:
        method = msg.get("method")
        params = msg.get("params", {})
        channel = params.get("channel")
        msg_id = msg.get("id")

        if method == "initialize":
            self.bus.send_to_client(conn_id, ahp.response(msg_id, {
                "type": "welcome",
                "protocolVersion": ahp.PROTOCOL_VERSION,
                "capabilities": ahp.CAPABILITIES,
            }))

        elif method == "subscribe":
            ch = self._ensure(channel)
            ch["subs"].add(conn_id)
            # Lazy loading (req #2): the subscriber gets a full snapshot on demand.
            self.bus.send_to_client(conn_id, ahp.response(msg_id, {
                "type": "snapshot", "channel": channel,
                "state": ch["state"], "seq": ch["seq"],
            }))

        elif method == "dispatch":
            ch = self._ensure(channel)
            action = params["action"]
            client_action_id = params.get("clientActionId")
            # Authoritative apply + ordering.
            ch["state"] = ahp.reduce(channel, ch["state"], action)
            ch["seq"] += 1
            envelope = ahp.action_envelope(channel, ch["seq"], action, conn_id, client_action_id)
            # Ack to the sender (JSON-RPC response) …
            self.bus.send_to_client(conn_id, ahp.response(msg_id, {
                "type": "ack", "channel": channel, "seq": ch["seq"],
            }))
            # … and broadcast the action to ALL subscribers (origin included).
            for sub in ch["subs"]:
                self.bus.send_to_client(sub, ahp.notification("action", envelope))

        else:
            if msg_id is not None:
                self.bus.send_to_client(conn_id, ahp.response(msg_id, {
                    "type": "error", "message": f"unknown method {method!r}"}))

    def authoritative(self, channel: str) -> dict:
        """The server's true state for a channel (for the demo's convergence check)."""
        return self.channels[channel]["state"]
