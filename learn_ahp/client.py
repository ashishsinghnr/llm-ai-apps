"""
client.py — An AHP client with write-ahead reconciliation
=========================================================
This is the interesting half. A client keeps, per channel:

    confirmed[channel] — state built ONLY from authoritative action envelopes
                         the server has broadcast (in `seq` order).
    pending[channel]   — its own local actions that have been optimistically
                         applied but NOT yet echoed back by the server.

The user-visible view is `fold(pending)` on top of `confirmed` — i.e. "the truth
so far, plus my not-yet-confirmed edits." When the server echoes an action:
    • confirmed advances by that action (canonical order),
    • if the echo is one of MY pending actions (matched by clientActionId), that
      pending entry is dropped.
The net effect: my optimistic edits reconcile against everyone's edits into the
one order the server chose — even if that reorders what I saw locally.
"""

from __future__ import annotations

from . import ahp_core as ahp
from .bus import InMemoryBus


class AHPClient:
    def __init__(self, name: str, bus: InMemoryBus) -> None:
        self.name = name
        self.conn_id = name
        self.bus = bus
        bus.register(self.conn_id)

        self._next = 0
        self.confirmed: dict[str, dict] = {}
        self.seq: dict[str, int] = {}
        self.pending: dict[str, list[tuple[str, dict]]] = {}
        self.server_version: int | None = None
        self.capabilities: dict | None = None

    def _id(self) -> int:
        self._next += 1
        return self._next

    # ── Outbound commands ─────────────────────────────────────────────────────
    def initialize(self) -> None:
        self.bus.send_to_server(self.conn_id, ahp.command(self._id(), "initialize", ahp.ROOT_CHANNEL))

    def subscribe(self, channel: str) -> None:
        self.bus.send_to_server(self.conn_id, ahp.command(self._id(), "subscribe", channel))

    def dispatch(self, channel: str, action: dict) -> str:
        """Optimistically apply `action` locally, then send it to the server.

        Returns the clientActionId so the demo can talk about it.
        """
        cid = f"{self.name}#{self._id()}"
        self.pending.setdefault(channel, []).append((cid, action))
        self.bus.send_to_server(
            self.conn_id,
            ahp.command(self._id(), "dispatch", channel, action=action, clientActionId=cid),
        )
        return cid

    # ── Inbound handling ──────────────────────────────────────────────────────
    def pump(self) -> list[str]:
        """Process every queued server→client message. Returns human-readable notes."""
        notes: list[str] = []
        for msg in self.bus.drain_client(self.conn_id):
            if "result" in msg:
                notes += self._handle_result(msg["result"])
            elif msg.get("method") == "action":
                notes += self._handle_action(msg["params"])
        return notes

    def _handle_result(self, result: dict) -> list[str]:
        rtype = result.get("type")
        if rtype == "welcome":
            self.server_version = result["protocolVersion"]
            self.capabilities = result["capabilities"]
            # Forward-compatible check (req #4): confirm we understand the server.
            ok = self.server_version <= ahp.PROTOCOL_VERSION
            return [f"handshake: server v{self.server_version}, caps={list(self.capabilities)} "
                    f"({'compatible' if ok else 'TOO NEW'})"]
        if rtype == "snapshot":
            ch = result["channel"]
            self.confirmed[ch] = result["state"]
            self.seq[ch] = result["seq"]
            self.pending.setdefault(ch, [])
            return [f"snapshot {ch} @seq{result['seq']} → {ahp.render(ch, result['state'])}"]
        if rtype == "ack":
            return []  # confirmation comes via the broadcast echo, not the ack
        return [f"result: {result}"]

    def _handle_action(self, env: dict) -> list[str]:
        ch = env["channel"]
        action = env["action"]
        cid = env.get("clientActionId")

        # 1) Advance confirmed state by the authoritative action, in seq order.
        self.confirmed[ch] = ahp.reduce(ch, self.confirmed.get(ch, ahp.initial_state(ahp.channel_kind(ch))), action)
        self.seq[ch] = env["seq"]

        # 2) If this echoes one of my pending actions, retire it.
        mine = False
        if cid is not None:
            before = len(self.pending.get(ch, []))
            self.pending[ch] = [(c, a) for (c, a) in self.pending.get(ch, []) if c != cid]
            mine = len(self.pending[ch]) != before

        who = "my own" if mine else f"{env['origin']}'s"
        return [f"action @seq{env['seq']} ({who}) → confirmed {ahp.render(ch, self.confirmed[ch])} "
                f"| view {ahp.render(ch, self.view(ch))}"]

    # ── Views ─────────────────────────────────────────────────────────────────
    def view(self, channel: str) -> dict:
        """What the UI shows = confirmed state + my still-pending optimistic actions."""
        base = self.confirmed.get(channel, ahp.initial_state(ahp.channel_kind(channel)))
        return ahp.fold(channel, base, [a for _, a in self.pending.get(channel, [])])

    def pending_count(self, channel: str) -> int:
        return len(self.pending.get(channel, []))
