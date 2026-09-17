"""
demo.py — Watch AHP's core mechanics, step by step
==================================================
Scenario: two clients (A and B) are subscribed to the SAME chat channel of an
agent session. They each post a message at the "same time" (before either has
seen the other's). We watch write-ahead reconciliation converge both clients —
and the server — onto one identical, canonically-ordered state.

Run:
    venv/bin/python -m learn_ahp.demo
"""

from __future__ import annotations

from . import ahp_core as ahp
from .bus import InMemoryBus
from .client import AHPClient
from .server import AHPServer


def _hr(title: str) -> None:
    print(f"\n── {title} " + "─" * max(0, 64 - len(title)))


def _pump_clients(clients, label: str) -> None:
    for c in clients:
        for note in c.pump():
            print(f"   [{c.name}] {label}{note}")


def main() -> None:
    bus = InMemoryBus()
    server = AHPServer(bus)
    chat = server.seed_session("s1", "c1", title="CSCO analysis")
    print(f"Server booted. Session 's1' created with chat channel: {chat}")

    alice = AHPClient("Alice", bus)
    bob = AHPClient("Bob", bus)
    clients = [alice, bob]

    # 1) Handshake — forward-compatible capability negotiation.
    _hr("1. initialize (capability handshake)")
    alice.initialize(); bob.initialize()
    server.pump()
    _pump_clients(clients, "")

    # 2) Subscribe — each client gets a snapshot (lazy loading).
    _hr("2. subscribe to the chat channel → snapshot")
    alice.subscribe(chat); bob.subscribe(chat)
    server.pump()
    _pump_clients(clients, "")

    # 3) Concurrent optimistic edits — BEFORE the server has ordered anything.
    _hr("3. concurrent edits (write-ahead: applied locally first)")
    alice.dispatch(chat, ahp.message_appended("Alice", "hi"))
    bob.dispatch(chat, ahp.message_appended("Bob", "yo"))
    print(f"   [Alice] optimistic view: {ahp.render(chat, alice.view(chat))}  "
          f"(pending={alice.pending_count(chat)})")
    print(f"   [Bob]   optimistic view: {ahp.render(chat, bob.view(chat))}  "
          f"(pending={bob.pending_count(chat)})")
    print("   → the two clients DISAGREE right now — each sees only its own edit.")

    # 4) Server serialises the concurrent edits into one canonical order.
    _hr("4. server applies both, assigns seq, broadcasts")
    server.pump()
    print(f"   server authoritative: {ahp.render(chat, server.authoritative(chat))} "
          f"(seq={server.channels[chat]['seq']})")

    # 5) Clients reconcile against the authoritative stream.
    _hr("5. clients reconcile (optimistic → canonical order)")
    _pump_clients(clients, "")
    print("   → Bob's local order was [Bob:yo] but reconciled to include Alice's "
          "edit ahead of his — a REORDER, resolved automatically.")

    # 6) Convergence check.
    _hr("6. convergence")
    av, bv, sv = alice.view(chat), bob.view(chat), server.authoritative(chat)
    print(f"   Alice : {ahp.render(chat, av)}  (pending={alice.pending_count(chat)})")
    print(f"   Bob   : {ahp.render(chat, bv)}  (pending={bob.pending_count(chat)})")
    print(f"   Server: {ahp.render(chat, sv)}")
    print("   " + ("✅ all three identical — clients converged." if av == bv == sv
                   else "❌ mismatch!"))

    # 7) A late joiner gets the full state immediately (lazy load, no replay).
    _hr("7. late-joining client subscribes → instant snapshot")
    carol = AHPClient("Carol", bus)
    carol.initialize(); carol.subscribe(chat)
    server.pump()
    _pump_clients([carol], "")

    _hr("what you just saw ↔ AHP concepts")
    print("   • Channels        the chat URI is the routing key on every message")
    print("   • JSON-RPC        commands (initialize/subscribe/dispatch) + action notifications")
    print("   • Reducers        identical (state,action)→state ran on server AND clients")
    print("   • Subscriptions   subscribe → snapshot, then a stream of action envelopes")
    print("   • Write-ahead     optimistic local edits, reconciled to the server's seq order")
    print("   • Versioning      capability handshake gates feature use")


if __name__ == "__main__":
    main()
