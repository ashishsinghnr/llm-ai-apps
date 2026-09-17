"""
bus.py — A trivial in-memory transport
=======================================
Real AHP runs JSON-RPC over a real connection (WebSocket / stdio / HTTP). For a
deterministic, dependency-free demo we replace the socket with in-memory queues
and step the system explicitly (drain → handle → drain), so the narrated output
is reproducible and easy to follow. The message *shapes* are exactly the same
JSON-RPC dicts a real transport would carry.
"""

from __future__ import annotations


class InMemoryBus:
    def __init__(self) -> None:
        self._to_server: list[tuple[str, dict]] = []          # (conn_id, message)
        self._to_client: dict[str, list[dict]] = {}           # conn_id -> [messages]

    def register(self, conn_id: str) -> None:
        self._to_client.setdefault(conn_id, [])

    # client → server
    def send_to_server(self, conn_id: str, msg: dict) -> None:
        self._to_server.append((conn_id, msg))

    def drain_server(self) -> list[tuple[str, dict]]:
        msgs, self._to_server = self._to_server, []
        return msgs

    # server → client
    def send_to_client(self, conn_id: str, msg: dict) -> None:
        self._to_client[conn_id].append(msg)

    def drain_client(self, conn_id: str) -> list[dict]:
        msgs, self._to_client[conn_id] = self._to_client[conn_id], []
        return msgs
