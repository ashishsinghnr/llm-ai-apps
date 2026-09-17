# 🧪 learn_ahp — Agent Host Protocol, by simulation

A tiny, **self-contained learning model** of Microsoft's [Agent Host Protocol (AHP)](https://microsoft.github.io/agent-host-protocol/guide/what-is-ahp.html).
Pure Python stdlib, no dependencies, no network — it steps through AHP's core
mechanics deterministically so you can *watch* how they behave.

> ⚠️ This is **not** the real AHP SDK and is unaffiliated with it. AHP itself is
> pre-1.0 and evolving. This package exists purely to build intuition. It touches
> nothing in `learn_mcp/`.

## Run it

```bash
venv/bin/python -m learn_ahp.demo
```

## What it demonstrates

A two-client scenario on one chat channel of an agent session:

1. **initialize** — capability/version handshake (forward-compatible versioning)
2. **subscribe** → **snapshot** (lazy loading: state fetched on demand)
3. **concurrent edits** — Alice and Bob each post a message *optimistically*, before
   seeing the other's → their views momentarily **disagree**
4. the **server serialises** both into one canonical `seq` order and broadcasts
5. **write-ahead reconciliation** — each client folds the authoritative stream over
   its confirmed state and drops its own pending action; Bob's local order gets
   **reordered** to match the server
6. **convergence** — all clients + server end identical
7. a **late joiner** subscribes and gets the full state instantly

## Files

| File | Role |
|---|---|
| [ahp_core.py](ahp_core.py) | Channels, JSON-RPC envelopes, state shapes, and the **pure reducers** shared by both sides |
| [server.py](server.py) | The **authoritative host**: applies actions, assigns `seq`, broadcasts |
| [client.py](client.py) | A client with **optimistic apply + reconciliation** (`confirmed` + `pending` → `view`) |
| [bus.py](bus.py) | Trivial in-memory transport (queues) so the demo is deterministic |
| [demo.py](demo.py) | The narrated scenario above |

## The one idea to take away

**AHP is a different layer from MCP.**

```
   IDE / Web / CLI clients          ← AHP: synchronized session state, multi-client
        │
   Agent Host / Session Server      ← runs the agent loop (Plan→Act→Observe)
        │
   tools, data, context             ← MCP: what YOU built in learn_mcp/
```

- **MCP** (learn_mcp/): agent ↔ tools. Request→response. Model-facing.
- **AHP** (this): session server ↔ client UIs. Subscribe→state-stream. UI-facing, multi-client.

They compose: a real AHP host would run MCP servers underneath and relay them to
its clients. The mechanic AHP adds that MCP doesn't have is **synchronized,
reconciled, multi-client state** — exactly what the demo shows.

## Mechanics mapped to the spec

| Concept | Where in the code |
|---|---|
| Channel (URI routing key) | `ahp_core.chat_channel()`, every message's `params.channel` |
| Immutable state + pure reducer | `ahp_core.reduce()` — run on server *and* client |
| Action envelope + `seq` | `ahp_core.action_envelope()`, assigned in `server._handle` |
| Subscription → snapshot | `server` `subscribe` handler; `client._handle_result` |
| Write-ahead reconciliation | `client.pending` / `client.confirmed` / `client.view()` |
| Forward-compatible versioning | `initialize` handshake + `CAPABILITIES` |
