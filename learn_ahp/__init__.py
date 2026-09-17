"""
learn_ahp — A tiny, self-contained simulation of Microsoft's Agent Host Protocol
================================================================================
FOR LEARNING ONLY. This is NOT the real AHP SDK and touches none of the MCP code
in `learn_mcp/`. It models AHP's *concepts* in pure Python (stdlib only) so you
can run it and watch how they behave:

    • Channels        — URI-identified subscribable resources (ahp-root://, ahp-chat:/…)
    • JSON-RPC wire   — commands / responses / notifications, each carrying `channel`
    • State + reducers— immutable state tree, pure (state, action) → newState,
                        run IDENTICALLY on server and client
    • Subscriptions   — subscribe → snapshot, then a stream of action envelopes
    • Write-ahead     — clients apply their own actions optimistically, then
      reconciliation    reconcile against the server's authoritative ordered stream

Contrast with MCP (what we built in learn_mcp/):
    MCP  = agent ↔ tools/data           (request→response, model-facing)
    AHP  = session server ↔ client UIs  (subscribe→state stream, UI-facing, multi-client)

Run the narrated demo:
    venv/bin/python -m learn_ahp.demo

Spec: https://microsoft.github.io/agent-host-protocol/  (⚠️ pre-1.0, evolving)
"""

__version__ = "0.0.1"
