# Agentic AI — Interview Revision Pack

Built from this repo (`llmapps`). Four frameworks, one set of patterns, so you can
answer "have you actually built this?" with a file reference every time.

## Read order (by time available)

| Time | Read |
|---|---|
| 5 min before call | [01-cheatsheet.md](01-cheatsheet.md) |
| 30 min | 01 + [02-patterns.md](02-patterns.md) |
| Full prep | all files, in order |

## Files

| File | Contents |
|---|---|
| [01-cheatsheet.md](01-cheatsheet.md) | One-page recall: definitions, decision rules, numbers |
| [02-patterns.md](02-patterns.md) | The 8 agentic patterns with code from this repo |
| [03-frameworks.md](03-frameworks.md) | LangGraph vs CrewAI vs Pydantic AI — same pattern, 3 ways |
| [04-mcp-ahp.md](04-mcp-ahp.md) | MCP (tools) and AHP (session state) — protocol layer |
| [05-production.md](05-production.md) | Cost, observability, guardrails, retries, security |
| [06-qa.md](06-qa.md) | 40 likely questions with answers grounded in your code |

## What this repo actually contains

```
llmapps/
├── 01–13_*.py              LangChain/LangGraph, 13 patterns × 2 providers (26 files)
├── pydantic_ai_samples/    Same 13 patterns in Pydantic AI 2.0 (single file, dual provider)
├── crewai_samples/         7 samples: crews → tools → structured → MCP → cost → loop
├── learn_mcp/              A real MCP server: 10 tools, 5 resources, 4 prompts
├── learn_ahp/              Agent Host Protocol simulation (multi-client state sync)
├── config.py               LLM factories, retry, Langfuse wiring
└── studio_graphs.py        Graph exports for LangGraph Studio
```

## The 60-second portfolio pitch

> "I built the same 13 agentic patterns three times — in LangGraph, CrewAI, and
> Pydantic AI — against a shared LLM gateway, so I could compare the frameworks
> on real code rather than docs. Underneath that I wrote an MCP server with all
> three primitives (tools, resources, prompts) that the CrewAI track consumes as
> a stdio subprocess. Then I took the most expensive crew and applied inference
> economics to it: model routing plus prompt-cache accounting, priced from the
> gateway's own `/models` endpoint — measured, not estimated. Everything is
> traced to Langfuse and New Relic. The part I'd defend hardest is sample 07:
> a self-improving loop where the verifier is pure Python, not an LLM grading
> its own homework."

## Interview framing — what each track proves

| Track | The claim it backs |
|---|---|
| LangChain 01–13 | I know the primitives and when graphs beat chains |
| LangGraph 07–13 | I can build stateful, cyclic, human-gated, parallel workflows |
| CrewAI 01–07 | I know role-based orchestration and its cost profile |
| Pydantic AI | I can evaluate frameworks, not just use one |
| learn_mcp | I understand the tool-integration protocol at server level |
| learn_ahp | I know the layer above agents — multi-client session state |
| config.py | I write shared infrastructure, not copy-pasted samples |
