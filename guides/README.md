# Guides

Written material about this repo — architecture, blog posts, interview notes,
and the design specs behind each track.

## Architecture

- [ARCHITECTURE.md](ARCHITECTURE.md) — how `config.py`, `newrelic.ini`, and
  `.env` fit together; the retry and observability layers

## Blog posts

- [BLOG.md](BLOG.md) — the LangChain/LangGraph learning-track writeup
- [blog-mcp-mental-models.md](blog-mcp-mental-models.md) — mental models for the
  Model Context Protocol

## Interview prep

[interview-prep/](interview-prep/) — a self-contained study set, start at
[00-INDEX.md](interview-prep/00-INDEX.md):

| File | Covers |
| ---- | ------ |
| [01-cheatsheet.md](interview-prep/01-cheatsheet.md) | quick reference |
| [02-patterns.md](interview-prep/02-patterns.md) | the 13 agent patterns |
| [03-frameworks.md](interview-prep/03-frameworks.md) | LangChain vs CrewAI vs Pydantic AI |
| [04-mcp-ahp.md](interview-prep/04-mcp-ahp.md) | MCP and AHP |
| [05-production.md](interview-prep/05-production.md) | deployment, observability, cost |
| [06-qa.md](interview-prep/06-qa.md) | practice questions |

`_merged.md` and `_pdf.css` build a printable single file; they are generated
artifacts, not sources to edit by hand.

## Design specs and plans

[superpowers/specs/](superpowers/specs/) holds the design doc for each piece of
work; [superpowers/plans/](superpowers/plans/) holds the task-by-task
implementation plans.

| Spec | Subject |
| ---- | ------- |
| `2026-06-29-pydantic-ai-track-design.md` | the Pydantic AI track |
| `2026-06-30-crewai-learning-track-design.md` | the CrewAI track |
| `2026-07-23-dotnet-agent-gap-detector-design.md` | .NET agent config gap detector |
| `2026-08-11-loop-engineering-harness-design.md` | loop engineering harness |
| `2026-08-17-repo-restructure-design.md` | **superseded** — first restructure design |
| `2026-09-18-repo-restructure-design.md` | the restructure as executed |
| `2026-09-18-llamaindex-track-design.md` | the LlamaIndex ingestion track |

## Path convention

Superpowers skills default to writing specs at `docs/superpowers/specs/`. This
repo uses **`guides/superpowers/`** instead — `docs/` was renamed to `guides/`
in the 2026-09-18 restructure.

If a new spec or plan appears under a fresh `docs/` directory, a skill used its
default path. Move it to `guides/superpowers/` and delete the stray `docs/`.
