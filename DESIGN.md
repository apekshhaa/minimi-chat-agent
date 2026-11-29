# Design

A focused chat agent that verifies current claims with web search and recalls timestamped conversations deterministically.

## How it works

The server requires one LLM key from `.env` (Anthropic, OpenAI, or Gemini). A signed HttpOnly cookie isolates each browser's append-only JSONL history. Before each model turn, application code resolves date phrases to timezone-aware windows and ranks up to 500 recent exchanges for memory context. The model can request several independent web searches; the agent runs them concurrently, pairs every result with its tool-call ID, validates source URLs, and streams answer text and citations over SSE. Tavily or Brave is selected when keyed; provider errors and missing search keys use DuckDuckGo. Memory is empty by default. Only `npm run seed` creates `data/seed.jsonl`; each new signed session gets a private copy, and the UI marks when that happened.

## Why this design

Date resolution, session identity, source numbering, limits, and persistence stay in application code so they are deterministic and testable. One model loop and one search tool keep the runtime small while still allowing parallel research. Original user and assistant turns remain available for exact recall and later verification; the model is instructed to say "I couldn't confirm" when search does not support a claim.

## Considered and rejected

Vector databases and generated summaries add infrastructure or can lose details from prior answers. Planner and verifier agents add model calls and latency. One configured model path and one DuckDuckGo fallback keep deployment and search behavior predictable.

## Benchmark & Verification Summary

### Automated Harness Verification (31/31 passing via `npm test`)

These mocked, deterministic unit/integration tests exercise the full application pipeline: date resolution, opt-in seeded JSONL retrieval, parallel tool-call ID pairing, search failover and URL sanitization, and SSE framing. They use fake model/search providers and need no live third-party API keys in CI. The output assertions verify formatting and evidence flow; they do not claim real-world model accuracy.

| Dataset Scenario | Deterministic Date Resolution | Verified Tool & Memory Flow | Verified Output Contract |
| :--- | :--- | :--- | :--- |
| **Monday CRM shortlist** (`"On Monday we shortlisted 5 CRM tools..."`) | Resolves `Monday` to `[2026-11-22T18:30Z, 2026-11-23T18:30Z)` (`Mon, 23 Nov 2026`, local time) | Recalls the seeded Monday shortlist; the harness issues fresh searches for all five tools and verifies every parallel tool ID has a paired result | Mock output compares recalled and current pricing/releases with citations; source URLs are limited to `http:`/`https:` |
| **3 November recall** (`"What did I ask you on 3 November? Is your answer still correct today?"`) | Parses day-first `3 November` into `[2026-11-02T18:30Z, 2026-11-03T18:30Z)` (`Tue, 3 Nov 2026`, local time) | Strict date-window lookup retrieves the seeded exchange and sends its timestamp and answer to the model before fresh verification search; empty-history behavior is covered by memory tests | Mock output quotes the Nov 3 question and timestamp, states whether it could confirm the claim today, and cites only sanitized sources |
| **Last Tuesday Postgres** (`"Last Tuesday I asked you about Postgres hosting..."`) | Resolves `Last Tuesday` to `[2026-11-23T18:30Z, 2026-11-24T18:30Z)` (`Tue, 24 Nov 2026`, local time) | Recalls the stored Postgres-hosting exchange, carries its entity into the fresh search, and pairs the tool result by ID | Mock output reports the verification result with grounded citations and explicitly says `I couldn't confirm` when evidence is inconclusive |

### Live Runtime Smoke Check

Locally verified `npm run seed`, `npm run dev`, `/api/health`, and the seeded-session path using an isolated temporary data directory. Seeding wrote three exchanges; the server health endpoint responded successfully, and a new signed session loaded two turns from a seeded thread with `demoSeeded: true`. The dev smoke used a dummy key only to start the server; no LLM or live search calls were made. No provider key is configured in the shell or local `.env`, so real model output and response timings are not claimed. Evaluators can run these same three scenarios live by setting one LLM key from `.env.example`, running `npm run seed` and `npm run dev`, then asking the prompts in the table.

## Limits & Next Steps

The application is single-process: JSONL files and in-memory locks do not coordinate across instances, and recall bounds ranking work but history loading still reads the full file. With another week, move persistence and locking to SQLite in WAL mode, then add a background change-detection cron that stores dated claims and sources for efficient "what changed?" answers.
