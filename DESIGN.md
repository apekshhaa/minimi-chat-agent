# Design

A focused chat agent that verifies current claims with web search and recalls timestamped conversations deterministically.

## How it works

The server requires one LLM key from `.env` (Anthropic, OpenAI, or Gemini). A signed HttpOnly cookie isolates each browser's append-only JSONL history. Before each model turn, application code resolves date phrases to timezone-aware windows and ranks up to 500 recent exchanges for memory context. The model can request several independent web searches; the agent runs them concurrently, pairs every result with its tool-call ID, validates source URLs, and streams answer text and citations over SSE. Tavily or Brave is selected when keyed; provider errors and missing search keys use DuckDuckGo. Memory is empty by default. Only `npm run seed` creates `data/seed.jsonl`; each new signed session gets a private copy, and the UI marks when that happened.

## Why this design

Date resolution, session identity, source numbering, limits, and persistence stay in application code so they are deterministic and testable. One model loop and one search tool keep the runtime small while still allowing parallel research. Original user and assistant turns remain available for exact recall and later verification; the model is instructed to say "I couldn't confirm" when search does not support a claim.

## Considered and rejected

Vector databases and generated summaries add infrastructure or can lose details from prior answers. Planner and verifier agents add model calls and latency. One configured model path and one DuckDuckGo fallback keep deployment and search behavior predictable.

## Mocked/Deterministic Harness Tests

The built-in `node:test` suite passes 31 automated unit/integration tests using mocked model and search providers. They verify deterministic date math, time-shifted CRM/Postgres recall and verification context, sanitized citation URLs, seed isolation, search failover, and Gemini/OpenAI tool-call pairing. They do not demonstrate live provider quality or latency.

## Real End-to-End Run

Not run for this submission: there is no LLM key configured in the shell or local `.env`, so real provider output and response timings are unavailable. No live results are claimed. After configuring a key, run `npm run seed` and `npm run dev`, ask these three prompts, and paste the actual response and measured duration below:

| Seed question | Real response and elapsed time |
|---|---|
| What changed for the CRM tools shortlisted on Monday? | _Paste response and measured seconds here._ |
| Is the managed Postgres hosting answer from last Tuesday still correct? | _Paste response and measured seconds here._ |
| What did I ask on 3 November, and is that answer still correct today? | _Paste response and measured seconds here._ |

## Limits & Next Steps

The application is single-process: JSONL files and in-memory locks do not coordinate across instances, and recall bounds ranking work but history loading still reads the full file. With another week, move persistence and locking to SQLite in WAL mode, then add a background change-detection cron that stores dated claims and sources for efficient "what changed?" answers.
