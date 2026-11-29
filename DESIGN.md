# Design

A focused chat agent that verifies current claims with web search and recalls timestamped conversations deterministically.

## How it works

The server requires one LLM key from `.env` (Anthropic, OpenAI, or Gemini). A signed HttpOnly cookie isolates each browser's append-only JSONL history. Before each model turn, application code resolves date phrases to timezone-aware windows and ranks up to 500 recent exchanges for memory context. The model can request several independent web searches; the agent runs them concurrently, pairs every result with its tool-call ID, validates source URLs, and streams answer text and citations over SSE. Tavily or Brave is selected when keyed; provider errors and missing search keys use DuckDuckGo. If `data/seed.jsonl` exists, a new session receives a private copy in its own log.

## Why this design

Date resolution, session identity, source numbering, limits, and persistence stay in application code so they are deterministic and testable. One model loop and one search tool keep the runtime small while still allowing parallel research. Original user and assistant turns remain available for exact recall and later verification; the model is instructed to say "I couldn't confirm" when search does not support a claim.

## Considered and rejected

Vector databases and generated summaries add infrastructure or can lose details from prior answers. Planner and verifier agents add model calls and latency. One configured model path and one DuckDuckGo fallback keep deployment and search behavior predictable.

## Benchmark

The built-in `node:test` suite passes 31 tests, including 3 November, Monday, and last Tuesday recall; time-shifted CRM/Postgres verification with safe citations; seed isolation; and parallel Gemini/OpenAI calls with distinct IDs and results.

## Limits & Next Steps

The application is single-process: JSONL files and in-memory locks do not coordinate across instances, and recall bounds ranking work but history loading still reads the full file. With another week, move persistence and locking to SQLite in WAL mode, then add a background change-detection cron that stores dated claims and sources for efficient "what changed?" answers.
