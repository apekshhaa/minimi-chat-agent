# Design

A time-aware chat agent with web search, saved conversation memory, and a zero-key fallback.

## How it works

1. **Recall:** Turns are stored in an append-only JSONL log. Before each answer, date references are resolved to local-day windows; recall cues use lexical ranking over up to 500 recent exchanges. Relevant timestamped turns are supplied to the agent.
2. **Answer:** The server selects a configured cloud model, a reachable local Ollama model, or grounded extractive mode. The model can call the single `web_search` tool. Extractive mode queries the active search provider directly and returns cited snippets with `[No-Key Mode]`.
3. **Search:** Tavily or Brave is used when configured; otherwise DuckDuckGo provides keyless search with a Wikipedia fallback. Search URLs are restricted to HTTP(S), excerpts are bounded, and source numbers are assigned by the app.
4. **Stream and save:** Status, answer deltas, sources, and completion stream over SSE. Each user and assistant record shares a `requestId` and is written before updating cache.

## Why this design

- Time and memory retrieval happen in code so date windows and recall are deterministic. The model handles synthesis and decides when live search helps.
- One model loop, one tool, parallel independent searches, bounded context, and prompt caching keep latency and complexity down.
- A keyless path lets reviewers use live search and memory immediately. Cloud keys upgrade synthesis; Ollama is used locally when available.
- Per-user signed HttpOnly sessions, serialized turns, request limits, safe source URLs, and a bounded recall window address the demo's main privacy and reliability risks.

## Considered and rejected

- **Embeddings/vector storage:** BM25 plus date windows is simpler for small personal histories; hybrid retrieval is a later scale improvement.
- **Planner/researcher/verifier agents:** extra model calls add latency and failure points for a one-tool task.
- **Provider-native search:** app-managed search keeps source numbering, caching, date filters, and fallback behavior consistent across providers.
- **Generated memory summaries:** summaries can omit claims needed for a later fact check, so the app stores and replays original exchanges.

## With another week

Build a claim ledger of entity, attribute, value, source, and date so "what changed?" becomes a dated diff. Add a time-shifted evaluation set for recall, freshness, and citation quality; then consider hybrid recall, search-provider fallback, and SQLite/Postgres storage with authenticated accounts.

## Limits

This remains a single-process demo with local JSONL storage. Extractive mode quotes retrieved text rather than synthesizing it, and search coverage depends on DuckDuckGo/Wikipedia availability. Production use needs durable shared storage, account authentication, and operational monitoring.
