# Design

A chat agent with one tool (web search) that answers fast, cites what it found, and remembers what you asked and when.

## How it works

```
message ─► recall memory ─► build context ─► model ◄──► web_search (parallel) ─► stream answer ─► persist
           (code)           time + memory     one loop, max 4 rounds
```

1. **Recall (code, before the model).** Every turn is stored with a timestamp in an append-only log. If the message contains a date reference ("last Tuesday", "3 November", "on Monday") the harness resolves it to a concrete local-day window with `chrono-node` and loads that day's exchanges. If it only contains a recall cue ("still correct?", "we discussed"), it runs a small BM25 over past exchanges. The result goes into a `<memory>` block with timestamps, and an explicit "no record found" line when the window is empty.
2. **Context.** The system prompt is split in two: a stable instruction block (prompt-cached) and a small dynamic block with the current date/time, timezone and memory.
3. **Loop.** One model, one tool. The model decides whether to search; independent queries are issued in the same turn and run in parallel. Sources are numbered per turn in code, so `[3]` always means the same URL. The final allowed round forces a text answer (`tool_choice: none`), so the loop always terminates with an answer.
4. **Stream.** Tokens and status lines ("Recalled 1 earlier exchange from Mon 23 Nov", "Searching: ...") stream over SSE, so the first useful thing appears quickly.

## Why this shape

- **Memory is not a tool.** The brief gives the agent exactly one tool. So recall is context assembly done by the harness, which also makes it deterministic and testable (`test/memory.test.ts`).
- **Time is handled in code.** Models are unreliable at "what date was last Tuesday". The harness gives the model the current time as a fact and resolves relative dates itself. For recall, a bare weekday or yearless date means the most recent *past* one.
- **"Has anything changed since?" needs a date, not a vibe.** Memory entries carry the date of the earlier answer plus a `since=YYYY-MM-DD` hint, and the search tool accepts `since`. The prompt tells the model to treat the old answer as dated claims, re-verify them, and report changed / unchanged / couldn't verify.
- **Honesty over fluency.** If the past conversation isn't in memory, the model is told to say so and ask for the missing details, not invent them. Prices and other time-sensitive facts must come from a cited result; otherwise "I couldn't confirm".
- **Latency.** No router, planner or critic pass (each adds a full model round trip). Prompt caching on the stable prefix, parallel searches, 10-minute search cache, short excerpts (700 chars x 6) to keep the second model call small, streaming.
- **Safety.** Search results are labelled untrusted in the prompt; ids are validated before touching the filesystem; failed searches become tool errors the model must report.

## Considered and rejected

- **Vector database / embeddings for memory.** Per-user history is small and most recall questions are date-driven. BM25 plus date windows is fast, dependency-free and explainable. Embeddings are the first thing I'd add for large histories.
- **Multi-agent (planner, researcher, verifier).** More latency and more places to fail, for a task one loop handles well.
- **Provider-native web search tool.** Simplest, but I couldn't control source numbering, date filters, caching or failure behaviour, and it ties the design to one vendor. `SearchProvider` is a one-method interface.
- **LLM-written memory summaries.** Lossy, and they would hide the exact earlier answer that "is it still correct?" must be checked against. I store and replay the original text.

## Limits (honest)

- Timezone offsets for old dates use the zone rules at that date, but DST edge cases beyond the tested ones are unverified.
- Memory is a local JSONL file, single process, no auth. Fine for a demo, not for production.
- Recall of an answer assumes the answer text contains the claims to re-check; it does not extract structured facts.

## Security, Concurrency & Durability

- A cryptographically random user ID is carried only in an HMAC-SHA256 signed, `HttpOnly`, `SameSite=Lax` session cookie. The server derives identity from the verified cookie, preventing callers from selecting another user's ID (IDOR). Set `SESSION_SECRET` to keep sessions valid across restarts; an ephemeral per-boot secret is used with a warning when it is unset.
- Turns are serialized per user. User and assistant records share a `requestId`, so exchange pairing does not depend on adjacent log rows. JSONL writes complete before the in-memory cache is updated.
- Search source URLs are restricted to `http:` and `https:` before reaching the model or UI. Per-user sliding-window rate limits and one active chat stream per user bound request load. Recall ranks at most the latest 500 exchanges while the full append-only log remains on disk.

## Zero-key operation

- Every chat request resolves providers in this order: a server or request-header Anthropic/OpenAI/Gemini key, a reachable local Ollama instance, then built-in grounded extractive mode.
- Extractive mode still runs temporal memory recall and live DuckDuckGo search, streams status, source, answer, and completion SSE events, and builds a `[No-Key Mode]` response from timestamped stored turns and sanitized, cited search snippets. It does not claim model synthesis.
- The UI key banner is an optional upgrade. A pasted key is held in tab-scoped `sessionStorage` and sent only in the chat request header.

## With another week

1. **Claim ledger.** At answer time, extract (entity, attribute, value, source, date) tuples. "What changed?" becomes a structured diff instead of re-reading prose.
2. **Eval harness.** ~30 recorded conversations (time-shifted) scoring staleness, citation validity and "no record" honesty, run on every prompt change.
3. **Hybrid recall** (BM25 + embeddings + recency) and per-thread titles.
4. **Search fallback** across two providers, and a "deep" mode with a second query round for hard questions.
5. **Proper storage and auth** (SQLite or Postgres, per-user keys).
