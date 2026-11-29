# Chat agent with web search and temporal memory

Built for the minimi hiring challenge. Read [DESIGN.md](./DESIGN.md) for how and why.

## Quickstart

```bash
git clone <repository-url> minimi-chat-agent
cd minimi-chat-agent
npm install
# Copy .env.example to .env using your file manager, set one LLM API key, then:
npm start
```

Startup fails fast with setup instructions if no key is configured. If more than one is set, Anthropic, then OpenAI, then Gemini is selected.

Open http://localhost:3000. Web search uses Tavily or Brave when configured; if neither is configured, or the selected search API fails, it falls back to keyless DuckDuckGo.

Optional `.env` configuration (copy `.env.example` if needed):

```dotenv
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GEMINI_API_KEY=
TAVILY_API_KEY=
BRAVE_API_KEY=
```

## Memory

Browser sessions receive a signed cookie and cannot select another user's memory. A normal `npm run dev` starts with empty memory. Seeding is opt-in: run `npm run seed` before opening the app to write ignored `data/seed.jsonl`. Each new signed browser session gets a private copy in its own history file, and the page shows **Demo seed history loaded (from `npm run seed`)** when that happens. Later writes stay private to that session. Existing sessions with a history file are not reseeded; use a fresh private browser session to try newly generated seed data. The seed file and session histories are local-only and are not committed.

## Layout

| File | Job |
|---|---|
| `src/agent.ts` | Provider adapters, LLM loop, temporal recall, parallel search, persistence |
| `src/memory.ts` | Append-only log, date and lexical recall, memory rendering |
| `src/time.ts` | Timezone-safe date resolution ("last Tuesday" to a day window) |
| `src/search.ts` | Search tool, Tavily/Brave with DuckDuckGo failover, URL validation, source numbering |
| `src/prompt.ts` | System prompt (stable, cached) and dynamic context |
| `src/server.ts` | Express + SSE streaming |
| `public/index.html` | Chat UI (no build step) |

## Test

```bash
npm test          # built-in node:test suite (fake model and search; no paid API calls)
npm run typecheck
```

## Config

`MODEL` (provider-appropriate default), `PORT`, `DATA_DIR`, `MAX_ROUNDS`, `SESSION_SECRET`, `RATE_LIMIT_MAX`, and `RATE_LIMIT_WINDOW_MS`. See `.env.example` for model and search key configuration.
