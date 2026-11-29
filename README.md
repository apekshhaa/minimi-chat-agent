# Chat agent with web search and time-aware memory

Built for the minimi hiring challenge. Read [DESIGN.md](./DESIGN.md) for how and why.

## Quickstart

```bash
git clone <repository-url> minimi-chat-agent
cd minimi-chat-agent && npm install && npm start
```

Open http://localhost:3000. `npm install && npm start` is playable immediately with zero API keys: DuckDuckGo provides live web search and the app's temporal memory provides recall. If Ollama is already running on `http://localhost:11434`, the app uses it automatically; otherwise it produces clearly tagged, cited extractive answers.

Add any of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` in the shell or `.env` to upgrade to full LLM synthesis. A temporary key can also be entered in the page; it is kept only in that browser tab's `sessionStorage` and sent in the request header, never written to disk.

Optional `.env` configuration (copy `.env.example` if needed):

```dotenv
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GEMINI_API_KEY=
TAVILY_API_KEY=
BRAVE_API_KEY=
```

## Memory

Browser sessions receive a signed cookie and cannot select another user's memory. Ask questions in one browser session, then refer back to earlier conversations in that session to exercise recall.

## Layout

| File | Job |
|---|---|
| `src/agent.ts` | Cloud/local LLM loop, no-key grounded answers, recall, parallel search, persist |
| `src/memory.ts` | Append-only log, date and lexical recall, memory rendering |
| `src/time.ts` | Timezone-safe date resolution ("last Tuesday" to a day window) |
| `src/search.ts` | Search tool, Tavily/Brave/DuckDuckGo providers, caching, URL validation, source numbering |
| `src/prompt.ts` | System prompt (stable, cached) and dynamic context |
| `src/server.ts` | Express + SSE streaming |
| `public/index.html` | Chat UI (no build step) |

## Test

```bash
npm test          # 26 tests: time, memory, search, agent loop (fake model, no keys needed)
npm run typecheck
```

## Config

`MODEL` (provider-appropriate default), `OLLAMA_MODEL`, `PORT`, `DATA_DIR`, `MAX_ROUNDS`, `SESSION_SECRET`, `RATE_LIMIT_MAX`, and `RATE_LIMIT_WINDOW_MS`. Search uses DuckDuckGo when neither search API key is set. See `.env.example`.
