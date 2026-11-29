import "dotenv/config";
import express from "express";
import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createLLM, createOllamaLLM, runGroundedTurn, runTurn, type AgentEvent, type LLM } from "./agent.ts";
import { MemoryStore, isSafeId } from "./memory.ts";
import { createSearchProvider } from "./search.ts";
import { validTimeZone } from "./time.ts";

const PORT = Number(process.env.PORT ?? 3000);
const serverProvider = process.env.ANTHROPIC_API_KEY ? "anthropic"
  : process.env.OPENAI_API_KEY ? "openai"
  : process.env.GEMINI_API_KEY ? "gemini" : "anthropic";
const serverApiKey = process.env.ANTHROPIC_API_KEY || process.env.OPENAI_API_KEY || process.env.GEMINI_API_KEY || "";
const MODEL = process.env.MODEL || (serverProvider === "openai" ? "gpt-4o-mini" : serverProvider === "gemini" ? "gemini-3.8-flash" : "claude-sonnet-5-5");
const DATA_DIR = path.resolve(process.env.DATA_DIR || "./data");
const MAX_ROUNDS = Math.max(2, Number(process.env.MAX_ROUNDS ?? 4));
const MAX_MESSAGE_CHARS = 4000;
const OLLAMA_MODEL = process.env.OLLAMA_MODEL;
const SESSION_COOKIE = "minimi_session";
const SESSION_SECRET = process.env.SESSION_SECRET || randomBytes(32).toString("hex");
if (!process.env.SESSION_SECRET) console.warn("SESSION_SECRET is unset; sessions will be invalidated when the server restarts.");
const RATE_LIMIT_MAX = positiveInt(process.env.RATE_LIMIT_MAX, 15);
const RATE_LIMIT_WINDOW_MS = positiveInt(process.env.RATE_LIMIT_WINDOW_MS, 60_000);
const activeUsers = new Set<string>();
const requestTimes = new Map<string, number[]>();

function positiveInt(raw: string | undefined, fallback: number): number {
  const value = Number(raw);
  return Number.isSafeInteger(value) && value > 0 ? value : fallback;
}

function signSession(userId: string): string {
  return createHmac("sha256", SESSION_SECRET).update(userId).digest("hex");
}

function sessionUser(req: express.Request, res: express.Response): string {
  const rawCookie = req.headers.cookie?.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${SESSION_COOKIE}=`));
  const value = rawCookie?.slice(SESSION_COOKIE.length + 1);
  const splitAt = value?.lastIndexOf(".") ?? -1;
  if (value && splitAt > 0) {
    const userId = value.slice(0, splitAt);
    const signature = value.slice(splitAt + 1);
    const expected = Buffer.from(signSession(userId), "hex");
    const actual = /^[a-f0-9]{64}$/i.test(signature) ? Buffer.from(signature, "hex") : Buffer.alloc(0);
    if (/^[a-f0-9]{32}$/.test(userId) && actual.length === expected.length && timingSafeEqual(actual, expected)) return userId;
  }
  const userId = randomBytes(16).toString("hex");
  const secure = req.secure || process.env.NODE_ENV === "production" ? "; Secure" : "";
  res.append("Set-Cookie", `${SESSION_COOKIE}=${userId}.${signSession(userId)}; HttpOnly; SameSite=Lax; Path=/${secure}`);
  return userId;
}

function rateLimit(userId: string, res: express.Response): boolean {
  const now = Date.now();
  const recent = (requestTimes.get(userId) ?? []).filter((at) => now - at < RATE_LIMIT_WINDOW_MS);
  if (recent.length >= RATE_LIMIT_MAX) {
    requestTimes.set(userId, recent);
    res.setHeader("Retry-After", String(Math.max(1, Math.ceil((recent[0]! + RATE_LIMIT_WINDOW_MS - now) / 1000))));
    res.status(429).json({ error: "rate limit exceeded" });
    return false;
  }
  recent.push(now);
  requestTimes.set(userId, recent);
  return true;
}

const hasServerKey = !!serverApiKey;
const searchMode = process.env.TAVILY_API_KEY || process.env.BRAVE_API_KEY ? "api" : "keyless";
if (!hasServerKey) console.warn("No server LLM key found. Add one in the page for this tab or configure ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY.");

const memory = new MemoryStore(DATA_DIR);
const deps = {
  llm: createLLM(serverProvider, serverApiKey || "missing"),
  search: createSearchProvider(),
  memory,
  config: { model: MODEL, maxRounds: MAX_ROUNDS, maxTokens: 2000 },
};

async function availableOllamaModel(): Promise<string | null> {
  try {
    const response = await fetch("http://localhost:11434/api/tags", { signal: AbortSignal.timeout(1200) });
    if (!response.ok) return null;
    const json: any = await response.json();
    const first = json.models?.[0]?.name;
    return OLLAMA_MODEL || (typeof first === "string" ? first : null);
  } catch { return null; }
}

const app = express();
app.use(express.json({ limit: "50kb" }));
app.use(express.static(path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "public")));

app.get("/api/health", (_req, res) => {
  res.json({ ok: true, model: MODEL, keys: { anthropic: !!process.env.ANTHROPIC_API_KEY, tavily: !!process.env.TAVILY_API_KEY } });
});

app.get("/api/config", async (_req, res) => {
  const localModel = hasServerKey ? null : await availableOllamaModel();
  res.json({ hasServerKey, searchMode, runtimeMode: hasServerKey ? "cloud" : localModel ? "ollama" : "extractive" });
});

app.get("/api/thread", async (req, res) => {
  const userId = sessionUser(req, res);
  const { threadId } = req.query;
  if (!isSafeId(threadId)) return void res.status(400).json({ error: "bad thread id" });
  const requested = Number(req.query.limit ?? 50);
  const limit = Number.isFinite(requested) ? Math.min(200, Math.max(1, Math.floor(requested))) : 50;
  const turns = await memory.thread(userId, threadId);
  const recent = turns.slice(-limit);
  res.json({ turns: recent.map((t) => ({ role: t.role, text: t.text, ts: t.ts, sources: t.sources ?? [] })), hasMore: turns.length > recent.length });
});

app.post("/api/chat", async (req, res) => {
  const userId = sessionUser(req, res);
  const { threadId, message, tz } = req.body ?? {};
  if (!isSafeId(threadId)) return void res.status(400).json({ error: "bad thread id" });
  if (typeof message !== "string" || !message.trim() || message.length > MAX_MESSAGE_CHARS)
    return void res.status(400).json({ error: `message must be 1-${MAX_MESSAGE_CHARS} characters` });
  const headerKey = req.get("X-LLM-Api-Key")?.trim();
  const headerProvider = req.get("X-LLM-Provider")?.trim().toLowerCase();
  const provider = headerKey ? headerProvider : serverProvider;
  if (headerKey && headerKey.length > 512) return void res.status(400).json({ error: "API key is too long" });
  if (headerKey && !["anthropic", "openai", "gemini"].includes(provider ?? ""))
    return void res.status(400).json({ error: "Choose Anthropic, OpenAI, or Gemini for this key" });
  if (activeUsers.has(userId)) return void res.status(429).json({ error: "a chat request is already in progress" });
  if (!rateLimit(userId, res)) return;
  activeUsers.add(userId);

  res.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache, no-transform",
    connection: "keep-alive",
    "x-accel-buffering": "no",
  });
  const send = (e: AgentEvent) => {
    if (!res.writableEnded) res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
  };

  const ac = new AbortController();
  res.on("close", () => ac.abort());

  try {
    let selectedLLM: LLM | undefined;
    if (headerKey) selectedLLM = createLLM(provider as "anthropic" | "openai" | "gemini", headerKey);
    else if (hasServerKey) selectedLLM = deps.llm;
    else {
      const localModel = await availableOllamaModel();
      if (localModel) selectedLLM = createOllamaLLM(localModel);
    }
    const input = { userId, threadId, message: message.trim(), tz: validTimeZone(tz) ? tz : "UTC", signal: ac.signal };
    if (selectedLLM) await runTurn(deps, { ...input, llm: selectedLLM }, send);
    else await runGroundedTurn(deps, input, send);
  } catch (e: any) {
    if (!ac.signal.aborted) {
      console.error("turn failed:", e?.message ?? e);
      const msg = /api[_ -]?key|authentication|401/i.test(String(e?.message))
        ? "The selected LLM API key is missing or invalid. Check the configured key or the temporary key provider."
        : "Something went wrong while answering. Please try again.";
      send({ type: "error", message: msg });
    }
  } finally {
    activeUsers.delete(userId);
    res.end();
  }
});

app.listen(PORT, () => console.log(`\n  Chat agent running at http://localhost:${PORT}  (model: ${MODEL})\n`));
