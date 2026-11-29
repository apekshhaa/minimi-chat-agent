import Anthropic from "@anthropic-ai/sdk";
import { randomUUID } from "node:crypto";
import { MAX_RECALL_EXCHANGES, MemoryStore, recall, renderMemory, toExchanges, withUserLock, type SourceRef } from "./memory.ts";
import { INSTRUCTIONS, dynamicContext } from "./prompt.ts";
import { SEARCH_TOOL, SourceRegistry, formatResults, type SearchProvider } from "./search.ts";
import { formatDay } from "./time.ts";

/**
 * One agent loop, no router, no planner:
 *   harness: recall memory -> build context (time + memory) -> loop { model -> parallel tool calls -> results } -> persist
 * The model decides whether to search. Everything that must be deterministic (time, memory lookup,
 * source numbering, limits) is done in code around it.
 */

export interface LLMParams {
  model: string;
  max_tokens: number;
  system: Anthropic.TextBlockParam[];
  messages: Anthropic.MessageParam[];
  tools: Anthropic.Tool[];
  tool_choice?: Anthropic.ToolChoice;
}

export interface LLM {
  stream(params: LLMParams, onText: (t: string) => void, signal?: AbortSignal): Promise<Anthropic.Message>;
}

export function anthropicLLM(client: Anthropic): LLM {
  return {
    async stream(params, onText, signal) {
      const s = client.messages.stream(params, { signal });
      s.on("text", onText);
      return s.finalMessage();
    },
  };
}

type LLMProvider = "anthropic" | "openai" | "gemini";

async function eachSseJson(response: Response, visit: (value: any) => void): Promise<void> {
  if (!response.ok || !response.body) throw new Error(`LLM provider returned ${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      const raw = line.slice(5).trim();
      if (!raw || raw === "[DONE]") continue;
      try { visit(JSON.parse(raw)); } catch { /* Ignore non-JSON SSE keepalives. */ }
    }
    if (done) break;
  }
  if (buffer.startsWith("data:")) {
    try { visit(JSON.parse(buffer.slice(5).trim())); } catch { /* Ignore incomplete final event. */ }
  }
}

function openAILLM(apiKey: string, fetchImpl: typeof fetch = fetch): LLM {
  return {
    async stream(params, onText, signal) {
      const toolNames = new Map<string, string>();
      const messages: any[] = [{ role: "system", content: params.system.map((b) => b.text).join("\n\n") }];
      for (const message of params.messages as any[]) {
        const blocks = Array.isArray(message.content) ? message.content : [{ type: "text", text: message.content }];
        if (message.role === "assistant") {
          const text = blocks.filter((b: any) => b.type === "text").map((b: any) => b.text).join("");
          const toolCalls = blocks.filter((b: any) => b.type === "tool_use").map((b: any) => {
            toolNames.set(b.id, b.name);
            return { id: b.id, type: "function", function: { name: b.name, arguments: JSON.stringify(b.input ?? {}) } };
          });
          messages.push({ role: "assistant", content: text || null, ...(toolCalls.length ? { tool_calls: toolCalls } : {}) });
        } else {
          for (const block of blocks) {
            if (block.type === "tool_result") messages.push({ role: "tool", tool_call_id: block.tool_use_id, content: typeof block.content === "string" ? block.content : JSON.stringify(block.content) });
            else if (block.type === "text") messages.push({ role: "user", content: block.text });
          }
        }
      }
      const tools = params.tools.map((tool: any) => ({ type: "function", function: { name: tool.name, description: tool.description, parameters: tool.input_schema } }));
      const response = await fetchImpl("https://api.openai.com/v1/chat/completions", {
        method: "POST", headers: { authorization: `Bearer ${apiKey}`, "content-type": "application/json" },
        body: JSON.stringify({ model: params.model, messages, tools, stream: true, ...(params.tool_choice?.type === "none" ? { tool_choice: "none" } : {}) }), signal,
      });
      let text = "";
      const toolCalls = new Map<number, { id: string; name: string; args: string }>();
      await eachSseJson(response, (chunk) => {
        const delta = chunk.choices?.[0]?.delta;
        if (delta?.content) { text += delta.content; onText(delta.content); }
        for (const call of delta?.tool_calls ?? []) {
          const entry = toolCalls.get(call.index) ?? { id: "", name: "", args: "" };
          entry.id += call.id ?? "";
          entry.name += call.function?.name ?? "";
          entry.args += call.function?.arguments ?? "";
          toolCalls.set(call.index, entry);
        }
      });
      const content: any[] = text ? [{ type: "text", text }] : [];
      for (const call of toolCalls.values()) {
        let input: unknown = {};
        try { input = JSON.parse(call.args || "{}"); } catch { input = {}; }
        content.push({ type: "tool_use", id: call.id, name: call.name, input });
      }
      return { content, stop_reason: toolCalls.size ? "tool_use" : "end_turn" } as unknown as Anthropic.Message;
    },
  };
}

function geminiLLM(apiKey: string, fetchImpl: typeof fetch = fetch): LLM {
  return {
    async stream(params, onText, signal) {
      const functionNames = new Map<string, string>();
      const contents: any[] = [];
      for (const message of params.messages as any[]) {
        const blocks = Array.isArray(message.content) ? message.content : [{ type: "text", text: message.content }];
        const parts: any[] = [];
        if (message.role === "assistant") {
          for (const block of blocks) {
            if (block.type === "text") parts.push({ text: block.text });
            if (block.type === "tool_use") {
              functionNames.set(block.id, block.name);
              parts.push({ functionCall: { name: block.name, args: block.input ?? {} } });
            }
          }
          contents.push({ role: "model", parts });
        } else {
          for (const block of blocks) {
            if (block.type === "text") parts.push({ text: block.text });
            if (block.type === "tool_result") {
              const name = functionNames.get(block.tool_use_id) ?? "web_search";
              parts.push({ functionResponse: { name, response: { result: typeof block.content === "string" ? block.content : JSON.stringify(block.content) } } });
            }
          }
          contents.push({ role: "user", parts });
        }
      }
      const declarations = params.tools.map((tool: any) => ({ name: tool.name, description: tool.description, parameters: tool.input_schema }));
      const model = encodeURIComponent(params.model);
      const response = await fetchImpl(`https://generativelanguage.googleapis.com/v1beta/models/${model}:streamGenerateContent?alt=sse`, {
        method: "POST", headers: { "content-type": "application/json", "x-goog-api-key": apiKey },
        body: JSON.stringify({
          systemInstruction: { parts: params.system.map((b) => ({ text: b.text })) },
          contents,
          tools: [{ functionDeclarations: declarations }],
          ...(params.tool_choice?.type === "none" ? { toolConfig: { functionCallingConfig: { mode: "NONE" } } } : {}),
          generationConfig: { maxOutputTokens: params.max_tokens },
        }), signal,
      });
      let text = "";
      const calls = new Map<string, { name: string; args: Record<string, unknown> }>();
      await eachSseJson(response, (chunk) => {
        for (const part of chunk.candidates?.[0]?.content?.parts ?? []) {
          if (part.text) { text += part.text; onText(part.text); }
          if (part.functionCall?.name) {
            const name = part.functionCall.name;
            const old = calls.get(name) ?? { name, args: {} };
            Object.assign(old.args, part.functionCall.args ?? {});
            calls.set(name, old);
          }
        }
      });
      const content: any[] = text ? [{ type: "text", text }] : [];
      for (const call of calls.values()) content.push({ type: "tool_use", id: randomUUID(), name: call.name, input: call.args });
      return { content, stop_reason: calls.size ? "tool_use" : "end_turn" } as unknown as Anthropic.Message;
    },
  };
}

export function createLLM(provider: LLMProvider, apiKey: string, fetchImpl?: typeof fetch): LLM {
  if (provider === "openai") return openAILLM(apiKey, fetchImpl);
  if (provider === "gemini") return geminiLLM(apiKey, fetchImpl);
  return anthropicLLM(new Anthropic({ apiKey }));
}

export type AgentEvent =
  | { type: "status"; text: string }
  | { type: "delta"; text: string }
  | { type: "sources"; sources: SourceRef[] }
  | { type: "done"; ms: number }
  | { type: "error"; message: string };

export interface AgentDeps {
  llm: LLM;
  search: SearchProvider;
  memory: MemoryStore;
  now?: () => Date;
  config: { model: string; maxRounds: number; maxTokens: number };
}

export interface TurnInput {
  userId: string;
  threadId: string;
  message: string;
  tz: string;
  signal?: AbortSignal;
  llm?: LLM;
}

const HISTORY_TURNS = 8; // exchanges from the current thread sent back to the model
const HISTORY_CHARS = 4000;

export async function runTurn(deps: AgentDeps, input: TurnInput, emit: (e: AgentEvent) => void): Promise<string> {
  return withUserLock(input.userId, () => runTurnLocked(deps, input, emit));
}

async function runTurnLocked(deps: AgentDeps, input: TurnInput, emit: (e: AgentEvent) => void): Promise<string> {
  const started = Date.now();
  const now = deps.now?.() ?? new Date();
  const { userId, threadId, message, tz, signal } = input;

  // 1. Memory recall (deterministic, before the model runs).
  const turns = await deps.memory.load(userId);
  const exchanges = toExchanges(turns, MAX_RECALL_EXCHANGES);
  const rec = recall({ exchanges, message, now, tz, currentThreadId: threadId });
  const memoryBlock = renderMemory(rec, tz);
  if (rec.reason !== "none") {
    emit({
      type: "status",
      text: rec.exchanges.length
        ? `Recalled ${rec.exchanges.length} earlier exchange${rec.exchanges.length > 1 ? "s" : ""}${
            rec.windows.length ? ` from ${rec.windows.map((w) => w.label).join(", ")}` : ""
          }`
        : `No stored conversation found${rec.windows.length ? ` for ${rec.windows.map((w) => w.label).join(", ")}` : ""}`,
    });
  }

  // 2. Current thread as ordinary chat history.
  const history: Anthropic.MessageParam[] = [];
  for (const e of exchanges.filter((x) => x.threadId === threadId).slice(-HISTORY_TURNS)) {
    if (!e.assistant) continue;
    history.push({ role: "user", content: e.user.text });
    history.push({ role: "assistant", content: e.assistant.text.slice(0, HISTORY_CHARS) });
  }
  const messages: Anthropic.MessageParam[] = [...history, { role: "user", content: message }];

  const requestId = randomUUID();
  await deps.memory.append(userId, [
    { id: randomUUID(), requestId, ts: now.toISOString(), threadId, role: "user", text: message },
  ]);

  // 3. Agent loop.
  const system: Anthropic.TextBlockParam[] = [
    { type: "text", text: INSTRUCTIONS, cache_control: { type: "ephemeral" } },
    { type: "text", text: dynamicContext(now, tz, memoryBlock) },
  ];
  const registry = new SourceRegistry();
  const searches: string[] = [];
  let answer = "";

  for (let round = 0; round < deps.config.maxRounds; round++) {
    const lastRound = round === deps.config.maxRounds - 1;
    if (round > 0 && answer && !answer.endsWith("\n")) {
      answer += "\n\n";
      emit({ type: "delta", text: "\n\n" });
    }
    const res = await (input.llm ?? deps.llm).stream(
      {
        model: deps.config.model,
        max_tokens: deps.config.maxTokens,
        system,
        messages,
        tools: [SEARCH_TOOL],
        ...(lastRound ? { tool_choice: { type: "none" as const } } : {}),
      },
      (t) => {
        answer += t;
        emit({ type: "delta", text: t });
      },
      signal,
    );

    const toolUses = res.content.filter((b): b is Anthropic.ToolUseBlock => b.type === "tool_use");
    if (res.stop_reason !== "tool_use" || !toolUses.length) break;

    messages.push({ role: "assistant", content: res.content });
    const results = await Promise.all(
      toolUses.map(async (tu): Promise<Anthropic.ToolResultBlockParam> => {
        const inp = (tu.input ?? {}) as { query?: unknown; since?: unknown; topic?: unknown };
        const query = typeof inp.query === "string" ? inp.query.trim().slice(0, 300) : "";
        if (tu.name !== "web_search" || !query) {
          return { type: "tool_result", tool_use_id: tu.id, is_error: true, content: "Invalid tool call. Use web_search with a non-empty query." };
        }
        const q = {
          query,
          since: typeof inp.since === "string" ? inp.since : undefined,
          topic: inp.topic === "news" ? ("news" as const) : ("general" as const),
        };
        searches.push(q.query);
        emit({ type: "status", text: `Searching: ${q.query}` });
        try {
          const hits = await deps.search.search(q, signal);
          return { type: "tool_result", tool_use_id: tu.id, content: formatResults(q, hits, registry) };
        } catch (e: any) {
          if (signal?.aborted) throw e;
          return {
            type: "tool_result",
            tool_use_id: tu.id,
            is_error: true,
            content: `Search failed (${e?.message ?? "unknown error"}). Tell the user you could not verify this rather than guessing.`,
          };
        }
      }),
    );
    messages.push({ role: "user", content: results });
    if (registry.list.length) emit({ type: "sources", sources: registry.list });
  }

  if (!answer.trim()) {
    emit({ type: "error", message: "The model returned no answer. Please try again." });
    return "";
  }

  if (registry.list.length) emit({ type: "sources", sources: registry.list });
  await deps.memory.append(userId, [
    {
      id: randomUUID(),
      requestId,
      ts: (deps.now?.() ?? new Date()).toISOString(),
      threadId,
      role: "assistant",
      text: answer,
      sources: registry.list,
      searches,
    },
  ]);
  emit({ type: "done", ms: Date.now() - started });
  return answer;
}

export { formatDay };
