import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type Anthropic from "@anthropic-ai/sdk";
import { runTurn, type AgentEvent, type LLM, type LLMParams } from "../src/agent.ts";
import { MemoryStore } from "../src/memory.ts";
import type { SearchProvider, SearchQuery } from "../src/search.ts";

const NOW = new Date("2026-11-29T11:47:00Z");
const TZ = "Asia/Kolkata";

const toolUse = (id: string, query: string, since?: string) =>
  ({ type: "tool_use", id, name: "web_search", input: { query, since } }) as Anthropic.ToolUseBlock;
const text = (t: string) => ({ type: "text", text: t }) as Anthropic.TextBlock;
const msg = (content: Anthropic.ContentBlock[], stop: "tool_use" | "end_turn") =>
  ({ content, stop_reason: stop }) as unknown as Anthropic.Message;

function fakeLLM(script: Array<(p: LLMParams, onText: (t: string) => void) => Anthropic.Message>) {
  const calls: LLMParams[] = [];
  const llm: LLM = {
    async stream(params, onText) {
      calls.push(JSON.parse(JSON.stringify(params)));
      const step = script[calls.length - 1];
      if (!step) throw new Error("unexpected extra LLM call");
      return step(params, onText);
    },
  };
  return { llm, calls };
}

async function setup() {
  const dir = await mkdtemp(path.join(tmpdir(), "agent-"));
  return { dir, memory: new MemoryStore(dir), cleanup: () => rm(dir, { recursive: true, force: true }) };
}

test("runs two searches in parallel, numbers sources, streams text, persists the turn", async () => {
  const { memory, cleanup } = await setup();
  try {
    const started: string[] = [];
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const search: SearchProvider = {
      async search(q: SearchQuery) {
        started.push(q.query);
        if (started.length === 2) release(); // both must be in flight before either finishes
        await gate;
        return [{ title: `Result for ${q.query}`, url: `https://example.com/${encodeURIComponent(q.query)}`, content: "c", published: "2026-11-25" }];
      },
    };
    const { llm, calls } = fakeLLM([
      () => msg([toolUse("t1", "pipedrive pricing"), toolUse("t2", "hubspot pricing")], "tool_use"),
      (_p, onText) => {
        onText("Pipedrive [1] and HubSpot [2] are unchanged.");
        return msg([text("Pipedrive [1] and HubSpot [2] are unchanged.")], "end_turn");
      },
    ]);
    const events: AgentEvent[] = [];
    const out = await runTurn(
      { llm, search, memory, now: () => NOW, config: { model: "m", maxRounds: 4, maxTokens: 100 } },
      { userId: "u1", threadId: "t1", message: "compare pricing", tz: TZ },
      (e) => events.push(e),
    );
    assert.deepEqual(started.sort(), ["hubspot pricing", "pipedrive pricing"]);
    assert.match(out, /unchanged/);
    assert.ok(events.some((e) => e.type === "status" && /Searching: pipedrive pricing/.test(e.text)));
    assert.ok(events.some((e) => e.type === "delta"));
    assert.equal(events.at(-1)?.type, "done");

    // second call carries tool results with numbered sources
    const toolResults = (calls[1]!.messages.at(-1)!.content as Anthropic.ToolResultBlockParam[]).map((b) => String(b.content));
    assert.ok(toolResults.some((c) => c.includes("[1]")) && toolResults.some((c) => c.includes("[2]")));

    const saved = await memory.load("u1");
    assert.equal(saved.length, 2);
    assert.equal(saved[1]!.sources?.length, 2);
    assert.deepEqual(saved[1]!.searches?.sort(), ["hubspot pricing", "pipedrive pricing"]);
  } finally {
    await cleanup();
  }
});

test("injects current time and recalled memory into the model context", async () => {
  const { memory, cleanup } = await setup();
  try {
    await memory.append("u2", [
      { id: "1", requestId: "r1", ts: "2026-11-24T11:00:00Z", threadId: "old", role: "user", text: "Which managed Postgres hosting for a startup?" },
      { id: "2", requestId: "r1", ts: "2026-11-24T11:00:20Z", threadId: "old", role: "assistant", text: "Neon, Supabase, RDS.", searches: ["pg hosting"] },
    ]);
    const { llm, calls } = fakeLLM([(_p, onText) => (onText("ok"), msg([text("ok")], "end_turn"))]);
    const events: AgentEvent[] = [];
    await runTurn(
      { llm, search: { search: async () => [] }, memory, now: () => NOW, config: { model: "m", maxRounds: 4, maxTokens: 100 } },
      { userId: "u2", threadId: "new", message: "Last Tuesday I asked you about Postgres hosting. Has any pricing changed since then?", tz: TZ },
      (e) => events.push(e),
    );
    const sys = calls[0]!.system.map((b) => b.text).join("\n");
    assert.match(sys, /Sunday, 29 November 2026/);
    assert.match(sys, /<memory>/);
    assert.match(sys, /Neon, Supabase, RDS/);
    assert.match(sys, /since=2026-11-24/);
    assert.ok(events.some((e) => e.type === "status" && /Recalled 1 earlier exchange/.test(e.text)));
    assert.equal(calls[0]!.system[0]!.cache_control?.type, "ephemeral"); // stable prefix is cacheable
  } finally {
    await cleanup();
  }
});

test("a failed search is reported to the model as an error, not thrown", async () => {
  const { memory, cleanup } = await setup();
  try {
    const { llm, calls } = fakeLLM([
      () => msg([toolUse("t1", "anything")], "tool_use"),
      (_p, onText) => (onText("I couldn't verify that."), msg([text("I couldn't verify that.")], "end_turn")),
    ]);
    const out = await runTurn(
      { llm, search: { search: async () => { throw new Error("boom"); } }, memory, now: () => NOW, config: { model: "m", maxRounds: 4, maxTokens: 100 } },
      { userId: "u3", threadId: "t", message: "latest news?", tz: TZ },
      () => {},
    );
    assert.match(out, /couldn't verify/);
    const tr = (calls[1]!.messages.at(-1)!.content as Anthropic.ToolResultBlockParam[])[0]!;
    assert.equal(tr.is_error, true);
    assert.match(String(tr.content), /Search failed \(boom\)/);
  } finally {
    await cleanup();
  }
});

test("the last allowed round forces a text answer (tool_choice none)", async () => {
  const { memory, cleanup } = await setup();
  try {
    const { llm, calls } = fakeLLM([
      () => msg([toolUse("t1", "q1")], "tool_use"),
      (_p, onText) => (onText("final"), msg([text("final")], "end_turn")),
    ]);
    await runTurn(
      { llm, search: { search: async () => [] }, memory, now: () => NOW, config: { model: "m", maxRounds: 2, maxTokens: 100 } },
      { userId: "u4", threadId: "t", message: "hi", tz: TZ },
      () => {},
    );
    assert.equal(calls[0]!.tool_choice, undefined);
    assert.deepEqual(calls[1]!.tool_choice, { type: "none" });
  } finally {
    await cleanup();
  }
});

test("thread history is sent back so follow-ups have context", async () => {
  const { memory, cleanup } = await setup();
  try {
    const { llm, calls } = fakeLLM([
      (_p, onText) => (onText("A1"), msg([text("A1")], "end_turn")),
      (_p, onText) => (onText("A2"), msg([text("A2")], "end_turn")),
    ]);
    const deps = { llm, search: { search: async () => [] }, memory, now: () => NOW, config: { model: "m", maxRounds: 4, maxTokens: 100 } };
    await runTurn(deps, { userId: "u5", threadId: "t", message: "first question", tz: TZ }, () => {});
    await runTurn(deps, { userId: "u5", threadId: "t", message: "and a follow up", tz: TZ }, () => {});
    const roles = calls[1]!.messages.map((m) => m.role);
    assert.deepEqual(roles, ["user", "assistant", "user"]);
  } finally {
    await cleanup();
  }
});
