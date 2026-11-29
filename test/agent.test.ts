import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type Anthropic from "@anthropic-ai/sdk";
import { createLLM, runTurn, type AgentEvent, type LLM, type LLMParams } from "../src/agent.ts";
import { MemoryStore } from "../src/memory.ts";
import type { SearchProvider, SearchQuery } from "../src/search.ts";
import { encodeSseEvent } from "../src/sse.ts";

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
    assert.equal(encodeSseEvent({ type: "delta", text: "hello" }), 'event: delta\ndata: {"type":"delta","text":"hello"}\n\n');

    // second call carries tool results with numbered sources
    const toolResults = (calls[1]!.messages.at(-1)!.content as Anthropic.ToolResultBlockParam[]).map((b) => String(b.content));
    assert.ok(toolResults.some((c) => c.includes("[1]")) && toolResults.some((c) => c.includes("[2]")));
    const returnedIds = (calls[1]!.messages.at(-1)!.content as Anthropic.ToolResultBlockParam[]).map((b) => b.tool_use_id).sort();
    assert.deepEqual(returnedIds, ["t1", "t2"]);

    const saved = await memory.load("u1");
    assert.equal(saved.length, 2);
    assert.equal(saved[1]!.sources?.length, 2);
    assert.match(saved[1]!.sources![0]!.url, /pipedrive/);
    assert.match(saved[1]!.sources![1]!.url, /hubspot/);
    assert.deepEqual(saved[1]!.searches?.sort(), ["hubspot pricing", "pipedrive pricing"]);
  } finally {
    await cleanup();
  }
});

test("time-shifted benchmark recalls dated turns, searches for verification, and keeps only safe citations", async () => {
  const { memory, cleanup } = await setup();
  try {
    const seeded = [
      { id: "u-nov3", requestId: "nov3", ts: "2026-11-03T04:10:00Z", threadId: "seed-nov3", role: "user" as const, text: "Explain Postgres and MySQL for a small SaaS." },
      { id: "a-nov3", requestId: "nov3", ts: "2026-11-03T04:10:20Z", threadId: "seed-nov3", role: "assistant" as const, text: "Postgres is the safer default for a small SaaS." },
      { id: "u-mon", requestId: "mon", ts: "2026-11-23T05:35:00Z", threadId: "seed-mon", role: "user" as const, text: "We shortlisted HubSpot, Pipedrive, Zoho CRM, Freshsales, and Salesforce Starter." },
      { id: "a-mon", requestId: "mon", ts: "2026-11-23T05:35:20Z", threadId: "seed-mon", role: "assistant" as const, text: "Pipedrive is simple; HubSpot has a broad suite." },
      { id: "u-tue", requestId: "tue", ts: "2026-11-24T11:00:00Z", threadId: "seed-tue", role: "user" as const, text: "Which managed Postgres hosting should a small startup use?" },
      { id: "a-tue", requestId: "tue", ts: "2026-11-24T11:00:20Z", threadId: "seed-tue", role: "assistant" as const, text: "Neon and Supabase are quick to start; AWS RDS is conventional for AWS teams." },
    ];
    await memory.append("bench", seeded);
    const cases = [
      {
        message: "On Monday we shortlisted 5 CRM tools. Has any of them changed pricing since?",
        match: /HubSpot, Pipedrive/, timestamp: /Mon, 23 Nov 2026, 11:05/, since: "2026-11-23", queryTopic: "HubSpot",
        toolQueries: ["HubSpot pricing updates", "Pipedrive pricing updates", "Zoho CRM pricing updates", "Freshsales pricing updates", "Salesforce Starter pricing updates"],
        answer: "Monday shortlist check: HubSpot [1], Pipedrive [2], Zoho CRM [3], Freshsales [4], Salesforce Starter [5]. I couldn't confirm release changes across every plan.",
      },
      {
        message: "What did I ask you on 3 November? Is your answer still correct today?",
        match: /Postgres and MySQL/, timestamp: /Tue, 3 Nov 2026, 09:40/, since: "2026-11-03", queryTopic: "Postgres",
        toolQueries: ["Postgres and MySQL SaaS guidance current verification"],
        answer: 'You asked "Explain Postgres and MySQL for a small SaaS." on Tue, 3 Nov 2026, 09:40. I couldn\'t confirm whether every part of that earlier answer still holds today [1].',
      },
      {
        message: "Last Tuesday I asked you about Postgres hosting. Has any pricing changed since then?",
        match: /managed Postgres hosting/, timestamp: /Tue, 24 Nov 2026, 16:30/, since: "2026-11-24", queryTopic: "Postgres",
        toolQueries: ["managed Postgres hosting pricing changes since 2026-11-24"],
        answer: "For managed Postgres hosting, I couldn't confirm a pricing change since Tuesday from these sources [1].",
      },
    ];
    for (const [i, benchmark] of cases.entries()) {
      const searched: SearchQuery[] = [];
      const { llm, calls } = fakeLLM([
        () => msg(benchmark.toolQueries.map((query, j) => toolUse(`verify-${i}-${j}`, query, benchmark.since)), "tool_use"),
        (_p, onText) => (onText(benchmark.answer), msg([text(benchmark.answer)], "end_turn")),
      ]);
      const result = await runTurn({
        llm,
        search: { search: async (query) => {
          searched.push(query);
          return [
            { title: "Current official information", url: `https://example.com/${encodeURIComponent(query.query)}`, content: "Current details." },
            { title: "Unsafe", url: "javascript:alert(1)", content: "Must not become a citation." },
          ];
        } },
        memory,
        now: () => NOW,
        config: { model: "test", maxRounds: 3, maxTokens: 100 },
      }, { userId: "bench", threadId: `new-${i}`, message: benchmark.message, tz: TZ }, () => {});

      const context = calls[0]!.system.map((block) => block.text).join("\n");
      assert.match(context, benchmark.match);
      assert.match(context, benchmark.timestamp);
      assert.match(context, /I couldn't confirm/);
      assert.match(context, /Every number, price, date and claim taken from a search needs a citation/);
      assert.equal(searched.length, benchmark.toolQueries.length);
      assert.ok(searched.every((query) => query.since === benchmark.since));
      assert.ok(searched.every((query) => query.query.toLowerCase().includes(benchmark.queryTopic.toLowerCase())));
      assert.match(result, /I couldn't confirm/);
      if (i === 0) for (const tool of ["HubSpot", "Pipedrive", "Zoho CRM", "Freshsales", "Salesforce Starter"]) assert.match(result, new RegExp(tool));
      if (i === 1) {
        assert.match(result, /Explain Postgres and MySQL for a small SaaS/);
        assert.match(result, /Tue, 3 Nov 2026, 09:40/);
      }
      const savedAssistant = (await memory.thread("bench", `new-${i}`)).find((turn) => turn.role === "assistant")!;
      assert.ok(savedAssistant.sources?.length);
      assert.ok(savedAssistant.sources!.every((source) => /^https?:$/.test(new URL(source.url).protocol)));
      const toolResult = calls[1]!.messages.at(-1)!.content as Anthropic.ToolResultBlockParam[];
      assert.deepEqual(toolResult.map((entry) => entry.tool_use_id), benchmark.toolQueries.map((_, j) => `verify-${i}-${j}`));
    }
  } finally {
    await cleanup();
  }
});

test("Gemini keeps parallel calls with the same function name and returns each result", async () => {
  const requests: any[] = [];
  const fakeFetch = (async (_url: any, init: any) => {
    requests.push(JSON.parse(init.body));
    const payload = requests.length === 1
      ? { candidates: [{ content: { parts: [
        { functionCall: { name: "web_search", args: { query: "postgres pricing" } } },
        { functionCall: { name: "web_search", args: { query: "crm pricing" } } },
      ] } }] }
      : { candidates: [{ content: { parts: [{ text: "Both searches are complete." }] } }] };
    return new Response(`data: ${JSON.stringify(payload)}\n\n`, { headers: { "content-type": "text/event-stream" } });
  }) as unknown as typeof fetch;
  const llm = createLLM("gemini", "test-key", fakeFetch);
  const params = {
    model: "gemini-test", max_tokens: 100, system: [{ type: "text", text: "system" }],
    messages: [{ role: "user", content: "Compare current pricing." }],
    tools: [{ name: "web_search", description: "search", input_schema: { type: "object", properties: { query: { type: "string" } } } }],
  } as unknown as LLMParams;
  const first = await llm.stream(params, () => {});
  const calls = first.content.filter((block) => block.type === "tool_use");
  assert.equal(calls.length, 2);
  assert.notEqual(calls[0]!.id, calls[1]!.id);
  assert.deepEqual(calls.map((block: any) => block.input.query), ["postgres pricing", "crm pricing"]);

  const results = calls.map((block: any) => ({ type: "tool_result", tool_use_id: block.id, content: `result for ${block.input.query}` }));
  const followup = { ...params, messages: [...params.messages, { role: "assistant", content: first.content }, { role: "user", content: results }] } as unknown as LLMParams;
  await llm.stream(followup, () => {});
  const returned = requests[1]!.contents.flatMap((turn: any) => turn.parts ?? []).filter((part: any) => part.functionResponse);
  assert.equal(returned.length, 2);
  assert.deepEqual(returned.map((part: any) => part.functionResponse.id), calls.map((block) => block.id));
  assert.match(JSON.stringify(returned), /postgres pricing/);
  assert.match(JSON.stringify(returned), /crm pricing/);
});

test("OpenAI keeps parallel tool indexes and pairs every follow-up result by call ID", async () => {
  const requests: any[] = [];
  const fakeFetch = (async (_url: any, init: any) => {
    requests.push(JSON.parse(init.body));
    const event = requests.length === 1
      ? { choices: [{ delta: { tool_calls: [
        { index: 0, id: "call-postgres", type: "function", function: { name: "web_search", arguments: '{"query":"postgres pricing"}' } },
        { index: 1, id: "call-crm", type: "function", function: { name: "web_search", arguments: '{"query":"crm pricing"}' } },
      ] } }] }
      : { choices: [{ delta: { content: "Both searches are complete." } }] };
    return new Response(`data: ${JSON.stringify(event)}\n\ndata: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
  }) as unknown as typeof fetch;
  const llm = createLLM("openai", "test-key", fakeFetch);
  const params = {
    model: "openai-test", max_tokens: 100, system: [{ type: "text", text: "system" }],
    messages: [{ role: "user", content: "Compare current pricing." }],
    tools: [{ name: "web_search", description: "search", input_schema: { type: "object", properties: { query: { type: "string" } } } }],
  } as unknown as LLMParams;
  const first = await llm.stream(params, () => {});
  const calls = first.content.filter((block) => block.type === "tool_use");
  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((block: any) => block.id), ["call-postgres", "call-crm"]);

  const results = calls.map((block: any) => ({ type: "tool_result", tool_use_id: block.id, content: `result for ${block.input.query}` }));
  const followup = { ...params, messages: [...params.messages, { role: "assistant", content: first.content }, { role: "user", content: results }] } as unknown as LLMParams;
  await llm.stream(followup, () => {});
  const messages = requests[1]!.messages;
  const callsSent = messages.find((message: any) => message.role === "assistant").tool_calls;
  const resultsSent = messages.filter((message: any) => message.role === "tool");
  assert.equal(callsSent.length, 2);
  assert.deepEqual(resultsSent.map((message: any) => message.tool_call_id), ["call-postgres", "call-crm"]);
  assert.match(JSON.stringify(resultsSent), /postgres pricing/);
  assert.match(JSON.stringify(resultsSent), /crm pricing/);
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
