import test from "node:test";
import assert from "node:assert/strict";
import { createSearchProvider, SourceRegistry, TavilySearch, formatResults } from "../src/search.ts";

const okResponse = (results: unknown[]) =>
  new Response(JSON.stringify({ results }), { status: 200, headers: { "content-type": "application/json" } });

test("maps Tavily results, sends since as start_date, and caches repeats", async () => {
  let calls = 0;
  let body: any;
  const fake = (async (_u: any, init: any) => {
    calls++;
    body = JSON.parse(init.body);
    return okResponse([{ title: "Pricing", url: "https://x.com/p", content: "  $10   per seat ", published_date: "2026-11-20T00:00:00Z" }]);
  }) as unknown as typeof fetch;
  const s = new TavilySearch("k", fake);
  const a = await s.search({ query: "x pricing", since: "2026-11-23", topic: "news" });
  await s.search({ query: "X pricing", since: "2026-11-23", topic: "news" });
  assert.equal(calls, 1);
  assert.equal(body.start_date, "2026-11-23");
  assert.equal(body.topic, "news");
  assert.deepEqual(a[0], { title: "Pricing", url: "https://x.com/p", content: "$10 per seat", published: "2026-11-20" });
});

test("retries once on a 5xx, then succeeds", async () => {
  let calls = 0;
  const fake = (async () => (++calls === 1 ? new Response("err", { status: 503 }) : okResponse([]))) as unknown as typeof fetch;
  const hits = await new TavilySearch("k", fake).search({ query: "retry me" });
  assert.equal(calls, 2);
  assert.deepEqual(hits, []);
});

test("does not retry a 401", async () => {
  let calls = 0;
  const fake = (async () => (calls++, new Response("no", { status: 401 }))) as unknown as typeof fetch;
  await assert.rejects(() => new TavilySearch("bad", fake).search({ query: "q" }));
  assert.equal(calls, 1);
});

test("falls back from a failing keyed provider to DuckDuckGo", async () => {
  const calls: string[] = [];
  const fake = (async (input: any) => {
    const url = String(input);
    calls.push(url);
    if (url.includes("api.tavily.com")) return new Response("provider unavailable", { status: 503 });
    return new Response('<div class="result"><div><a class="result__a" href="https://example.com/page">Example</a><a class="result__snippet">A useful snippet.</a></div></div>', { status: 200 });
  }) as unknown as typeof fetch;
  const provider = createSearchProvider({ TAVILY_API_KEY: "test" }, fake);
  const results = await provider.search({ query: "example" });
  assert.equal(calls.length, 3); // two Tavily attempts, then DuckDuckGo
  assert.equal(results[0]?.url, "https://example.com/page");
  assert.equal(results[0]?.content, "A useful snippet.");
});

test("source numbers stay stable across searches and dedupe by URL", () => {
  const reg = new SourceRegistry();
  const a = formatResults({ query: "a" }, [{ title: "A", url: "https://a.com/1", content: "aa" }, { title: "B", url: "https://b.com/1", content: "bb", published: "2026-11-01" }], reg);
  const b = formatResults({ query: "b", since: "2026-11-23" }, [{ title: "B again", url: "https://b.com/1", content: "bb" }, { title: "C", url: "https://c.com/1", content: "cc" }], reg);
  assert.match(a, /\[1\] A \| a\.com \| published: date unknown/);
  assert.match(a, /\[2\] B \| b\.com \| published: 2026-11-01/);
  assert.match(b, /\[2\] B again/);
  assert.match(b, /\[3\] C/);
  assert.match(b, /results since 2026-11-23/);
  assert.equal(reg.list.length, 3);
});
