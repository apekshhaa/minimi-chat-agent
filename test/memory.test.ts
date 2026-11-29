import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { MemoryStore, recall, renderMemory, toExchanges, type Turn } from "../src/memory.ts";

const NOW = new Date("2026-11-29T11:47:00Z");
const TZ = "Asia/Kolkata";

let n = 0;
const pair = (thread: string, iso: string, q: string, a: string): Turn[] => {
  const requestId = `r${n++}`;
  return [
    { id: `u${n++}`, requestId, ts: iso, threadId: thread, role: "user", text: q },
    { id: `a${n++}`, requestId, ts: new Date(new Date(iso).getTime() + 20_000).toISOString(), threadId: thread, role: "assistant", text: a, searches: ["q"] },
  ];
};

const turns: Turn[] = [
  ...pair("t1", "2026-11-03T04:10:00Z", "Explain Postgres vs MySQL for a small SaaS", "Postgres is the safer default."),
  ...pair("t2", "2026-11-23T05:35:00Z", "Shortlist: HubSpot, Pipedrive, Zoho CRM, Freshsales, Salesforce Starter. Compare for 20 sellers", "Pipedrive is simplest; HubSpot broadest."),
  ...pair("t3", "2026-11-24T11:00:00Z", "Which managed Postgres hosting for a startup?", "Neon, Supabase, RDS or Render."),
];
const ex = toExchanges(turns);

test("date reference returns that day's exchanges only", () => {
  const r = recall({ exchanges: ex, message: "Last Tuesday I asked you about Postgres hosting. Has any pricing changed since then?", now: NOW, tz: TZ, currentThreadId: "new" });
  assert.equal(r.reason, "date");
  assert.equal(r.exchanges.length, 1);
  assert.match(r.exchanges[0]!.user.text, /managed Postgres hosting/);
});

test("explicit date 'on 3 November' finds that day", () => {
  const r = recall({ exchanges: ex, message: "What did I ask you on 3 November? Is your answer still correct today?", now: NOW, tz: TZ, currentThreadId: "new" });
  assert.equal(r.exchanges.length, 1);
  assert.match(r.exchanges[0]!.user.text, /Postgres vs MySQL/);
});

test("'On Monday we shortlisted...' recalls Monday's CRM exchange", () => {
  const r = recall({ exchanges: ex, message: "On Monday we shortlisted 5 CRM tools for a 20-person sales team. Has any of them changed pricing or shipped something big since?", now: NOW, tz: TZ, currentThreadId: "new" });
  assert.equal(r.exchanges.length, 1);
  assert.match(r.exchanges[0]!.user.text, /HubSpot/);
});

test("recall cue without a date falls back to lexical match", () => {
  const r = recall({ exchanges: ex, message: "Is your answer about the CRM tools we discussed still correct?", now: NOW, tz: TZ, currentThreadId: "new" });
  assert.equal(r.reason, "cue");
  assert.match(r.exchanges[0]!.user.text, /HubSpot/);
});

test("ordinary questions trigger no recall", () => {
  const r = recall({ exchanges: ex, message: "What is the capital of France?", now: NOW, tz: TZ, currentThreadId: "new" });
  assert.equal(r.reason, "none");
  assert.equal(renderMemory(r, TZ), "");
});

test("the current thread is excluded (it is already in the chat history)", () => {
  const r = recall({ exchanges: ex, message: "Last Tuesday I asked about Postgres hosting", now: NOW, tz: TZ, currentThreadId: "t3" });
  assert.equal(r.exchanges.length, 0);
});

test("an empty window tells the model there is no record instead of staying silent", () => {
  const r = recall({ exchanges: ex, message: "What did I ask you on 10 October?", now: NOW, tz: TZ, currentThreadId: "new" });
  const block = renderMemory(r, TZ);
  assert.match(block, /No stored exchange was found/);
  assert.match(block, /no record/i);
});

test("rendered memory carries timestamps and the since= hint", () => {
  const r = recall({ exchanges: ex, message: "Last Tuesday I asked about Postgres hosting", now: NOW, tz: TZ, currentThreadId: "new" });
  const block = renderMemory(r, TZ);
  assert.match(block, /24 Nov 2026/);
  assert.match(block, /since=2026-11-24/);
});

test("store persists and reloads", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "mem-"));
  try {
    const a = new MemoryStore(dir);
    await a.append("u_test", turns.slice(0, 2));
    const b = new MemoryStore(dir);
    assert.equal((await b.load("u_test")).length, 2);
    assert.equal(await b.hasSeededHistory("u_test"), false);
    await assert.rejects(() => a.load("../etc/passwd"));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("seed history is copied into each new session log without sharing later writes", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "seed-memory-"));
  try {
    const dataDir = path.join(root, "data");
    const seedFile = path.join(dataDir, "seed.jsonl");
    const seed = pair("seed-thread", "2026-11-23T05:35:00Z", "We shortlisted HubSpot and Pipedrive CRM tools.", "Pipedrive is simple.");
    await mkdir(dataDir, { recursive: true });
    await writeFile(seedFile, seed.map((turn) => JSON.stringify(turn)).join("\n") + "\n", "utf8");

    const a = new MemoryStore(dataDir, seedFile);
    const b = new MemoryStore(dataDir, seedFile);
    assert.equal((await a.thread("session-a", "seed-thread")).length, 2);
    assert.equal((await b.thread("session-b", "seed-thread")).length, 2);
    assert.equal(await a.hasSeededHistory("session-a"), true);
    assert.equal(await b.hasSeededHistory("session-b"), true);
    await a.append("session-a", [{ id: "new", requestId: "new", ts: NOW.toISOString(), threadId: "new-thread", role: "user", text: "private follow-up" }]);

    assert.equal((await new MemoryStore(dataDir, seedFile).load("session-a")).length, 3);
    assert.equal((await new MemoryStore(dataDir, seedFile).load("session-b")).length, 2);
    assert.equal(await new MemoryStore(dataDir, seedFile).hasSeededHistory("session-a"), true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
