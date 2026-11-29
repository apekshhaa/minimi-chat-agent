import test from "node:test";
import assert from "node:assert/strict";
import { formatNow, resolveTimeRefs, startOfLocalDay, addLocalDays } from "../src/time.ts";

// Sunday 29 Nov 2026, 17:17 in Asia/Kolkata
const NOW = new Date("2026-11-29T11:47:00Z");
const TZ = "Asia/Kolkata";
const dayStart = (iso: string) => new Date(iso); // local midnight expressed in UTC

test("formatNow states the weekday, date and zone", () => {
  const s = formatNow(NOW, TZ);
  assert.match(s, /Sunday/);
  assert.match(s, /29 November 2026/);
  assert.match(s, /17:17/);
});

test("'last Tuesday' resolves to Tue 24 Nov", () => {
  const w = resolveTimeRefs("Last Tuesday I asked you about Postgres hosting", NOW, TZ);
  assert.equal(w.length, 1);
  assert.equal(w[0]!.from.toISOString(), dayStart("2026-11-23T18:30:00Z").toISOString());
  assert.equal(w[0]!.to.toISOString(), dayStart("2026-11-24T18:30:00Z").toISOString());
});

test("a bare weekday in a recall message means the most recent past one", () => {
  const w = resolveTimeRefs("On Monday we shortlisted 5 CRM tools for a 20-person sales team.", NOW, TZ);
  assert.equal(w.length, 1);
  assert.equal(w[0]!.from.toISOString(), dayStart("2026-11-22T18:30:00Z").toISOString()); // Mon 23 Nov local
});

test("a yearless date resolves to this year when it is in the past", () => {
  const w = resolveTimeRefs("What did I ask you on 3 November?", NOW, TZ);
  assert.equal(w.length, 1);
  assert.equal(w[0]!.from.toISOString(), dayStart("2026-11-02T18:30:00Z").toISOString());
});

test("a yearless date that would be in the future rolls back a year", () => {
  const w = resolveTimeRefs("what did we talk about on 15 December", NOW, TZ);
  assert.equal(w.length, 1);
  assert.equal(w[0]!.from.getUTCFullYear(), 2025);
});

test("'yesterday' and ranges", () => {
  const y = resolveTimeRefs("what did I ask yesterday", NOW, TZ);
  assert.equal(y[0]!.from.toISOString(), dayStart("2026-11-27T18:30:00Z").toISOString());
  const lw = resolveTimeRefs("what did I ask last week", NOW, TZ);
  assert.equal(lw.length, 1);
  assert.equal(lw[0]!.from.toISOString(), dayStart("2026-11-15T18:30:00Z").toISOString()); // Mon 16 Nov
  assert.equal(lw[0]!.to.toISOString(), dayStart("2026-11-22T18:30:00Z").toISOString()); // Mon 23 Nov
});

test("future references are ignored", () => {
  assert.equal(resolveTimeRefs("remind me next Monday", NOW, TZ).length, 0);
  assert.equal(resolveTimeRefs("What's the weather like?", NOW, TZ).length, 0);
});

test("day arithmetic is timezone-correct across a DST change", () => {
  const tz = "America/New_York"; // DST ends 1 Nov 2026
  const d0 = startOfLocalDay(new Date("2026-10-31T12:00:00Z"), tz);
  const d1 = addLocalDays(d0, 1, tz);
  const d2 = addLocalDays(d0, 2, tz);
  assert.equal(d1.getTime() - d0.getTime(), 24 * 3600_000);
  assert.equal(d2.getTime() - d1.getTime(), 25 * 3600_000);
});
