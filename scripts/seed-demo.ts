/**
 * Writes shared benchmark fixtures that MemoryStore copies into each new
 * signed session's private log. Run `npm run seed`, then open http://localhost:3000.
 * The stored answers are fixtures: they contain no prices or facts about the real world.
 */
import { promises as fs } from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { addLocalDays, startOfLocalDay } from "../src/time.ts";
import type { Turn } from "../src/memory.ts";

const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
const now = new Date();
const today = startOfLocalDay(now, tz);

function lastWeekday(target: number): Date {
  // target: 1 = Monday ... 7 = Sunday; most recent past occurrence
  const names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  let d = addLocalDays(today, -1, tz);
  for (let i = 0; i < 8; i++) {
    const wd = new Intl.DateTimeFormat("en-US", { timeZone: tz, weekday: "short" }).format(d);
    if (names.indexOf(wd) + 1 === target) return d;
    d = addLocalDays(d, -1, tz);
  }
  return d;
}

const at = (day: Date, h: number, m = 0) => new Date(day.getTime() + (h * 60 + m) * 60_000);

const monday = at(lastWeekday(1), 11, 5);
const tuesday = at(lastWeekday(2), 16, 30);
const nov3 = at(new Date(Date.UTC(now.getUTCFullYear(), 10, 3)), 9, 40);

const ex: Array<{ ts: Date; q: string; a: string; searches?: string[] }> = [
  {
    ts: nov3,
    q: "Explain the difference between Postgres and MySQL for a small SaaS.",
    a: "[demo seed data] For a small SaaS, Postgres is usually the safer default: richer SQL features, strong JSON support and extensions. MySQL is simpler to operate and fine for straightforward workloads. Pick Postgres unless you have a specific reason not to.",
  },
  {
    ts: monday,
    q: "We're choosing a CRM for a 20-person sales team. Shortlist: HubSpot Sales Hub, Pipedrive, Zoho CRM, Freshsales and Salesforce Starter. Compare them for us.",
    a: "[demo seed data] Shortlist reviewed: HubSpot Sales Hub, Pipedrive, Zoho CRM, Freshsales, Salesforce Starter. Qualitatively: Pipedrive is the simplest pipeline tool; HubSpot has the broadest marketing and sales suite; Zoho is the most configurable for the price; Freshsales bundles phone and email; Salesforce Starter has the deepest ecosystem. This fixture contains no prices.",
    searches: ["CRM comparison small sales team"],
  },
  {
    ts: tuesday,
    q: "Which managed Postgres hosting should a small startup use?",
    a: "[demo seed data] Options reviewed: Neon, Supabase, AWS RDS and Render. Neon and Supabase are the quickest to start with; RDS is the most conventional for teams already on AWS; Render is simple if you also host apps there. This fixture contains no prices.",
    searches: ["managed Postgres hosting comparison"],
  },
];

const threadFor = (i: number) => `t_demo_${i}`;
const turns: Turn[] = ex.flatMap((e, i) => [
  { id: randomUUID(), requestId: `seed_${i}`, ts: e.ts.toISOString(), threadId: threadFor(i), role: "user" as const, text: e.q },
  {
    id: randomUUID(),
    requestId: `seed_${i}`,
    ts: new Date(e.ts.getTime() + 25_000).toISOString(),
    threadId: threadFor(i),
    role: "assistant" as const,
    text: e.a,
    searches: e.searches,
  },
]);

const dir = path.resolve(process.env.DATA_DIR || "./data");
await fs.mkdir(dir, { recursive: true });
await fs.writeFile(path.join(dir, "seed.jsonl"), turns.map((t) => JSON.stringify(t)).join("\n") + "\n");
console.log(`Wrote ${ex.length} benchmark exchanges to ${dir}/seed.jsonl (timezone ${tz}).`);
console.log("New signed browser sessions each receive a private copy. Open http://localhost:3000 and ask about Monday's CRM shortlist, last Tuesday's Postgres hosting, or 3 November's Postgres/MySQL question.");
