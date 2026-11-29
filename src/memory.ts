import { promises as fs } from "node:fs";
import path from "node:path";
import { formatStamp, isoDay, resolveTimeRefs, type TimeWindow } from "./time.ts";

/**
 * Memory is an append-only log of every turn, with timestamps and the sources used.
 * Recall is done by the harness before the model runs (not as a tool: the agent has
 * exactly one tool, web search). Two triggers:
 *   1. a date reference in the message ("last Tuesday", "3 November") -> that day's exchanges
 *   2. a recall cue ("earlier", "we discussed", "still correct") -> lexical match over history
 */

export interface SourceRef {
  n: number;
  title: string;
  url: string;
  published?: string;
}

export interface Turn {
  id: string;
  requestId: string;
  ts: string; // ISO UTC
  threadId: string;
  role: "user" | "assistant";
  text: string;
  sources?: SourceRef[];
  searches?: string[];
}

export interface Exchange {
  ts: Date; // when the user asked
  threadId: string;
  user: Turn;
  assistant?: Turn;
}

export interface Recall {
  exchanges: Exchange[];
  windows: TimeWindow[];
  reason: "date" | "cue" | "none";
}

const SAFE_ID = /^[A-Za-z0-9_-]{1,64}$/;
export const isSafeId = (s: unknown): s is string => typeof s === "string" && SAFE_ID.test(s);
export const MAX_RECALL_EXCHANGES = 500;

const userLocks = new Map<string, Promise<void>>();

/** Run a task after earlier tasks for this user have finished. */
export async function withUserLock<T>(userId: string, fn: () => Promise<T>): Promise<T> {
  const previous = userLocks.get(userId) ?? Promise.resolve();
  let release!: () => void;
  const current = new Promise<void>((resolve) => { release = resolve; });
  userLocks.set(userId, current);
  await previous;
  try {
    return await fn();
  } finally {
    release();
    if (userLocks.get(userId) === current) userLocks.delete(userId);
  }
}

export class MemoryStore {
  private cache = new Map<string, Turn[]>();
  private seededUsers = new Set<string>();
  constructor(private dir: string, private seedFile?: string) {}

  private file(userId: string) {
    if (!isSafeId(userId)) throw new Error("invalid user id");
    return path.join(this.dir, `${userId}.jsonl`);
  }

  private seedMarker(userId: string) {
    if (!isSafeId(userId)) throw new Error("invalid user id");
    return path.join(this.dir, `${userId}.seeded`);
  }

  private async noteSeeded(userId: string): Promise<void> {
    try {
      await fs.writeFile(this.seedMarker(userId), "seed.jsonl\n", { encoding: "utf8", flag: "wx" });
    } catch (error: any) {
      if (error?.code !== "EEXIST") throw error;
    }
    this.seededUsers.add(userId);
  }

  async load(userId: string): Promise<Turn[]> {
    const hit = this.cache.get(userId);
    if (hit) return hit;
    let turns: Turn[] = [];
    try {
      let raw: string;
      try {
        raw = await fs.readFile(this.file(userId), "utf8");
      } catch (error: any) {
        if (error?.code !== "ENOENT" || !this.seedFile) throw error;
        try {
          const seed = await fs.readFile(this.seedFile, "utf8");
          await fs.mkdir(this.dir, { recursive: true });
          try {
            await fs.writeFile(this.file(userId), seed, { encoding: "utf8", flag: "wx" });
          } catch (createError: any) {
            if (createError?.code !== "EEXIST") throw createError;
          }
          await this.noteSeeded(userId);
          raw = await fs.readFile(this.file(userId), "utf8");
        } catch (seedError: any) {
          if (seedError?.code === "ENOENT") raw = "";
          else throw seedError;
        }
      }
      try {
        await fs.access(this.seedMarker(userId));
        this.seededUsers.add(userId);
      } catch (error: any) {
        if (error?.code !== "ENOENT") throw error;
      }
      turns = raw
        .split("\n")
        .filter(Boolean)
        .map((l) => {
          try { return JSON.parse(l) as Partial<Turn> & Pick<Turn, "id" | "ts" | "threadId" | "role" | "text">; } catch { return null; }
        })
        .filter((t): t is NonNullable<typeof t> => t !== null)
        .map((t, i, rows): Turn => {
          // Give old logs deterministic pairing IDs without rewriting the append-only file.
          const prior = rows[i - 1];
          const requestId = t.requestId ?? (t.role === "assistant" && prior?.role === "user"
            ? (prior.requestId ?? `legacy:${prior.id}`)
            : `legacy:${t.id}`);
          return { ...t, requestId } as Turn;
        });
    } catch (e: any) {
      if (e?.code !== "ENOENT") throw e;
    }
    this.cache.set(userId, turns);
    return turns;
  }

  async hasSeededHistory(userId: string): Promise<boolean> {
    await this.load(userId);
    return this.seededUsers.has(userId);
  }

  async append(userId: string, newTurns: Turn[]): Promise<void> {
    const turns = await this.load(userId);
    await fs.mkdir(this.dir, { recursive: true });
    await fs.appendFile(this.file(userId), newTurns.map((t) => JSON.stringify(t)).join("\n") + "\n");
    turns.push(...newTurns);
  }

  async thread(userId: string, threadId: string): Promise<Turn[]> {
    return (await this.load(userId)).filter((t) => t.threadId === threadId);
  }
}

export function toExchanges(turns: Turn[], maxExchanges = MAX_RECALL_EXCHANGES): Exchange[] {
  const assistants = new Map<string, Turn>();
  for (const turn of turns) {
    if (turn.role === "assistant") assistants.set(turn.requestId, turn);
  }
  const out: Exchange[] = [];
  for (const t of turns) {
    if (t.role !== "user") continue;
    const candidate = assistants.get(t.requestId);
    const assistant = candidate?.threadId === t.threadId ? candidate : undefined;
    out.push({ ts: new Date(t.ts), threadId: t.threadId, user: t, assistant });
  }
  return out.slice(-Math.max(0, maxExchanges));
}

// ---- lexical ranking (small BM25-style scorer; history per user is small) ----

const STOP = new Set(
  ("a an the and or but if of to in on at for with about from by is are was were be been it its this that these those " +
    "i me my we our you your he she they them his her their do did does done have has had will would can could should " +
    "what which who when where why how not no yes so than then there here as into over under again any some all more most " +
    "ask asked tell told said say remember earlier before last time previously discussed talked still correct today now " +
    "ago since yesterday monday tuesday wednesday thursday friday saturday sunday january february march april may june " +
    "july august september october november december week month please answer question")
    .split(" "),
);

export function tokens(s: string): string[] {
  return (s.toLowerCase().match(/[a-z0-9][a-z0-9.+#-]*/g) ?? []).filter((w) => w.length > 1 && !STOP.has(w));
}

function scoreExchanges(exs: Exchange[], query: string[]): number[] {
  if (!query.length || !exs.length) return exs.map(() => 0);
  const docs = exs.map((e) => tokens(e.user.text + " " + (e.assistant?.text ?? "")));
  const df = new Map<string, number>();
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1);
  const N = docs.length;
  const avg = docs.reduce((a, d) => a + d.length, 0) / N || 1;
  const k1 = 1.4, b = 0.75;
  return docs.map((d) => {
    const tf = new Map<string, number>();
    for (const w of d) tf.set(w, (tf.get(w) ?? 0) + 1);
    let s = 0;
    for (const q of new Set(query)) {
      const f = tf.get(q) ?? 0;
      if (!f) continue;
      const idf = Math.log(1 + (N - (df.get(q) ?? 0) + 0.5) / ((df.get(q) ?? 0) + 0.5));
      s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.length) / avg)));
    }
    return s;
  });
}

const RECALL_CUE =
  /\b(i asked|did i ask|have i asked|we (discussed|talked|covered|looked)|you (said|told|recommended|suggested|mentioned|answered)|earlier|before|last time|previous(ly)?|remember|still (correct|true|valid|right|accurate)|changed|since|shortlist(ed)?|any of them|those|that answer|your answer)\b/i;

export function recall(opts: {
  exchanges: Exchange[];
  message: string;
  now: Date;
  tz: string;
  currentThreadId: string;
  limit?: number;
}): Recall {
  const { message, now, tz, currentThreadId } = opts;
  const limit = opts.limit ?? 6;
  const pool = opts.exchanges.filter((e) => e.threadId !== currentThreadId);
  const windows = resolveTimeRefs(message, now, tz);
  const q = tokens(message);

  if (windows.length) {
    const inWin = pool.filter((e) => windows.some((w) => e.ts >= w.from && e.ts < w.to));
    const scores = scoreExchanges(inWin, q);
    const ranked = inWin
      .map((e, i) => ({ e, s: scores[i]! }))
      .sort((a, b) => b.s - a.s || a.e.ts.getTime() - b.e.ts.getTime())
      .slice(0, limit)
      .map((x) => x.e)
      .sort((a, b) => a.ts.getTime() - b.ts.getTime());
    return { exchanges: ranked, windows, reason: "date" };
  }

  if (RECALL_CUE.test(message) && pool.length) {
    const scores = scoreExchanges(pool, q);
    const ranked = pool
      .map((e, i) => ({ e, s: scores[i]! }))
      .filter((x) => x.s > 0)
      .sort((a, b) => b.s - a.s || b.e.ts.getTime() - a.e.ts.getTime())
      .slice(0, Math.min(limit, 4))
      .map((x) => x.e)
      .sort((a, b) => a.ts.getTime() - b.ts.getTime());
    return { exchanges: ranked, windows: [], reason: ranked.length ? "cue" : "none" };
  }
  return { exchanges: [], windows: [], reason: "none" };
}

const clip = (s: string, n: number) => (s.length > n ? s.slice(0, n) + " [...truncated]" : s);

export function renderMemory(r: Recall, tz: string): string {
  if (r.reason === "none") return "";
  const lines: string[] = ["<memory>"];
  lines.push(
    "Stored exchanges from the user's earlier conversations, retrieved by the app because the message refers to the past.",
    `All times are in ${tz}. This is the only record of past conversations; do not claim to remember anything beyond it.`,
  );
  if (!r.exchanges.length) {
    const what = r.windows.length ? r.windows.map((w) => w.label).join("; ") : "the described conversation";
    lines.push(`No stored exchange was found for: ${what}. Say you have no record of it.`);
  }
  r.exchanges.forEach((e, i) => {
    lines.push("", `[M${i + 1}] User asked on ${formatStamp(e.ts, tz)}:`, clip(e.user.text, 1200));
    if (e.assistant) {
      lines.push(`You answered on ${formatStamp(new Date(e.assistant.ts), tz)} (use since=${isoDay(new Date(e.assistant.ts), tz)} to look for changes after this answer):`);
      lines.push(clip(e.assistant.text, 2500));
      if (e.assistant.searches?.length) lines.push(`Searches you ran then: ${e.assistant.searches.join(" | ")}`);
      if (e.assistant.sources?.length)
        lines.push("Sources you used then: " + e.assistant.sources.slice(0, 6).map((s) => `${s.title} (${s.url})`).join("; "));
    } else {
      lines.push("(No answer was stored for this question.)");
    }
  });
  lines.push("</memory>");
  return lines.join("\n");
}
