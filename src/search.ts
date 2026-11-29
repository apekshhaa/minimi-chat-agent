import type { SourceRef } from "./memory.ts";

/** The single tool. A provider interface keeps the agent independent of the vendor. */

export interface SearchQuery {
  query: string;
  since?: string; // YYYY-MM-DD
  topic?: "general" | "news";
}

export interface SearchHit {
  title: string;
  url: string;
  content: string;
  published?: string;
}

export interface SearchProvider {
  search(q: SearchQuery, signal?: AbortSignal): Promise<SearchHit[]>;
}

const CACHE_TTL_MS = 10 * 60_000;
const EXCERPT_CHARS = 700;

export function sanitizeHttpUrl(raw: string): string | null {
  try {
    const url = new URL(raw.trim());
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

export class TavilySearch implements SearchProvider {
  private cache = new Map<string, { at: number; hits: SearchHit[] }>();
  constructor(private apiKey: string, private fetchImpl: typeof fetch = fetch) {}

  async search(q: SearchQuery, signal?: AbortSignal): Promise<SearchHit[]> {
    const key = JSON.stringify([q.query.trim().toLowerCase(), q.since ?? "", q.topic ?? "general"]);
    const hit = this.cache.get(key);
    if (hit && Date.now() - hit.at < CACHE_TTL_MS) return hit.hits;

    const body: Record<string, unknown> = {
      query: q.query,
      search_depth: "basic",
      max_results: 6,
      topic: q.topic ?? "general",
      include_answer: false,
    };
    if (q.since && /^\d{4}-\d{2}-\d{2}$/.test(q.since)) body.start_date = q.since;

    let lastErr: unknown;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const res = await this.fetchImpl("https://api.tavily.com/search", {
          method: "POST",
          headers: { "content-type": "application/json", authorization: `Bearer ${this.apiKey}` },
          body: JSON.stringify(body),
          signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(10_000)]) : AbortSignal.timeout(10_000),
        });
        if (res.status >= 500 || res.status === 429) throw new Error(`search provider returned ${res.status}`);
        if (!res.ok) throw Object.assign(new Error(`search provider returned ${res.status}`), { fatal: true });
        const json: any = await res.json();
        const hits: SearchHit[] = (json.results ?? []).map((r: any) => ({
          title: String(r.title ?? r.url),
          url: String(r.url),
          content: String(r.content ?? "").replace(/\s+/g, " ").trim().slice(0, EXCERPT_CHARS),
          published: r.published_date ? String(r.published_date).slice(0, 10) : undefined,
        })).filter((r: SearchHit) => sanitizeHttpUrl(r.url) !== null)
          .map((r: SearchHit) => ({ ...r, url: sanitizeHttpUrl(r.url)! }));
        this.cache.set(key, { at: Date.now(), hits });
        return hits;
      } catch (e: any) {
        lastErr = e;
        if (e?.fatal || signal?.aborted) break;
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error("search failed");
  }
}

export class BraveSearch implements SearchProvider {
  constructor(private apiKey: string, private fetchImpl: typeof fetch = fetch) {}

  async search(q: SearchQuery, signal?: AbortSignal): Promise<SearchHit[]> {
    const url = new URL("https://api.search.brave.com/res/v1/web/search");
    url.searchParams.set("q", q.query);
    url.searchParams.set("count", "6");
    if (q.since && /^\d{4}-\d{2}-\d{2}$/.test(q.since)) url.searchParams.set("freshness", `after:${q.since}`);
    const res = await this.fetchImpl(url, {
      headers: { accept: "application/json", "x-subscription-token": this.apiKey },
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(10_000)]) : AbortSignal.timeout(10_000),
    });
    if (!res.ok) throw new Error(`search provider returned ${res.status}`);
    const json: any = await res.json();
    return (json.web?.results ?? []).map((r: any) => ({
      title: String(r.title ?? r.url), url: String(r.url),
      content: String(r.description ?? "").replace(/\s+/g, " ").trim().slice(0, EXCERPT_CHARS),
    })).map((h: SearchHit) => {
      const url = sanitizeHttpUrl(h.url);
      return url ? { ...h, url } : null;
    }).filter((h: SearchHit | null): h is SearchHit => h !== null);
  }
}

function decodeHtml(raw: string): string {
  const codePoint = (value: number) => value >= 0 && value <= 0x10ffff ? String.fromCodePoint(value) : "�";
  return raw.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&#(\d+);/g, (_, n) => codePoint(Number(n)))
    .replace(/&#x([\da-f]+);/gi, (_, n) => codePoint(parseInt(n, 16)))
    .replace(/\s+/g, " ").trim();
}

function parseDuckDuckGoHtml(html: string): SearchHit[] {
  const out: SearchHit[] = [];
  const blocks = html.match(/<div\b[^>]*class="[^"]*result[^"]*"[^>]*>[\s\S]*?<\/div>\s*<\/div>/gi) ?? [];
  for (const block of blocks) {
    const link = block.match(/<a\b(?=[^>]*class="[^"]*result__a[^"]*")([^>]*)>([\s\S]*?)<\/a>/i);
    const href = link?.[1]?.match(/\bhref="([^"]+)"/i)?.[1];
    if (!link || !href) continue;
    let target = decodeHtml(href);
    try {
      const parsed = new URL(target, "https://duckduckgo.com");
      target = parsed.searchParams.get("uddg") ?? parsed.href;
    } catch { continue; }
    const safeUrl = sanitizeHttpUrl(target);
    if (!safeUrl) continue;
    const snippet = block.match(/class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/[^>]+>/i);
    out.push({ title: decodeHtml(link[2]!), url: safeUrl, content: decodeHtml(snippet?.[1] ?? "").slice(0, EXCERPT_CHARS) });
    if (out.length === 6) break;
  }
  return out;
}

async function wikipediaFallback(query: string, fetchImpl: typeof fetch, signal?: AbortSignal): Promise<SearchHit[]> {
  const url = new URL("https://en.wikipedia.org/w/api.php");
  for (const [key, value] of Object.entries({ action: "query", list: "search", format: "json", srsearch: query, srlimit: "6" })) url.searchParams.set(key, value);
  const response = await fetchImpl(url, {
    headers: { accept: "application/json", "user-agent": "Mozilla/5.0 (compatible; MinimiChat/1.0)" },
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(10_000)]) : AbortSignal.timeout(10_000),
  });
  if (!response.ok) throw new Error(`Wikipedia returned ${response.status}`);
  const json: any = await response.json();
  return (json.query?.search ?? []).map((result: any) => {
    const title = String(result.title ?? "Wikipedia result");
    const article = `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`;
    const safeUrl = sanitizeHttpUrl(article);
    return safeUrl ? { title, url: safeUrl, content: decodeHtml(String(result.snippet ?? "")).slice(0, EXCERPT_CHARS) } : null;
  }).filter((hit: SearchHit | null): hit is SearchHit => hit !== null);
}

export class DuckDuckGoSearch implements SearchProvider {
  constructor(private fetchImpl: typeof fetch = fetch) {}

  async search(q: SearchQuery, signal?: AbortSignal): Promise<SearchHit[]> {
    let ddgHits: SearchHit[] = [];
    try {
      const response = await this.fetchImpl("https://html.duckduckgo.com/html/", {
        method: "POST",
        headers: {
          "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
          accept: "text/html,application/xhtml+xml",
          "accept-language": "en-US,en;q=0.9",
          "content-type": "application/x-www-form-urlencoded",
        },
        body: new URLSearchParams({ q: q.query }).toString(),
        signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(10_000)]) : AbortSignal.timeout(10_000),
      });
      if (response.ok) ddgHits = parseDuckDuckGoHtml(await response.text());
    } catch (error) {
      if (signal?.aborted) throw error;
      // Try the secondary public index when DuckDuckGo is unavailable or blocks the request.
    }
    if (ddgHits.length) return ddgHits;
    return wikipediaFallback(q.query, this.fetchImpl, signal);
  }
}

export function createSearchProvider(env: NodeJS.ProcessEnv = process.env): SearchProvider {
  if (env.TAVILY_API_KEY) return new TavilySearch(env.TAVILY_API_KEY);
  if (env.BRAVE_API_KEY) return new BraveSearch(env.BRAVE_API_KEY);
  return new DuckDuckGoSearch();
}

/** Numbers sources per turn so citations like [3] stay stable across several searches. */
export class SourceRegistry {
  readonly list: SourceRef[] = [];
  private byUrl = new Map<string, SourceRef>();

  add(h: SearchHit): SourceRef {
    const url = sanitizeHttpUrl(h.url);
    if (!url) throw new Error("invalid source URL");
    const existing = this.byUrl.get(url);
    if (existing) return existing;
    const ref: SourceRef = { n: this.list.length + 1, title: h.title, url, published: h.published };
    this.list.push(ref);
    this.byUrl.set(url, ref);
    return ref;
  }
}

const host = (u: string) => {
  try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return u; }
};

export function formatResults(q: SearchQuery, hits: SearchHit[], reg: SourceRegistry): string {
  hits = hits.filter((h) => sanitizeHttpUrl(h.url) !== null);
  const head = `Search "${q.query}"${q.since ? ` (results since ${q.since})` : ""}: ${hits.length} result(s)`;
  if (!hits.length) return `${head}. No results. Try a different query, or tell the user you could not find it.`;
  const body = hits.map((h) => {
    const ref = reg.add(h);
    return `[${ref.n}] ${h.title} | ${host(h.url)} | published: ${h.published ?? "date unknown"}\n${h.content}`;
  });
  return `${head}\n\n${body.join("\n\n")}`;
}

export const SEARCH_TOOL = {
  name: "web_search",
  description:
    "Search the web. Returns ranked results with title, domain, publication date (when known) and an excerpt. " +
    "Write specific queries: entity + attribute (e.g. 'Pipedrive pricing plans 2026'). " +
    "For 'has anything changed since X' questions, set `since` to the date of the earlier answer and use topic 'news' for announcements. " +
    "To check several independent things, call this tool several times in the same turn; the calls run in parallel.",
  input_schema: {
    type: "object" as const,
    properties: {
      query: { type: "string", description: "The search query." },
      since: { type: "string", description: "Only results published on or after this date, YYYY-MM-DD." },
      topic: { type: "string", enum: ["general", "news"], description: "'news' for recent announcements and events." },
    },
    required: ["query"],
  },
};
