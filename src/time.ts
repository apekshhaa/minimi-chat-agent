import * as chrono from "chrono-node";

/**
 * Time handling lives in code, not in the model. The model gets the current time
 * as a fact, and phrases like "last Tuesday" are resolved to concrete windows here,
 * so memory lookups are deterministic and testable.
 */

export interface TimeWindow {
  from: Date; // inclusive
  to: Date; // exclusive
  label: string; // human readable, e.g. "Tue 24 Nov 2026"
}

const DAY = 86_400_000;

export function tzOffsetMinutes(date: Date, tz: string): number {
  const p = parts(date, tz);
  const asUTC = Date.UTC(p.y, p.m - 1, p.d, p.h, p.min, p.s);
  const truncated = Math.floor(date.getTime() / 1000) * 1000;
  return Math.round((asUTC - truncated) / 60_000);
}

function parts(date: Date, tz: string) {
  const f = new Intl.DateTimeFormat("en-US", {
    timeZone: tz,
    hourCycle: "h23",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const o: Record<string, string> = {};
  for (const x of f.formatToParts(date)) o[x.type] = x.value;
  return { y: +o.year!, m: +o.month!, d: +o.day!, h: +o.hour!, min: +o.minute!, s: +o.second! };
}

export function validTimeZone(tz: unknown): tz is string {
  if (typeof tz !== "string" || !tz) return false;
  try {
    new Intl.DateTimeFormat("en-US", { timeZone: tz });
    return true;
  } catch {
    return false;
  }
}

/** UTC instant of local midnight for a calendar date in tz. */
function localMidnight(y: number, m: number, d: number, tz: string): Date {
  const guess = Date.UTC(y, m - 1, d);
  let t = guess - tzOffsetMinutes(new Date(guess), tz) * 60_000;
  t = guess - tzOffsetMinutes(new Date(t), tz) * 60_000; // refine across DST edges
  return new Date(t);
}

export function startOfLocalDay(date: Date, tz: string): Date {
  const p = parts(date, tz);
  return localMidnight(p.y, p.m, p.d, tz);
}

export function addLocalDays(startOfDay: Date, n: number, tz: string): Date {
  const p = parts(startOfDay, tz);
  const shifted = new Date(Date.UTC(p.y, p.m - 1, p.d + n));
  return localMidnight(shifted.getUTCFullYear(), shifted.getUTCMonth() + 1, shifted.getUTCDate(), tz);
}

export function formatNow(date: Date, tz: string): string {
  const f = new Intl.DateTimeFormat("en-GB", {
    timeZone: tz,
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZoneName: "short",
  });
  return `${f.format(date)} (${tz})`;
}

export function formatStamp(date: Date, tz: string): string {
  const f = new Intl.DateTimeFormat("en-GB", {
    timeZone: tz,
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  return f.format(date);
}

export function formatDay(date: Date, tz: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: tz,
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
}

export function isoDay(date: Date, tz: string): string {
  const p = parts(date, tz);
  return `${p.y}-${String(p.m).padStart(2, "0")}-${String(p.d).padStart(2, "0")}`;
}

function mondayOf(dayStart: Date, tz: string): Date {
  // 0 = Sunday in en-US weekday numbering; compute via Intl
  const wd = new Intl.DateTimeFormat("en-US", { timeZone: tz, weekday: "short" }).format(dayStart);
  const idx = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].indexOf(wd);
  return addLocalDays(dayStart, -idx, tz);
}

const NEXT_WORDS = /\b(next|this coming|coming|upcoming|tomorrow|in \d+)\b/i;
const MONTH_NAME = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const MONTH_INDEX = new Map(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].map((m, i) => [m, i + 1]));

function explicitDateWindow(day: number, monthName: string, yearText: string | undefined, now: Date, tz: string): TimeWindow | null {
  const month = MONTH_INDEX.get(monthName.slice(0, 3).toLowerCase());
  if (!month) return null;
  const today = startOfLocalDay(now, tz);
  const currentYear = parts(today, tz).y;
  const explicitYear = yearText !== undefined;
  let year = explicitYear ? Number(yearText) : currentYear;
  const tomorrow = addLocalDays(today, 1, tz);
  const makeDate = (y: number) => new Date(Date.UTC(y, month - 1, day));
  let utcDate = makeDate(year);
  if (utcDate.getUTCMonth() + 1 !== month || utcDate.getUTCDate() !== day) return null;
  let from = localMidnight(year, month, day, tz);
  if (!explicitYear && from.getTime() >= tomorrow.getTime()) {
    year--;
    utcDate = makeDate(year);
    if (utcDate.getUTCMonth() + 1 !== month || utcDate.getUTCDate() !== day) return null;
    from = localMidnight(year, month, day, tz);
  } else if (from.getTime() >= tomorrow.getTime()) {
    return null;
  }
  return { from, to: addLocalDays(from, 1, tz), label: formatDay(from, tz) };
}

/**
 * Resolve date references in a user message to concrete local-day windows.
 * Used for recall, so a bare weekday or a yearless date is read as the most recent
 * past occurrence, never the future.
 */
export function resolveTimeRefs(text: string, now: Date, tz: string): TimeWindow[] {
  const out: TimeWindow[] = [];
  const today = startOfLocalDay(now, tz);
  let rest = text;

  // Ranges chrono would flatten to a single point.
  const ranges: Array<[RegExp, () => [Date, Date]]> = [
    [/\blast week\b/gi, () => { const m = mondayOf(today, tz); return [addLocalDays(m, -7, tz), m]; }],
    [/\bthis week\b/gi, () => { const m = mondayOf(today, tz); return [m, addLocalDays(today, 1, tz)]; }],
    [/\blast month\b/gi, () => {
      const p = parts(today, tz);
      return [localMidnight(p.y, p.m - 1, 1, tz), localMidnight(p.y, p.m, 1, tz)];
    }],
    [/\bthis month\b/gi, () => {
      const p = parts(today, tz);
      return [localMidnight(p.y, p.m, 1, tz), addLocalDays(today, 1, tz)];
    }],
  ];
  for (const [re, make] of ranges) {
    if (re.test(rest)) {
      const [from, to] = make();
      out.push({ from, to, label: `${formatDay(from, tz)} to ${formatDay(addLocalDays(to, -1, tz), tz)}` });
      rest = rest.replace(re, " ");
    }
  }

  // chrono-node versions vary in how confidently they parse day-first forms;
  // resolve these explicitly so ordinal and abbreviated month names are stable.
  const datePatterns = [
    new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(${MONTH_NAME})\\.?[,]?\\s*(\\d{4})?\\b`, "gi"),
    new RegExp(`\\b(${MONTH_NAME})\\s+(\\d{1,2})(?:st|nd|rd|th)?[,]?\\s*(\\d{4})?\\b`, "gi"),
  ];
  for (const [patternIndex, pattern] of datePatterns.entries()) {
    rest = rest.replace(pattern, (match, first: string, second: string, third: string | undefined) => {
      const day = Number(patternIndex === 0 ? first : second);
      const monthName = patternIndex === 0 ? second : first;
      const yearText = third;
      const window = explicitDateWindow(day, monthName, yearText, now, tz);
      if (window && !out.some((existing) => existing.from.getTime() === window.from.getTime())) out.push(window);
      return " ";
    });
  }
  if (out.length && /\b(?:still\s+)?(?:correct|true|valid|right|accurate)\s+today\b/i.test(rest)) {
    // In "is the old answer still correct today?", today is the verification
    // horizon, not another conversation date to recall.
    rest = rest.replace(/\btoday\b/gi, " ");
  }

  const results = chrono.parse(rest, { instant: now, timezone: tzOffsetMinutes(now, tz) }, { forwardDate: false });
  for (const r of results) {
    if (NEXT_WORDS.test(r.text)) continue; // future reference, nothing in memory
    let d = r.start.date();
    const weekdayOnly = r.start.isCertain("weekday") && !r.start.isCertain("day");
    if (weekdayOnly && d.getTime() >= addLocalDays(today, 1, tz).getTime()) {
      d = new Date(d.getTime() - 7 * DAY);
    } else if (!weekdayOnly && !r.start.isCertain("year") && d.getTime() >= addLocalDays(today, 1, tz).getTime()) {
      d = new Date(d.getTime() - 365 * DAY);
    }
    if (d.getTime() >= addLocalDays(today, 1, tz).getTime()) continue; // still in the future
    const from = startOfLocalDay(d, tz);
    const to = addLocalDays(from, 1, tz);
    if (out.some((w) => w.from.getTime() === from.getTime() && w.to.getTime() === to.getTime())) continue;
    out.push({ from, to, label: formatDay(from, tz) });
  }
  return out;
}
