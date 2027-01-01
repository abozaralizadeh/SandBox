// What the home page shows: /home.json and /home-history.json.
//
// Each app writes its own small part after it publishes (home.py), and this puts them together.
// So there is no shared file that one run could spoil for another.
//
// THE DAY CHANGES AT 00:00 UTC, FOR EVERYBODY. The projects run on UTC days, so a visitor's own
// time zone would call yesterday's paper "today" or the other way round. `day` in the answer is
// the only clock a page should use. No answer is kept past midnight, so `day` is right on the
// second. A card is from today only when its own `date` equals `day`.

export const HOME_PARTS = ["tomorrownews", "genbox", "aiblog", "comicbook", "aiops"] as const;

export interface Part {
  app: string;
  made: string;
  date: string; // the day this app last published something
  card: Record<string, unknown>;
  days: string; // "1" for every day since START with something, "0" for the others
  arcs?: { t: string; a: string; b: string; n: number }[];
  finds?: { k: string; d: string; t: string; i: string }[];
}

const START = "2024-12-08"; // home.py: START
const DAY = 86400000;
// Storage copy, edge copy and browser copy each live this long at most, one after the other, so a
// new edition is on the page after 12 minutes at worst.
const KEEP = 240;

export const utcDay = (now: number) => new Date(now).toISOString().slice(0, 10);

/** Seconds an answer may be kept: never across midnight UTC. */
export const keepFor = (now: number) => Math.max(1, Math.min(KEEP, Math.floor((DAY - (now % DAY)) / 1000)));

export interface Result {
  until: string; // the last day of the line
  days: number; // how many days it covers
  pct: number; // the result over those days, as the public page shows it for "1M"
  line: number[]; // 0 = bottom and 1 = top of the ticket's little graph
}

/** The agent's own equity line, from the same daily index as the public /traide page (100 = the start, never
 *  an amount). The result is the real one, plus or minus. The height follows that page too: it never spans less than
 *  2% of the index, or a quiet month would look like a wild one. null when there is nothing to draw. */
export function agentResult(points: { day: number; indexClose: unknown }[], days: number): Result | null {
  const all = points.filter((p) => p.indexClose !== null && p.indexClose !== undefined).map((p) => ({ day: p.day, v: Number(p.indexClose) }));
  if (all.length < 2 || !all.every((p) => p.v > 0)) return null;
  const v = all.map((p) => p.v);
  const lo = Math.min(...v);
  const hi = Math.max(...v);
  const mid = (lo + hi) / 2;
  const half = Math.max((hi - lo) / 2, mid * 0.01);
  return {
    until: utcDay(all[all.length - 1].day * DAY),
    days,
    pct: Math.round((v[v.length - 1] / v[0] - 1) * 10000) / 100,
    line: v.map((x) => Math.round(((x - mid + half) / (2 * half)) * 1000) / 1000),
  };
}

export function homeToday(parts: (Part | null)[], agent: Result | null, now: number) {
  const card = (i: number) => (parts[i] ? { date: parts[i].date, ...parts[i].card } : null);
  return {
    day: utcDay(now),
    news: card(0),
    genbox: card(1),
    blog: card(2),
    comic: card(3),
    solver: card(4),
    traide: { url: "/traide", ...(agent ?? { until: null, line: [] }) },
  };
}

// Bits of a day in `days`: who published something. The order is fixed, pages rely on it.
const BIT: Record<string, number> = { genbox: 1, tomorrownews: 2, aiblog: 4, comicbook: 8, aiops: 16 };

/** Every day of the archive. Today joins once somebody has published today: before that, an
 *  empty stripe would say that nobody worked, and the day has only just begun. */
export function homeHistory(parts: (Part | null)[], now: number) {
  const today = Math.round((Date.parse(utcDay(now)) - Date.parse(START)) / DAY);
  const days: number[] = new Array(Math.max(0, today + 1)).fill(0);
  for (const p of parts) {
    if (p) for (let i = 0; i < days.length; i++) if (p.days[i] === "1") days[i] |= BIT[p.app];
  }
  if (days.length && !days[days.length - 1]) days.pop();
  return {
    day: utcDay(now),
    start: START,
    days,
    arcs: parts.find((p) => p?.arcs)?.arcs ?? [],
    finds: parts.flatMap((p) => p?.finds ?? []).filter((f) => f.t && f.i).sort((a, b) => (a.d < b.d ? 1 : -1)),
  };
}
