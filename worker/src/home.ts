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

export interface Shape {
  until: string; // when the last candle started
  candles: number[][]; // [open, high, low, close], 0 = lowest and 1 = highest of these hours
}

/** The shape of the last 60 hours, without any price. null when there is not enough to draw. */
export function priceShape(all: { t: number; o: number; h: number; l: number; c: number }[]): Shape | null {
  const last = all.slice(-60);
  if (last.length < 20) return null;
  const lo = Math.min(...last.map((c) => c.l));
  const hi = Math.max(...last.map((c) => c.h));
  if (!(hi > lo)) return null;
  const f = (v: number) => Math.round(((v - lo) / (hi - lo)) * 1000) / 1000;
  return {
    until: new Date(last[last.length - 1].t * 1000).toISOString(),
    candles: last.map((c) => [f(c.o), f(c.h), f(c.l), f(c.c)]),
  };
}

export function homeToday(parts: (Part | null)[], price: Shape | null, now: number) {
  const card = (i: number) => (parts[i] ? { date: parts[i].date, ...parts[i].card } : null);
  return {
    day: utcDay(now),
    news: card(0),
    genbox: card(1),
    blog: card(2),
    comic: card(3),
    solver: card(4),
    traide: { url: "/traide", ...(price ?? { until: null, candles: [] }) },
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
