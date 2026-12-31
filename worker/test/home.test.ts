// The home page's files: put together from one part per app, on UTC days.
import { describe, expect, it } from "vitest";
import { homeHistory, homeToday, keepFor, type Part, priceShape, utcDay } from "../src/home";

const at = (iso: string) => Date.parse(iso);
const part = (app: string, date: string, days = ""): Part => ({ app, date, days, made: `${date}T01:00:00Z`, card: { title: app, url: `/${app}` } });
const all = (date: string) => ["tomorrownews", "genbox", "aiblog", "comicbook", "aiops"].map((a) => part(a, date));

describe("the day", () => {
  it("changes at 00:00 UTC, whatever the visitor's clock says", () => {
    expect(utcDay(at("2026-12-31T23:59:59.999Z"))).toBe("2026-12-31");
    expect(utcDay(at("2027-01-01T00:00:00Z"))).toBe("2027-01-01");
    // Still New Year's Eve in New York, already January 1 in Tokyo: the same moment, the same day.
    expect(utcDay(at("2026-12-31T19:30:00-05:00"))).toBe("2027-01-01");
    expect(utcDay(at("2027-01-01T08:59:00+09:00"))).toBe("2026-12-31");
  });
  it("lets nothing be kept across midnight", () => {
    expect(keepFor(at("2026-12-31T12:00:00Z"))).toBe(240);
    expect(keepFor(at("2026-12-31T23:59:00Z"))).toBe(60);
    expect(keepFor(at("2026-12-31T23:59:59.900Z"))).toBe(1);
    expect(keepFor(at("2027-01-01T00:00:00Z"))).toBe(240);
  });
});

describe("homeToday", () => {
  it("keeps each card's own date after midnight, until that app has published", () => {
    const parts = all("2026-12-31");
    parts[0] = part("tomorrownews", "2027-01-01");
    parts[1] = part("genbox", "2026-12-31");
    const out = homeToday(parts, null, at("2027-01-01T00:20:00Z"));
    expect(out.day).toBe("2027-01-01");
    expect(out.news?.date).toBe("2027-01-01");
    expect([out.genbox, out.blog, out.comic, out.solver].map((c) => c?.date)).toEqual(Array(4).fill("2026-12-31"));
  });
  it("still answers when an app or the price source is missing", () => {
    const parts: (Part | null)[] = all("2027-01-01");
    parts[2] = null;
    const out = homeToday(parts, null, at("2027-01-01T10:00:00Z"));
    expect(out.blog).toBeNull();
    expect((out.comic as Record<string, unknown>).title).toBe("comicbook");
    expect(out.traide).toEqual({ url: "/traide", until: null, candles: [] });
  });
});

describe("homeHistory", () => {
  const ones = (n: number) => "1".repeat(n);
  // 2026-12-31 is day 753 since 2024-12-08.
  it("grows by one day, and only once somebody has published", () => {
    const eve = [part("tomorrownews", "2026-12-31", ones(754)), null, null, null, null];
    expect(homeHistory(eve, at("2026-12-31T23:00:00Z")).days.length).toBe(754);
    expect(homeHistory(eve, at("2027-01-01T00:05:00Z")).days.length).toBe(754);
    eve[0] = part("tomorrownews", "2027-01-01", ones(755));
    const out = homeHistory(eve, at("2027-01-01T00:30:00Z"));
    expect(out.days.length).toBe(755);
    expect(out.days[754]).toBe(2);
  });
  it("shows a missed day as empty and keeps the days after it", () => {
    const p = [part("tomorrownews", "2026-12-29", `${ones(752)}`), part("genbox", "2026-12-31", `${"0".repeat(753)}1`), null, null, null];
    expect(homeHistory(p, at("2026-12-31T20:00:00Z")).days.slice(-3)).toEqual([2, 0, 1]);
  });
});

describe("priceShape", () => {
  it("has a shape and no price in it", () => {
    const c = Array.from({ length: 80 }, (_, i) => ({ t: 1798700000 + i * 3600, o: 90000 + i, h: 90010 + i, l: 89990 + i, c: 90005 + i }));
    const s = priceShape(c);
    expect(s?.candles.length).toBe(60);
    expect(Math.max(...(s?.candles.flat() ?? []))).toBe(1);
    expect(Math.min(...(s?.candles.flat() ?? []))).toBe(0);
    expect(priceShape(c.slice(0, 5))).toBeNull();
    expect(priceShape([])).toBeNull();
  });
});
