// The home page's files: put together from one part per app, on UTC days.
import { describe, expect, it } from "vitest";
import { homeHistory, homeToday, keepFor, type Part, agentResult, utcDay } from "../src/home";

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
  it("still answers when an app or the agent's line is missing", () => {
    const parts: (Part | null)[] = all("2027-01-01");
    parts[2] = null;
    const out = homeToday(parts, null, at("2027-01-01T10:00:00Z"));
    expect(out.blog).toBeNull();
    expect((out.comic as Record<string, unknown>).title).toBe("comicbook");
    expect(out.traide).toEqual({ url: "/traide", until: null, line: [] });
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

describe("agentResult", () => {
  const month = (v: (number | null)[]) => v.map((indexClose, i) => ({ day: 20820 - v.length + i, indexClose }));
  it("tells the real result, a minus too, with the last day of the line", () => {
    expect(agentResult(month([89.957131, 90.2, 90.414464]), 31)).toMatchObject({ until: "2027-01-01", days: 31, pct: 0.51 });
    expect(agentResult(month([100, 104, 91.5]), 31)?.pct).toBe(-8.5);
    expect(agentResult(month([90, 90]), 31)).toMatchObject({ pct: 0, line: [0.5, 0.5] });
  });
  it("keeps the index itself out of the answer and a quiet month quiet", () => {
    const quiet = agentResult(month([90, 90.2, 90.4]), 31);
    expect(Object.keys(quiet ?? {}).sort()).toEqual(["days", "line", "pct", "until"]);
    expect(Math.max(...(quiet?.line ?? [])) - Math.min(...(quiet?.line ?? []))).toBeLessThan(0.3);
    const wild = agentResult(month([90, 120, 60]), 31)?.line ?? [];
    expect([Math.min(...wild), Math.max(...wild)]).toEqual([0, 1]);
  });
  it("is nothing when there is nothing to draw", () => {
    expect(agentResult([], 31)).toBeNull();
    expect(agentResult(month([90]), 31)).toBeNull();
    expect(agentResult(month([90, null]), 31)).toBeNull();
    expect(agentResult(month([90, 0]), 31)).toBeNull();
  });
});
