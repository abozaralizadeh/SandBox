// The whole Worker over three days on a fake clock: caches that expire, a missed run, a broken
// file, storage down and the agent's table down.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import worker, { type Env } from "../src/index";

const env = { BLOB_BASE: "https://acc.blob.core.windows.net/sandbox-site", TRAIDE_TABLE_URL: "https://acc.table.core.windows.net/t", TRAIDE_TABLE_SAS: "sig=x" } as Env;
const APPS = ["tomorrownews", "genbox", "aiblog", "comicbook", "aiops"];
let files: Record<string, string>;
let storageUp = true;
let tableUp = true;
let tableEmpty = false;
let reads = 0;

const store = new Map<string, { body: string; init: ResponseInit; until: number }>();
const life = (r: Response) => Number(/max-age=(\d+)/.exec(r.headers.get("cache-control") ?? "")?.[1] ?? 0) * 1000;
const cache = {
  async match(req: Request) {
    const hit = store.get(req.url);
    if (!hit || hit.until <= Date.now()) return undefined;
    // What Cloudflare really does: its browser time of 4 hours goes over a shorter one.
    const res = new Response(hit.body, hit.init);
    if (life(res) < 14400000) res.headers.set("cache-control", "public, max-age=14400");
    return res;
  },
  async put(req: Request, res: Response) {
    store.set(req.url, { until: Date.now() + life(res), init: { status: res.status, headers: [...res.headers] }, body: await res.text() });
  },
};
// Cloudflare's own copy of a storage file, kept for as long as the Worker asks.
const copies = new Map<string, { body: string; status: number; until: number }>();

const publish = (app: string, date: string) => {
  const n = Math.round((Date.parse(date) - Date.parse("2024-12-08")) / 86400000) + 1;
  files[`home/${app}.json`] = JSON.stringify({ app, date, made: date, days: "1".repeat(n), card: { title: `${app} ${date}`, url: "/" } });
};

async function visit(path = "/home.json"): Promise<{ status: number; keep: number; data: any }> {
  const jobs: Promise<unknown>[] = [];
  const res = await worker.fetch(new Request(`https://sandboxes.live${path}`, { headers: { referer: "https://sandboxes.live/" } }), env,
    { waitUntil: (p: Promise<unknown>) => jobs.push(p) } as unknown as ExecutionContext);
  await Promise.all(jobs);
  return { status: res.status, keep: life(res) / 1000, data: await res.json() };
}
const clock = (iso: string) => vi.setSystemTime(new Date(iso));
const shown = (d: any) => ["news", "genbox", "blog", "comic", "solver"].map((k) => d[k]?.date ?? null);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.spyOn(console, "log").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  files = {};
  storageUp = tableUp = true;
  tableEmpty = false;
  reads = 0;
  store.clear();
  copies.clear();
  vi.stubGlobal("caches", { default: cache });
  vi.stubGlobal("fetch", async (input: string, init?: { cf?: { cacheTtl?: number } }) => {
    if (input.startsWith(env.BLOB_BASE)) {
      const kept = copies.get(input);
      if (kept && kept.until > Date.now()) return new Response(kept.body, { status: kept.status });
      reads++;
      if (!storageUp) return new Response("down", { status: 503 });
      const body = files[input.slice(env.BLOB_BASE.length + 1)];
      const status = body === undefined ? 404 : 200;
      copies.set(input, { body: body ?? "", status, until: Date.now() + (init?.cf?.cacheTtl ?? 0) * 1000 });
      return new Response(body ?? "", { status });
    }
    if (!input.startsWith(env.TRAIDE_TABLE_URL as string)) throw new Error(`the home page asked ${input}`);
    if (!tableUp) return new Response("no", { status: 403 });
    if (tableEmpty) return new Response(JSON.stringify({ value: [] }));
    const from = Number(/RowKey ge '(\d+)'/.exec(new URL(input).searchParams.get("$filter") ?? "")?.[1] ?? 20700);
    const today = Math.floor(Date.now() / 86400000);
    return new Response(JSON.stringify({ value: Array.from({ length: today - from + 1 }, (_, i) => ({ RowKey: String(from + i).padStart(8, "0"), indexClose: 100 - i })) }));
  });
});
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("how long a browser keeps an answer", () => {
  it("is the same from Cloudflare's cache as from a fresh answer", async () => {
    clock("2026-12-31T12:00:00Z");
    files["aiblog/index.json"] = files["comicbook/index.json"] = JSON.stringify({ editions: [], episodes: [], arcs: [] });
    files["aiops/overview.json"] = "{}";
    for (const path of ["/aiblogindex?v=2", "/comicbookindex?v=2", "/ai-open-problem-solver/overview?v=2"]) {
      const fresh = await visit(path);
      const before = reads;
      const cached = await visit(path);
      expect(fresh.status).toBe(200);
      expect(fresh.keep).toBeLessThanOrEqual(300);
      expect(cached.keep).toBe(fresh.keep);
      expect(reads).toBe(before); // still answered from the cache
    }
  });
});

describe("an answer that went wrong", () => {
  it("is never kept: a refusal, a table that is down, or a line without points", async () => {
    clock("2027-01-01T17:24:00Z");
    const ask = async (referer: string) => {
      const jobs: Promise<unknown>[] = [];
      const res = await worker.fetch(new Request("https://sandboxes.live/traide/equity?period=all&v=2", { headers: { referer } }), env,
        { waitUntil: (p: Promise<unknown>) => jobs.push(p) } as unknown as ExecutionContext);
      await Promise.all(jobs);
      return [res.status, res.headers.get("cache-control"), ((await res.json()) as { points?: unknown[] }).points?.length];
    };
    expect(await ask("https://sandboxes.live/aiblog")).toEqual([403, "no-store", undefined]);
    tableUp = false;
    expect(await ask("https://sandboxes.live/traide")).toEqual([502, "no-store", undefined]);
    expect(store.size).toBe(0);
    tableUp = true;
    tableEmpty = true;
    expect(await ask("https://sandboxes.live/traide")).toEqual([200, "no-store", 0]);
    expect(store.size).toBe(0);
    tableEmpty = false;
    expect((await ask("https://sandboxes.live/traide")).slice(0, 2)).toEqual([200, "public, max-age=45"]);
    expect(store.size).toBe(1);
  });
});

describe("three days in a row", () => {
  it("moves from December 31 to January 1 by itself, app by app", async () => {
    clock("2026-12-30T12:00:00Z");
    APPS.forEach((a) => publish(a, "2026-12-30"));
    expect((await visit()).data.day).toBe("2026-12-30");

    clock("2026-12-31T12:00:00Z");
    // The comic's run is missed on this day.
    ["tomorrownews", "genbox", "aiblog", "aiops"].forEach((a) => publish(a, "2026-12-31"));
    let v = await visit();
    expect(shown(v.data)).toEqual(["2026-12-31", "2026-12-31", "2026-12-31", "2026-12-30", "2026-12-31"]);

    // Half a minute before midnight nothing may be kept longer than that half minute.
    clock("2026-12-31T23:59:30Z");
    v = await visit();
    expect(v.data.day).toBe("2026-12-31");
    expect(v.keep).toBeLessThanOrEqual(30);
    clock("2026-12-31T23:59:55Z");
    v = await visit(); // the edge's copy, and the browser may keep it for 5 s, not 30
    expect(v.keep).toBeLessThanOrEqual(5);

    clock("2027-01-01T00:00:00Z");
    v = await visit();
    expect(v.data.day).toBe("2027-01-01");
    expect(shown(v.data)[0]).toBe("2026-12-31"); // so the page says "31 December", not "today"
    expect((await visit("/home-history.json")).data.days.length).toBe(754);

    clock("2027-01-01T00:22:00Z");
    publish("tomorrownews", "2027-01-01");
    clock("2027-01-01T00:30:01Z");
    v = await visit();
    expect(shown(v.data)).toEqual(["2027-01-01", "2026-12-31", "2026-12-31", "2026-12-30", "2026-12-31"]);
    expect((await visit("/home-history.json")).data.days.length).toBe(755);
  });

  it("shows a new edition within 15 minutes, even with every copy as old as it can be", async () => {
    clock("2027-01-01T09:00:00Z");
    APPS.forEach((a) => publish(a, "2026-12-31"));
    await visit(); // storage copy made now, then the edition comes out one second later
    clock("2027-01-01T09:00:01Z");
    publish("aiblog", "2027-01-01");
    let browser = await visit();
    let expires = Date.now() + browser.keep * 1000;
    let t = Date.now();
    while (browser.data.blog.date !== "2027-01-01") {
      t += 1000;
      vi.setSystemTime(t);
      if (t >= expires) { browser = await visit(); expires = t + browser.keep * 1000; }
    }
    expect((t - Date.parse("2027-01-01T09:00:01Z")) / 60000).toBeLessThan(15);
  });
});

describe("when something is broken", () => {
  it("keeps the last good part when a file is broken, gone or storage is down", async () => {
    clock("2027-01-01T10:00:00Z");
    APPS.forEach((a) => publish(a, "2027-01-01"));
    await visit();
    clock("2027-01-01T10:10:00Z");
    files["home/aiblog.json"] = '{"date": "2027-01-';
    files["home/genbox.json"] = "{}";
    delete files["home/comicbook.json"];
    expect(shown((await visit()).data)).toEqual(Array(5).fill("2027-01-01"));
    clock("2027-01-01T10:20:00Z");
    storageUp = false;
    const v = await visit();
    expect(v.status).toBe(200);
    expect(shown(v.data)).toEqual(Array(5).fill("2027-01-01"));
  });

  it("works without the agent's table, first with the last line and then with none", async () => {
    clock("2027-01-01T10:00:00Z");
    APPS.forEach((a) => publish(a, "2027-01-01"));
    const line = (await visit()).data.traide;
    expect(line).toMatchObject({ until: "2027-01-01", days: 31, pct: -31 });
    expect(line.line.length).toBe(32);
    tableUp = false;
    clock("2027-01-01T11:00:00Z");
    expect((await visit()).data.traide).toEqual(line);
    store.clear();
    const v = await visit();
    expect(v.status).toBe(200);
    expect(v.data.traide.line).toEqual([]);
    expect(v.data.news.date).toBe("2027-01-01");
  });

  it("costs storage one read per file and four minutes, not one per visitor", async () => {
    clock("2027-01-01T10:00:00Z");
    APPS.forEach((a) => publish(a, "2027-01-01"));
    for (let i = 0; i < 100; i++) await visit(i % 2 ? "/home.json" : `/home.json?x=${i}`);
    for (let i = 0; i < 100; i++) await visit("/home-history.json");
    expect(reads).toBe(5);
  });
});
