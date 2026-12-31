// The Open Problem Solver's shareable problem pages and its public wording.
//
// The page itself is one static file on GitHub Pages (templates/aiopenproblemsolver.html). A
// problem's own link, /ai-open-problem-solver/riemann-hypothesis, is that same file with its own
// title, description, canonical and structured data, plus a short readable summary for readers
// without JavaScript. The page's script sees the path and opens the problem.
import wording from "../../AIOpenProblemSolver/public_wording.json";
import { ORIGIN, clip, esc, type SeoEnv } from "./seo";

export const AIOPS = "/ai-open-problem-solver";

// Same rules as AIOpenProblemSolver/history.py `clean`, from the same file.
const RULES = wording.rules.map((r) => {
  const cap = "cap" in r && r.cap === true;
  return { re: new RegExp(cap ? `${r.find}(\\w?)` : r.find, "gi"), with: r.with, cap };
});

/** Working-note wording ("Following the STOP directive, ...") turned into plain words. The
 *  stored entry is not changed, only what a reader sees. */
export function cleanText(s: string): string {
  for (const r of RULES) {
    s = r.cap ? s.replace(r.re, (_m, next: string) => r.with + (next ?? "").toUpperCase()) : s.replace(r.re, () => r.with);
  }
  return s;
}

/** cleanText on every string inside a value, except links. */
export function cleanDeep<T>(value: T): T {
  if (typeof value === "string") return cleanText(value) as T;
  if (Array.isArray(value)) return value.map(cleanDeep) as T;
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, k === "references" ? v : cleanDeep(v)])) as T;
  }
  return value;
}

/** One published entry as the page gets it: plain wording, without the duplicate raw reply. */
export function publicEntry(entry: Record<string, unknown>): Record<string, unknown> {
  const meta = { ...((entry.metadata as Record<string, unknown>) ?? {}) };
  delete meta.raw_response;
  return cleanDeep({ ...entry, metadata: meta });
}

export interface OverviewProblem {
  name: string;
  short: string;
  slug: string;
  id: string;
  description: string;
  updated: string;
  entries: number;
  score: number | null;
  last: string;
  line?: { label: string; from: string; days: number };
}

/** 0.0110 -> "0.011": enough digits to see a small move. */
export const pct = (p: number) => `${p >= 10 ? +p.toFixed(1) : +p.toPrecision(3)}%`;

/** The "Statement:" part of the stored description, without the emoji bullets. */
export function statementOf(description: string): string {
  const first = description.split("🔸").map((p) => p.trim()).filter(Boolean)[0] ?? "";
  return first.replace(/^(Statement|Open question):\s*/i, "").replace(/\s+/g, " ");
}

/** The static page with one problem's head and a readable summary. */
export function problemPage(html: string, p: OverviewProblem): string {
  const url = `${ORIGIN}${AIOPS}/${p.slug}`;
  const title = `${p.name}: an AI's daily attempts | AI Open Problem Solver`;
  const description = clip(`${statementOf(p.description)} An AI works on it every day: ${p.entries} daily notes, what it tried, what failed and how its own score moved.`, 200);
  const put = (re: RegExp, value: string) => {
    html = html.replace(re, (_m, a: string, b: string) => a + esc(value) + b);
  };
  put(/(<title>)[^<]*(<\/title>)/, title);
  put(/(<meta name="description" content=")[^"]*(")/, description);
  put(/(<link rel="canonical" href=")[^"]*(")/, url);
  put(/(<meta property="og:url" content=")[^"]*(")/, url);
  for (const kind of ['property="og', 'name="twitter']) {
    put(new RegExp(`(<meta ${kind}:title" content=")[^"]*(")`), title);
    put(new RegExp(`(<meta ${kind}:description" content=")[^"]*(")`), description);
  }
  const ld = {
    "@context": "https://schema.org",
    "@type": "BreadcrumbList",
    itemListElement: [
      { "@type": "ListItem", position: 1, name: "SandBoxes.live", item: `${ORIGIN}/` },
      { "@type": "ListItem", position: 2, name: "AI Open Problem Solver", item: `${ORIGIN}${AIOPS}` },
      { "@type": "ListItem", position: 3, name: p.name, item: url },
    ],
  };
  const summary = `<h1>${esc(p.name)}</h1><p>${esc(statementOf(p.description))}</p>
<p>${p.score === null ? "" : `The AI's own estimate of its progress: ${pct(p.score)}. `}Last update ${esc(p.updated)}: ${esc(p.last)}</p>${
    p.line ? `<p>Working on now: ${esc(p.line.label)}</p>` : ""}`;
  return html
    .replace("</head>", () => `<script type="application/ld+json">${JSON.stringify(ld).replace(/</g, "\\u003c")}</script>\n</head>`)
    .replace("<!--seed-->", () => summary);
}

const htmlResponse = (body: string, status: number) => new Response(body, {
  status,
  headers: { "content-type": "text/html; charset=utf-8", "cache-control": "public, max-age=300" },
});

export async function problemRoute(env: SeoEnv, slug: string): Promise<Response> {
  const [shell, data] = await Promise.all([
    fetch(`${env.PAGES_BASE ?? ORIGIN}${AIOPS}`, { cf: { cacheTtl: 300, cacheEverything: true } }),
    fetch(`${env.BLOB_BASE}/aiops/overview.json`, { cf: { cacheTtl: 300, cacheEverything: true } }),
  ]);
  if (!shell.ok || !data.ok) throw new Error(`page ${shell.status}, overview ${data.status}`);
  const { problems } = (await data.json()) as { problems: OverviewProblem[] };
  const problem = problems.find((p) => p.slug === slug);
  if (!problem) {
    return htmlResponse(`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>No such problem | AI Open Problem Solver</title></head>
<body style="font-family:system-ui;background:#0b1120;color:#f9fafb;padding:3rem 1.5rem"><h1>No such problem</h1>
<p><a style="color:#38bdf8" href="${AIOPS}">See all the problems</a></p></body></html>`, 404);
  }
  return htmlResponse(problemPage(await shell.text(), problem), 200);
}
