// Pages for search engines and link previews.
//
// The reader pages (/comicbook, /aiblog) are one static page each that load a day with fetch(),
// so a search engine sees one URL for the whole archive and a shared link shows no episode.
// These routes give every published day its own URL, with its own title, description,
// canonical, language alternates, social card and structured data, plus an archive page that
// links every day, an RSS feed and the sitemap.
//
// Everything comes from files sitepub.py publishes: the day's page and the two `pages.json`
// manifests (title, recap, image and when the content last changed, per page). A request costs
// at most four storage reads, well inside a Worker's subrequest budget.

import { AIOPS, problemRoute } from "./aiops";
import { fitPhone, fixMarkdownLinks, previewImage, rewriteMedia } from "./media";

export interface SeoEnv {
  BLOB_BASE: string;
  PAGES_BASE?: string; // only for local testing: where the static pages are
}

export const ORIGIN = "https://sandboxes.live";
const GA_ID = "G-4C6ZLXGB36";
const CLARITY = { comicbook: "wov9qpoj0m", aiblog: "t77ktota2r" };
const SITE_CARD = `${ORIGIN}/static/og-card.jpg`;

export const CB_LANGS = ["en", "it", "fa"] as const;
export type Lang = (typeof CB_LANGS)[number];

interface ComicEntry {
  title: string;
  subtitle?: string;
  number: number | null;
  recap: string;
  teaser?: string;
  image: string;
  updated?: string;
}
interface BlogEntry {
  title: string;
  description: string;
  image: string;
  image_alt?: string;
  updated?: string;
}
type Manifest<T> = Record<string, T>;
interface ComicIndex {
  episodes: { arc_id: string; arc_title: string; date: string; episode_number: number }[];
}
interface BlogIndex {
  editions: string[];
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

async function get(env: SeoEnv, path: string, ttl = 300): Promise<string | null> {
  const res = await fetch(`${env.BLOB_BASE}/${path}`, { cf: { cacheTtl: ttl, cacheEverything: true } });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`blob ${path}: HTTP ${res.status}`);
  return res.text();
}

async function getJson<T>(env: SeoEnv, path: string, ttl = 300): Promise<T | null> {
  const body = await get(env, path, ttl);
  return body === null ? null : (JSON.parse(body) as T);
}

export function esc(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const ENTITIES: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ", bull: "•", rsquo: "’", lsquo: "‘", ldquo: "“", rdquo: "”", mdash: "—", ndash: "–", hellip: "…" };

export function decode(s: string): string {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e: string) => {
    if (e[0] === "#") {
      const code = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : m;
    }
    return ENTITIES[e.toLowerCase()] ?? m;
  });
}

/** Visible text of an HTML fragment. */
export function textOf(fragment: string): string {
  return decode(fragment.replace(/<br\s*\/?>/gi, " ").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
}

/** Shorten to a search-result length on a word boundary. */
export function clip(s: string, n = 158): string {
  s = s.replace(/\s+/g, " ").trim();
  if (s.length <= n) return s;
  const cut = s.slice(0, n - 1);
  const space = cut.lastIndexOf(" ");
  return (space > n * 0.6 ? cut.slice(0, space) : cut).replace(/[\s,.;:،]+$/, "") + "…";
}

export const isoOf = (flat: string) => `${flat.slice(0, 4)}-${flat.slice(4, 6)}-${flat.slice(6, 8)}`;
export const flatOf = (iso: string) => iso.replace(/-/g, "").slice(0, 8);

function ldJson(obj: unknown): string {
  return `<script type="application/ld+json">${JSON.stringify(obj).replace(/</g, "\\u003c")}</script>`;
}

function page(body: string, status = 200, maxAge = 300): Response {
  return new Response(body, {
    status,
    headers: { "content-type": "text/html; charset=utf-8", "cache-control": `public, max-age=${maxAge}` },
  });
}

function xml(body: string, type: string, maxAge = 900): Response {
  return new Response(body, { headers: { "content-type": `${type}; charset=utf-8`, "cache-control": `public, max-age=${maxAge}` } });
}

/** Both analytics tags, loaded after the page so they never hold up the first paint. */
export function analytics(clarityId: string): string {
  return `<script>
window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${GA_ID}');
addEventListener('load',function(){setTimeout(function(){
(function(c,l,a,r,i,t,y){c[a]=c[a]||function(){(c[a].q=c[a].q||[]).push(arguments)};t=l.createElement(r);t.async=1;t.src="https://www.clarity.ms/tag/"+i;y=l.getElementsByTagName(r)[0];y.parentNode.insertBefore(t,y);})(window,document,"clarity","script","${clarityId}");
var g=document.createElement('script');g.async=true;g.src='https://www.googletagmanager.com/gtag/js?id=${GA_ID}';document.head.appendChild(g);
},2500);});
</script>`;
}

// The page-wide rules, for the pages built here. A blog post keeps its own and gets PARTS only.
const BASE_CSS = `:root{color-scheme:dark}
body{margin:0;background:#0b0b18;color:#e6e6f2;font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
a{color:#ffa36b}
main{max-width:1000px;margin:0 auto;padding:0 20px 32px}
`;
const PARTS_CSS = `.sbx-bar{max-width:1000px;margin:0 auto;padding:14px 20px;display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;justify-content:space-between}
.sbx-crumbs{font-size:15px;color:#b4b4d0}
.sbx-crumbs a{color:#d6d6ee;text-decoration:none}
.sbx-crumbs a:hover{text-decoration:underline}
.sbx-crumbs .sbx-brand{font-weight:800;color:#fff}
.sbx-langs a{display:inline-block;margin-left:6px;padding:2px 10px;border:1px solid #3a3a62;border-radius:6px;color:#d6d6ee;text-decoration:none;font-size:14px}
.sbx-langs a[aria-current]{background:#ff6b2b;border-color:#ff6b2b;color:#140a04;font-weight:700}
.sbx-wrap{max-width:1000px;margin:0 auto;padding:0 20px}
.sbx-pager{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;margin:28px 0 12px;font-size:15px}
.sbx-pager a{color:#ffa36b}
.sbx-about{color:#c2c2dc;max-width:760px;font-size:15px}
.sbx-foot{max-width:1000px;margin:0 auto;padding:18px 20px 40px;color:#a8a8c6;font-size:14px;border-top:1px solid #23233d}
.sbx-foot a{color:#d6d6ee}
h1.sbx-h1{font-size:30px;line-height:1.2;margin:8px 0 6px}
.sbx-list{list-style:none;padding:0;margin:0 0 26px}
.sbx-list li{padding:6px 0;border-bottom:1px solid #1d1d33}
.sbx-list time{color:#b4b4d0;font-variant-numeric:tabular-nums;margin-right:10px}
.sbx-list .sbx-alt a{margin-left:8px;font-size:14px}
h2.sbx-h2{font-size:20px;margin:30px 0 6px}`;
const CSS = BASE_CSS + PARTS_CSS;

interface Head {
  lang: string;
  title: string;
  description: string;
  url: string;
  image?: string;
  imageAlt?: string;
  type?: "website" | "article";
  alternates?: [string, string][];
  locale?: string;
  feed?: [string, string];
  icon: string;
  clarity: string;
  jsonld: unknown;
  robots?: string;
  published?: string;
}

function head(h: Head): string {
  const alt = (h.alternates ?? []).map(([l, u]) => `<link rel="alternate" hreflang="${l}" href="${esc(u)}">`).join("\n");
  const image = previewImage(h.image || SITE_CARD);
  return `<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(h.title)}</title>
<meta name="description" content="${esc(h.description)}">
<meta name="robots" content="${h.robots ?? "index, follow, max-image-preview:large"}">
<link rel="canonical" href="${esc(h.url)}">
${alt}
${h.feed ? `<link rel="alternate" type="application/rss+xml" title="${esc(h.feed[0])}" href="${h.feed[1]}">` : ""}
<meta property="og:site_name" content="SandBoxes.live">
<meta property="og:type" content="${h.type ?? "website"}">
<meta property="og:title" content="${esc(h.title)}">
<meta property="og:description" content="${esc(h.description)}">
<meta property="og:url" content="${esc(h.url)}">
<meta property="og:image" content="${esc(image)}">
${h.imageAlt ? `<meta property="og:image:alt" content="${esc(h.imageAlt)}">` : ""}
<meta property="og:locale" content="${h.locale ?? "en_US"}">
${h.published ? `<meta property="article:published_time" content="${h.published}">` : ""}
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${esc(h.title)}">
<meta name="twitter:description" content="${esc(h.description)}">
<meta name="twitter:image" content="${esc(image)}">
${h.imageAlt ? `<meta name="twitter:image:alt" content="${esc(h.imageAlt)}">` : ""}
<link rel="icon" type="image/png" sizes="96x96" href="${h.icon}">
<link rel="apple-touch-icon" href="${h.icon.replace("-96.png", "-180.png")}">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
${ldJson(h.jsonld)}
${analytics(h.clarity)}`;
}

function crumbsLd(items: [string, string | null][]) {
  return {
    "@type": "BreadcrumbList",
    itemListElement: items.map(([name, item], i) => ({ "@type": "ListItem", position: i + 1, name, ...(item ? { item } : {}) })),
  };
}

function crumbsHtml(items: [string, string | null][]): string {
  return items
    .map(([name, item], i) => (item ? `<a href="${esc(item.replace(ORIGIN, "") || "/")}"${i === 0 ? ' class="sbx-brand"' : ""}>${esc(name)}</a>` : `<span aria-current="page">${esc(name)}</span>`))
    .join(" › ");
}

const PUBLISHER = { "@type": "Organization", name: "SandBoxes.live", url: `${ORIGIN}/` };

function footer(): string {
  return `<footer class="sbx-foot">SandBoxes.live is a hobby playground of AI projects that publish something new every day.
<a href="/">All projects</a> · <a href="/comicbook/archive">ComicBook archive</a> · <a href="/aiblog/archive">AI Blog archive</a> ·
<a href="https://github.com/abozaralizadeh/SandBox">Source on GitHub</a></footer>`;
}

// ---------------------------------------------------------------------------
// ComicBook
// ---------------------------------------------------------------------------

const CB_TEXT = {
  en: {
    name: "English", short: "EN", locale: "en_US", dir: "ltr", sep: ", ", episode: "Episode", archive: "Archive",
    reader: "Open in the comic reader", prev: "Previous", next: "Next",
    title: (t: string, n: number | string) => `${t}, Episode ${n} | Daily AI comic`,
    desc: (t: string, n: number | string, r: string) => `Episode ${n} of ${t}, a daily AI comic. ${r}`,
    about: "ComicBook is a daily AI comic on SandBoxes.live. A new episode comes out every day in English, Italian and Persian, and each story runs over several episodes.",
  },
  it: {
    name: "Italiano", short: "IT", locale: "it_IT", dir: "ltr", sep: ", ", episode: "Episodio", archive: "Archivio",
    reader: "Apri nel lettore", prev: "Precedente", next: "Successivo",
    title: (t: string, n: number | string) => `${t}, Episodio ${n} | Fumetto AI quotidiano`,
    desc: (t: string, n: number | string, r: string) => `Episodio ${n} di ${t}, un fumetto quotidiano fatto con l'IA. ${r}`,
    about: "ComicBook è un fumetto quotidiano fatto con l'IA su SandBoxes.live. Ogni giorno esce un nuovo episodio in inglese, italiano e persiano, e ogni storia continua per più episodi.",
  },
  fa: {
    name: "فارسی", short: "FA", locale: "fa_IR", dir: "rtl", sep: "، ", episode: "قسمت", archive: "آرشیو",
    reader: "باز کردن در کمیک‌خوان", prev: "قبلی", next: "بعدی",
    title: (t: string, n: number | string) => `${t}، قسمت ${n} | کمیک روزانه با هوش مصنوعی`,
    desc: (t: string, n: number | string, r: string) => `قسمت ${n} از «${t}»، یک کمیک روزانه ساخته‌شده با هوش مصنوعی. ${r}`,
    about: "ComicBook یک کمیک روزانه با هوش مصنوعی در SandBoxes.live است. هر روز یک قسمت تازه به انگلیسی، ایتالیایی و فارسی منتشر می‌شود و هر داستان در چند قسمت ادامه پیدا می‌کند.",
  },
} as const;

export const comicUrl = (iso: string, lang: Lang) => `${ORIGIN}/comicbook/${iso}${lang === "en" ? "" : `/${lang}`}`;

/** Title, number, recap and first panel straight from a published page. */
export function comicFacts(html: string): ComicEntry {
  const pick = (re: RegExp) => {
    const m = re.exec(html);
    return m ? textOf(m[1]) : "";
  };
  const num = /\d+/.exec(pick(/<div class="comic-meta">([\s\S]*?)<\/div>/));
  const full = /data-full="([^"]+)"/.exec(html);
  return {
    title: pick(/<h1 class="comic-title">([\s\S]*?)<\/h1>/),
    subtitle: pick(/<div class="comic-subtitle">([\s\S]*?)<\/div>/),
    number: num ? +num[0] : null,
    recap: pick(/<div class="comic-recap">([\s\S]*?)<\/div>/),
    image: full ? decode(full[1]) : "",
  };
}

/** The first panel is the page's largest paint: load it at once instead of lazily. */
export function eagerFirstImage(html: string): string {
  return html.replace(/<img\b[^>]*>/, (tag) => tag.replace(/\sloading="lazy"/, "").replace(/<img\b/, '<img fetchpriority="high"'));
}

/**
 * Each episode loads its own Google Fonts with display=swap, so its text is redrawn when they
 * arrive and the panels below it jump (CLS 0.11 in Lighthouse). On the crawlable day page the
 * font only shows if it is there in time; the comic reader keeps swap.
 */
export function steadyFonts(html: string): string {
  return html.replace(/(fonts\.googleapis\.com\/css2\?[^"')]*?)display=swap/g, "$1display=optional");
}

function langsFor(flat: string, manifest: Manifest<unknown> | null, current?: Lang): Lang[] {
  return CB_LANGS.filter((l) => (manifest ? `${flat}_${l}` in manifest : false) || l === current);
}

function alternatesFor(iso: string, langs: Lang[]): [string, string][] {
  const alts: [string, string][] = langs.map((l) => [l, comicUrl(iso, l)]);
  if (langs.includes("en")) alts.push(["x-default", comicUrl(iso, "en")]);
  return alts;
}

async function comicDay(env: SeoEnv, iso: string, lang: Lang): Promise<Response> {
  const flat = flatOf(iso);
  const [file, manifest, index] = await Promise.all([
    get(env, `comicbook/${flat}_${lang}.html`),
    getJson<Manifest<ComicEntry>>(env, "comicbook/pages.json"),
    getJson<ComicIndex>(env, "comicbook/index.json"),
  ]);
  if (file === null) return notFound("comicbook");
  const html = file.replace(/^<!--arc:[^>]*-->\n/, "");
  const eps = (index?.episodes ?? []).slice().sort((a, b) => a.date.localeCompare(b.date));
  const i = eps.findIndex((e) => e.date === flat);
  const facts = comicFacts(html);
  facts.title ||= eps[i]?.arc_title || "ComicBook";
  facts.number ??= eps[i]?.episode_number ?? null;
  const t = CB_TEXT[lang];
  const n = facts.number ?? "";
  const url = comicUrl(iso, lang);
  const langs = langsFor(flat, manifest, lang);
  const updated = manifest?.[`${flat}_${lang}`]?.updated;
  const link = (e: { date: string; episode_number: number; arc_title: string } | undefined, rel: string, label: string) => {
    if (!e) return "<span></span>";
    const l: Lang = manifest && `${e.date}_${lang}` in manifest ? lang : "en";
    const who = manifest?.[`${e.date}_${l}`]?.title || e.arc_title;
    return `<a rel="${rel}" href="${esc(comicUrl(isoOf(e.date), l).replace(ORIGIN, ""))}">${rel === "prev" ? "← " : ""}${esc(label)}: ${esc(who)}${t.sep}${t.episode} ${e.episode_number}${rel === "next" ? " →" : ""}</a>`;
  };

  const crumbs: [string, string | null][] = [
    ["SandBoxes.live", `${ORIGIN}/`],
    ["ComicBook", `${ORIGIN}/comicbook`],
    [t.archive, `${ORIGIN}/comicbook/archive`],
    [`${t.episode} ${n}`, null],
  ];
  const name = `${facts.title}${t.sep}${t.episode} ${n}`;
  const jsonld = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "ComicIssue",
        "@id": `${url}#episode`,
        url,
        name,
        headline: clip(name, 110),
        issueNumber: facts.number ?? undefined,
        datePublished: iso,
        ...(updated ? { dateModified: updated } : {}),
        inLanguage: lang,
        description: facts.recap,
        ...(facts.image ? { image: [previewImage(facts.image)] } : {}),
        isAccessibleForFree: true,
        isPartOf: { "@type": "ComicSeries", name: facts.title },
        publisher: PUBLISHER,
      },
      crumbsLd(crumbs),
    ],
  };

  const reader = `/comicbook?date=${iso}${lang === "en" ? "" : `&amp;lang=${lang}`}`;
  const langLinks = langs
    .map((l) => `<a href="${esc(comicUrl(iso, l).replace(ORIGIN, ""))}" hreflang="${l}" lang="${l}"${l === lang ? ' aria-current="page"' : ""}>${CB_TEXT[l].short}</a>`)
    .join("");

  return page(`<!doctype html>
<html lang="${lang}" dir="${t.dir}">
<head>
${head({
    lang, title: t.title(facts.title, n), description: clip(t.desc(facts.title, n, facts.recap)), url,
    image: facts.image, imageAlt: name, type: "article", alternates: alternatesFor(iso, langs),
    locale: t.locale, feed: ["ComicBook", "/comicbook/feed.xml"], icon: "/static/icons/comicbook-96.png",
    clarity: CLARITY.comicbook, jsonld, published: iso,
  })}
<style>${CSS}</style>
</head>
<body>
<div class="sbx-bar" role="navigation" aria-label="Breadcrumb">
<div class="sbx-crumbs">${crumbsHtml(crumbs)}</div>
<div class="sbx-langs" aria-label="Language">${langLinks}</div>
</div>
<main>
${rewriteMedia(steadyFonts(eagerFirstImage(html)))}
<div class="sbx-pager" role="navigation" aria-label="Episodes">${link(eps[i - 1], "prev", t.prev)}<a href="${reader}">${t.reader}</a>${link(eps[i + 1], "next", t.next)}</div>
<p class="sbx-about">${esc(t.about)}</p>
</main>
${footer()}
</body>
</html>`);
}

async function comicArchive(env: SeoEnv): Promise<Response> {
  const [manifest, index] = await Promise.all([
    getJson<Manifest<ComicEntry>>(env, "comicbook/pages.json"),
    getJson<ComicIndex>(env, "comicbook/index.json"),
  ]);
  const eps = (index?.episodes ?? []).slice().sort((a, b) => a.date.localeCompare(b.date));
  const arcs: { id: string; title: string; eps: typeof eps }[] = [];
  for (const e of eps) {
    let arc = arcs.find((a) => a.id === e.arc_id);
    if (!arc) arcs.push((arc = { id: e.arc_id, title: e.arc_title, eps: [] }));
    arc.eps.push(e);
  }
  arcs.reverse();
  const first = eps[0] ? isoOf(eps[0].date) : "";
  const sections = arcs
    .map((a) => {
      const items = a.eps
        .map((e) => {
          const iso = isoOf(e.date);
          const others = langsFor(e.date, manifest).filter((l) => l !== "en");
          const alt = others.map((l) => `<a href="${comicUrl(iso, l).replace(ORIGIN, "")}" hreflang="${l}" lang="${l}">${CB_TEXT[l].short}</a>`).join("");
          return `<li><time datetime="${iso}">${iso}</time><a href="/comicbook/${iso}">Episode ${e.episode_number}</a><span class="sbx-alt">${alt}</span></li>`;
        })
        .join("\n");
      return `<section id="${esc(a.id)}"><h2 class="sbx-h2">${esc(a.title)}</h2>\n<ol class="sbx-list">\n${items}\n</ol></section>`;
    })
    .join("\n");
  const url = `${ORIGIN}/comicbook/archive`;
  const title = "ComicBook archive: every episode of the daily AI comic";
  const description = clip(`Every episode of ComicBook, a daily AI comic on SandBoxes.live: ${eps.length} episodes in ${arcs.length} stories since ${first}, in English with Italian and Persian versions.`);
  const crumbs: [string, string | null][] = [["SandBoxes.live", `${ORIGIN}/`], ["ComicBook", `${ORIGIN}/comicbook`], ["Archive", null]];
  const jsonld = {
    "@context": "https://schema.org",
    "@graph": [{ "@type": "CollectionPage", url, name: title, description, inLanguage: "en", isPartOf: { "@type": "WebSite", name: "SandBoxes.live", url: `${ORIGIN}/` } }, crumbsLd(crumbs)],
  };
  return page(`<!doctype html>
<html lang="en">
<head>
${head({ lang: "en", title, description, url, feed: ["ComicBook", "/comicbook/feed.xml"], icon: "/static/icons/comicbook-96.png", clarity: CLARITY.comicbook, jsonld })}
<style>${CSS}</style>
</head>
<body>
<div class="sbx-bar" role="navigation" aria-label="Breadcrumb"><div class="sbx-crumbs">${crumbsHtml(crumbs)}</div></div>
<main>
<h1 class="sbx-h1">ComicBook archive</h1>
<p class="sbx-about">Every episode of ComicBook, the daily AI comic on SandBoxes.live, grouped by story with the newest first.
${eps.length} episodes in ${arcs.length} stories since ${first}. Each one is in English, and most days also have an Italian and a Persian version.
Read today's episode in the <a href="/comicbook">comic reader</a> or follow the <a href="/comicbook/feed.xml">RSS feed</a>.</p>
${sections}
</main>
${footer()}
</body>
</html>`, 200, 900);
}

// ---------------------------------------------------------------------------
// AI Blog
// ---------------------------------------------------------------------------

export const blogUrl = (iso: string) => `${ORIGIN}/aiblog/${iso}`;

/** A day whose stored "post" is only a placeholder line (no title at all). */
function isEmptyPost(manifest: Manifest<BlogEntry> | null, iso: string): boolean {
  const e = manifest?.[flatOf(iso)];
  return !!e && !e.title;
}

/** Title, description and banner straight from a published post. */
export function blogFacts(html: string): BlogEntry {
  const h1 = /<h1[^>]*>([\s\S]*?)<\/h1>/i.exec(html);
  const tt = /<title>([\s\S]*?)<\/title>/i.exec(html);
  const md = /<meta\s+name="description"\s+content="([^"]*)"/i.exec(html);
  let description = md ? textOf(md[1]) : "";
  if (!description) {
    for (const m of html.matchAll(/<p[^>]*>([\s\S]*?)<\/p>/gi)) {
      const p = textOf(m[1]);
      if (p.length >= 80) {
        description = p;
        break;
      }
    }
  }
  const img = /<img\b[^>]*>/i.exec(html)?.[0] ?? "";
  return {
    title: textOf(h1?.[1] ?? tt?.[1] ?? ""),
    description,
    image: decode(/\ssrc="([^"]+)"/.exec(img)?.[1] ?? ""),
    image_alt: textOf(/\salt="([^"]*)"/.exec(img)?.[1] ?? ""),
  };
}

async function blogDay(env: SeoEnv, iso: string): Promise<Response> {
  const flat = flatOf(iso);
  const [post, manifest, index] = await Promise.all([
    get(env, `aiblog/${flat}.html`),
    getJson<Manifest<BlogEntry>>(env, "aiblog/pages.json"),
    getJson<BlogIndex>(env, "aiblog/index.json"),
  ]);
  const facts = post === null ? null : blogFacts(post);
  // A day the generator only stored "no content today" for has nothing to show or index.
  if (post === null || !facts || !facts.title) return notFound("aiblog");
  const title = facts.title;
  const url = blogUrl(iso);
  const updated = manifest?.[flat]?.updated;
  const dates = (index?.editions ?? []).map((d) => d.slice(0, 10)).filter((d) => !isEmptyPost(manifest, d)).sort();
  const i = dates.indexOf(iso);
  const near = (d: string | undefined, rel: string) =>
    d ? `<a rel="${rel}" href="/aiblog/${d}">${rel === "prev" ? "← " : ""}${esc(manifest?.[flatOf(d)]?.title || `Post of ${d}`)}${rel === "next" ? " →" : ""}</a>` : "<span></span>";
  const crumbs: [string, string | null][] = [["SandBoxes.live", `${ORIGIN}/`], ["AI Blog", `${ORIGIN}/aiblog`], ["Archive", `${ORIGIN}/aiblog/archive`], [iso, null]];
  const jsonld = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "BlogPosting",
        "@id": `${url}#post`,
        mainEntityOfPage: url,
        url,
        headline: clip(title, 110),
        description: facts.description,
        ...(facts.image ? { image: [previewImage(facts.image)] } : {}),
        datePublished: iso,
        ...(updated ? { dateModified: updated } : {}),
        inLanguage: "en",
        author: { "@type": "Organization", name: "SandBoxes.live AI Blog", url: `${ORIGIN}/aiblog` },
        publisher: PUBLISHER,
        isPartOf: { "@type": "Blog", name: "AI Blog", url: `${ORIGIN}/aiblog` },
      },
      crumbsLd(crumbs),
    ],
  };
  const extra = head({
    lang: "en", title: `${title} | AI Blog`, description: clip(facts.description || title), url, image: facts.image, imageAlt: facts.image_alt,
    type: "article", feed: ["AI Blog", "/aiblog/feed.xml"], icon: "/static/icons/aiblog-96.png", clarity: CLARITY.aiblog, jsonld, published: iso,
  })
    // The post brings its own charset, viewport and description: keep those, add the rest.
    .replace(/<meta charset="utf-8">\n<meta name="viewport"[^>]*>\n/, "")
    .replace(/<title>[\s\S]*?<\/title>\n/, "")
    .replace(/<meta name="description"[^>]*>\n/, "");
  const ownDescription = /<meta\s+name="description"/i.test(post);
  const bar = `<style>${PARTS_CSS}
.sbx-shell{background:#0b0b18;color:#e6e6f2;font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.sbx-shell a{color:#ffa36b}</style>
<div class="sbx-shell"><div class="sbx-bar" role="navigation" aria-label="Breadcrumb"><div class="sbx-crumbs">${crumbsHtml(crumbs)}</div></div></div>`;
  const tail = `<div class="sbx-shell"><div class="sbx-bar sbx-pager" role="navigation" aria-label="Posts">${near(dates[i - 1], "prev")}<a href="/aiblog#${iso}">Open in the blog reader</a>${near(dates[i + 1], "next")}</div>
<p class="sbx-wrap sbx-about">AI Blog is a daily post about new AI research on SandBoxes.live, researched and written by AI agents every day.</p>
${footer()}</div>`;
  let html = post
    .replace(/<title>([\s\S]*?)<\/title>/i, (_m, t: string) => `<title>${esc(textOf(t))} | AI Blog</title>`)
    .replace(/<head[^>]*>/i, (m) => `${m}\n${extra}\n${ownDescription ? "" : `<meta name="description" content="${esc(clip(facts.description || title))}">`}`)
    .replace(/<body[^>]*>/i, (m) => `${m}\n${bar}`)
    .replace(/<\/body>/i, `${tail}\n</body>`);
  if (!/<title>/i.test(html)) html = html.replace(/<head[^>]*>/i, (m) => `${m}\n<title>${esc(title)} | AI Blog</title>`);
  return page(fitPhone(fixMarkdownLinks(rewriteMedia(eagerFirstImage(html)))));
}

async function blogArchive(env: SeoEnv): Promise<Response> {
  const [manifest, index] = await Promise.all([
    getJson<Manifest<BlogEntry>>(env, "aiblog/pages.json"),
    getJson<BlogIndex>(env, "aiblog/index.json"),
  ]);
  const dates = (index?.editions ?? []).map((d) => d.slice(0, 10)).filter((d) => !isEmptyPost(manifest, d)).sort().reverse();
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const groups = new Map<string, string[]>();
  for (const d of dates) {
    const key = `${MONTHS[+d.slice(5, 7) - 1]} ${d.slice(0, 4)}`;
    groups.set(key, [...(groups.get(key) ?? []), d]);
  }
  const sections = [...groups]
    .map(([month, ds]) => `<section><h2 class="sbx-h2">${month}</h2>\n<ul class="sbx-list">\n${ds
      .map((d) => `<li><time datetime="${d}">${d}</time><a href="/aiblog/${d}">${esc(manifest?.[flatOf(d)]?.title || `Post of ${d}`)}</a></li>`)
      .join("\n")}\n</ul></section>`)
    .join("\n");
  const url = `${ORIGIN}/aiblog/archive`;
  const title = "AI Blog archive: a daily post on new AI research";
  const first = dates[dates.length - 1] ?? "";
  const description = clip(`Every post of AI Blog on SandBoxes.live: ${dates.length} daily articles on new AI research papers and ideas since ${first}, researched and written by AI agents.`);
  const crumbs: [string, string | null][] = [["SandBoxes.live", `${ORIGIN}/`], ["AI Blog", `${ORIGIN}/aiblog`], ["Archive", null]];
  const jsonld = {
    "@context": "https://schema.org",
    "@graph": [{ "@type": "CollectionPage", url, name: title, description, inLanguage: "en", isPartOf: { "@type": "WebSite", name: "SandBoxes.live", url: `${ORIGIN}/` } }, crumbsLd(crumbs)],
  };
  return page(`<!doctype html>
<html lang="en">
<head>
${head({ lang: "en", title, description, url, feed: ["AI Blog", "/aiblog/feed.xml"], icon: "/static/icons/aiblog-96.png", clarity: CLARITY.aiblog, jsonld })}
<style>${CSS}</style>
</head>
<body>
<div class="sbx-bar" role="navigation" aria-label="Breadcrumb"><div class="sbx-crumbs">${crumbsHtml(crumbs)}</div></div>
<main>
<h1 class="sbx-h1">AI Blog archive</h1>
<p class="sbx-about">Every post of AI Blog, a daily article on new AI research, researched and written by AI agents on SandBoxes.live.
${dates.length} posts since ${first}, newest first. Read today's post in the <a href="/aiblog">blog reader</a> or follow the <a href="/aiblog/feed.xml">RSS feed</a>.</p>
${sections}
</main>
${footer()}
</body>
</html>`, 200, 900);
}

// ---------------------------------------------------------------------------
// Feeds and the sitemap
// ---------------------------------------------------------------------------

const cdata = (s: string) => `<![CDATA[${s.replace(/]]>/g, "]]]]><![CDATA[>")}]]>`;

function rfc822(iso: string): string {
  return new Date(`${iso.slice(0, 10)}T00:00:00Z`).toUTCString();
}

function rss(title: string, link: string, self: string, description: string, items: string[]): string {
  return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
<channel>
<title>${esc(title)}</title>
<link>${link}</link>
<atom:link href="${self}" rel="self" type="application/rss+xml"/>
<description>${esc(description)}</description>
<language>en</language>
${items.join("\n")}
</channel>
</rss>`;
}

async function comicFeed(env: SeoEnv): Promise<Response> {
  const manifest = (await getJson<Manifest<ComicEntry>>(env, "comicbook/pages.json")) ?? {};
  const days = Object.keys(manifest).filter((k) => k.endsWith("_en")).sort().reverse().slice(0, 30);
  const items = days.map((k) => {
    const e = manifest[k];
    const iso = isoOf(k);
    const url = comicUrl(iso, "en");
    const body = `${e.image ? `<p><img src="${esc(previewImage(e.image))}" alt="${esc(e.title)}"></p>` : ""}<p>${esc(e.recap)}</p>`;
    return `<item><title>${esc(`${e.title}, Episode ${e.number ?? ""}`)}</title><link>${url}</link><guid isPermaLink="true">${url}</guid><pubDate>${rfc822(iso)}</pubDate><description>${cdata(body)}</description></item>`;
  });
  return xml(rss("ComicBook, a daily AI comic", `${ORIGIN}/comicbook`, `${ORIGIN}/comicbook/feed.xml`,
    "A new episode of an AI comic every day, with stories that run over several episodes.", items), "application/rss+xml");
}

async function blogFeed(env: SeoEnv): Promise<Response> {
  const manifest = (await getJson<Manifest<BlogEntry>>(env, "aiblog/pages.json")) ?? {};
  const days = Object.keys(manifest).filter((k) => manifest[k].title).sort().reverse().slice(0, 30);
  const items = days.map((k) => {
    const e = manifest[k];
    const iso = isoOf(k);
    const url = blogUrl(iso);
    const body = `${e.image ? `<p><img src="${esc(previewImage(e.image))}" alt="${esc(e.image_alt || e.title)}"></p>` : ""}<p>${esc(e.description)}</p>`;
    return `<item><title>${esc(e.title || `AI Blog, ${iso}`)}</title><link>${url}</link><guid isPermaLink="true">${url}</guid><pubDate>${rfc822(iso)}</pubDate><description>${cdata(body)}</description></item>`;
  });
  return xml(rss("AI Blog on SandBoxes.live", `${ORIGIN}/aiblog`, `${ORIGIN}/aiblog/feed.xml`,
    "A daily post on new AI research, researched and written by AI agents.", items), "application/rss+xml");
}

const newest = (values: (string | undefined)[]) => values.filter(Boolean).sort().pop() as string | undefined;

export function sitemapXml(comics: Manifest<ComicEntry>, blogs: Manifest<BlogEntry>, tnLatest?: string, gbLive?: string,
  problems: { slug: string; updated: string }[] = []): string {
  const urls: string[] = [];
  const add = (loc: string, lastmod?: string, alts: [string, string][] = []) =>
    urls.push(`<url><loc>${esc(loc)}</loc>${lastmod ? `<lastmod>${lastmod}</lastmod>` : ""}${alts
      .map(([l, u]) => `<xhtml:link rel="alternate" hreflang="${l}" href="${esc(u)}"/>`)
      .join("")}</url>`);
  const comicNewest = newest(Object.values(comics).map((e) => e.updated));
  const blogNewest = newest(Object.values(blogs).map((e) => e.updated));
  add(`${ORIGIN}/`, newest([comicNewest, blogNewest, tnLatest, gbLive]));
  add(`${ORIGIN}/comicbook`, comicNewest);
  add(`${ORIGIN}/comicbook/archive`, comicNewest);
  add(`${ORIGIN}/aiblog`, blogNewest);
  add(`${ORIGIN}/aiblog/archive`, blogNewest);
  add(`${ORIGIN}/tomorrownews`, tnLatest);
  add(`${ORIGIN}/genbox`, gbLive);
  add(`${ORIGIN}${AIOPS}`, newest(problems.map((p) => p.updated)));
  for (const p of problems) add(`${ORIGIN}${AIOPS}/${p.slug}`, p.updated);

  const days = [...new Set(Object.keys(comics).map((k) => k.slice(0, 8)))].sort().reverse();
  for (const flat of days) {
    const iso = isoOf(flat);
    const langs = langsFor(flat, comics);
    const alts = alternatesFor(iso, langs);
    for (const l of langs) add(comicUrl(iso, l), comics[`${flat}_${l}`]?.updated, alts);
  }
  for (const flat of Object.keys(blogs).sort().reverse()) if (blogs[flat].title) add(blogUrl(isoOf(flat)), blogs[flat].updated);
  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${urls.join("\n")}
</urlset>`;
}

async function sitemap(env: SeoEnv): Promise<Response> {
  const [comics, blogs, tn, gb, ps] = await Promise.all([
    getJson<Manifest<ComicEntry>>(env, "comicbook/pages.json"),
    getJson<Manifest<BlogEntry>>(env, "aiblog/pages.json"),
    getJson<{ latest?: { en?: string } }>(env, "tomorrownews/index.json"),
    getJson<{ live?: string }>(env, "genbox/channels.json"),
    getJson<{ problems: { slug: string; updated: string }[] }>(env, "aiops/overview.json"),
  ]);
  const tnLatest = tn?.latest?.en ? `${tn.latest.en.slice(0, 10)}` : undefined;
  return xml(sitemapXml(comics ?? {}, blogs ?? {}, tnLatest, gb?.live, ps?.problems), "application/xml");
}

function notFound(project: "comicbook" | "aiblog"): Response {
  const name = project === "comicbook" ? "ComicBook" : "AI Blog";
  return page(`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>Nothing published on this date | ${name}</title><style>${CSS}</style></head>
<body><main><h1 class="sbx-h1">Nothing was published on this date</h1>
<p class="sbx-about">${name} publishes once a day, and this day has no page. The <a href="/${project}/archive">archive</a> lists every day that has one.</p></main>
${footer()}</body></html>`, 404, 300);
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

export type SeoHandler = (env: SeoEnv) => Promise<Response>;

/** The handler for a crawlable path, or null if the path is not one of these pages. */
export function seoRoute(path: string): SeoHandler | null {
  let m = /^\/comicbook\/(\d{4}-\d{2}-\d{2})(?:\/(it|fa))?$/.exec(path);
  if (m) {
    const [, iso, lang] = m;
    return (env) => comicDay(env, iso, (lang as Lang) ?? "en");
  }
  m = /^\/aiblog\/(\d{4}-\d{2}-\d{2})$/.exec(path);
  if (m) {
    const iso = m[1];
    return (env) => blogDay(env, iso);
  }
  m = /^\/ai-open-problem-solver\/([a-z0-9]+(?:-[a-z0-9]+)+)$/.exec(path);
  if (m && m[1] !== "problem-details") {
    const slug = m[1];
    return (env) => problemRoute(env, slug);
  }
  switch (path) {
    case "/comicbook/archive":
      return comicArchive;
    case "/comicbook/feed.xml":
      return comicFeed;
    case "/aiblog/archive":
      return blogArchive;
    case "/aiblog/feed.xml":
      return blogFeed;
    case "/sitemap.xml":
      return sitemap;
  }
  return null;
}
