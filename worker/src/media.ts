// Pictures, video and audio on our own domain: /media/{container}/{file}.
//
// The files live in public Azure containers. Linking to them directly made every reader and
// every crawler download them from Azure again (3 to 14 GB a day in December 2026, mostly the
// 2.7 MB original PNGs that the per-day pages named as their preview image). Here Cloudflare
// keeps a copy, so Azure sends each file about once per Cloudflare location. File names carry a
// random id and are never reused, so a copy can be kept for a year.
//
// The stored pages are not touched: links are rewritten while a page is served. The old Azure
// addresses keep working.

export const MEDIA = "/media/";
const ORIGIN = "https://sandboxes.live";
const CONTAINERS = ["tomorrownewsphotos", "aiblogphotos", "comicbook-html", "genbox-video"];
const TYPES: Record<string, string> = {
  png: "image/png", webp: "image/webp", mp4: "video/mp4", mp3: "audio/mpeg",
  wav: "audio/wav", aac: "audio/aac", flac: "audio/flac", opus: "audio/ogg",
};
const YEAR = 31536000;
const HOUR = 3600;

const NAME = "[A-Za-z0-9][A-Za-z0-9_-]*";
const PATH_RE = new RegExp(`^/media/(${CONTAINERS.join("|")})/(${NAME})\\.(${Object.keys(TYPES).join("|")})$`);
const BLOB_RE = new RegExp(`https://[a-z0-9]+\\.blob\\.core\\.windows\\.net/(${CONTAINERS.join("|")})/(${NAME})\\.(png|webp|mp4|mp3)`, "g");
const CBIMG_RE = new RegExp(`/cbimg\\?u=https%3A%2F%2F[a-z0-9.]+%2Fcomicbook-html%2F(${NAME})\\.png(?:&(?:amp;)?w=(\\d+)&(?:amp;)?q=(\\d+))?`, "g");

/** The copy a page shows. The publisher makes it (sitepub.py); serveMedia falls back without it. */
const shown = (container: string, stem: string) => `${stem}${container === "comicbook-html" ? "_q92" : "_w1200_q82"}.webp`;

/** A stored Azure picture address -> our address for the lighter copy. Anything else as is. */
export function previewImage(url: string): string {
  return url.replace(BLOB_RE, (_m, c: string, stem: string, ext: string) =>
    `${ORIGIN}${MEDIA}${c}/${ext === "png" ? shown(c, stem) : `${stem}.${ext}`}`);
}

/** Point a stored page's media at /media/. The comic's click-to-zoom keeps the original PNG. */
export function rewriteMedia(html: string): string {
  return html
    .replace(CBIMG_RE, (_m, stem: string, w?: string, q?: string) =>
      `${MEDIA}comicbook-html/${stem}${w ? `_w${w}` : ""}_q${q ?? 92}.webp`)
    .replace(/data-full="([^"]*)"/g, (_m, u: string) =>
      `data-full="${u.replace(BLOB_RE, (_n, c: string, stem: string, ext: string) => `${ORIGIN}${MEDIA}${c}/${stem}.${ext}`)}"`)
    .replace(BLOB_RE, (m) => previewImage(m));
}

/** Try the wanted file, then the next best one, so a copy that was never made is no broken image. */
export function candidates(container: string, stem: string, ext: string): string[] {
  const out = [`${stem}.${ext}`];
  const m = ext === "webp" ? /^(.*?)(_w\d+)?_q\d+$/.exec(stem) : null;
  if (m) {
    const full = `${m[1]}_q92.webp`;
    if (container === "comicbook-html" && full !== out[0]) out.push(full);
    out.push(`${m[1]}.png`);
  }
  return out;
}

export async function serveMedia(req: Request, path: string, account: string): Promise<Response> {
  const m = PATH_RE.exec(path);
  if (!m) return new Response("Not found", { status: 404, headers: { "cache-control": "public, max-age=3600" } });
  const [, container, stem, ext] = m;
  // Players ask for pieces (Safari plays nothing without a 206). fetch() ignores Range on a
  // cached file, but the Cache API cuts the piece itself, so ranges are answered from there.
  const range = req.method === "GET" ? req.headers.get("range") : null;
  const key = `${ORIGIN}${path}`;
  if (range) {
    const piece = await caches.default.match(new Request(key, { headers: { range } }));
    if (piece) return piece;
  }
  const names = candidates(container, stem, ext);
  for (let i = 0; i < names.length; i++) {
    const res = await fetch(`${account}/${container}/${names[i]}`, {
      method: req.method,
      cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": YEAR, "404": HOUR, "500-599": 0 } },
    });
    if (res.status === 404) {
      await res.body?.cancel();
      continue;
    }
    if (!res.ok) {
      await res.body?.cancel();
      return new Response("Upstream error", { status: 502, headers: { "cache-control": "no-store" } });
    }
    const headers = new Headers();
    for (const h of ["content-length", "etag", "last-modified", "cf-cache-status"]) {
      const v = res.headers.get(h);
      if (v) headers.set(h === "cf-cache-status" ? "x-media-cache" : h, v);
    }
    headers.set("content-type", TYPES[names[i].split(".").pop() as string]);
    headers.set("accept-ranges", "bytes");
    headers.set("access-control-allow-origin", "*");
    headers.set("x-content-type-options", "nosniff");
    // A stand-in is kept briefly, so the right copy wins once it exists.
    headers.set("cache-control", i === 0 ? `public, max-age=${YEAR}, immutable` : `public, max-age=${HOUR}`);
    const whole = new Response(res.body, { status: 200, headers });
    if (!range) return whole;
    await caches.default.put(key, whole.clone());
    const piece = await caches.default.match(new Request(key, { headers: { range } }));
    if (!piece) return whole;
    await whole.body?.cancel();
    return piece;
  }
  return new Response("Not found", { status: 404, headers: { "cache-control": "public, max-age=3600" } });
}

/** Some generated pages carry source links as raw markdown, "([ohchr.org](https://...))". Make
 *  them real links while the page is served. */
export function fixMarkdownLinks(html: string): string {
  return html.replace(/\[([^\[\]<>"]{1,120})\]\((https?:\/\/[^\s()<>"']+(?:\([^\s()<>"']*\)[^\s()<>"']*)?)\)/g,
    (_m, label: string, url: string) => `<a href="${url}" rel="nofollow noopener" target="_blank">${label}</a>`);
}

const FIT = "<style>p,li,dd,h1,h2,h3,h4{overflow-wrap:break-word}"
  + "@media(max-width:700px){table{display:block;max-width:100%;overflow-x:auto}pre{max-width:100%;overflow-x:auto}img{max-width:100%}}</style>";

/** Every generated post has its own layout, and about one in six was wider than a phone: a table
 *  without its own scroll box, or a formula that can't break. Added while the page is served. */
export function fitPhone(html: string): string {
  const at = html.search(/<\/head>/i);
  return at < 0 ? html + FIT : html.slice(0, at) + FIT + html.slice(at);
}
