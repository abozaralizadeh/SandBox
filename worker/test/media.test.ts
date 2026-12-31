// Media on our own domain: link rewriting and the fallback order.
import { describe, expect, it } from "vitest";
import { fitPhone, candidates, fixMarkdownLinks, previewImage, rewriteMedia, serveMedia } from "../src/media";

const B = "https://pkrstr.blob.core.windows.net";

describe("media links", () => {
  it("points a comic panel at our copies and keeps the original for zoom", () => {
    const u = "https%3A%2F%2Fpkrstr.blob.core.windows.net%2Fcomicbook-html%2F2026_a-b.png";
    const html = `<img src="/cbimg?u=${u}" srcset="/cbimg?u=${u}&amp;w=800&amp;q=80 800w, /cbimg?u=${u} 1536w" data-full="${B}/comicbook-html/2026_a-b.png">`;
    expect(rewriteMedia(html)).toBe('<img src="/media/comicbook-html/2026_a-b_q92.webp" srcset="/media/comicbook-html/2026_a-b_w800_q80.webp 800w, /media/comicbook-html/2026_a-b_q92.webp 1536w" data-full="https://sandboxes.live/media/comicbook-html/2026_a-b.png">');
  });
  it("gives news and blog photos the lighter copy", () => {
    expect(rewriteMedia(`<img src='${B}/tomorrownewsphotos/x_1.png'>`)).toBe("<img src='https://sandboxes.live/media/tomorrownewsphotos/x_1_w1200_q82.webp'>");
    expect(previewImage(`${B}/aiblogphotos/x.png`)).toBe("https://sandboxes.live/media/aiblogphotos/x_w1200_q82.webp");
  });
  it("turns raw markdown sources into links", () => {
    expect(fixMarkdownLinks("<p>x ([ohchr.org](https://www.ohchr.org/a_(b)?q=1&amp;r=2))</p>"))
      .toBe('<p>x (<a href="https://www.ohchr.org/a_(b)?q=1&amp;r=2" rel="nofollow noopener" target="_blank">ohchr.org</a>)</p>');
    for (const t of ["a[0](x)", '<a href="https://x.org">y</a>', "[1] (https://x.org)"]) expect(fixMarkdownLinks(t)).toBe(t);
  });
  it("leaves other links alone", () => {
    for (const u of [`${B}/aismm-media/x.png`, "https://arxiv.org/a.png", "https://sandboxes.live/static/og-card.jpg"]) expect(rewriteMedia(u)).toBe(u);
  });
  it("falls back from a missing copy to the full one to the original", () => {
    expect(candidates("comicbook-html", "a_w800_q80", "webp")).toEqual(["a_w800_q80.webp", "a_q92.webp", "a.png"]);
    expect(candidates("aiblogphotos", "a_w1200_q82", "webp")).toEqual(["a_w1200_q82.webp", "a.png"]);
    expect(candidates("genbox-video", "a", "mp4")).toEqual(["a.mp4"]);
  });
  it("serves nothing outside the public media containers", async () => {
    for (const p of ["/media/traide-dashboard/live.json", "/media/sandbox-site/x.png", "/media/comicbook-html/../x.png", "/media/comicbook-html/a.html"]) {
      expect((await serveMedia(new Request("https://sandboxes.live/"), p, B)).status).toBe(404);
    }
  });
});

describe("fitPhone", () => {
  it("adds its rules at the end of the head and never before the doctype", () => {
    expect(fitPhone("<!DOCTYPE html><head><style>a{}</style></head><body>x</body>")).toMatch(/a\{\}<\/style><style>.*<\/style><\/head><body>x/);
    expect(fitPhone("<!DOCTYPE html><p>x").startsWith("<!DOCTYPE html>")).toBe(true);
  });
});
