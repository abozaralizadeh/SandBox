// The crawlable pages (seo.ts): what they read out of a published page, and the sitemap.
import { describe, expect, it } from "vitest";
import { blogFacts, clip, comicFacts, eagerFirstImage, seoRoute, sitemapXml, steadyFonts } from "../src/seo";

const COMIC = `<style>.comic-page{}</style>
<div class="comic-page"> <div class="comic-header"> <h1 class="comic-title">The Hat That Took the Wind</h1>
<div class="comic-meta">Episode 2 &bull; 2026-12-15</div> </div>
<div class="comic-recap">Sayo hides the spool.<br>The Magistrate&#39;s hat is gone.</div>
<div class="panel"><img src="/cbimg?u=x" data-full="https://example.net/a.png" decoding="async" alt="Panel 1" loading="lazy"></div>
<div class="panel"><img src="/cbimg?u=y" data-full="https://example.net/b.png" decoding="async" alt="Panel 2" loading="lazy"></div>`;

describe("comicFacts", () => {
  it("reads the title, number, recap and first panel the page shows", () => {
    expect(comicFacts(COMIC)).toEqual({
      title: "The Hat That Took the Wind",
      subtitle: "",
      number: 2,
      recap: "Sayo hides the spool. The Magistrate's hat is gone.",
      image: "https://example.net/a.png",
    });
  });
});

describe("eagerFirstImage", () => {
  it("loads only the first panel at once", () => {
    const out = eagerFirstImage(COMIC);
    expect(out).toContain('<img fetchpriority="high" src="/cbimg?u=x" data-full="https://example.net/a.png" decoding="async" alt="Panel 1">');
    expect(out).toContain('alt="Panel 2" loading="lazy"');
  });
});

describe("blogFacts", () => {
  it("prefers the h1, the meta description and the banner", () => {
    const post = `<html><head><title>Long title</title><meta name="description" content="Short &amp; sharp."></head>
<body><h1>Title</h1><img src="https://example.net/b.png" alt="Banner"><p>Body</p></body></html>`;
    expect(blogFacts(post)).toEqual({ title: "Title", description: "Short & sharp.", image: "https://example.net/b.png", image_alt: "Banner" });
  });
  it("falls back to the first real paragraph", () => {
    const para = "A".repeat(90);
    expect(blogFacts(`<h1>T</h1><p>short</p><p>${para}</p>`).description).toBe(para);
  });
});

describe("clip", () => {
  it("cuts on a word and marks it", () => {
    const out = clip("word ".repeat(60), 40);
    expect(out.length).toBeLessThanOrEqual(40);
    expect(out.endsWith("…")).toBe(true);
    expect(clip("short")).toBe("short");
  });
});

describe("seoRoute", () => {
  it("matches only the crawlable pages", () => {
    for (const p of ["/comicbook/2026-12-15", "/comicbook/2026-12-15/it", "/comicbook/2026-12-15/fa", "/comicbook/archive",
      "/comicbook/feed.xml", "/aiblog/2026-12-14", "/aiblog/archive", "/aiblog/feed.xml", "/sitemap.xml"]) {
      expect(seoRoute(p), p).not.toBeNull();
    }
    for (const p of ["/comicbook", "/comicbook/2026-12-15/en", "/comicbook/2026-12-15/de", "/comicbookcontent", "/aiblog/x", "/traide/live"]) {
      expect(seoRoute(p), p).toBeNull();
    }
  });
});

describe("sitemapXml", () => {
  const comics = {
    "20261214_en": { title: "A", number: 1, recap: "", image: "", updated: "2026-12-14T01:30:00Z" },
    "20261214_it": { title: "A", number: 1, recap: "", image: "", updated: "2026-12-14T01:40:00Z" },
    "20261215_en": { title: "A", number: 2, recap: "", image: "", updated: "2026-12-15T01:30:00Z" },
  };
  const blogs = {
    "20261214": { title: "B", description: "", image: "", updated: "2026-12-14T03:20:00Z" },
    "20251224": { title: "", description: "", image: "", updated: "2025-12-24T03:20:00Z" },
  };
  const xml = sitemapXml(comics, blogs, "2026-12-15", "2026-12-10");

  it("lists every language of a day with the others as alternates", () => {
    const it = xml.split("\n").find((l) => l.includes("<loc>https://sandboxes.live/comicbook/2026-12-14/it</loc>"))!;
    expect(it).toContain("<lastmod>2026-12-14T01:40:00Z</lastmod>");
    expect(it).toContain('hreflang="en" href="https://sandboxes.live/comicbook/2026-12-14"');
    expect(it).toContain('hreflang="x-default" href="https://sandboxes.live/comicbook/2026-12-14"');
    expect(it).not.toContain('hreflang="fa"');
  });
  it("lists blog posts and the static pages with their real dates", () => {
    expect(xml).toContain("<loc>https://sandboxes.live/aiblog/2026-12-14</loc><lastmod>2026-12-14T03:20:00Z</lastmod>");
    expect(xml).toContain("<loc>https://sandboxes.live/comicbook</loc><lastmod>2026-12-15T01:30:00Z</lastmod>");
    expect(xml).toContain("<loc>https://sandboxes.live/genbox</loc><lastmod>2026-12-10</lastmod>");
  });
  it("leaves out a day that only says there is no post", () => {
    expect(xml).not.toContain("/aiblog/2025-12-24");
  });
  it("leaves out the private trAIde page and lists the problem solver", () => {
    expect(xml).not.toContain("/traide");
    expect(xml).toContain("<loc>https://sandboxes.live/ai-open-problem-solver</loc>");
  });
});

describe("steadyFonts", () => {
  it("turns the episode's font swap into optional", () => {
    const css = "@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&display=swap');";
    expect(steadyFonts(css)).toContain("display=optional");
    expect(steadyFonts("display=swap elsewhere")).toBe("display=swap elsewhere");
  });
});
