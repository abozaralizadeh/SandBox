// The Open Problem Solver: public wording and the shareable problem pages.
import { describe, expect, it } from "vitest";
import { cleanText, pct, problemPage, publicEntry, statementOf } from "../src/aiops";
import { seoRoute, sitemapXml } from "../src/seo";

const P = {
  name: "Goldbach’s Conjecture", short: "Goldbach", slug: "goldbachs-conjecture", id: "a".repeat(40),
  description: "🔸 Statement: Every even integer greater than 2 is the sum of two primes.  \n🔸 Why it matters: Old.",
  updated: "2026-12-31", entries: 430, score: 0.062, last: "Found $& <b>nothing</b>",
};

describe("wording", () => {
  it("hides working-note wording, like history.py", () => {
    expect(cleanText("<p>Following the STOP directive, I abandoned the line")).toBe("<p>I abandoned the line");
    expect(cleanText("New focus (label in JSON below): X")).toBe("New focus: X");
    expect(cleanText("see <code>dead_ends</code>")).toBe("see the dead ends");
    expect(cleanText("a record. \uE200cite\uE202turn0search3\uE202turn0search4\uE201 Next")).toBe("a record. Next");
    expect(cleanText("A plain sentence about primes.")).toBe("A plain sentence about primes.");
  });
  it("drops the raw reply and leaves links alone", () => {
    const out = publicEntry({ summary: "in the research memory", metadata: { raw_response: {}, references: ["https://x.org/next_steps"] } });
    expect(out).toEqual({ summary: "in the notes from earlier days", metadata: { references: ["https://x.org/next_steps"] } });
  });
});

describe("problem pages", () => {
  it("gives a problem its own head and readable text", () => {
    const html = `<head><title>x</title><meta name="description" content="x"><link rel="canonical" href="x"><meta property="og:url" content="x"></head><div><!--seed--></div>`;
    const out = problemPage(html, P);
    expect(out).toContain('<link rel="canonical" href="https://sandboxes.live/ai-open-problem-solver/goldbachs-conjecture">');
    expect(out).toContain("<title>Goldbach’s Conjecture");
    expect(out).toContain("Found $&amp; &lt;b&gt;nothing&lt;/b&gt;");
    expect(statementOf(P.description)).toBe("Every even integer greater than 2 is the sum of two primes.");
    expect([pct(0.062), pct(0.011), pct(62), pct(0)]).toEqual(["0.062%", "0.011%", "62%", "0%"]);
  });
  it("routes problems but not the data paths", () => {
    expect(seoRoute("/ai-open-problem-solver/goldbachs-conjecture")).not.toBeNull();
    for (const p of ["problem-details", "problems", "history", "overview", "scores", "results", "entry"]) {
      expect(seoRoute(`/ai-open-problem-solver/${p}`)).toBeNull();
    }
    expect(sitemapXml({}, {}, undefined, undefined, [P])).toContain("/ai-open-problem-solver/goldbachs-conjecture</loc><lastmod>2026-12-31<");
  });
});
