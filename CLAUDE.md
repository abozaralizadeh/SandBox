# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this repo is

SandBox is a single Flask app (`main.py`) hosting six independent AI subprojects. It ran on
Azure App Service (web app "genbox" in `sandbox_rg`, deployed by `azure-pipelines.yml`) until
2026-11-23, when SandBoxes.Live moved to GitHub Pages + a Cloudflare Worker + GitHub Actions
(see *Hosting off the App Service* below). `main.py` is still the reference for what every URL
returns, and still runs locally. The generators are lazy: content for a date is made by the
first request that finds it missing, then cached in Azure Table Storage. What made those
requests on a timer were five **Azure Logic Apps** in `sandbox_rg` (Scheduler00..04, now
DISABLED; see the table in *Hosting*), not visitors. GenBox publishes on a cadence
(`GENBOX_GENERATION_INTERVAL_DAYS`, 7 in production) and only on dates that land on the
interval grid; see `GenBox/schedule.py`.

Run locally:

```bash
python main.py                          # Flask dev server on :5050
gunicorn --bind=0.0.0.0 --timeout 3600 --workers 4 --threads 2 main:app   # prod (startup.sh)
langgraph dev                           # LangGraph server for the graphs in langgraph.json
```

The 1-hour gunicorn timeout is deliberate — it matches the ComicBook generation budget
(`COMICBOOK_LLM_TIMEOUT` / `COMICBOOK_IMAGE_TIMEOUT`, both default 3600s). Don't lower it.

## Subprojects at a glance

| Directory | What it makes | Agent framework | Entry point (called from main.py) |
|---|---|---|---|
| `TomorrowNews/` | Speculative "tomorrow's newspaper" (en/fa/it) from real RSS news | LangGraph (`StateGraph` agent↔ToolNode loop; legacy supervisor variants exist) | `prompt.gettomorrownews(date, lang)` |
| `AIBlog/` | Daily AI-research blog post with DALL·E banner | LangGraph `create_react_agent` over `TokenAwareAzureChatOpenAI` | `prompt.getaiblog(date)` (async) |
| `ComicBook/` | Daily comic strip with persistent multi-episode arcs, it/fa retellings | **OpenAI Agents SDK** (handoff chain, NOT LangGraph) | `prompt.get_comicbook(date, lang)` |
| `GenBox/` | Daily "AI world government" decision + Sora 2 news video + TTS narration | Plain HTTP for decision text; OpenAI Agents SDK for the video Producer | `prompt.get_llm_response(date)`, `video.ensure_generation_started(date)` |
| `AIOpenProblemSolver/` | Daily research iterations on open math problems (one entry per day; `memory.py` keeps the cross-day record of tried/failed work) | `deepagents.create_deep_agent` (LangGraph-based; ReAct fallback) | `prompt.get_problem_history(...)` |
| `TrAIde/` | Read-only dashboard for the separate trAIde trading bot | None — pure consumer | `azurestorage.*` getters, `market.get_candles` |

`TrAIde/` contains **no LLM code**. The producing agents live in the separate repo at
`/Users/abozar/Documents/Projects/trAIde`; its `dashboard_publisher.py` writes a sanitized,
privacy-safe projection (indexed equity starting at 100, no dollar amounts) to Azure, and this
repo only reads it. Never add account data or absolute amounts to the dashboard payload. Leverage arrives as ratios only (per-position/order/closed `leverage`, top-level `leverage` block: `exposureX` = position value ÷ account value, `riskPerTradePct`, `maxEntryLeverage`, …) and renders as the Leverage KPI tile, the violet `2×` chips (open positions, resting orders, recently closed, decision feed) and the `@ 3×` suffix on the trade-outcome tooltip (ROE is price return × leverage; since Oct 7 the outcome bars and the closed-trade cards lead with `accountPct` — the trade's P&L as % of the account — and show ROE as a labelled detail; a row without `accountPct` — closes before Sep 25 — is a faded "size not recorded" stub, never an invented height) in `templates/traide.html`; a payload without it must still render (the chips and tile simply stay empty/`—`). The Jev dual run (trAIde `JEV_MODE`) adds a top-level `dualRun` block (mode, model, per-trader calls/verdict/net %/t/closes/win rate/R, outcome counts, agreement, median latency, the 25 latest Jev answers — ratios, labels and gate codes only) rendered by `renderDualRun` as its own hidden-until-used section right under Performance (`#h2hSection`, titled "Jev vs <name>" — the LLM is named by `traders.llm.model`, `gpt-6-luna` → "Luna"): a plain-words headline, a scoreboard of tiles (the better number marked), a real-money race from each trader's `curve` (cumulative `accountPct`), call quality from `byHorizon` (incl. `t`) and a calibration chart from `calibration` — ECharts, trader identity in the validated `--jev` (blue) / `--llm` (orange) tokens, text in text tokens, a table twin for every chart under "Numbers behind the charts" — then the last-pass `status` line, `orderStability`, each trader's `exits` vs the exit rules, and, collapsed (open state kept across refreshes), `recent` rows: `kind: "entry"` with Jev's probabilities, the LLM's same-time call `llm`, the plan, what happened, the closed trade's `result` and `fwdPct`, or `kind: "manage"` — Jev reviewing its own open position (action, probabilities, R now/best, thesis intact, outcome) — the list is capped at 60vh like the other long lists; like everything on this page it comes only from the published `live.json` blob, never from the bot), and a `trader: "jev"` field on Jev's positions, resting entries, closes and feed rows rendered as the blue `JEV` chip (`jevTag`, Jev's `--jev` identity hue); LLM rows carry no field, so older payloads render unchanged. Since Oct 27 trAIde runs `JEV_MODE=archived`: `dualRun.mode` is `"archived"` with an `archived` block (`since`, `until`, `days`, `frozenAt`) and no `status`; the record is frozen bot-side. `renderDualRun` then moves `#h2hSection` just above the footer once, labels it "Archived experiment", adds an ARCHIVED tag and a dashed border (`#dualRunPanel.archived`), replaces the last-pass line with the run's dates, hides the answers list when it is empty, and ends the race at `archived.until`. `mode: "archived"` without `traders` hides the section like `off`. The judge (trAIde `JUDGE_MODE`, a helper for the LLM, not a second trader) adds a top-level `judge` block (mode, backend, control, per-backend `status`, `calls` and `controlCalls` scoreboards: rank correlation and t for the judge and for the LLM's own confidence, low/mid/high bands, agree share, order spread; `triage` 24h counts) rendered by `renderJudge` as the "Second opinion" panel (`#judgePanel`) right after Exit discipline. Since Nov 3 the block also names the models (`model`, `controlModel`: deployment names only, never a url or key) and `minSamples`; the panel shows a "who is judging" cell per backend (model, what it reads, its own `status` health) and, once the control has scored calls, a "control on the same calls" line. A payload without those fields falls back to the backend's default model name. Ratios, counts and labels only, never `$`. `mode: "off"` (or no block) hides it, so older payloads render unchanged. The hedged-carry shadow (trAIde `HEDGED_CARRY_MODE`, Dec 20 2026: PAPER pairs of long spot + short perp, never an order) adds a top-level `hedgedCarry` block (`mode`, `closed` n / pending / netPct / t / win / funding, fees, spread and basis averages / medianHoldH / perDayInUsePct / annualizedInUsePct, `open` n / netPct / `pairs`, `bands` by entry rate vs cost, `survival` maxAdversePerpPct / maxSafeLeverage, `liveReview` ready / n / t / minN / minT, `recent` closes, `lastScan` with `nearest` pairs) rendered by `renderHedgedCarry` as the "Hedged carry" panel (`#hedgedCarryPanel`) right after the Second opinion panel. Percent of each pair's own size, counts and ratios only (the bot never publishes sizes). `mode: "off"` or no block hides it.

## Hosting off the App Service (live since 2026-11-23)

Only the App Service went. Azure OpenAI (through APIM) and the `pkrstr` storage account stay,
and every generator keeps its own `azurestorage.py` unchanged.

- **Pages.** `scripts/build_site.py` renders the seven templates once (only `index.html`'s
  `hide_traide` and the AIOPS seed use Jinja; the AIOPS page loads its description and progress
  itself) and copies `static/`. `.github/workflows/pages.yml` deploys it. GitHub Pages serves
  `/tomorrownews` from `tomorrownews.html`, so URLs don't change. `/genbox` is `tv.html`.
- **Data URLs.** The Cloudflare Worker in `worker/` is routed ONLY on the data paths
  (`wrangler.toml`), so the pages' `fetch()` calls stay same-origin and unchanged. It reads a
  static copy of everything from the public blob container `sandbox-site`, written by
  `sitepub.py` (layout in its docstring), and trAIde live from its table/blob with two
  read-only SAS secrets (`worker/set_secrets.sh`). Referer guards run before the edge cache.
  It was checked URL by URL against the Flask test client and then against the live App
  Service before the cut-over: same bodies, status codes and `Timestamp` / `Edition-Missing` /
  `Arc-Id` headers. Keep it that way when changing either. Deliberate differences:
  `/ai-open-problem-solver/history` always says `generating:false`, and pictures, video and audio
  come from `/media/` (see *Media* below). Three more routes are not data paths: the
  SEO pages under `/comicbook/*`, `/aiblog/*` and `/sitemap.xml` (see *SEO* below).
- **Cloudflare writes 4 hours over our cache times** (the zone's "Browser Cache TTL", default value) on every answer
  that comes out of `caches.default`. Until 2027-01-01 returning visitors kept a post, a list of days, even
  trAIde's live numbers for 4 hours. `forCache` stores the real header in `x-keep` and `asMeant` puts it back, use
  both for anything new that goes through the Cache API. The pages ask with `v=2` only to skip the copies browsers had
  saved by then, a new number is not needed after a normal change. Test like a returning visitor: same
  browser profile twice, and read the header of the SECOND answer (`cf-cache-status: HIT`).
- **Errors are never kept** (since 2027-01-01). `json` and `text` in the Worker send `no-store` with every 403 and 5xx. The
  Referer refusals used to say "keep for 60 seconds", so whoever had asked for `/traide/equity` from another page of the site
  saw "Building history" on `/traide` for a minute. The trAIde page keeps what it shows when a request fails, asks again after
  2, 6 and 15 seconds, and says "The curve didn't load" only when it has no curve at all. Checking data by hand from
  another page's console still gives a 403, that's the guard.
- **trAIde candles from a Worker.** Cloudflare's egress IPs are shared: KuCoin answers about
  half the calls with 429 and Binance refuses them outright (403), which never happened from
  the App Service's own IP. The Worker retries KuCoin (the bot trades there, so it stays
  first), falls back to OKX (same `BTC-USDT` symbols), then Binance, and keeps the last good
  chart per symbol/interval for 15 min in the Cache API so a bad moment shows slightly older
  candles instead of an empty chart. Each failed source is logged (`npx wrangler tail`).
- **Generation.** `.github/workflows/generate.yml` replaces the Logic Apps, same cadence:

  | Logic App | Called | Every | Actions cron (UTC) |
  |---|---|---|---|
  | Scheduler01 | `/tomorrownewscontent` | 1 h | `7 * * * *` |
  | Scheduler02 | `/aiblogcontent` | 3 h | `37 */3 * * *` |
  | Scheduler04 | `/comicbookcontent` | 4 h | `23 1-23/4 * * *` |
  | Scheduler00 | `/genbox-video-status` | 3 h | `52 */3 * * *` |
  | Scheduler03 | AIOPS `history?ensure_latest=true` per problem | 1 h | `47 * * * *` |

  `jobs/needed.py` (stdlib only, runs before any install) maps the cron to its project and
  skips it if today's content is already in the published indexes, so the hourly crons cost
  seconds. `jobs/run.py` calls the same entry points the routes did and then publishes. GenBox
  and AIOPS hand their slow work to daemon threads; `jobs/run.py` collects the threads whose
  target is in our packages and joins them, or the job would exit and kill the work. The
  GenBox job also makes the decision text itself: before, only a visitor's `/get-string` did.
  TomorrowNews uses `_generate_all`, because `gettomorrownews` stops at a cached English
  edition and a failed Persian or Italian one was never retried by the Logic App.
- **The overlap switch.** Generation in Actions only happens when the repo variable
  `GENERATE_ENABLED` is `true`; until then the jobs only publish. Never let the Logic Apps and
  Actions both generate: TomorrowNews and AIBlog have no cross-process lock.
- **Settings.** `scripts/sync_github_secrets.sh` copies the App Service settings into Actions
  secrets and writes `SANDBOX_ENV_NAMES` (names only). The job names every secret in its `env:`
  block in the original spelling (`connection_string: ${{ secrets.connection_string }}`, lookups
  ignore case). **Never pass `toJSON(secrets)`**: GitHub marked that version of the workflow "may
  be malicious" and held every run for approval. A new setting needs a line there too; the sync
  script lists any it finds missing. The plan job does nothing while `SANDBOX_ENV_NAMES` is empty.
- **Scheduled workflows in a public repo die after 60 days without a commit.** The weekly
  `keepalive` job re-enables the workflow through the API.
- **GitHub's scheduler is late and lossy on this account.** Measured 2026-11-23: the
  `abozaralizadeh.github.io` cron `17 4 * * *` really runs between 12:37 and 14:43 UTC, and
  Felinquent's `17 */6 * * *` runs about 2 of its 4 slots a day, an hour late. Generate had no
  scheduled run at all in its first 4 hours. That is why the crons are hourly and `needed.py`
  makes every run idempotent: any run that fires before UTC midnight does the day's work. If a
  day's content is late, look at `gh run list --workflow generate.yml` for `schedule` events
  before suspecting the code.
- **So the Worker starts generation too.** Its cron (`15 * * * *`, `[triggers]` in
  `wrangler.toml`, 1 of the Free plan's 5 per account) calls `workflow_dispatch` once per
  project due that hour; `dueProjects` in `worker/src/index.ts` mirrors the `cron:` lines and a
  test pins it, so change both together. GitHub's own crons stay as a fallback. Doubled runs are
  harmless: the planner skips published projects, the per-project concurrency group stops two
  runs of a project overlapping, and every generator reads its cache first. The token is the
  Worker secret `GH_DISPATCH_TOKEN`, a fine-grained PAT with Actions read/write on this repo only,
  with a 366-day expiry (`wrangler secret list` shows it is set, GitHub's token page shows when it
  expires). When it dies, the cron runs show as failed in the
  Cloudflare dashboard and `npx wrangler tail` logs `generate trigger: <project> -> 401`; make a
  new one and `npx wrangler secret put GH_DISPATCH_TOKEN` from `worker/`. Without the secret the
  cron logs that and does nothing, and generation falls back to GitHub's schedule.
- **DNS** for sandboxes.live is on Cloudflare (Free plan, nameservers
  `max`/`rita.ns.cloudflare.com`, registrar still GoDaddy). The apex has GitHub Pages' four A
  records (185.199.108-111.153) and `www` is a CNAME to `abozaralizadeh.github.io`, all
  PROXIED: the Worker routes only fire on proxied hostnames. SSL mode is **Full**, not strict,
  because GitHub cannot issue its own certificate for a domain it only sees through the proxy,
  so the origin answers with its `*.github.io` one. "Always Use HTTPS" is on, as the App
  Service redirected http too. `asuid` (App Service domain check) and `_domainconnect` are
  GoDaddy/Azure leftovers. `beta.sandboxes.live` was the test hostname and was DELETED after
  the cut-over: a CNAME to github.io that Pages no longer claims can be taken over by anyone
  who adds that domain to their own Pages site. Don't leave one behind if you add a test host.
- **What stays in Azure from the old setup:** the App Service `genbox`, STOPPED on 2026-11-24
  so nothing can generate there behind Actions' back (its URL answers 403), and the five disabled
  Logic Apps. A stopped app still bills: its P1v3 plan `asp-genbox` costs the same until it is
  deleted or scaled down, and that is Abozar's call. Its settings still read fine while stopped,
  which `sync_github_secrets.sh` relies on, so re-run that first if a setting changed.

## Core architecture pattern (all generators)

1. Flask route checks Azure **Table Storage** keyed by flat date (`YYYYMMDD`, sometimes
   `YYYYMMDD_HH` or `YYYYMMDD_00_{lang}`; helpers in `utils.py`).
2. Cache miss → generate: synchronously in-request (TomorrowNews, AIBlog, ComicBook) or in a
   **background daemon thread** (GenBox text/video/audio, AIOpenProblemSolver).
   **Anything that runs for minutes belongs in the thread.** AIOPS generated inline on
   `ensure_latest=true` and its iterations measure 2-10.5 min in LangSmith; the reader's request
   died long before that with `Failed to load progress: Server error (500)` — Azure App Service
   drops a request at ~230s — while the work carried on server-side and the entry appeared
   later. Every timed-out attempt then released the single-flight lock on its way out and the
   next visitor started ANOTHER run: 11 overlapping iterations on 2026-09-07. It now starts a
   daemon thread that owns the lock for the whole run and returns immediately with
   `generating: true`, which the page shows as "running now — reload to see it".
   ComicBook still has this shape (19-25 min pipelines) and hides it because the episode simply
   appears on the next load; move it to a thread if its page ever needs to report progress.
3. HTML larger than **32,000 chars** doesn't fit a table property — it is offloaded to Blob
   Storage and the table row keeps an `html_blob_name` pointer, hydrated on read. Preserve this
   in any storage change.
4. Cross-worker single-flight is done with **Azure-table entity-create locks** with TTLs
   (ComicBook `generation_lock` 1h; GenBox decision/video/audio locks, stale after 1800s;
   AIOpenProblemSolver `iteration_lock`, `AIOPS_ITERATION_LOCK_TTL` 5400s — its iteration runs
   from a *blocking* request, so without the lock every concurrent visitor started its own).
   There are 4 gunicorn workers — never assume in-process state is shared.
5. **A failed generation must never be persisted.** `run_comic_pipeline` returns `failed: True`
   when the Cartoonist never produced a page, and `get_comicbook` then stores nothing. A stored
   fallback page would be served from cache for that date forever (so the day could never
   regenerate), would consume an episode slot via `episodes_count`, and would blank the arc's
   `last_story_summary` — the "where the story stands" note the next day's Director reads.
   Failures are counted per date (`generation_failure` partition) and capped at 3 attempts so a
   persistently failing day stops re-running the whole image pipeline on every page view.
6. Content endpoints (`/tomorrownewscontent`, `/aiblogcontent`, `/comicbookcontent`, `/traide/*`)
   are **Referer-guarded** against hotlinking; keep the guard on new data endpoints.
7. **Every page template carries two analytics tags at the top of `<head>`:** Microsoft Clarity
   (a separate project ID per page) and Google Analytics (one property, `G-4C6ZLXGB36`, on all
   seven). A new template needs both. Since 2026-12-15 both are injected 2.5 s after `load`
   (the snippet stays at the top of `<head>`): loaded up front, Clarity alone cost GenBox 1.9 s
   of main-thread time in Lighthouse. The Worker's SEO pages (`worker/src/seo.ts`) carry the
   same pair, with the ComicBook and AIBlog Clarity IDs. Do NOT add them to generated content or
   to `_missing_edition_page`: those are written into the reader's iframe inside a page that is
   already tagged, so a tag there would count every view twice.

## Gaps in the archives (every generator)

Nothing schedules these generators: content exists for a date only if a visitor arrived that
day and the app was up. Every archive therefore has **holes**, and any downtime adds more. Two
rules keep that from breaking, and both must hold for anything new:

- **Only the LIVE date generates.** A request for any earlier date serves what is stored or
  reports the gap; it never generates. Each edition reports the day it was made (TomorrowNews
  predicts tomorrow from *that day's* real news, AIBlog covers research published that day), so a
  back-dated edition would be a lie — and for ComicBook actively destructive, since `save_episode`
  advances the arc's `last_episode_date`/`last_story_summary` and a back-dated episode would
  leave the running arc describing something that is not its newest chapter. `save_episode`
  additionally numbers episodes **by date order** and only ever moves the arc's pointer forward,
  so a stray back-dated write cannot corrupt continuity. GenBox's live date is its schedule slot
  (`GenBox/schedule.py`), not simply today.
- **Navigation follows storage, not the calendar.** Stepping ±1 day walks straight into a hole,
  which is why every ◀/▶ pair steps over an index of dates that actually exist:
  `/aiblogindex`, `/tomorrownewsindex` (grouped per language — `fa`/`it` start much later than
  `en`, and the early archive is hourly, so editions are matched on the full timestamp),
  `/comicbookindex`, `/genbox-channels`, and AIOpenProblemSolver's paginated timeline. All clamp
  at both ends, recover when landing on a gap date (a shared link), and fall back to plain
  ±1-day stepping if the index endpoint is unreachable. Calendars grey out dates with no content.
  A date with no content returns a placeholder page plus an `Edition-Missing: 1` header.

## Agent-design conventions (repo-wide)

- **The model never writes a URL or a file name.** A tool hands it a short id and keeps the real
  link in the run's state; code turns ids back into links. Long blob names get retyped wrong:
  ComicBook stored two pages whose panel `src` the Cartoonist had copied and made up the end of
  (see *Panel image links* below). A test (`tests/test_panel_images.py`) fails if a comic
  `@function_tool` grows a parameter with `url` in its name.
- **Tools never call the LLM.** A `@function_tool` (or LangChain tool) does deterministic work
  only. Anything that needs to reason is its own `Agent`, exposed via `as_tool` or a handoff
  (see ComicBook's OriginalityCritic and the Italian/Persian authors).
- **Prefer SDK-native handoff chains** over imperative `Runner.run` sequencing. The ComicBook
  pipeline is a single `Runner.run(Director)` handoff chain (Director → Storyteller →
  Cartoonist → Reteller) with *deterministic recovery*: after the optimistic run, any stage
  whose artifact is missing is re-run directly. Keep the recovery when touching the pipeline.
- **Localization is done by blind native authors, not translators**: the Reteller/native agents
  write from an English-echo-guarded beat sheet in fresh context, never from the English text.
- **Guard misbehaving agents in three layers**: prompt instruction + input flags + the tool
  itself refusing (e.g. `end_current_arc` refusing early arc-closes, `commit_style_card` refusing
  a style that collides with a recent arc's family/construction/process). A prompt-only guard is
  not enough.
- **A quality gate that judges its own subject will pass it.** Where an agent checks work, make
  the blindness structural: the beat sheet is written by an agent that never saw the English
  script; `StyleForensics` catalogues the sheet image knowing nothing about the intended style,
  and `StyleAuditor` compares the two descriptions without ever seeing the image.

## AIBlog: the paper is chosen before the writing (`topic.py`, since 2027-01-01)

Seven December 2026 posts were about one paper. `get_last_n_rows` sorted ascending and took the
first n, so the "avoid these" list held the oldest posts of 2025. Now `recent_posts(60)` reads the
newest titles and sources (two columns), and `choose_paper` runs first: a scout with web search
proposes one paper for each of 5 fields (15 fields, rotated by date), code opens every page and
compares the arXiv title, drops any paper in a recent post's `source` column, and a second call that
sees only titles says which candidates repeat a recent post and how much each would interest an
outsider. Code takes the day's first field within one point of the best (plain "highest wins" gave
physics 3 days of 6), and only a paper whose full text it can read.

- `None` (nothing usable, or an error) falls back to the writer searching for itself, as before.
- The chosen link is saved in the row's `source` (posts before this have none), and `with_source`
  adds it to the post if the writer forgot it.
- Each post has a short "From the paper / Added here" box. Checked blind on 3 posts each: telling the
  paper from the blog's own ideas went from 5 to 8 out of 10 up to 9, faithful to the paper from 4 to
  7 up to 8.
- **The paper's text goes into the prompt, and then there is no browser** (`paper.py`, since the evening
  of 2026-12-31). The browser version read well but opened 16 to 23 pages per post, each sent again
  with every later step: 1.4 to 4.95 USD at list price for ONE post (4 runs). With the text supplied: 0.21.
  Blind, 5 papers: 75 of 75 checked statements true; against the published posts readers learned more in
  5 of 6 comparisons and never less; against the browser version slightly less (3 to 7, 2 open).
- Without a readable text the browser comes back with a budget (`_on_a_budget`: 6 uses, 30,000 characters each).
- **Test the blog with `playwright` on the PATH.** Without it the browser silently disappears, which made the
  first comparison of that day worthless and hid the price.
- Tried and NOT shipped: a rewritten prompt (start with the finding, one worked case, plain headings, 1100 to
  1700 words). It beat the published posts but taught less than the old instructions with the same text
  (1 to 8) and was not easier to finish (0 of 12 decided).

## GenBox: short decisions with a past (`world.py`, since the Jan 7, 2027 slot)

Every stored bulletin was a "Global ... Compact" of about 2,570 words with sixteen pillars, and 11 of
the last 14 were cut off at the token limit. The history sent along was the oldest rows, not the newest
(same sort bug as the blog), and resent whole bulletins.

- `turn(date)` gives each slot an area (17) and a kind of decision (7), so 119 slots pass before a pair
  returns. The model only picks the subject inside them.
- The bulletin is 450 to 650 words: the decision in one sentence first, then why now, how, a look back at
  one named earlier decision, who loses. It is JSON, and a reply without a complete `output` stores nothing.
- `world` in the stored JSON holds at most 8 facts that are true in its world and is sent along next time.
- Checked blind on 4 bulletins each: how different they are from each other went from 3 to 9 out of 10,
  clearer 4 of 4. The old ones won 4 of 4 on facts and depth, simply because they are five times longer.
- `_post_chat` drops JSON mode and asks again if the endpoint answers 400: production has its own
  `OAIENDPOINT`, which the local `.env` can't reach.

## TomorrowNews remembers itself (`memory.py`, since 2027-01-01)

Each edition was written without knowing what the last ones said. Now the prompt carries the headlines
of the last 5 days in that language (`past_block`: don't repeat them, follow up on one or two), three
rotating desks (`desks_for`) and the rules (`rules_block`): real companies and private people never get
invented bad news, invented ones can.

- **The last look before printing is `proofread`** (since 2027-01-01, it replaced a plain name swap). A second
  call names the stories that give a real name invented harm, and the lines where the paper talks about itself
  ("the scenario keeps this to one brief item"). A name story is told again as a whole about something
  invented, because swapping the name alone left "ala Richelieu" in a story about "a museum", with a small
  first letter. A line about the paper is mended or dropped on its own, nothing else in the story changes.
  Only text inside `<article>` is touched, never a tag, link or attribute except `alt`. `_ITSELF` finds such
  lines in code too, `_BEFORE` protects "we reported on Monday". If the check fails, the page is printed as written.
  Four test editions after it: no such line left, tense stories still about half.
- The check varies between runs: a mild story about a real museum (a room closed after a leak) is flagged
  by one run and not by the next.
- **The mood line is there for a reason.** The first version only said "never invent anything damaging about
  real names", and the paper turned into good news from top to bottom (0 or 1 tense stories in four test
  editions, against 3 to 5 before). Count the tense stories again after touching `rules_block`.
- On the same feed, 3 editions each: different subjects per edition went from 6 or 7 up to 9 to 11,
  countries from 5 or 6 up to 10 or 11, tense stories stayed at about half. About 15% more tokens.

- **Photos are taken after the page is written** (`photos.py`, since 2027-01-01). The writer used to order its photos first
  and write the stories later, so a picture ordered as "a grocery shop in a British town" ended up on a story about Japan and
  again on one about Kenya (5 of 135 editions had a repeat). Now the page holds orders, `<img data-photo="...">`, and code
  takes one photo per order (at most 4, the lead first) after the last check, so a retold story gets a photo of the
  invented thing. A photo that fails goes out with its figure and caption. `no_twice` is the last guard, the blog uses it too, and
  the comic asks once when two panels share a picture. The log has a `[photos]` line for every order.

## ComicBook art style (`ComicBook/style.py`)

The arc's look is a `StyleCard`, not a label, and it is injected into every image prompt **by
code** (`compose_image_prompt` / `compose_sheet_prompt`) — never by asking the Cartoonist to
retype it. Constraints that were learned the hard way; do not undo them:

- **gpt-image has no negative-prompt channel.** "avoid glossy 3D" summons glossy 3D. Only
  positive `contrastive_assertions` are sent; the avoid-list (`generic_tells`) is audit-only.
- **`render_directive` must be brand-free.** Naming a studio/franchise/living artist trips the
  image safety layer and returns a blank panel. Describe technique, material and proportions
  instead — it also renders more distinctly.
- **Panel GENERATION still carries no text** (`compose_image_prompt` appends the no-text clause).
  Lettering is a SEPARATE edit pass afterwards, see *Lettering* below. Do not merge the two: a
  panel prompt that also asks for dialogue gets you neither a clean scene nor clean letters.
- **Never prompt for "a character reference sheet".** That phrase has a stronger visual prior
  (clean flat turnaround on white) than any style adjective, and that sheet is reference #1 for
  every panel of the arc, so its look propagates everywhere. Use `sheet_conceit` — an artefact
  the medium itself would produce.
- **The character sheet is IMMUTABLE once panels have been drawn from it.** The style audit
  runs after the chain, so the episode is already rendered; it may only strengthen the stored
  `render_directive`, never swap `character_sheet_url`. Replacing it produced exactly the bug it
  was meant to prevent — the page showed a reference image the art was never drawn from, and the
  next episode was anchored on a different sheet, so the cast changed between episodes. Style
  does not travel through the sheet any more (`compose_image_prompt` injects the directive into
  every panel prompt), so a failed audit costs nothing by leaving the anchor alone. To change a
  running arc's look, use `COMICBOOK_RESTYLE_ARC=true`, which drops the sheet *before* the chain
  so anchor and panels are made together.
- **Style names are not the anti-repetition test**; `commit_style_card` compares production
  family, figure construction and physical process, computed LRU-style from arc history.
- New style fields must be added to the explicit `select=[...]` in `get_recent_arc_summaries` or
  they come back empty with no error, silently breaking the rotation.
- `COMICBOOK_PANEL_QUALITY` (default `high`; see *Image model capability* for `xhigh`/`max`) and `COMICBOOK_RESTYLE_ARC` (re-style a running arc
  today rather than waiting for the next arc boundary) are the two rollout dials.

## AIOPS: stopping the research walk from going in circles

The solver drifts if nothing holds it to the problem. Measured on the Riemann history: 40
straight days of rigorous micro-results that never touched the conjecture, drifting saddle
ratios (Sep 23) to auxiliary hypergeometric sums (Oct 2) to theta-kernel Turan ratios
(Oct 16), each day proving a property of an object invented the day before.

The cause was in the prompt and the memory shape. `open_leads` is REPLACED by today's
`next_steps` every day, and the prompt said to prefer an open lead over a fresh direction, so
the agenda could only ever go deeper. Nothing measured distance to the problem, and
`progress_percent` was asked for as cumulative but reported fresh each day, so the page's
headline bounced 0.3 to 0.1 to 0.01 and looked like the work was reversing.

Three things now hold it:

- **Lines of attack** (`memory.py`, `attack_lines`): the agent names its line in the `focus`
  output key; the ledger counts consecutive days on it. Past `AIOPS_MAX_LINE_DAYS` (7) the
  line goes overdue and a STOP directive is injected demanding it either close the line out
  or abandon it. The line is NOT auto-parked at the cap, it stays active and overdue so the
  directive keeps firing until the agent actually moves. Resuming a parked label restores its
  old counter, so renaming a line for a day does not buy another seven.
- **A text backstop** (`_rut_terms`): the ledger trusts the agent's own label, so this reads
  what it actually wrote. It is a CHANGE detector, not a repetition detector: it compares the
  distinctive vocabulary of the last 7 days against the 7 before. One window on its own always
  looks repetitive, which is just what focused work is. Generic maths words and the problem's
  own name are stopworded, without which it flagged 32 of 34 windows and meant nothing.
  **Since 2027-01-01 it is `stop_is_due`, not the words alone, that stops a line.** Replayed since
  Nov 5, the word check fired on ordinary vocabulary ("regularity") for 56 of 57 days on Navier-Stokes,
  the approach changed 266 of 266 times it fired, and each forced change fed the next day's check.
  Repeated words now only count after a line has had its full 7 days since the last stop
  (`since_stop`). A line carries a `goal` and a `next_step`, shown the next day, and leaving early
  needs `left_because`.
- **`relation_to_problem`**, a required output key: one line on what today gives you toward
  the problem. "Nothing direct yet" is an allowed answer and a useful signal.

`progress_percent` now gets the previous value in the prompt and is asked to be
non-decreasing unless the agent is retracting something, which it must then say.

## AIOPS: the second look (`review.py`, since 2027-01-01)

"Proven" used to be the solver grading itself: about 1,120 claims in 58 days. Now a second reader
writes a program per claim that tries to break it, code runs them, and the reader answers holds /
known / gap / wrong. `apply_review` writes the labels, so they always mean the same: **Proven** (held
up and isn't a textbook fact), **Known fact**, **Verified** (computed, with its range), **Idea**, and
wrong ones move to the dead ends as "Claim withdrawn". If the second look fails, claims are saved as
"Claimed, not checked", and the summary says when nothing held. It never stops a day from being
saved. The page lists Known facts and Ideas in their own tab.

- Checked with 12 planted claims (true, textbook, false, unproved): 12 of 12 right on both
  model-router and gpt-6-luna. Rerun something like that after touching its prompts. It runs on
  gpt-6-luna (`AIOPS_REVIEW_MODEL` in `generate.yml`), which costs about half a cent per problem.
- Of 7 claims called proved on Dec 29 to 31, it called 5 textbook, 1 real. So expect far fewer
  "Proven" lines. That is the point, not a bug.
- `parse_reply` repairs LaTeX backslashes and raw line breaks in the reply. Without it about one day
  in four was lost to "not valid JSON" in tests.
- `python_math_sandbox` starts `sys.executable` (plain `python3` had no sympy on a Mac) with an
  environment that holds none of our keys: the code is written by a model that reads the web.
- **The short lines follow the verdicts** (`settle_wording` in `review.py`, since 2027-01-01). The overview line,
  the progress comment and the note used to be written before the second look, so the overview announced
  things the note itself called wrong. Now one more call rewrites those lines after it, and code limits what
  it may touch: in the note only sentences that claim a proof, with the same tags and the same formulas. If that
  fails, code writes a plain sentence. `scripts/settle_aiops_lines.py` does it for stored days (it ran for
  2027-01-01 only, the first wording is kept in the row's `first_lines`).
- The referee isn't steady on borderline claims: of Jan 1's 18 verdicts a few change between "gap", "known" and
  "wrong" when it runs again. The 12 planted claims come out right 11 or 12 times of 12.
- "Event loop is closed" at the end of a run was the HTTP clients being cleaned up late. Harmless, now ignored.
- `timeout=600` on the solver, newspaper and blog models. With `None`, one lost reply hung a run for good.

## AIOPS page: overview, graphs and problem links (since 2026-12-31)

One static page (`templates/aiopenproblemsolver.html`, no Jinja, no chart library) draws two views
from the path: `/ai-open-problem-solver` (all ten) and `/ai-open-problem-solver/{slug}` (one,
`?day=YYYY-MM-DD` opens a day). The Worker serves the second as the same file with its own head and
a readable summary (`worker/src/aiops.ts`), and lists them in the sitemap.

- **The graphs never read an entry.** `AIOpenProblemSolver/history.py` turns entries into
  `aiops/overview.json` (31 KB, the whole first page), `aiops/{sha1}/scores.json` and
  `results.json`. `sitepub.publish_aiops` tops them up with missing days only (3 rows per problem
  per run); if a file is lost, the next run rebuilds it from the table, which costs ~8 MB per
  problem once.
- **The score is not one scale.** `SCALES` in `history.py` lists the days it stopped being
  comparable: 2026-05-06 (stricter rules), 2026-09-24 (new model, all ten fell overnight),
  2026-11-04 (running total). If you change how `progress_percent` is asked for, or the model and
  all scores jump together, add a line there. Never rescale or smooth old scores.
- **The score only rises on a direct gain.** On its first day model-router raised 7 of 10 scores
  while most of its own notes said nothing direct came of it. The reply now has `direct_gain` (what
  the day settled about the problem itself, usually empty) and `hold_score` in `history.py` keeps
  the old number when that is empty or `relation_to_problem` contradicts it. Going down is still
  allowed. A scale with `"same": True` is only a mark on the graph: changes are still counted
  across it. If you reword the rule, also test that a real gain still raises the score: a wording
  that never lets it rise passes every other check.
- **Stored metadata has start dates**: results and dead ends since 2026-08-12, approach (`focus`) and
  `relation_to_problem` since 2026-11-04, `plain_result` since 2027-01-01. Missing stays missing.
- **Public wording.** `public_wording.json` is one list of rules used by both Python (`clean`) and
  the Worker (`cleanText`): it hides prompt talk, key names and broken citation codes when an entry
  is SHOWN. Stored text is never changed. Patterns must be valid in both languages.
- A visit can't start a run: the Worker only reads files, and the Flask route ignores
  `ensure_latest` now. Runs start from `jobs/run.py` only.

## Media: `/media/`, never a blob address (since 2026-12-31)

From 2026-12-15, when the per-day SEO pages went live, anonymous blob downloads went from
0.3 GB to 3 to 14 GB a day: the pages named the 2.7 MB original PNG as their preview image, so
every crawler visit downloaded one from Azure. `/cbimg` also checked each file with a HEAD, which
Cloudflare turns into a full GET, and 80% of the panels had no phone-size copy (the 4xx).

- `worker/src/media.ts` serves `/media/{container}/{file}` for the four public media containers
  from Cloudflare's cache (a year, immutable: names carry a random id). `rewriteMedia` changes the
  links while a stored page is served, so stored pages are never edited. A missing copy falls back
  to the full WebP, then the PNG, cached for an hour only.
- **Range requests need the Cache API.** `fetch()` with `cacheEverything` ignores Range and answers
  200 with the whole file, and Safari plays nothing without a 206. Test both after any change.
- Copies: comic `_q92.webp` and `_w800_q80.webp`, news and blog photos `_w1200_q82.webp`
  (`sitepub.publish_photo_copies`). Older photos wait in `media/backlog.json` in `sandbox-site`;
  each daily run takes 150 of them (`SITEPUB_BACKLOG_PER_RUN`) to keep the download small.
- **No page links to an original any more** (since 2027-01-01). Every panel carried a `data-full` link to its
  2.7 MB PNG for the zoom, and scrapers follow it: the two biggest bursts in 37 minutes of recording (15 MB
  each) lined up with one going through a comic page. Zoom now opens the full-size WebP, and `/comicbookindex` hands out
  `/media/` links for the character sheets. The comic job keeps its reference pictures in memory
  (`_FETCHED` in `getimage.py`) instead of downloading them again for every panel.
- Old `/cbimg` and direct Azure links still work. Anything new must link to `/media/`.
- 48 photos from January 2025 editions no longer exist in storage; those pages show a gap.
- The drop in table reads on 2026-12-25 was not from here: AISM²'s publish sweep (its commit
  e3e03db) used to read every staged post once a minute, about 4.6 GB a day.

## The home page's daily file (since 2026-12-31)

`/home.json` (5 KB: today's card of each app, plus the agent's own line for trAIde) and
`/home-history.json` (13 KB: every day since 2024-12-08 as bits, comic arcs, old finds; no page reads it
yet). The home page reads `/home.json`, see *The home page* below.

- **One file per app, never a shared one.** `sitepub.publish` calls `home.publish_home_part` after each
  project, which writes only `home/{project}.json`; the Worker joins the five on request. So
  overlapping runs of different apps can't touch each other. Two runs of the same app are settled
  by `Sink.swap` (a write that only goes through if the file has not changed since it was read) and
  `home.newer` (an older day never replaces a newer one).
- **A part that can't be built is not written.** The old one stays with its real `date`, the run goes
  red, and `jobs/needed.py` plans one more run while a part is behind its app's index.
- **The day changes at 00:00 UTC for everybody.** `day` in the answer is the only clock a page may
  use, never the visitor's. A card is "today" only if its own `date` equals `day`. No answer is kept
  past midnight (`keepFor`).
- **Freshness:** storage copy, edge copy and browser copy live 4 minutes each, so 12 at worst. It
  costs storage five small reads per 4 minutes and Cloudflare location, however many visitors.
- **Last good answer:** the Worker keeps each part and the agent's line for a week in the Cache API and
  uses them when a file is broken or the table is down.
- **The trAIde ticket shows the agent's result, never a market's** (since 2027-01-01, Abozar's wish; it was bitcoin before).
  `agentResult` reads the same daily index as `/traide` and the same 31 days as its "1M" button, so both say the same number,
  also when it's a minus. Only percent and a line from 0 to 1 leave the Worker, never an index, amount or size. The line's
  height never spans less than 2% of the index, as on that page. Table down: the last known line for a week, then a
  ticket without one. `share.jpg` has the blank ticket on purpose, a number in a picture gets old.
- **The newspaper's card takes headline and picture from the same `<article>`** (`lead_story`), the
  first story with its own picture. Taking the first headline and the first picture put a snowy
  Welsh village under a headline about Cuba.
- **Two small pictures are made here too** (`make_home_pictures` in `sitepub.py`): `news.small`, the news
  photo at 620 px, and `comic.strip`, six panels in one 780x556 picture. A card names a picture only if it
  was really made, and a failure never costs the card or turns the run red.
- `worker/test/home-days.test.ts` plays three days on a fake clock, `tests/test_home.py` the missed and
  the overlapping runs. Rerun both after any change here.

## The home page: a box of sand (since 2026-12-31)

`templates/index.html` plus `static/home/`: `box.js` draws (WebGL2, no library: a height field for the sand,
shadows traced in the shader), `toy.js` has the things, what is printed on them, dragging, raking and the
light of the day. `share.jpg` is the social picture, made from the real page. The old six-card page is one
`git revert` away.

- **It draws only when something changes**: 0 frames when idle, nothing while `document.hidden`. Keep it so.
- **Clock and privacy**: the light uses the visitor's own clock, the date on the page is `day` from
  `/home.json`. No location, nothing stored, nothing sent.
- **Every card and picture may be missing.** No strip: the comic prints its story in words and the first panel.
  No news photo: the text gets bigger. No card: the thing is blank and its link still works. File down: all
  blank, no error. No WebGL2: flat pictures (`?flat` shows it). No scripts: plain pictures with links.
- **Look at the in-between hours after touching `DAY`** (`?hour=20` sets the clock): 19:15, 20, 23:45, 5:15 and
  6:15 are where the light goes dull. Small print is kept at 4.5 to 1 or better at every hour, except the tiny
  decorative newspaper text on phones (about 4 px; the link carries the headline).
- **Sand on a thing has volume** (`drift`, `deep`, `dust`, `strays` in `box.js`, plus a bank in the terrain).
  A flat mask looked like a bite taken out.
- `build_site.py` puts a hash of both scripts in their address (`home_version`), so a cached old script never
  meets a new page. Pictures and fonts have none: give a changed one a new name.
- Weight: about 550 KB of pictures on a computer, 330 KB on a phone. 60 frames a second while raking on a Mac;
  a big retina window drops one now and then. Not tried on a real phone at launch.

## Reader pages (since 2026-12-31)

- `tomorrownews.html` and `aiblog.html` share one top-bar block of CSS (marked `top bar and
  layout`); only the variables under it differ (paper and serif against white and teal). Change
  both together. Dates go through `showDate`, never a bare `toLocaleString()`.
- Generated news and blog pages sometimes carry sources as raw markdown, `([site](https://...))`
  (120 stored pages, both models). `fixMarkdownLinks` in `worker/src/media.ts` turns them into
  links while serving; stored pages are not edited.
- **No generated page may be wider than its screen, phone or desktop** (since 2027-01-01, when a `nowrap` on the source
  links made the day's post 721 px wide on a phone and 1833 px in a 1440 px window. The first fix and its check only looked
  at phones). `phone_fit.json` is the one shared style. Its first rules count at every width and have no weight (`:where`),
  so a page's own layout wins. The Worker adds it to every blog post and newspaper while serving (`fitPhone`), and
  `phonecheck.py` measures every new one with it before it is stored: real browser, 360, 390, 768, 1024 and 1440 px, also text
  that is cut off instead of pushing the page wide. Too wide means a repair style for that kind of screen goes into the
  page and it is measured again; on wider screens the columns stay if they can. The log says `fits`, `repaired`, `STILL TOO
  WIDE` or `NOT CHECKED` (no browser: the page is kept as it is, a check never costs the day).
  After changing the style run `python phonecheck.py page.html ...` on saved pages and compare a few before and after: a
  cap of `100%` on everything cut the newspaper's full-width strip at its top, that's why it is `100vw` on phones.
  **Measure inside the reader's iframe.** The outer page always looks fine.
- GenBox's "Read" button shows the bulletin in a `<dialog>`. Its viewport is a fixed 800 on phones,
  so the TV fills the screen; sizes for phones are under `@media (pointer: coarse)`.

## Table egress: read keys, then rows

The storage account `pkrstr` is in West Europe and the web app moved to North Europe on
2026-09-19, so every table read is billed cross-region egress. It went from 49 GB in August to
about 800 GB a month, 97% of it Table Storage. Measured per call on 2026-11-09:

| read | before | after |
|---|---|---|
| `GET /ai-open-problem-solver` | 10.32 MB | 0.03 MB |
| `GET /ai-open-problem-solver/history` | 10.32 MB | 0.09 MB |
| `get_decision_feed` (`/traide/feed`) | 24.23 MB | 0.49 MB |

Two rules came out of it, and they apply to any new reader:

- **Never fetch rows you are not going to show.** AIOPS stores ~500 iterations per problem at
  ~20 KB each, and `get_iterations` read the whole partition with every column so that callers
  could take five of them, or one, or a single progress number. The fix is two steps:
  `iteration_rowkeys` reads `select=["RowKey"]` only (tens of KB for the whole partition, cached
  for `AIOPS_KEYS_CACHE_TTL`, 60s, and invalidated on write), then `_fetch_iterations` reads just
  the rows being returned. Same output, same order, same de-duplication by day.
- **Bound a growing partition by a RowKey range, not by slicing in Python.** TrAIde's decision
  partition is 44k rows and the page polls it; the old code read all of it and kept the newest
  30. RowKeys there are `{epoch_seconds}-...` and fixed width, so `RowKey ge` is a range the
  service can seek. The window widens step by step (`TRAIDE_FEED_WINDOW_DAYS`, 3,21,90) and only
  falls back to the whole partition when every step comes up short, so the reader can never see
  a shorter list than before, it just costs less to find it.

Not everything needs this. `comicbook` (`RowKey eq`, server-side filtered, 0.04 MB) and the
`/aiblogindex` / `/tomorrownewsindex` / `/genbox-channels` endpoints already `select` narrowly
and were left alone. `traidedashboard`'s trade partition is ~410 rows, so windowing it would
only buy an extra round trip.

A read-through cache sits in front of the TrAIde readers (`_cached`, `TRAIDE_CACHE_TTL` 45s,
`TRAIDE_FEED_CACHE_TTL` 300s for the feed nothing polls). The dashboard polls per OPEN TAB, so
without it ten tabs cost ten reads a cycle; with it they cost one. Each of the 4 gunicorn
workers has its own cache, so the real ceiling is 4 reads per TTL. Results are shared, not
copied, because every caller hands them straight to `jsonify` and none mutate: keep it that
way or copy at the call site. `live.json` does carry `trades` (60) and `feed` (30), but the
durable `trade` partition holds 410 and the route allows up to 200, so the snapshot is not a
drop-in substitute for `/traide/trades`.

Tables in `pkrstr` that NO code in this repo touches: `aismm`, `visits`, `pretnhistory`,
`pretvhistory`. `traidedashboard` is written by the separate trAIde bot and only read here.

## SEO: one URL per day (since 2026-12-15)

The readers (`/comicbook`, `/aiblog`) are one static page each that `fetch()` a day, so a search
engine saw a single URL for the whole archive and a shared link showed no episode. A web search
for "sandboxes.live" found nothing from the site (all developer "sandbox" products), so the topic
words have to carry it. `worker/src/seo.ts` adds, on the same domain:

| URL | What |
|---|---|
| `/comicbook/2026-12-15`, `/comicbook/2026-12-15/it`, `.../fa` | One page per episode and language: own title and description (from the recap), canonical, `hreflang` between the languages that exist plus `x-default`, the first panel as social image, `ComicIssue` + `BreadcrumbList` JSON-LD, prev/next links |
| `/aiblog/2026-12-14` | The post itself with canonical, social tags, `BlogPosting` JSON-LD and a nav bar injected |
| `/comicbook/archive`, `/aiblog/archive` | Every day, linked. The landing page's footer links both |
| `/comicbook/feed.xml`, `/aiblog/feed.xml` | RSS, newest 30 |
| `/sitemap.xml` | Every day of both, with alternates, and `lastmod` from the manifests |

- **The manifests.** `sitepub.py` writes `comicbook/pages.json` and `aiblog/pages.json` (title,
  recap or description, image, `updated`) after each publish, so a page, the archive, a feed or
  the sitemap costs at most four storage reads (the Free plan allows 50 subrequests). Only files
  whose blob changed are re-read, and `updated` moves only when the bytes changed (a SHA-1), so
  the hourly republish of the last two days does not make every `lastmod` "now".
- **Placeholder days.** `aiblog/20251224.html` and `20260410.html` are just "no content today".
  An entry with no title is left out of the day pages (404), archive, feed and sitemap.
- **Private pages.** trAIde carries `<meta name="robots" content="noindex">` and is not in the
  sitemap: it is a real-money bot's dashboard, keep it that way. AIOPS was noindex too until
  2026-12-22, when Search Console flagged it and Abozar asked for it indexed (it holds no private
  data, just public read-only research): it now has a canonical, social tags and a sitemap line.
  `robots.txt` (written by `build_site.py`) allows everything on purpose: a `Disallow` would
  stop a crawler from ever reading trAIde's noindex.
- **Search engines.** Google Search Console has the URL-prefix property `https://sandboxes.live/`,
  verified through the Google Analytics tag (so removing GA from `index.html` would unverify
  it), with `/sitemap.xml` submitted. Bing Webmaster Tools has the site added through the
  `msvalidate.01` meta tag in `index.html`; keep that tag too.
- **Text that must stay true.** The JSON-LD repeats what the page shows (the landing page's
  subtitle IS the description). Public copy is hobby tone, no dashes, and nothing about how the
  agents or prompts work.
- **Images.** Panels carry a `srcset` with an 800px q80 WebP (about 80 KB against ~500 KB);
  `sitepub.py` makes it next to the full one, and `/cbimg` falls back to the full WebP for days
  published before. Favicons are 96/180px copies in `static/icons/`: the originals are
  1024px PNGs of up to 1.2 MB and the ComicBook reader drew one in its header. The social card
  (every page but the home page) `static/og-card.jpg` is real type next to a real comic panel, labelled as AI-generated.
- **Fonts.** Episodes `@import` their Google Fonts with `display=swap`; the day pages rewrite
  that to `optional` (`steadyFonts`), or the late font shifted the panels (CLS 0.11). The reader
  keeps swap.
- **Contrast.** The comic's episode line was the title colour at 70% opacity and the credit was
  `#888`, both under 4.5:1 on most themes. `_ensure_readable_theme` now derives both, and
  `fix_comic_contrast` patches stored pages as they are published.

## Panel image links are built by code

Until 2026-12-09 the Cartoonist copied each panel's blob URL from `generate_panel_image`'s
result into the `panels_json` it sends `assemble_layout`. The names are long
(`YYYYMMDD_HHMM_<uuid>.png`) and twice it retyped one and invented the tail: panel 6 of
2026-10-07 became `...1e7bf1bf-a08d-4b1f-bb0c0cca?` and panel 1 of 2026-10-19 got a wrong middle.
Both pages pointed at nothing for two months, the publisher never made their WebP copies
(it follows the page's links), and AISM²'s ComicBook agent got stuck on the dead link.

How it works now (`ComicBook/panel_images.py`):

- `generate_panel_image` returns an `image_id` (`img_1`, ...) and records the URL in
  `state["panel_images"]`. It no longer takes `reference_url`: the sheet is attached by code from
  `state["sheet_url"]`. `mark_key_panel` takes an `image_id`. `get_arc_status` and the brief show
  no URLs. The Cartoonist is told to refer to images only by id.
- `assemble_layout` maps ids to URLs (`resolve_panel_images`). A URL the model wrote anyway is
  only a hint matched to an issued image by name (`closest`, similarity >= 0.6: a retyped name
  scores 0.7-0.9, another panel of the same minute 0.3-0.5). Then it HEADs every panel and
  returns an error naming the panels to redraw if one is missing.
- Before storing, `run_comic_pipeline` HEADs every image on all three pages
  (`_verify_page_images`), repairs a broken one from the run's images and that day's blobs, and
  treats the run as FAILED if any is still missing, so it is never persisted (rule 5 above).
- `sitepub.py` HEADs every panel while publishing. A missing one still publishes the page but
  fails the run, so it shows red in Actions.
- `scripts/repair_comic_images.py` scans every stored episode (all languages) and every arc's
  key panels against the container's real names, and with `--apply` rewrites the broken links
  (table property, or the HTML blob in place). Then `python sitepub.py comicbook --dates ...`
  republishes those days, which also makes their WebP copies. On 2026-12-09 it found exactly the
  two links above (6 pages) in 627 and fixed them.

**The heading line too.** The English "Episode N • date" line printed the `date` the Cartoonist
passed to `assemble_layout` ("2025-03-08" on 2026-12-10; the Italian and Persian pages already
used the real date). `assemble_layout` no longer takes a date or an episode number: every
language gets `episode_meta_line` (`helpers.py`), `Episode 2 &bull; 2026-12-10`, from
`target_date` and `state["episode_number"]`. `scripts/repair_comic_headings.py` rewrote the
stored pages on 2026-12-10: 49 of 630 lines, 25 with a wrong date or number, the rest only in
another format ("December 9, 2026"). It takes the number from the episode's position by date in
its arc (`save_episode`'s rule) and fixes a stored `episode_number` that disagrees: 2026-08-09
was stored as 7 but is the arc's 6th day, so the navigation said EP 7.

## Lettering: the model draws the balloons, not CSS

Dialogue and captions used to be HTML boxes laid over the panel by CSS. They are now drawn INTO
the art by the image model, as a second `images.edit` pass over the finished panel
(`ComicBook/lettering.py` builds the prompt, `letter_image` in `getimage.py` makes the call,
`letter_panels` in `agent_tools.py` runs them).

**Why the model and not Pillow.** A balloon has to point at the right character, and only
something that can see the panel knows which figure is which. A Pillow prototype placed balloons
in the lowest-detail region and guessed the tails, which put one character's line over another's
head about half the time. The model reads the cast description, finds that person in the frame
and aims the tail at them. Measured on `arc_20261111_35e835`: English, Italian and Persian all
spelled correctly, Persian as properly joined right-to-left script with the ezafe kept, and every
line attributed to the right speaker, including the panel the Pillow version got backwards.

Things that matter if you touch this:

- **Letter from `base_image_url`, never from an already-lettered copy.** Each panel keeps the
  untouched art there and every language letters from it. Letter the English result again for
  Italian and you get two sets of balloons stacked on one picture.
- **`panels_for_html` blanks dialogue/caption/sfx for panels that were lettered**, or every line
  prints twice, once inside the picture and once in a CSS box. The panel objects themselves keep
  their text: the Reteller reads them to build the beat sheet, and a panel whose lettering failed
  still needs its overlay.
- **Reading order is in the prompt.** Until 2026-12-17 the prompt listed the lines but never
  said where they go, so two balloons often sat at the same height and the reader met the
  answer before the question. `reading_order_rule` numbers the lines and orders them by HEIGHT
  (each one clearly lower than the one before), left to right, mirrored for Persian, which is
  read right to left. Height is the hard rule and side the soft one on purpose: a first version
  that said "balloon 1 at the top right" made the model redraw the Persian panel with a copied
  character on the right to aim it at. The Cartoonist is also told to stage the first speaker
  on the left and leave headroom, which is how letterers expect the art to arrive.
- **The cast list must not be empty.** `cast_block` only understood "ADA BELL (dash) ...", and the
  Director writes the roster differently every time, so 36 of 39 arcs were lettered without the model
  knowing who anyone was, and lines went to the wrong person. It now reads every form used so far (a
  test lists them), puts clothes first, falls back to the raw text, and each balloon line carries the
  speaker's look. Check `cast_block` on a new arc when a line sits on the wrong person.
- **Faces come before order.** With every line on the right person, the height rule alone pushed a
  balloon onto a face in 3 of 3 tries on a crowded panel. The prompt now says faces win and a balloon may
  hang below one. The exact number of balloons is stated too, because one was once left out.
- **Tiny reading-order numbers** (`balloons.py`, since 2027-01-01), only in panels with two or more balloons.
  Code finds the balloons in the pixels, a reader (`COMICBOOK_READER_MODEL`, gpt-6-luna) copies the text of
  each cut-out WITHOUT seeing the script, code matches that with the script's order and prints the number with
  Pillow on the upper edge (left, for Persian right, with Persian digits). Not sure = no numbers in that panel.
  Replayed on 226 published panels: 221 numbered, 4 of the other 5 had the whole talk in one balloon.
  `COMICBOOK_BALLOON_NUMBERS=false` turns it off. The `alt` of a lettered panel carries its words in order.
- **Names on the character sheet** (`sheet_names.py`): the sheet is reference picture 1 for every panel, so it
  never gets letters. The arc row holds `sheet_cast` (`[{x, y, en, it, fa}]`, feet as fractions) for the picture
  named in `sheet_cast_for`, `/comicbookindex` passes it on as `cast`, and `comicbook.html` writes the names over
  the picture. Two looks must agree on who is who, local spellings must exist in the story's glossary. Sheets of
  the first 13 stories have names drawn in and get none. `scripts/name_comic_sheets.py` did the old ones.
- **One line per speaker** (`one_line_per_speaker`): the Cartoonist sometimes sends a whole exchange on
  one line, which became one balloon with the names printed in it.
  A new speaker only starts after a finished sentence: "Regola di MODEM-MA'AM: un solo bip" was cut into a
  balloon that said "Regola di" (2027-01-01, Italian, first panel).
- Tried and NOT shipped (2026-12-31): Director and Storyteller rules against replaying moments, for
  tracking objects and for shorter captions. Judged blind on real episodes it was no better than chance.
- **Voices from elsewhere** (since 2027-01-01): the script marks them after the name, `CALLER 1 (on screen):`, with
  one of four marks (`MARKS` in `lettering.py`: screen, phone, writing, off-panel, in three languages). They get a
  square box that comes out of the screen, a jagged one from the phone, a slip of paper without a tail, or a tail
  from the panel's edge, never a tail to a person. `off_voices` tells the Italian and Persian authors which speakers
  need the mark, and `assemble_localized` asks once if none of a panel's lines has one. The Cartoonist is told
  not to draw such a person in the room (not tested with new art yet).
- **Failure is per panel and never fatal.** `letter_image` returns None on any error, including
  moderation, and unlike `create_image_with_reference` it does NOT fall back to a prompt-only
  generate: the prompt describes balloons, so a fallback would throw the artwork away and draw
  something else. A panel that fails keeps its art and its HTML overlay.
- **Lettering calls run concurrently** (`COMICBOOK_LETTERING_CONCURRENCY`, 3). They are
  independent, unlike panel generation which chains references through the last few panels. Keep
  the cap low: the 2.5 image deployment 429s under load.
- It is one extra edit per panel PER LANGUAGE, so an episode costs 3x the lettering calls.
  `COMICBOOK_LETTERING=false` turns the whole thing off and restores the CSS overlay.
- The baked-in text cannot reflow, so the mobile rule (text below the photo) no longer applies to
  a lettered panel: the words are in the picture at whatever size the panel renders.

## Handoffs on reasoning models

Do NOT use the SDK's `remove_all_tools` as a handoff `input_filter` here. It strips
`ReasoningItem` while keeping the assistant messages, and on a reasoning deployment every
message is bound to the reasoning item from the same turn — so replaying that history is
rejected with `400 ... Item 'msg_...' of type 'message' was provided without its required
'reasoning' item`. That killed the whole chain at the Director→Storyteller handoff *after* the
arc and outline had been written, and looked intermittent because it only fires when the
handing-off agent emitted a message alongside its reasoning. `_strip_tools_keep_reasoning` in
`agents.py` drops the same tool items but preserves reasoning items.

## Model capability

Reasoning-family deployments accept **only the default `temperature` of 1** and reject every
other value with a 400 (production `AZURE_OPENAI_MODEL` was `gpt-5.6-luna`, then `gpt-6-luna`,
and is `model-router` since 2026-12-30, see the next section). The error text
misleads twice over: it blames the parameter rather than the value, and it differs by surface —
Responses says *"Unsupported parameter: 'temperature' is not supported with this model"*, chat
completions says *"Unsupported value: 'temperature' does not support 0.8"*. Measured on
`gpt-5.6-luna`: 1 succeeds on both surfaces, 0.6/0.8/1.3 fail on both.

So a deliberate creative temperature must be **dropped**, not clamped — omitting it sends
exactly the 1 the model requires. `temperature_kwargs(value)` / `supports_custom_temperature()`
in `llm_runtime.py` do that for the whole repo (ComicBook's `_model_settings` delegates to
them); override with `LLM_MODEL_SUPPORTS_TEMPERATURE` or the older
`COMICBOOK_MODEL_SUPPORTS_TEMPERATURE`. **The rule is by generation — any `gpt-N` with N >= 5,
plus o1/o3/o4 — never a list of names.** The old list (`gpt-5`, `o1`, `o3`, `o4`) held until
production moved to `gpt-6-luna` on 2026-09-24; from 16:38 UTC every chat call in the app 400'd
(TomorrowNews in all three languages, AIOPS, ComicBook), which looked like "image generation
failed everywhere" because every image is drawn by an agent that now died first. Measured on
`gpt-6-luna`: identical to 5.6 (1 or omitted succeeds on both surfaces, 0.7 fails on both). It
over-matches on purpose: `gpt-5.4` chat completions *does* accept 0.6-0.9, but dropping never
400s. GenBox's raw-HTTP decision call sends 0.75/0.9 to its own `OAIENDPOINT` deployment
(`gpt-5.4`), which accepts them — repoint that URL at a reasoning model and it needs the guard
too. AISMM's `supports_sampling` already matched `gpt-[5-9]` and was unaffected.

Beware which client you are using — the guard is only needed where the value reaches the wire.
LangChain's `init_chat_model` strips temperature only for model names IT recognises — it knew
gpt-5 (so AIOPS survived that switch) but not gpt-6, so AIOPS now routes through
`temperature_kwargs` like everything else. A directly-constructed
`AzureChatOpenAI(temperature=…)` (TomorrowNews) and the Agents SDK's `ModelSettings(temperature=…)`
(GenBox's Producer) both send it and 400.

## model-router (production chat model since 2026-12-30)

`AZURE_OPENAI_MODEL` (and its unused twin `AZURE_OPENAI_MODEL_NAME`) is `model-router`: Azure
picks a model per call and the response's `model` says which. It is a setting, not code: the
GitHub Actions secret is what production uses, the stopped App Service holds a copy that
`sync_github_secrets.sh` reads. **Rollback:** set both back to `gpt-6-luna` in both places.

- It goes through the same APIM path as before (`/abopenailb/`, pool `ab-openai-lb-pool`:
  veronica, pietro, mirko, anna, gioak). All five have the deployment, on router version
  2025-11-18 (pietro was upgraded from 2025-08-07 on 2026-12-30/31). The pool
  retries 400/401/429/5xx on another member, so a broken member shows up as latency first.
- `supports_custom_temperature` treats it as a reasoning deployment, so no temperature is sent.
- Measured 2026-12-30, all through that path: 95 of 95 multi-turn calls with `store=False` were
  accepted, 27 of them replaying one model's encrypted reasoning to a different model; prompts of
  260k tokens, strict JSON schema, streaming, hosted web_search, function tools and image input
  all work. Mostly it picks gpt-5.6-luna, then gpt-5-mini, gpt-5-nano and now and then a gpt-6.
- The comic's Storyteller ends its turn without the handoff on the router (5 of 6 runs,
  against 0 of 4 on gpt-6-luna), so "Cartoonist (recovery)" in the log is normal now. The recovery gets
  the full script and every run finished, about 50 s slower. Never remove that recovery.
- AIOPS parses its reply with `strict=False`: models put raw line breaks inside the JSON string
  that holds `html_content`, which lost days on gpt-6-luna and on the router alike.
- **Compared with gpt-6-luna on 2026-12-31** (one router day against 14 stored luna days, plus
  unpublished runs). List prices per 1M tokens in/out: gpt-6-luna 0.10/0.50, gpt-5.6-luna 0.20/1.20,
  gpt-5-mini 0.25/2, gpt-6.1-sol 2/10, plus 0.14 per 1M input for the router itself. One day of text
  came to about 1.2 USD on the router against 0.5 on gpt-6-luna, before cache discounts. The English
  newspaper went to gpt-6.1-sol in every run looked at: 3 minutes instead of 1.5, and more than
  twice as long. AIOPS notes are 60% longer on fewer tokens. Blog sources were real papers on both.
  Production also needed the Storyteller recovery on 5 of 14 gpt-6-luna days, so it is not new.
- **The English newspaper is back on gpt-6-luna** (2026-12-31, Abozar's choice after that
  comparison). `TOMORROWNEWS_MODEL_EN` is plain text in `generate.yml`: remove the line and it
  follows `AZURE_OPENAI_MODEL` again. `_FA` and `_IT` work the same way and are not set.
- Not on the router: GenBox's topic and decision (`OAIENDPOINT`, a full URL to `gpt-5.4`).
- `traide.html` still says gpt-6-luna as a fallback label. That names the trAIde bot's own model,
  not ours: leave it unless the bot changes.

## Image model capability

`AZURE_OPENAI_MODEL_DALLE` is read by ComicBook, TomorrowNews and AIBlog. Measured on this
resource on 2026-09-23 (gpt-image-2 vs gpt-image-2.5-sunburst, api-version 2025-04-01-preview):

- **`xhigh`/`max` exist only on gpt-image-2.5**; gpt-image-2 answers *"does not support quality
  'xhigh'"*. 2.5's OWN 400 for a bad value still lists only low/medium/high/auto — stale text, as
  misleading as the temperature error. `_resolve_quality` (`ComicBook/tools/getimage.py`) passes
  them through on 2.5 and falls back to `high` elsewhere; its old catch-all silently turned them
  into `medium`, a step DOWN. The character sheet renders at `SHEET_QUALITY` (`agent_tools.py`):
  `high`, or the panel tier when that is higher — the anchor must never be drawn below the
  panels it anchors.
- **The tiers were re-priced, not just extended.** Output tokens at 1024x1024 — gpt-image-2:
  low 196 / medium 1,756 / high 7,024; 2.5: low 196 / medium 439 / high 1,756 / xhigh 3,122 /
  max 7,024. Per-token rates are the same, so on 2.5 `high` costs what 2's `medium` did (~4x
  cheaper, ~2x faster) and `max` costs what 2's `high` did. Fewer tokens is not proof of equal
  fidelity — judge the tier by eye.
- **TomorrowNews and AIBlog send no `size`/`quality` ON PURPOSE.** `auto` lets the model fit the
  shape the prompt asks for: stored AIBlog banners range 1672x941 to 2172x724, TomorrowNews is
  1536x1024. On realistic prompts both models' `auto` chose the same size and tier, so pinning
  them would only break the banner shapes.
- Both reject `webp` output (png/jpeg only) and 512x512 (*"below the current minimum pixel
  budget"*); both return `b64_json` only; `response_format` is an unknown parameter. 2.5 also
  supports transparent backgrounds and 2k/4k sizes. The edits endpoint still takes 16 references.
- The 2.5 deployment 429'd repeatedly under light probing. ComicBook draws panels sequentially
  with only `COMICBOOK_IMAGE_ATTEMPTS` (3) retries at 2s/4s/8s; raise it if episodes start
  losing panels to placeholders.

## LangSmith tracing

- LangGraph graphs must be **named** (`compile(name=...)`, `create_react_agent(..., name=...)`,
  `create_deep_agent(..., name=...)`) or every trace shows up as "LangGraph". All current graphs
  carry project names ("Tomorrow News (en/fa/it)", "AIBlog", "AI Open Problem Solver").
- ComicBook routes the OpenAI Agents SDK tracer into LangSmith via
  `set_trace_processors([OpenAIAgentsTracingProcessor()])` in `ComicBook/agents.py`. Do NOT add
  `wrap_openai` or `@traceable` around the same calls — it duplicates traces.
- **Reading traces by hand:** use `client.runs.query()` (async, `async for`), never `list_runs` or `read_run`, which fail on weekdays from 2027-01-11 and are gone on 2027-02-15. It takes `project_ids` (get the id with `read_project(project_name=...)`), looks at the last 24 hours only unless you pass `min_start_time`, and returns only the id unless you name fields in `selects=["NAME", ...]`. No code in this repo reads from LangSmith, sending traces isn't affected.
- **Hosted tools (WebSearchTool) emit no SDK span** and no `on_tool_start/end` hooks fire for
  them. `WebSearchTracingHooks` in `ComicBook/agents.py` compensates by emitting a `custom_span`
  per `web_search_call` from `on_llm_end`; pass `hooks=_WEB_SEARCH_HOOKS` to any new
  `Runner.run` that binds `WebSearchTool`.
- gpt-image calls (`images.generate/edit`) are invisible to both tracers;
  `ComicBook/tools/getimage.py` wraps them in `generation_span` (no-op without an active trace).
- GenBox's producer runs with `RunConfig(tracing_disabled=True)` **on purpose** (per-run
  disable; the process-global switch would kill ComicBook's tracing too) and uses `wrap_openai`
  instead. `GenBox/newsvideo/tracing.py` redacts per-resource API keys and binary payloads —
  route new traced GenBox code through it.

## Debug & environment

- `DEBUG=true` — skip cache reads (TomorrowNews/AIBlog force regeneration); in ComicBook,
  isolates all reads/writes to `arc_debug` / debug-lock partitions so local runs never touch
  prod data. `DEBUG_SAVE=false` (with DEBUG) makes ComicBook/AIBlog a pure dry run (no writes).
  Prod (DEBUG unset) always persists. Use these for any local pipeline test.
- One shared `connection_string` for all Azure Storage; per-project table/blob names are
  lowercase env vars (`comicbook_table_name`, `aiblog_blob_name`, `genbox_table_name`,
  `aiops_table_name`, `traide_table_name`, …).
- Chat models come from `AZURE_OPENAI_{API_KEY,ENDPOINT,MODEL,API_VERSION}`; image models from a
  separate `*_DALLE` resource; Sora/TTS from `*_SORA` vars (comma-separated lists for a
  resource pool). `.env` is loaded by `python-dotenv` and by `langgraph.json`.
- **Sora is gone.** On 2026-12-31 Azure answered "The Videos API has been retired" and the backup
  host `pocs-abozar2-openai` no longer resolves, so GenBox makes no new video. The decision text
  is separate and keeps working.
- Sora's API is **job-scoped**: a video id only exists on the resource that created it, so each
  clip's create→poll→download lifecycle must stay pinned to one resource
  (`newsvideo/sora_client.py` handles affinity + failover). Never put the Sora endpoints behind
  a round-robin gateway.
- The same rule binds the **Responses API**, and here it BITES: in production
  `AZURE_OPENAI_ENDPOINT` is the APIM load balancer
  (`https://pocs-abozar-apim.azure-api.net/abopenailb/` in the `genbox` App Service settings —
  *not* the single resource the local `.env` points at), which round-robins three independent
  Azure OpenAI resources. With the API default `store=true`, each turn's output items carry ids
  minted by the serving resource (`fc_*`, `rs_*`) and the SDK replays them as the next turn's
  input; another resource rejects them with *"The requested item was created under a different
  Azure OpenAI resource"*. Every multi-turn run — ComicBook's whole handoff chain, GenBox's
  Producer — therefore failed on 2 of 3 backends and was retried by the gateway. Fixed by
  `llm_runtime.py`: every `Runner.run` passes `store=False`, which carries the conversation in
  the request and mints no ids. On the `gpt-5.6-luna` reasoning deployment `store=False` returns
  the reasoning item with `encrypted_content` automatically, so cross-resource replay keeps the
  reasoning that `_strip_tools_keep_reasoning` protects — no `response_include` needed. Never
  add a `Runner.run` here without that run config. The **LangGraph** subprojects reach the
  same API through `use_responses_api=True` / `output_version="responses/v1"` and replay the
  same ids, so they take the LangChain half of the rule: `**STATELESS_CHAT_KWARGS`
  (`store=False`) on every chat model — AIBlog, TomorrowNews, GenBox research,
  AIOpenProblemSolver. AIOPS lost 16 daily runs to this in six days before it was applied;
  verified that a replayed turn fails on another resource with `store` unset and succeeds
  with `store=False`.

## Gotchas
- **"My change isn't live" — check the deploy before the code.** A failed Deploy stage leaves
  the old build serving happily, so the site looks healthy while every push is silently dropped.
  Azure Pipelines posts its result to GitHub as check-runs, readable without any Azure access:
  `curl https://api.github.com/repos/abozaralizadeh/SandBox/commits/<sha>/check-runs`. On
  2026-09-19 Deploy began failing with `Resource 'genbox' doesn't exist` while Build passed: the
  web app had left `anna_pocs_rg` (which is now empty), so the service connection
  (`azureServiceConnectionId` in `azure-pipelines.yml`) could no longer see it. Two days of
  commits, a Clarity tag among them, never reached production.
- **`/agents/python` must be stripped in `startup.sh`, not in Python.** It is the App Insights
  agent (`ApplicationInsightsAgent_EXTENSION_VERSION=~3`): the platform prepends it to
  `PYTHONPATH`, and its bootstrap imports its own older `typing_extensions` at interpreter startup.
  `main.py`'s `sys.path` strip (and `sitecustomize.py`, which is shadowed by the agent's own) runs
  too late — the stale module is already in `sys.modules`. Once `openai-agents` pulled in `mcp` → a
  recent `anyio` (`from typing_extensions import sentinel`), every agent-on start died at import
  with exit code 3. From 09-18 this was masked by Azure's fallback, which retries with App Insights
  off after 2 failed starts — but if that retry ALSO fails it concludes "AppInsights was not the
  cause" and re-enables it for good. On 2026-09-22 the retry landed while a second push was
  re-extracting `wwwroot` (`startup.sh: not found`, exit 127), so the agent was re-enabled and the
  site stayed down. Two lessons: the fix is the `PYTHONPATH` filter at the top of `startup.sh`
  (reproduced locally with a stand-in agent dir: crash without it, clean gunicorn boot with it);
  and don't push twice in a row while a site is failing to start — the overlapping deploy can
  poison the platform's own recovery. The real traceback is in
  `LogFiles/StartupLogs/*_failure.log` (Kudu `/api/vfs/`), NOT the `*_docker.log`, which only
  holds platform status lines while app logging is off.
- `AIBlog/tools/searchinternet.py` requires `TAVILY_API_KEY` at import time.
- ComicBook panel prompts carry a reference stack built in priority order: character sheet →
  one mid-arc key panel → the last `COMICBOOK_RECENT_PANEL_REFS` (default 5) panels already drawn
  in this episode → one prior-episode anchor, truncated to the endpoint's 16-image ceiling. The
  5-panel window is only possible because panels are generated **sequentially** — a parallel call
  has nothing finished to reference. More references buy character/scene consistency and cost
  style fidelity (each one pulls the render toward its own look), so treat the count as a dial.
- Locally (Flask), ComicBook panels go through `/cbimg`, a lazy WebP transcode/302 proxy with an
  open-relay guard (`imageproxy.py`). Live, the Worker turns those links into `/media/`.
- The image API distinguishes **moderation blocks** (`ContentModerationError` — rewrite the
  prompt, don't retry) from transient failures (retry/fallback). Preserve that split.
  `COMICBOOK_IMAGE_ATTEMPTS` (default 3) drives the transient retry; it was effectively 1
  (no retries) once, and a single connection blip then tripped the run's 2-failure circuit
  breaker and rendered every remaining panel as a grey placeholder.
- **Playwright is OPTIONAL — never let a missing browser end a run.** Azure App Service's Python
  image stopped shipping Chromium's system libraries on 2026-09-08: `BrowserType.launch: Host
  system is missing dependencies to run browsers` (libglib2.0-0, libnss3, …). The bundled
  `_ensure_playwright()` runs `playwright install-deps`, which cannot fix it from inside the
  running container (and would be lost on the next restart anyway). Because the launch happens
  in `get_react_agent()` / `get_open_deep_search_agent()` **before the agent exists**, it took
  down two subprojects at once: AIBlog 500'd on `/aiblogcontent` with no LangSmith trace, and
  AIOPS's daily iteration failed inside its background thread — silently, since that thread
  swallows exceptions. Both `browseweb.py` helpers now catch the launch failure and return
  `([], noop_aclose)`, so a run continues with the hosted `web_search` tool and Tavily/DDG.
  `startup.sh` now bootstraps the browser on every cold start (`playwright install-deps
  chromium`, falling back to an explicit `apt-get install` of the library list, then
  `playwright install chromium`) — in the BACKGROUND, because the site failed to start twice on
  2026-09-08 and was briefly blocked for consecutive cold-start failures, so gunicorn must not
  wait behind apt. Every step logs a `[playwright-setup]` marker: grep the container stream log
  for it to see which path worked, since `install-deps` needs root and the fallback's output is
  the only evidence of whether apt is usable in that container at all. Note the container
  filesystem is ephemeral, so this reinstall happens on EVERY cold start — and until it
  finishes, runs simply proceed search-only.
- **AIBlog's browser tools need the same containment — but NOT via `ToolNode`.** A dead link
  (`Page.goto: net::ERR_ABORTED`, a 404'd arXiv paper) used to end the whole post, because
  `create_react_agent`'s default ToolNode re-raises everything but `ToolInvocationError` — 20 lost
  blog runs across 15 days in LangSmith. The obvious fix, passing
  `tools=ToolNode(tools, handle_tool_errors=…)`, **breaks the app**: AIBlog's list contains the
  hosted `{"type": "web_search"}` dict, which `create_react_agent` understands (it splits hosted
  from executable tools) but `ToolNode` rejects with *"The first argument must be a string or a
  callable"* — raised at CONSTRUCTION, so `/aiblogcontent` 500s with **no LangSmith trace at all**
  (that signature — a dead subproject with zero runs, not failed ones — means the failure is
  before the graph exists). It cost the posts of 2026-09-05..07; from 09-08 the Playwright
  failure above took over as the cause, which is why fixing this one alone did not bring
  AIBlog back — the production traceback, not the diff, is what distinguished them.
  Containment is per tool
  instead: `_resilient_tool()` wraps `invoke`/`ainvoke` so failures become text, and passes
  dicts through untouched. TomorrowNews may use the ToolNode handler only because its ToolNode
  gets executable tools alone, with the hosted dict going to `bind_tools`.
- **An image failure must never kill a TomorrowNews edition.** `get_image_by_text` used to let
  the API's exception propagate, and LangGraph's `ToolNode` absorbs only `ToolInvocationError` —
  everything else is re-raised, failing the `tools` node, cancelling the sibling images
  generating in parallel, and ending the run. One rejected photo therefore cost the whole
  newspaper (LangSmith: the `fa` editions on 2026-09-03/04). The tool now degrades to an
  `IMAGE_UNAVAILABLE` string, and `ToolNode` carries a `handle_tool_errors` callback as a second
  layer. `_generate_all` also isolates each language: the loop is sequential (en → fa → it), so
  an unguarded `fa` failure meant `it` was never attempted at all.
- **gpt-image output-stage moderation is deterministic, and the trigger is depicted minors, not
  the language.** Measured: three real blocked prompts re-ran 9/9 blocked (`moderation_stage:
  output`, `categories: ['other']`), so retrying the same prompt is pure waste — but the same
  scene with the people removed generated every time, in Persian *and* English. That is why the
  moderation retry appends a people-free framing instead of retrying verbatim, and why Persian
  looked singled out (its paper ran classroom stories those days).
- `TomorrowNews/ReAct.py`, `multiagent.py`, `supervisor.py` are legacy/alternate architectures;
  the Flask path uses `graph.py`'s per-language graphs. `langgraph.json` still exposes the
  supervisor for the dev server.
- Mobile ComicBook layout is a single column with text **below** each photo (flex order in the
  `@600` media block); desktop keeps the overlay look. Don't regress this when touching CSS.
- **A long list in `templates/traide.html` must be BOUNDED on mobile, one way or the other.** The
  house rule is a viewport-capped scroller (`.feed` 55vh, `#closedBox` 60vh, `#researchPlans` 45vh,
  `#notesBox` 40vh in the `@900` block) — otherwise each panel grows to its full length and nothing
  below it can be reached. The taker-flow tape does both: it is COLLAPSED to the few most lopsided
  symbols (`flowPreviewCount()`, 2 on a phone / 4 = one desktop row) behind a `+N more` toggle, and
  the expanded grid is then capped at 60vh like the rest. `flowExpanded` and
  `lastTakerFlowSnapshot` live outside `renderTakerFlow` and the toggle is delegated on
  `#takerFlowBox`, because the panel is rebuilt from scratch on every 30s poll — state kept inside
  the render, or a handler bound to the button itself, is gone one poll later.
