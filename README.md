# SandBox

These projects are not isolated tools but rather facets of a broader exploration into AI autonomy. The presence of these three distinct yet related projects reveals a cohesive vision. My work is not merely about code but about exploring the potential of agentic AI to interact with and reason about the real world in increasingly sophisticated ways. The repository's associated topics, such as AI governance, ethics, and simulation, underscore this focus on the higher-order implications of autonomous systems.

## ComicBook

Multi-Agent AI Comic Strip Generator  
ComicBook produces a daily AI-generated comic strip on the **OpenAI Agents SDK**, orchestrated as a **handoff chain**: Director → Storyteller → Cartoonist → Reteller. A single `Runner.run(Director)` drives the whole episode; each agent calls its `transfer_to_<next>` tool to pass control on, and a **deterministic recovery** runs any stage a missed handoff skipped — so a comic always ships. The Director also consults an **OriginalityCritic** sub-agent (via `as_tool`) before starting a new arc.
[Read more](https://medium.com/towards-artificial-intelligence/the-comic-that-draws-itself-building-a-daily-ai-graphic-novel-studio-da4f7a61e39c)

📐 **Architecture:** [Technical flow and Mermaid diagrams](ComicBook/architecture.md)

#### Agent Pipeline
- **Director** (temp 1.2) — Invents original story arcs. For a new arc it **web-searches for fresh inspiration**, forms a candidate, calls `check_arc_originality`, and retries until it's distinct from recent arcs; decides arc length organically; writes the story outline; plans each episode's panels and tone. Then hands off to the Storyteller.
- **OriginalityCritic** (temp 0.2, `as_tool`) — Reads recent arcs and judges a candidate's core story (plot shape, conflict, archetypes, setting, art style), returning `ok` / `too_similar` + retry guidance. `start_new_arc` additionally refuses a recently-used art style.
- **Storyteller** (temp 0.5) — Transforms the Director's plan into a panel-by-panel script (dialogue, captions, SFX, camera angles, per-panel size), then hands off to the Cartoonist.
- **Cartoonist** — Pulls the full arc roster, generates a **character reference sheet** for visual consistency, then draws each panel sequentially using the reference via Azure OpenAI image editing, assembles the English HTML page, and hands off to the Reteller.
- **Reteller** (temp 0.9) — In one run, **retells** the episode natively in Italian and Persian over the same fixed images (not a translation), adapting + saving the localized outline on episode 1 and maintaining a per-language glossary.

#### Key Features
- **Dynamic Story Arcs**: arcs run for as many episodes as they need (3, 8, 15…), then close and a completely fresh arc begins. A **three-layer originality guard** (prompt-mandated search + the OriginalityCritic + an art-style refusal) keeps each arc genuinely different.
- **Character Consistency**: one character reference sheet per arc (cached), then every panel is drawn sequentially with that reference (plus mid-arc key panels and prior-episode anchors).
- **Multi-language editions**: English is native; the Reteller produces it/fa over the shared art. The **main title comes from the arc** (consistent every episode) with the episode's native title shown as a **subtitle**.
- **Readability guard**: the page's color theme is contrast-checked at render time — any low-contrast text is auto-flipped to near-black/near-white, so a box is never light-on-light or dark-on-dark.
- **Local debug mode**: `DEBUG=true` isolates all reads/writes to a separate `arc_debug` partition (and lock) so local tests never touch production; `DEBUG_SAVE=false` is a pure dry run.
- **Arc Memory**: Azure Table Storage tracks arc metadata, outlines, glossaries, key panels, and episode summaries so each strip honors continuity.
- **Responsive Comic Layout**: comic-book styling (speech bubbles, caption boxes, SFX) that adapts to mobile and desktop.
- **Reading order and names**: panels with several speech bubbles carry tiny numbers in the order of the talk, and the character sheet shows everyone's name in the reader's language.
- **Frontend**: `/comicbook` fetches the latest strip (or a selected date) and renders the comic page.

#### Tech Stack
- **OpenAI Agents SDK** (`openai-agents`) — agent definitions, `@function_tool` tools (deterministic only), **handoffs** with `input_filter` + `prompt_with_handoff_instructions`, sub-agents via `Agent.as_tool`, `Runner.run()`
- **Azure OpenAI**: chat model (`AZURE_OPENAI_MODEL`, `model-router` in production, which picks a model per call) for the agents, `gpt-image` for image generation (1-hour client timeouts, override via `COMICBOOK_LLM_TIMEOUT` / `COMICBOOK_IMAGE_TIMEOUT`)
- **Azure Table & Blob Storage** — arc/episode persistence (with `DEBUG` partition isolation), image and HTML hosting

![ComicBook](https://github.com/abozaralizadeh/SandBox/blob/main/static/ComicBook.png?raw=true)

## AI Open Problem Solver

Autonomous Creative Mathematician & Deep-Research Agent  
AI Open Problem Solver extends the LangGraph infrastructure with a creative autonomous mathematician that actively attempts to solve open mathematical problems — including the Millennium Prize Problems. Rather than just searching the internet for existing work, the agent formulates original conjectures, runs computational experiments, develops proof strategies, and uses web research only as a supplement. Each daily iteration is recorded as a rich HTML lab notebook entry. [Read more](https://pub.towardsai.net/can-my-autonomous-ai-agent-solve-a-millennium-problem-and-win-1-000-000-3ff8fff8a786)

📐 **Architecture:** [Technical flow and Mermaid diagrams](AIOpenProblemSolver/architecture.md)

#### Key Capabilities
- **Creative Problem Solving**: The agent thinks independently — formulating hypotheses, testing conjectures computationally, building proof sketches, and pivoting when approaches fail, rather than passively summarizing existing research.
- **Python Math Sandbox**: A dedicated computational tool gives the agent a full mathematical laboratory with SymPy (symbolic algebra/calculus), NumPy (numerical computation), SciPy (optimization, integration, special functions), and Matplotlib — enabling it to run experiments, verify proofs numerically, and search for counterexamples.
- **Symbolic Calculator**: A lightweight tool for quick symbolic operations (simplify, factor, solve, integrate, differentiate, series expansion) without writing full Python scripts.
- **Deep Search Agent**: Uses LangGraph's deep-search workflow (with a ReAct fallback) to supplement its own thinking with web research — looking up specific theorems, checking whether an approach has been tried, or finding relevant papers.
- **Tuned for Creativity**: Higher LLM temperature (configurable via `AIOPS_LLM_TEMPERATURE`) encourages novel and diverse mathematical thinking across iterations.
- **Persistent Research Memory**: Stores every daily update, plus structured summaries, next steps, and citations in Azure Table Storage.
- **Resume & Continue**: On each run, the agent ingests the historical context and advances the same problem instead of starting from scratch.
- **A Second Look**: every claim of a proof is read again and tested by a program that tries to break it, so "proven", "known fact", "checked by computer" and "idea" stay different things, and wrong claims are withdrawn in public.
- **One Line at a Time**: a line of attack has a goal and a next step that carry over to the next day.
- **All Problems at a Glance**: The first page shows every problem with its score, the change over 1, 7 and 30 days, a small graph, the current approach and the last result, plus one graph comparing all of them.
- **A Link per Problem**: `/ai-open-problem-solver/riemann-hypothesis` (add `?day=2026-12-31` for one day) has the full score history, what changed since the day before, and what the AI tried, proved and dropped. The score is the AI's own guess, and the page says so.
- **Problem Catalog Table**: Configure `aiops_problem_table_name` for the dedicated problem registry table; add or remove problems there to control which threads are available in the UI.

Set up the storage names (`aiops_table_name`, `aiops_blob_name`) and optionally define `AIOPS_DEFAULT_PROBLEM` in `.env` to choose the default unsolved problem tackled by the agent. Tune creativity with `AIOPS_LLM_TEMPERATURE` (default `0.8`) and sandbox execution time with `AIOPS_SANDBOX_TIMEOUT` (default `120` seconds).

Live Demo
View the daily progress of AI open problems solver:
https://sandboxes.live/ai-open-problem-solver

![AIBlog](https://raw.githubusercontent.com/abozaralizadeh/SandBox/refs/heads/main/static/AiProblemSolverImage.png)

## AI Blog

An Autonomous AI Researcher That Writes About AI
AIBlog is an autonomous agent that discovers new developments in machine learning and generative AI, performs multi-source research, and publishes a daily blog post written entirely by AI. It uses a ReAct agent wrapped in a LangGraph state machine to orchestrate web search, academic reading, synthesis, and final composition into clean HTML.

#### Each post is automatically:

- About one real, recent paper that the blog hasn't covered in its last 60 posts, from a field that changes every day.
- Researched via arXiv, journals, OpenAI, DeepMind, HuggingFace, and other credible sources.
- Clear about what the paper says and what the blog adds.
- Enriched with citations, code snippets, tables, and technical diagrams.
- Published as a fully responsive, styled HTML article.
- Illustrated with a custom banner image generated by DALL·E 3 and hosted on Azure Blob Storage.

AIBlog showcases the potential of recursive agent architectures to create high-quality, verifiable technical content without any human-in-the-loop. [Read more](https://medium.com/design-bootcamp/recursive-intelligence-an-ai-agent-that-researches-and-writes-about-ai-autonomously-100bccd81001)

📐 **Architecture:** [Technical flow and Mermaid diagrams](AIBlog/architecture.md)

Live Demo
View the daily AI-written blog:
https://SandBoxes.Live/aiblog

![AIBlog](https://raw.githubusercontent.com/abozaralizadeh/SandBox/refs/heads/main/static/AIBlog.png)

## Tomorrow News

AI-Driven News Prediction and Decision-Making
TomorrowNews is an experimental open-source project that uses LangChain Agents and Azure OpenAI to generate speculative, AI-driven news predictions based on real-world events. The project aims to simulate decision-making for the future, providing a creative glimpse into what might happen in various sectors, such as politics, economy, society, and the environment.

By feeding real news as input, this project generates predictions and outcomes for the following day, creating speculative headlines and decisions related to global topics. [Read more](https://medium.com/@abozar-alizadeh/tomorrow-news-speaks-three-languages-how-ai-reports-the-future-in-multiple-languages-473f2303b284)

📐 **Architecture:** [Technical flow and Mermaid diagrams](TomorrowNews/architecture.md)

#### Key Features:
- **Autonomous AI Predictions**: Uses real-time news data to predict plausible future events.
- **It Remembers Its Own Stories**: each edition knows the last five days, follows up on its own earlier stories and avoids repeating them.
- **Invented Trouble for Invented Names Only**: real companies and private people don't get made-up bad news.
- **Generative AI Agents**: Powered by Azure OpenAI, the system creates detailed and imaginative newspaper articles.
- **Responsive HTML Layout**: The final output is a beautifully designed newspaper page optimized for both desktop and mobile screens.
- **Dynamic Image Generation**: Incorporates AI-generated images that complement the headlines, ensuring a cohesive and engaging visual experience.

### Core Components

#### 1. **LangGraph Framework**
LangGraph is the backbone of this project, providing a stateful, multi-actor environment for building agent workflows. Key features of LangGraph include:

- **Cycles and Branching**: Allows the implementation of loops and conditionals within the application.
- **Persistence**: Saves the state of the application after each step, supporting error recovery and human-in-the-loop workflows.
- **Human-in-the-Loop**: Enables interruption of graph execution for human approval or edits.
- **Streaming Support**: Outputs are streamed as they are generated by each node.
- **Integration with LangChain**: Seamlessly integrates with LangChain and LangSmith for enhanced functionality.

#### 2. **Azure OpenAI Integration**
The project leverages Azure OpenAI for generating news content and images. Using GPT-4, the AI models analyze current events and generate predictions for the next day's newspaper.

#### 3. **Tools and Agents**
- **News Feed Tool**: Fetches the latest news to provide the AI with the necessary context for predictions.
- **Image Generation Tool**: Creates realistic images based on detailed prompts to enhance the newspaper's visual appeal.
- **Agent Workflow**: The agent processes the news feed, generates predictions, and formats the output into an HTML page. This process involves multiple iterations and decision-making steps to ensure high-quality content.

### How It Works

1. **News Collection**: The system fetches the latest news every hour using the News Feed Tool.
2. **AI Analysis and Prediction**: The generative AI agent analyzes the current news and predicts potential future events.
3. **Content Creation**: The agent creates detailed articles and generates appropriate images using the Image Generation Tool.
4. **HTML Newspaper Generation**: The content is formatted into an HTML page that resembles a traditional newspaper layout, complete with headlines, articles, and images.
5. **Output Delivery**: The HTML page is ready to be rendered in a browser, providing users with a speculative look at tomorrow’s news.


Note: All content generated by this project is purely speculative, based on AI's interpretation of current events, and should not be viewed as factual or actual news predictions.

Live Demo
You can view the live version of the project here:
https://SandBoxes.Live/tomorrownews

![TN](https://github.com/abozaralizadeh/SandBox/blob/main/static/TomorrowNewsSample4.png?raw=true)

## GenBox

This experimental project explores the potential of AI as an autonomous decision-maker for a virtual world. Using Azure OpenAI and a structured prompt-response loop, the system generates daily high-level decisions on critical areas such as economy, society, environment, and global politics. Each decision is designed to be realistic, impactful, and ethically informed, balancing immediate outcomes with long-term sustainability. The goal is to create an engaging and evolving narrative that demonstrates the capabilities of generative AI while inviting users to reflect on governance and the complexities of decision-making in a simulated world. [Read more](https://medium.com/@abozar-alizadeh/giving-the-ai-government-a-face-and-a-voice-building-genboxs-self-producing-newsroom-db7f57b9e1c7)

**Grounded in the real world:** each decision is built in two phases. First the AI **picks a fresh topic** for the day, in an area and a form (a law, a project, a ban, an experiment...) that change every time. Once the topic is set — but *before* writing the decision — GenBox runs an internet research step using the model's **native web search** (the Azure OpenAI Responses API `web_search` tool, the same approach AIBlog and ComicBook use), gathering the current real-world **achievements, challenges, blockers, and limits** on that topic. That briefing is fed into the second phase, so the AI's decision proposes concrete, actionable solutions to *real* current problems rather than abstract policy; the chosen topic and the source URLs it grounded on are saved alongside the decision. The research is best-effort: if web search is unavailable, the decision is still produced (just ungrounded).

**A world with a past:** a bulletin is short, starts with the decision itself, and looks back at what an earlier decision really caused, good and bad.

The decisions are presented on a retro CRT television: the classic experience scrolls the day's decision as green terminal text, and the four physical knobs let you step backward/forward through the timeline and pause or reverse the scroll.

📐 **Architecture:** [Technical flow and Mermaid diagrams](GenBox/architecture.md)

I invite you to explore the very simple interface at https://SandBoxes.Live/genbox, where you can witness the AI’s daily decisions and follow the evolving narrative of this virtual world.

![TV](https://github.com/abozaralizadeh/SandBox/blob/main/static/sample.png?raw=true)

### AI News Anchor (Sora 2 Video)

GenBox now broadcasts each daily decision as an AI-generated **TV news segment** that plays on the CRT in place of the scrolling text. Instead of reading the (often long) decision verbatim, it's covered like a real bulletin — a short anchor headline ("The AI Government today decided to…"), a field report with b-roll, and a brief interview — all with natively generated speech and lip-sync from **Sora 2 on Azure OpenAI**. When a video is available it becomes the default display mode; the original scrolling text is always one button-press away.

#### Key Features
- **News-Bulletin Format**: An **OpenAI Agents SDK** "Producer" agent distills the decision (not a verbatim read) into a segmented shot list — **anchor lead → field report → interview → sign-off** — with every spoken line sized to Sora's 4/8/12-second clip limits.
- **Anchor, Reporter & Interviewee**: Beyond the studio anchor, the segment features an on-location **correspondent** and an **interviewee** (an official, expert, or citizen), each rendered as their own on-camera speaker.
- **Native Speech & B-Roll**: Sora 2 generates synchronized audio and dialogue directly, so each speaker actually talks. The producer interleaves face-free b-roll cutaways (cityscapes, factories, solar farms, maps) to illustrate the report.
- **Scene Consistency (via remix)**: Sora 2 has no seed and rejects human faces in `input_reference`, so each speaker's *first* clip is a fresh generation and every later clip of that same speaker is a **remix** of it — reusing the source's layout, wardrobe, and lighting so the anchor/reporter/interviewee stay recognizable. Face-free b-roll is additionally chained via last-frame→first-frame (`input_reference`).
- **Seamless Stitching**: All clips are merged with a bundled static `ffmpeg` (via `imageio-ffmpeg`, no system package required) into a single MP4 stored in Azure Blob Storage and streamed back to the TV.
- **Non-Blocking Generation**: Both the decision text (topic + web research + write) and the video/narration run in background threads guarded by single-flight table locks, so the page never hangs. While today's bulletin is still being prepared the TV shows **no-signal static** ("Tuning in…") and re-polls `/get-string` until the text is ready; it then switches to video automatically once the segment is ready. Status is polled via `/genbox-video-status` and cached per day.
- **CRT Controls, Now for Video**: The **lowest knob** toggles between the classic scrolling text and the news video. The back/next knobs move through the timeline (loading each day's video when available), and the pause knob pauses/plays the clip. Older, text-only decisions keep working exactly as before.

#### Configuration
Video is generated for new dates only (configurable cutoff). Point GenBox at a dedicated Sora 2 deployment and storage container via `.env`:

```
AZURE_OPENAI_ENDPOINT_SORA       # Sora 2 resource endpoint(s)
AZURE_OPENAI_API_KEY_SORA        # matching API key(s)
AZURE_OPENAI_MODEL_SORA=sora-2   # deployment name(s)
AZURE_OPENAI_API_VERSION_SORA=preview
AZURE_OPENAI_MODEL_TTS=tts       # text-to-speech deployment on the SAME resources
genbox_video_blob_name=genbox-video   # blob container for merged MP4s + narration
GENBOX_VIDEO_CUTOFF_DATE=2026-06-05   # only dates >= this get video + narration
GENBOX_VIDEO_ENABLED=true
GENBOX_VIDEO_MAX_CLIPS=6               # cost cap on clips per segment
GENBOX_TTS_VOICE=onyx                 # narration voice (optional)
```

When `AZURE_OPENAI_MODEL_TTS` is set, GenBox also narrates the daily decision in a government-spokesperson tone (via the same resources' TTS deployment). The narration renders quickly — well before the video — and plays over the scrolling text, with the scroll slowed to match the speech length. It's gated, cached, stored (in the video blob container), and referenced in the table just like the video, and served same-origin via `/genbox-audio`.

**Multiple Sora resources / distributed credits.** Sora's API is job-scoped: a `create` call returns a video id that only exists on the resource that served it, so the follow-up `poll {id}` and `download {id}` must hit that *same* resource — a round-robin gateway in front of several resources breaks this affinity. To spread load across resources instead, list them **directly** (not behind a balancer) as comma-separated values aligned by index; GenBox round-robins at the *job* level and pins each clip's whole create→poll→download lifecycle to the resource it picked (and fails a clip over to the next resource on error):

```
AZURE_OPENAI_ENDPOINT_SORA=https://res1.openai.azure.com,https://res2.openai.azure.com,https://res3.openai.azure.com
AZURE_OPENAI_API_KEY_SORA=key1,key2,key3
AZURE_OPENAI_MODEL_SORA=sora-2   # single value applies to all, or give one per resource
```

#### Tech Stack
- **OpenAI Agents SDK** (`openai-agents`) — the Producer agent that scripts the segment
- **Sora 2 on Azure OpenAI** — text/image-to-video with native audio (`/openai/v1/videos`)
- **imageio-ffmpeg** — bundled static `ffmpeg` for last-frame extraction and clip concatenation
- **Azure Table & Blob Storage** — per-date video status/metadata and merged MP4 hosting

---
## Command to run the project
`gunicorn --bind=0.0.0.0 --timeout 3600 --workers 4 --threads 2 main:app`

(The 1-hour worker timeout matches the ComicBook generation budget so a long comic run is not cut off; see `startup.sh`.)

---
## Hosting: GitHub Pages + Cloudflare + Actions

The site no longer needs a web server. Three pieces replace the Azure App Service, while
Azure OpenAI (through APIM) and Azure Storage stay exactly where they were:

| Piece | What it does |
|---|---|
| **GitHub Pages** (`.github/workflows/pages.yml`) | Serves the seven pages, rendered once from `templates/` by `scripts/build_site.py` |
| **Cloudflare Worker** (`worker/`) | Answers the data URLs the pages fetch (`/tomorrownewscontent`, `/aiblogindex`, `/traide/*`, ...) on the same domain, from the static copy in blob storage, with edge caching. Its hourly cron also starts the Generate workflow, because GitHub's own scheduler runs late |
| **GitHub Actions** (`.github/workflows/generate.yml`) | Runs the generators on the same schedule the old Azure Logic Apps used, then publishes the static copy with `sitepub.py` |

The Worker also builds the pages search engines and link previews read: one URL per comic
episode and language (`/comicbook/2026-12-15/it`), one per blog post (`/aiblog/2026-12-14`), an
archive of each (`/comicbook/archive`, `/aiblog/archive`), RSS feeds (`/comicbook/feed.xml`,
`/aiblog/feed.xml`) and `/sitemap.xml`. See `worker/src/seo.ts`.

The home page is a box of sand with today's things in it: the newspaper, the comic, the TV, the
notebook, the slate and the ticket. You can drag them, rake the sand and open them, and the light
follows your own clock. It's one HTML file (`templates/index.html`), two scripts and a few pictures
in `static/home/`, no library. To see it locally, build the site (`scripts/build_site.py`) and serve
the folder together with a copy of `/home.json`.

What it shows (the latest edition of every app, plus the whole archive in days) is at `/home.json` and `/home-history.json`. Each app writes its own small part
right after it publishes (`home.py`) and the Worker puts the parts together (`worker/src/home.ts`).
A new day starts at 00:00 UTC for everybody.

This has been live since 2026-11-23. sandboxes.live's DNS is on Cloudflare, and the five Logic
Apps that used to trigger generation are disabled. What it took, for the record (or to set it up
again):

```bash
bash scripts/sync_github_secrets.sh                      # App Service settings -> Actions secrets
cd worker && npm install && npx wrangler deploy && bash set_secrets.sh
npx wrangler secret put GH_DISPATCH_TOKEN                # fine-grained token, Actions write on this repo only
gh workflow run generate.yml -f full=true -f publish_only=true   # backfill the archive
gh variable set GENERATE_ENABLED --body true             # let Actions generate (turn the Logic Apps off first)
```

Run a generator by hand: `python -m jobs.run comicbook` (generates if missing, then publishes),
or in Actions: `gh workflow run generate.yml -f project=comicbook` (add `-f force=true` to run even
when today's content is already published).
Republish without generating: `python sitepub.py all` (add `--full` for the whole archive,
`--out DIR` for a dry run into a folder, or `python sitepub.py comicbook --dates 20261007,20261019`
for chosen days).
Check stored comics for panel images that point at nothing:
`DEBUG=false python scripts/repair_comic_images.py` (add `--apply` to fix them).
Tests: `python -m unittest discover -s tests` (Python), `cd worker && npm test` (Worker).
