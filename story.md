# The story of SandBox

Notes for blog posts and social posts about building SandBox (sandboxes.live). Newest first.

## New Year's Day 2027, evening: three things I only see when I open my own site

1. The blog still scrolled sideways, on a desktop this time. I had fixed it for phones in the morning and measured it on
   phones, so of course it was fine there. In a 1440 px window the same post was 1833 px wide. Now every new page is measured
   at five widths, from a small phone to a desktop. Of the last 225 pages only that one was broken.
2. The little ticket on the home page showed the bitcoin price. Nice line, but it isn't what my agent does! Now it shows the
   agent's own last 31 days, in percent, and it will show a minus just as big as a plus.

   ![The ticket](docs/story/2027-01-01-ticket.png)
3. The newspaper had the same photo on two stories. A shopkeeper from a British town was standing in for Japanese villages and,
   two columns later, for maize in Kenya. The paper was ordering its photos before it had written the stories. Turned
   around, every story gets its own: a test edition had yellow taxis next to a sinkhole in Lima and maize sacks in Nairobi.

## New Year's Day 2027: read it like a visitor

After a night where everything ran green, somebody read all of it the way a visitor would. Five things were wrong,
and no test had seen any of them.

The worst one was on the math page. The overview said a hard question "reduces entirely" to an easier one. One
click further, the second look at the same note said: wrong. Both were doing their job, only in the wrong order.
The short line was written first and nobody went back to it. Now it's written last.

The newspaper had started to talk about itself. "The scenario keeps this development to one brief item on the
tariff dispute" is a great sentence, and no newspaper should ever print it.

And in the comic, three people typing on a bulletin board in 1997 seemed to be standing in the girl's bedroom,
because every speech bubble has to point at someone. Words from a screen now get a square box that comes out of
the screen.

![Before, and a test with the new boxes](docs/story/2027-01-01-comic-voices.jpg)

Then, on the very morning I posted about the site, that day's blog post was twice as wide as a phone. Every day's
page brings its own design, and this one said its links must never break, on links that were whole paper titles.
So every new page is now opened at phone size before it's published, and measured.

The last one was a detective story. Something kept downloading gigabytes of pictures in short bursts. I was sure it
was old addresses. Then I laid the traffic next to our own visitors, minute by minute, and the big bursts matched
somebody's robot walking through a comic page: each panel had a hidden link to its huge original, made for zooming in.

## New Year's Eve 2026: the site is called Sandboxes, so why wasn't there any sand?

The old home page was six cards. Fine, and forgettable. The new one is a wooden box of sand with toys in
it: an old TV, tomorrow's newspaper, today's comic lying open, a school notebook, a slate, a ticket, and a
small red rake. They show what each project made today. You can drag the TV and it leaves a dent, you can
rake the sand, and it stays raked until you smooth it.

![Morning and night in the sandbox](docs/story/2026-12-31-home-toybox.jpg)

The light follows your own clock. Low sun in the morning, long shadows in the evening, and at night a
lantern, then the moon, and the TV glowing on the sand. The hour between evening and night was the hardest:
two weak lights together just look like fog. What fixed it was letting one come up while the other goes, so
there's never a moment without a real light.

The other hard one was sand lying on a corner. My first try looked like somebody had bitten the notebook.
Sand isn't a mask, it's a little hill: once it had its own height, its own shadow and a few loose grains next to
it, the notebook was whole again.

Nothing is drawn while you do nothing, and nothing at all when the tab is hidden. If a day has no comic, the
book has words in it. It hasn't met many real phones yet, that's the next test.

## New Year's Eve 2026: who spoke first?

In the comic it wasn't always clear which speech bubble to read first. The bubbles are drawn by an image
model, and it puts them where there's room, not where the conversation wants them. So now each bubble
gets a tiny number on its edge. The funny part is how the number finds its bubble: one step looks for
white round shapes in the picture, another one reads the text in them without knowing the script, and
plain code compares that with the script. If they don't clearly match, no numbers.

![Before and after](docs/story/2026-12-31-comic-numbers.jpg)

And the picture of the characters now has their names under it, in English, Italian or Persian. They're
written by the page, not by the model, because that same picture is the example every panel is drawn
from. Put letters in it and you'd find letters in the comic.

![The same picture in three languages](docs/story/2026-12-31-comic-names.jpg)

The first night it ran by itself, every panel got its numbers except one. That one had a bubble that only said
"Regola di". One of the characters in this story is called MODEM-MA'AM, and the line was "the MODEM-MA'AM rule:
one beep". A name in capitals, then a colon: my code thought somebody else had started talking.

## New Year's Eve 2026: a front door that knows what day it is

The home page is getting a proper redesign, and three drafts are on the table. All of them show
what the apps made today, which raises a boring question that turned out to be the interesting one:
what is "today"?

The newspaper comes out just after midnight, the comic a few hours later, the TV once a week. If one
job collected everything, the page would wait for the slowest. If they all wrote into one file, two
of them finishing together could wipe each other's news. So each app now writes its own little note
when it's done, and the notes are only put together when somebody visits. If one app has a bad
night, its old note stays there with its old date, and the page doesn't pretend.

And the day changes at midnight UTC, for everybody. In Tokyo that's nine in the morning, in New York
it's still last evening. A bit odd, but the apps live on that clock too, and it's better than a paper
that is "today's" in Rome and "yesterday's" in Lisbon. I built this on December 31, so the first
real test was the change of the year itself.

A small thing from the drafts: the paper showed a snowy Welsh village under a headline about Cuba.
Nice picture, wrong story. Now the headline and the picture always come from the same article.

## New Year's Eve 2026: the test that lied to me

I rewrote the blog's instructions, compared old and new blind, and the new one won 18 to 0. Perfect,
ship it! Except that my test had no browser. In the real run the writer opens web pages, in my test that
tool was quietly missing, so I had beaten a writer with its glasses off.

With the browser back, the old version won. And it showed something worse: for one post it opened
about twenty pages, and every page was sent along again with each next step. One post cost between
1.4 and 5 dollars at list price. That version would have gone live the same night.

The fix is almost boring. The code now downloads the paper and puts the full text in front of the
writer, so it doesn't have to go looking for it. Same instructions, 21 cents, and all 75 statements I
had checked against the papers were right. My lovely new instructions went in the bin.

## Jan 2027: from prettier pages to better content

After weeks of polishing how the pages look, a fair question came up: did the results get any
better? Mostly not. So this round was only about what the apps produce, one app at a time, old
against new on the same input, judged without knowing which was which.

**The problem solver** was the odd one. It's supposed to build on yesterday, but on Navier-Stokes it
had changed its approach almost every single day for two months. The culprit was my own safety
rule. It was meant to notice when the AI goes round in circles, by looking for words that keep
coming back. Of course "regularity" keeps coming back when you work on regularity. So it said
"stop, try something else" every morning. In the new test runs it stayed on its line every day.

The other thing: it graded its own homework. Now a second reader tries to break every proof with a
small program. On the last three days before the change, seven results were called "proved". Five
were textbook facts and one was really new. The page will show fewer big words from now on, and I
like it better that way.

**The blog** wrote about the same paper seven times in December. I had given it a list of posts to
avoid, and the list was sorted the wrong way round: it was carefully avoiding what it wrote in
January 2025. One word in a sort, and I never noticed. Now the paper is picked first, from
a different corner of AI every day, checked that it exists, and compared with the last 60 posts.
Each post also says what comes from the paper and what the blog made up itself.

**The newspaper** had no memory, so it kept announcing the same tomorrow. It also sent a real British
shop chain into bankruptcy on Dec 30, which is not a joke if you work there. Now it reads its own last
five days, follows up on its own stories, and keeps invented disasters for invented companies. My first fix overdid it: told to be careful with real
names, it printed nothing but good news. A newspaper where nothing goes wrong is worse than a repetitive
one, so that version never went out.

**GenBox** had signed so many "global compacts" with sixteen pillars each that I couldn't tell them apart,
and most of them stopped mid-sentence because they were too long. From Jan 7 it decides one thing, says it
in the first line, and then has to look back at an older decision and admit what went wrong with it.

**The comic** was already the best of the five, so I read three full stories and looked for what was
clearly wrong. Every now and then a character said somebody else's line. It turned out the artist who
draws the speech bubbles was supposed to get a description of each character, and in 36 of 39 stories
that description was empty, because names weren't written in capitals. It had been guessing, and guessing
surprisingly well. I also tried new rules for the writers. They made no difference, so they stayed out.

## Dec 2026: ten problems, one page, and a very flat line

The Open Problem Solver had been writing one note a day per problem for more than a year, and
the page showed one problem at a time behind a dropdown. Over 4,300 notes, and no way to see
whether anything was moving. So the page got rebuilt around that question.

![All ten problems at once](docs/story/2026-12-31-problems-overview.jpg)

The first draft of the graph looked like a disaster: scores of 20% and 60% in late 2025, then a
cliff, then 0.01%. Nothing had collapsed. The way of scoring had changed three times (stricter
in May, a different model in September, a running total since November), and on each of those
days all ten problems jumped together. Smoothing it would have been a lie, so the old numbers
stay exactly as they were, the three dates are marked, and the graph opens on the current scale.

![Everything, with the three marks](docs/story/2026-12-31-problem-history.jpg)

The honest graph of the last two months is mostly a flat line, which is what you'd expect from
an AI poking at the Riemann hypothesis. The more interesting number was hiding in the notes: the
AI also writes one line on what each day gave toward the real problem, and on 538 of 580 notes
it said, more or less, "nothing direct yet". That's on the page now, next to the score.

![On a phone](docs/story/2026-12-31-problem-phone.jpg)

Two smaller finds along the way. Some notes talked to themselves in public ("following the STOP
directive", broken citation codes), so the page now cleans that up when it shows them. And the
graphs never open the big notes: one 31 KB file draws the whole first page, where the notes
themselves are 84 MB.

## Dec 2026: the crawlers were downloading everything

Two weeks after every comic episode got its own page for search engines, the storage account was
sending out up to 14 GB a day instead of 0.3. The pages told crawlers which picture to use as a
preview, and that picture was the 2.7 MB original. Search engines and link previews did
exactly what they were asked to do, thousands of times a day.

Now all pictures, video and audio come from our own address with a cached copy in between, and
the preview is a light version. The first try broke video for Safari, by the way: the cache
answered "give me these bytes" with the whole file. A quick test caught it a few minutes later.

The newspaper and the blog also got a proper top bar, with a date a person would write instead
of "31/12/2026, 00:00:00", and the TV has a Read button for people who don't want to chase green
text up a tiny screen.

![The newspaper on a phone](docs/story/2026-12-31-news-phone.jpg)

## Dec 2026: letting something else pick the model

Until now every text agent on the site used one model, and changing it meant changing it for
everything. On Dec 30 I moved them all to Azure's model router: you call one name, and it
decides per request which model answers. A tiny one for a tool call, a bigger one for a hard
page.

The scary part was the middle of a conversation. These agents talk to the model many times in
one run, and each turn hands back the model's own encrypted notes from the turn before. What
happens when the next turn lands on a different model? The docs don't say, so I tried it: 95
turns, 27 of them switching model halfway, all accepted.

Then I ran every project for real with saving switched off. The papers, the blog post, the
math entry, the TV shot list and the comic all came out fine. One thing did change: the comic's
writer now usually finishes its script and forgets to pass it to the artist. A safety net I
wrote months ago for exactly that picks the script up and carries on. I was very happy to have
it!

## Dec 2026: a site Google could only see one page of

I searched for "sandboxes.live" and got LiveKit, Vercel, Deno and CodeSandbox. Nothing of mine.
"Sandbox" is a developer word, and that name was never going to win a search on its own. So the
words that matter are the ones about what's actually there: daily AI comic, AI blog, Persian,
Italian.

The bigger problem was the comic itself. 215 episodes in three languages, and to a search
engine they were one URL. The reader is a single page that fetches the day you pick, so there
was nothing to link to, nothing to index, and a shared link showed no episode. Now every
episode has its own address, like /comicbook/2026-12-15/it, with its own title, a short
summary of the story so far, the first panel as the preview image, and links to the same
episode in the other two languages. Same for the blog. There's an archive page for each, RSS
feeds, and a sitemap with 1,240 URLs that knows when each page last really changed. The hourly
republish rewrites the last two days, but the sitemap checks a fingerprint of each file, so
those days don't look brand new every hour.

Lighthouse, phone settings, before and after:

| Page | Speed | Accessibility | Best practices | SEO |
|---|---|---|---|---|
| Home | 98 to 99 | 91 to 100 | 100 | 92 to 100 |
| ComicBook | 62 to 93 | 95 to 100 | 100 | 92 to 100 |
| AI Blog | 92 to 100 | 100 | 93 to 100 | 100 |
| TomorrowNews | 75 to 98 | 92 to 100 | 93 to 100 | 100 |
| GenBox | 46 to 87 | 86 to 100 | 93 to 100 | 100 |

The new pages score well too: a comic episode page 83, 100, 100, 100 and a blog post page
100 across the board.

Most of the speed came from files nobody had looked at in a while. The GenBox TV frame was a
6.5 MB PNG and is now a 365 KB WebP. The comic reader drew its 1.2 MB app icon at 28 pixels.
The newspaper's paper texture went from 2.2 MB to 38 KB. Analytics now load a couple of seconds
after the page instead of before it, and phones get an 800 pixel copy of each comic panel
instead of the full one.

One fix made a new bug visible. Three pages had no mobile viewport, so phones drew them as a
shrunken desktop page. Once they had one, the floating Home link sat right on top of the
previous button. Nobody could have tapped it on a phone, and Lighthouse only noticed because
the page finally rendered at phone width.

Search Console was the nice surprise: the site verified itself through the Google Analytics tag
that was already there, and the home page had been in Google's index all along, found through
a project comparison site. It was just the only page Google knew about. A few minutes after the
sitemap went in, Google had read all 1,240 addresses.

## Dec 2026: the panel that wasn't there

Another of my projects, AISM², reads the daily comic and got stuck on one picture: panel 6 of an
October episode. The link pointed at nothing. A scan of all 211 days of comics found exactly two
dead links, and both had the same shape. The start of the file name was right, the end was
made up.

That was the model's handwriting. The cartoonist agent draws each panel through a tool, gets
back a long link like `20261007_0334_1e7bf1bf-a08d-4b83-aaf2-a6747fa636a3.png`, and later
copies those links into the page layout. Out of thousands of panels it retyped two of them
wrong, and nothing checked. A typo in a 60-character random string is an easy mistake for a
person too, but you'd at least see the broken image.

The fix is boring on purpose. The agent never sees a link anymore. Each panel comes back as
`img_1`, `img_2` and so on, and code swaps the real link in when the page is built. Every
picture is then checked to exist before the episode is saved, and again when the site is
published. If one is missing, the run fails out loud instead of storing a broken page. The two
old pages were repaired from the real files, which had been sitting in storage the whole time.

The lesson I keep relearning with agents: let them decide things, but don't let them copy
things. Copying long strings is exactly where they slip, and it's the one job code never gets
wrong.

The next morning proved it again. The new episode loaded every panel fine, and its heading
said "Episode 2 • 2025-03-08". The agent had been typing the date line itself, and when it
didn't know the date it guessed one, often that same day in March 2025. A sweep of the archive
found 25 headings with a wrong date or episode number, going back to May. Same fix: the date
and the number now come from code, in one format for all three languages.

## Nov 2026: moving off the App Service

SandBox is six AI projects in one Flask app: a newspaper from tomorrow, a daily AI research
blog, a comic with running story arcs, an "AI government" TV channel, an agent chipping away at
open maths problems, and a dashboard for a trading bot. For two years it all ran on one Azure
App Service, about $123 a month, plus five Logic Apps that poked it on a timer so each day's
content got made.

The thing is, the server mostly sat there. Every page is the same for every visitor. The only
real work happens a few times a day, when a generator runs for anywhere from two minutes to
half an hour. Paying for a box that's awake all month to do that felt silly.

So the plan was to keep the expensive and stateful bits (Azure OpenAI through APIM, and the
storage account with two years of archives) and drop only the server:

- GitHub Pages serves the pages.
- A Cloudflare Worker answers the data requests the pages make, on the same domain, so not a
  single line of the front end had to change.
- GitHub Actions runs the generators on the same schedule the Logic Apps had.

The part I liked most: the Worker was tested against the old Flask app URL by URL, same
bodies, same status codes, same headers, 28 out of 28. That's what lets you swap the engine
without anyone noticing.

Things that bit along the way:

- GitHub stores secret names in upper case. Half of our settings are lower case
  (`connection_string`). My first fix handed the job all secrets at once and restored the
  spelling in a script. GitHub took one look and marked the workflow "may be malicious",
  because dumping every secret is exactly what secret-stealing workflows do. Fair enough. Now
  the workflow names each secret on its own line.
- Scheduled workflows in a public repo switch themselves off after 60 days with no commits.
  A weekly job re-enables it.
- The generators were built for a web server, so the slow parts run in background threads and
  the request returns at once. In a job, returning at once means the work dies with the
  process. The job runner now waits for exactly those threads.
- Two systems generating the same day at the same time would double the cost, so Actions only
  publishes until a single switch says it's its turn.

- The trading dashboard's price charts went blank about half the time once they were served
  from Cloudflare. The exchange we read candles from rate-limits by IP, and a Worker shares its
  outgoing IPs with a huge number of other Workers. The old server had an IP all to itself, so
  this never showed up before. The fix: retry briefly, fall back to a second exchange, and keep
  the last good chart for a few minutes. Thirty calls in a row, thirty charts.

The cut-over itself, on Nov 23: test everything on beta.sandboxes.live first, compare the new
data URLs against the live old server one by one (28 of 28 identical, trAIde matched on shape
because its numbers move every few seconds), switch off the five Logic Apps, let Actions take
over generation, then point the domain at GitHub Pages through Cloudflare. Nobody visiting
would have noticed a thing. The last bit of tidying was deleting the beta hostname, because a
DNS record that points at GitHub Pages without a site claiming it is an open door: anyone could
put their own Pages site on it.

One more thing showed up on day one: GitHub's scheduler. The workflow said "every hour" and
nothing ran for four hours. Looking at my other repos explained it: a job set for 04:17 UTC
really runs around 13:00, and one set for every six hours manages about two runs a day. It's
best effort, and on a busy platform best effort means late. So the Cloudflare Worker, which was
only meant to answer data requests, got a second job: a cron that pokes the workflow every hour
through GitHub's API. Cloudflare's crons fire on the minute. GitHub's schedule stays as a
backup, and since every run first checks whether today's content already exists, two triggers
for the same hour cost a few seconds, not a second newspaper.

Numbers for the post: 7,607 published files (about 140 MB) cover the full archive, from 983
English front pages to 579 comic pages and 3,929 research entries.
