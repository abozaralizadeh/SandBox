import os, json, re, threading
from dotenv import load_dotenv
import requests
from langsmith import traceable
from GenBox.azurestorage import (
    recent_decisions,
    get_row,
    insert_history,
    try_acquire_decision_lock,
    release_decision_lock,
)
from GenBox.research import research_real_world
from GenBox.schedule import current_slot_date, generation_interval_days
from GenBox.world import facts, look_back, short, turn
from utils import get_flat_date, get_readable_date

load_dotenv()
# Configuration
API_KEY = os.getenv('AZURE_OPENAI_API_KEY')
ENDPOINT = os.getenv('OAIENDPOINT')

def _salvage_string_field(content, field):
    """Best-effort extraction of a JSON string field from `content` whose JSON is invalid —
    typically because the model hit its token limit and the value was cut off mid-string
    (an "Unterminated string" error). Decodes the common JSON escapes and returns the
    (possibly partial) value, or '' if the field isn't present at all."""
    m = re.search(r'"%s"\s*:\s*"' % re.escape(field), content or "")
    if not m:
        return ""
    rest = content[m.end():]
    chars, i, n = [], 0, len(rest)
    _esc = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f"}
    while i < n:
        c = rest[i]
        if c == "\\" and i + 1 < n:
            chars.append(_esc.get(rest[i + 1], rest[i + 1]))
            i += 2
            continue
        if c == '"':            # closing quote of the field's value
            break
        chars.append(c)
        i += 1
    return "".join(chars).strip()


def _decision_output(content):
    """The decision's 'output' text from a saved row's content. Tolerates JSON the model
    truncated at its token limit by salvaging the partial 'output' instead of returning ''."""
    content = (content or "").strip()
    if not content:
        return ""
    try:
        return (json.loads(content.replace("\n", " ")).get("output") or "").strip()
    except Exception:
        return _salvage_string_field(content, "output")


def _extract_output(row):
    """Return the decision's 'output' text from a history row, or '' when the row is missing
    or has no usable 'output' (so callers can treat any broken/empty row as 'no content'
    instead of crashing). Truncated-but-present output is salvaged, not dropped."""
    if not row:
        return ""
    return _decision_output(row.get("content"))


def get_llm_response(date=None):
  # The live channel is the current publication slot, which is today only when today lands
  # on the GENBOX_GENERATION_INTERVAL_DAYS grid; between publications it is the most recent
  # slot, whose bulletin stays on air.
  slot = current_slot_date()
  target = date if date else slot
  flat = get_flat_date(target)

  row = get_row("assistant", flat)
  if row:
      print("date row exists")
      output = _extract_output(row)
      # Row exists but is empty/malformed -> no content (frontend shows TV static).
      return f"{output}\n\n{get_readable_date(target)}" if output else ""

  if flat != get_flat_date(slot):
      # No row for this past/other day -> no content.
      return ""

  # Cache miss on the live slot — generate its decision in the BACKGROUND (topic + web
  # research + the detailed decision is slow) so this request returns immediately. The TV
  # shows static and keeps polling /get-string until the bulletin is ready.
  _ensure_decision_generation(target)
  return ""


def _ensure_decision_generation(date=None):
    """Non-blocking, idempotent trigger for the live slot's decision text. Starts a daemon
    thread guarded by an Azure-table single-flight lock so only one worker generates a given
    day, and never blocks the HTTP request. Only the current publication slot is generated —
    off-schedule days and past channels never do."""
    slot = current_slot_date()
    flat = get_flat_date(slot)
    if date and get_flat_date(date) != flat:
        return  # past/other days never generate (they're 'no content' if absent)
    if not try_acquire_decision_lock(flat):
        return  # another worker/thread is already generating this day

    def _run():
        try:
            _call_llm_decision(slot)
        except SystemExit as e:
            # _call_llm_decision raises SystemExit on a failed upstream request; in a
            # background thread that would just kill the thread — log and release instead.
            print(f"GenBox decision generation failed: {e}")
        except Exception as e:
            print(f"GenBox decision generation error: {e}")
        finally:
            release_decision_lock(flat)

    threading.Thread(target=_run, daemon=True).start()


def _post_chat(messages, max_completion_tokens=2000, temperature=0.75, as_json=False):
    """POST a chat-completion to the configured Azure endpoint; return the message text
    (or "" on any failure). Used for both topic selection and the detailed decision."""
    payload = {
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_completion_tokens": max_completion_tokens,
    }
    if as_json:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json", "api-key": API_KEY}
    resp = requests.post(ENDPOINT, headers=headers, json=payload, timeout=600)
    if resp.status_code == 400 and as_json:      # an older api-version may not know JSON mode
        payload.pop("response_format")
        resp = requests.post(ENDPOINT, headers=headers, json=payload, timeout=600)
    resp.raise_for_status()
    return (resp.json()["choices"][0]["message"]["content"] or "")


def _choose_topic(rows, plan):
    """Phase A: what today's decision is about, before any research. The area and the kind of
    decision come from the calendar (`world.turn`), so only the subject inside them is open."""
    avoid = "\n".join(f"- {short(r, _decision_output)}" for r in rows[-15:]) or "(none yet)"
    known = "\n".join(f"- {f}" for f in facts(rows)) or "(nothing noted yet)"
    user_text = (
        f"Area: {plan['area']}\nKind of decision: {plan['kind']}. {plan['meaning']}\n\n"
        f"Your earlier decisions, never repeat their subject:\n{avoid}\n\n"
        f"True in your world by now:\n{known}\n\n"
        "Name today's subject in one or two plain sentences: what exactly you decide and for whom. "
        "Pick something people would argue about at dinner. It isn't a treaty, a compact, a framework "
        "or a reporting standard. No preamble, no JSON."
    )
    try:
        topic = _post_chat(
            [
                {"role": "system", "content": "You are an AI that governs the world and publishes one decision at a time."},
                {"role": "user", "content": user_text},
            ],
            max_completion_tokens=200,
            temperature=0.9,
        ).replace("\n", " ").strip()
        if topic:
            return topic
    except Exception as e:
        print(f"GenBox topic selection failed ({e}); using the area alone")
    return f"{plan['kind']} about {plan['area']}"


_SYSTEM = """You are an AI that governs the world, and this is your bulletin. People read it on an old TV, so it
has to be clear at once and worth arguing about. The world is yours and imagined, but it starts from the real one:
real places from more than one country, real numbers from the briefing, real obstacles.

How the bulletin goes, as plain text in "output", 450 to 650 words in total, short paragraphs separated by an
empty line, no markdown and no bullet points:
1. First line: "Decision: " and then the decision itself in at most 35 words. A twelve-year-old should understand
   what changes, for whom and from when.
2. Why now: two or three facts from the briefing, with their numbers.
3. How it works: the few steps that matter, who does them and who pays.
4. Looking back: what the earlier decision named below has really caused since. Name it, give one effect that went
   well and one that went badly or surprised you, and say what that changed in today's decision. These effects are
   part of your imagined world.
5. Who loses, the strongest objection, and your honest answer to it. Stop there: no closing line, no motto.

Vary how you write: no sentence may start with "Today, the world adopts" or "This decision is grounded in". Don't call
anything a compact. Never invent that a real, named person or company did something. Don't mention a briefing.

Reply with ONLY a JSON object:
{"topic": "<today's subject in one sentence>",
 "output": "<the bulletin>",
 "world": ["<at most 8 short facts that are now true in your world: keep those listed below that still hold, change
            those this decision changes, add the new ones, each with its year>"],
 "prompt": "<one loose end from today that a later decision could pick up>",
 "context": "<one sentence on where things stand>"}"""


def _decision_user_message(topic, research, rows, plan, date=None):
    """Phase B: today's subject, the real facts, and what already happened in this world."""
    parts = [f"Date: {get_readable_date(date)}\nToday's subject: {topic}\nKind of decision: {plan['kind']}. {plan['meaning']}"]
    known = facts(rows)
    if known:
        parts.append("True in your world by now, don't contradict it:\n" + "\n".join(f"- {f}" for f in known))
    at = look_back(rows, date or current_slot_date(), generation_interval_days())
    if at >= 0:
        old = rows[at]
        parts.append(f"Earlier decision to look back on, taken on {old['date'][:4]}-{old['date'][4:6]}-{old['date'][6:]}: "
                     + _decision_output(old["content"])[:1500])
    briefing = (research or {}).get("briefing", "").strip()
    if briefing:
        parts.append(f"Real facts about today's subject, found on the web:\n{briefing}")
    return {"role": "user", "content": "\n\n".join(parts)}


def _annotate_decision(content, topic, sources):
    """Record the chosen topic and the exact research source URLs on the saved decision
    JSON (reliable provenance, not model-claimed). Returns `content` unchanged if it isn't
    the expected JSON object."""
    urls = [s.get("url") for s in (sources or []) if s.get("url")]
    if not topic and not urls:
        return content
    try:
        data = json.loads(content)
    except Exception:
        return content
    if isinstance(data, dict):
        if topic:
            data.setdefault("topic", topic)
        if urls:
            data["sources"] = urls
        return json.dumps(data, ensure_ascii=False)
    return content


@traceable(run_type="chain", name="GenBox Decision")
def _call_llm_decision(date=None):
  # Every row this run writes is keyed by the publication slot, which with an interval > 1
  # can be earlier than the day the generation actually runs on.
  date = date or current_slot_date()
  flat_date = get_flat_date(date)
  rows = recent_decisions()
  plan = turn(date.date() if hasattr(date, "date") else date, generation_interval_days())

  topic = _choose_topic(rows, plan)
  print(f"GenBox topic for {get_readable_date(date)}: {topic}")

  # Research step, native web search on the chosen topic (best-effort, may be empty).
  research = research_real_world(topic, date=date)

  user_message = _decision_user_message(topic, research, rows, plan, date)
  insert_history("user", user_message["content"], flat_date)
  messages = [{"role": "system", "content": _SYSTEM}, user_message]
  for attempt in (1, 2):
      try:
          content = _post_chat(messages, max_completion_tokens=4000, as_json=True).strip()
      except requests.RequestException as e:
          body = getattr(e.response, "text", "<no response body>") if e.response is not None else "<no response>"
          raise SystemExit(f"Failed to make the request. Error: {e}\nResponse body: {body}")
      try:
          output = (json.loads(content, strict=False).get("output") or "").strip()
      except Exception:
          output = ""
      if output:
          break
      print(f"GenBox: attempt {attempt} gave no complete bulletin")
  if not output:
      return ""      # nothing is stored, so the slot can be tried again

  # Persist the chosen topic + the exact sources the research surfaced (provenance).
  insert_history("assistant", _annotate_decision(content, topic, research.get("sources")), flat_date)
  return f"{output}\n\n{get_readable_date(date)}"
