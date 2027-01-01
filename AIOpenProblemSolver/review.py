"""A second pass over the day's claims, by a reader who did not write them.

The solver used to grade its own work, and in 58 days it called about 1,120 statements proved.
Many were textbook facts, or true for a one-line reason. Here a fresh reader first writes small
programs that try to break each claim, code runs them, and the reader then gives a verdict
with the output in hand:

    holds    the argument on the page proves it, and it isn't a standard fact
    known    true, but textbook or a one-line consequence of the definitions
    gap      may be true, but the argument given doesn't prove it
    wrong    false as stated

`apply_review` turns the verdicts into labels. "Proven:" is only ever written for `holds`.
`settle_wording` then rewrites the short lines and the note's own "proven" so that they say the same.
"""
import asyncio
import html
import json
import os
import re
from typing import Any, Dict, List, Optional

MAX_CLAIMS = int(os.getenv("AIOPS_REVIEW_MAX_CLAIMS", "8"))
MAX_BODY_CHARS = 24000
VERDICTS = ("holds", "known", "gap", "wrong")
_PREFIX = re.compile(r"^\W*(proven|proved|verified|conjectured|established|computed)\b[^:]{0,40}:\s*", re.I)
_CLAIMS_PROOF = re.compile(r"^\W*(proven|proved)\b", re.I)

_BREAK = """Another mathematician wrote the note below about: {problem}
You are the referee. Your job is to find what is wrong with its claims, not to be polite.

For each numbered claim, write one short Python 3 program that tries hard to BREAK it: search small and
extreme cases, test the exact statement as written (including edge cases such as 0, 1, empty, equality), and
print any counterexample or the range covered. sympy, numpy and scipy are available. Each program must finish
in 40 seconds. If a claim cannot be tested by computer, use an empty string.

CLAIMS
{claims}

NOTE
{body}

Reply with ONLY a JSON object: {{"programs": ["<code for claim 1>", ...]}} with exactly {n} entries."""

_JUDGE = """Another mathematician wrote the note below about: {problem}
You are the referee. Give one verdict per numbered claim, using the note's argument and the output of the
programs that tried to break it.

Verdicts:
- "holds": the note contains an argument that really proves the claim as stated, and it is not a standard fact.
- "known": the claim is true, but it is a textbook fact, a published theorem, or follows in a line or two from
  the definitions.
- "gap": it may be true, but the note does not prove it: a step is missing, a case is skipped, it is only
  supported by numbers, or it is stated more generally than what was shown.
- "wrong": false as stated. A counterexample in the output decides it, unless the program itself is at fault.
Read each claim with the note's own definitions. If the note leaves a normalisation or an obvious convention
unstated, take the usual reading that makes sense: a constant factor from a convention is not a counterexample, and
neither is a value nobody would mean (a negative viscosity, a zero vector where one divides by its length), a value
outside the range the note works in (an even d in a note about odd d, an empty product) or rounding.
When unsure between "holds" and "gap", say "gap".

CLAIMS
{claims}

OUTPUT OF THE PROGRAMS
{outputs}

NOTE
{body}

Reply with ONLY a JSON object: {{"verdicts": [{{"verdict": "...", "reason": "<one plain sentence, at most 160
characters>"}}, ...]}} with exactly {n} entries."""


def claims_proof(text: str) -> bool:
    return bool(_CLAIMS_PROOF.match(text or ""))


def bare(text: str) -> str:
    """The claim without its own label, so the referee isn't told what to think of it."""
    return _PREFIX.sub("", text or "").strip()


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


# A JSON escape that is really the start of a LaTeX command: \frac, \beta, \theta, \rho, \nabla...
_LATEX = re.compile(r"\\(?=(?:frac|forall|beta|binom|bar|bigl?|text|theta|times|tau|tfrac|to\b|rho|right|rangle|rightarrow"
                    r"|nabla|neq|ne\b|nu\b|notin|left)(?![a-z]))")
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')


def parse_reply(text: str) -> Dict[str, Any]:
    """The first JSON object in a model's reply. Models write maths as `\\(x\\)` or `\\frac` inside
    the strings, which JSON rejects or turns into control characters, and that lost whole days.
    Real line breaks inside strings are accepted too (strict=False)."""
    text = text[text.index("{"):]
    pairs = re.compile(r"\\\\")
    # Protect backslashes that are already doubled, repair the single ones, then put them back.
    fixed = _BAD_ESCAPE.sub(lambda m: "\\\\", _LATEX.sub(lambda m: "\\\\", pairs.sub("\0", text)))
    return json.JSONDecoder(strict=False).raw_decode(fixed.replace("\0", "\\\\"))[0]


def _model():
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model=os.getenv("AIOPS_REVIEW_MODEL", "").strip() or os.environ["AZURE_OPENAI_MODEL"],
        model_provider="azure_openai", api_version=os.environ["AZURE_OPENAI_API_VERSION"], max_retries=3)


def _run(code: str) -> str:
    from AIOpenProblemSolver.tools.mathtools import python_math_sandbox

    if not (code or "").strip():
        return "(can't be tested by computer)"
    return str(python_math_sandbox.invoke({"code": code}))[:1500]


async def review_claims(problem: str, claims: List[str], html_content: str, model: Any = None,
                        run=_run) -> List[Dict[str, str]]:
    """One {verdict, reason} per claim that says it is proved. Raises if the referee's reply is unusable."""
    model = model or _model()
    body = html_content[:MAX_BODY_CHARS]
    numbered = "\n".join(f"{i}. {bare(c)}" for i, c in enumerate(claims, 1))
    ask = {"problem": problem, "claims": numbered, "body": body, "n": len(claims)}
    try:
        reply = await model.ainvoke(_BREAK.format(**ask))
        programs = list(parse_reply(_text(reply.content)).get("programs") or [])
    except Exception as exc:  # the verdicts can still be given without programs
        print(f"AIOPS review: no test programs ({exc})")
        programs = []
    programs = (programs + [""] * len(claims))[:len(claims)]
    ran = await asyncio.gather(*(asyncio.to_thread(run, code if isinstance(code, str) else "") for code in programs))
    outputs = "\n".join(f"{i}. {out}" for i, out in enumerate(ran, 1))
    reply = await model.ainvoke(_JUDGE.format(outputs=outputs, **ask))
    verdicts = parse_reply(_text(reply.content)).get("verdicts") or []
    if len(verdicts) != len(claims) or any(v.get("verdict") not in VERDICTS for v in verdicts):
        raise ValueError(f"unusable verdicts: {str(verdicts)[:200]}")
    return [{"verdict": v["verdict"], "reason": " ".join(str(v.get("reason") or "").split())[:240]} for v in verdicts]


def apply_review(parsed: Dict[str, Any], claims: List[str], verdicts: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
    """Relabel the day's report. `verdicts` None means the second look didn't happen."""
    out = dict(parsed)
    established = [e for e in _strings(parsed.get("established")) if e not in claims]
    dead, steps = _strings(parsed.get("dead_ends")), _strings(parsed.get("next_steps"))
    if verdicts is None:
        out["established"] = [f"Claimed, not checked: {bare(c)}" for c in claims] + established
        out["direct_gain"] = ""
        for k in ("plain_result", "progress_comment"):
            if overclaims(str(parsed.get(k) or "")):
                out[k] = f"{str(parsed[k]).strip().rstrip('.')} (not checked yet)."
        return out
    relabelled, rows = [], []
    for claim, v in zip(claims, verdicts):
        text, reason = bare(claim), v["reason"].rstrip(".")
        if v["verdict"] == "holds":
            relabelled.append(f"Proven: {text}")
        elif v["verdict"] == "known":
            relabelled.append(f"Known fact: {text}")
        elif v["verdict"] == "gap":
            relabelled.append(f"Idea, not proved yet: {text} (missing: {reason})")
            steps.insert(0, f"Close the gap or drop the claim: {text} (missing: {reason})")
        else:
            dead.append(f"Claim withdrawn: {text} ({reason})")
        rows.append((v["verdict"], text, v["reason"]))
    out["established"], out["dead_ends"], out["next_steps"] = relabelled + established, dead, steps[:6]
    if not any(v["verdict"] == "holds" for v in verdicts):
        out["direct_gain"] = ""      # nothing that survived could have settled anything
    out["html_content"] = (parsed.get("html_content") or "") + _section(rows)
    return out


# The short lines are written before anyone checks the claims. On 2027-01-01 four of ten overview lines
# still told readers what the second look had just called wrong or unproved.
LINES = {"summary": 900, "plain_result": 200, "progress_comment": 160, "relation_to_problem": 400, "direct_gain": 400}
_SETTLE = """A note about "{problem}" was written first, and its claims were checked afterwards. The verdicts are final.
Bring the short texts and the note's own wording in line with them.

VERDICTS
{verdicts}

What a verdict means for every text:
- wrong: the claim is false. No text may state it, hint at it or build on it. If it was the day's main result, say
  plainly that it turned out to be wrong.
- gap: nobody has proved it. Write "not proved yet", "looks true in the cases tried" or similar, never as a fact.
- known: true, but not a discovery. Don't call it found, proved or new today.
- holds: may be called proved.
What the computations showed stays as it is, with its range. Don't add results, don't praise, don't apologise.

SHORT TEXTS
{lines}

Change as few words as you can. A text that doesn't lean on a wrong, gap or known claim comes back character for
character, and nothing said about a claim that holds is weakened. Return each short text:
- summary: at most 4 sentences. plain_result: ONE sentence of at most 160 characters, for someone who likes maths but is
  no specialist, saying what is really left of the day, in everyday words: no formulas, no letters for quantities, no
  term the first version didn't need. progress_comment: at most 120 characters.
- relation_to_problem: one line. direct_gain: an empty string if it rests on a claim that doesn't hold.
- note_edits: the places in the NOTE that call a claim proven, rigorous, exact or a theorem although its verdict isn't
  "holds", or state a wrong claim as a fact. Copy the heading, label or sentence exactly as it stands in the HTML into
  "find", tags and maths included, and put the same text with only those words changed into "put". Examples: "Proven:"
  becomes "Claimed, and wrong:" or "Not proved yet:" or "Known:", "This proves that" becomes "This was meant to show
  that". NEVER correct, add or remove maths: every formula and number stays as its author wrote it, also a wrong one. The
  reasons stand in a list under the note. Only touch text about a claim that is wrong, gap or known. At most 8 edits.
{again}
NOTE
{body}

Reply with ONLY a JSON object: {{"summary": "...", "plain_result": "...", "progress_comment": "...",
"relation_to_problem": "...", "direct_gain": "...", "note_edits": [{{"find": "...", "put": "..."}}]}}"""

_PROOF_WORD = re.compile(r"\b(prove[dns]?|proof|rigorous(ly)?|theorem)\b", re.I)
_TAKEN_BACK = re.compile(r"\b(not|no|never|un\w+|without|wrong|false|fail\w*|isn't|doesn't|didn't|already|known|withdrawn|open|nothing)\b", re.I)


def overclaims(text: str) -> bool:
    """A sentence that speaks of a proof without taking it back. Only asked when nothing held up."""
    return any(_PROOF_WORD.search(s) and not _TAKEN_BACK.search(s) for s in re.split(r"(?<=[.!?;])\s", text or ""))


def _plain_truth(found: set) -> str:
    if "wrong" in found:
        return "Today's main claim turned out to be wrong when it was checked."
    return "Today's main claim is not proved yet." if "gap" in found else "Today's result turned out to be already known."


_TAGS = re.compile(r"</?[a-zA-Z][^>]*>")
_CLAIMS_TOO_MUCH = re.compile(r"\b(prove[dns]?|proof|rigorous\w*|theorem|exact\w*|settle[ds]?|establish\w*)\b", re.I)


def edit_note(body: str, edits: Any) -> str:
    """Changes of wording only. The same tags and the same maths (every word with a digit, a symbol or a
    single letter) must be on both sides: a first version also "repaired" formulas, and got one wrong."""
    def fixed(text):
        words = re.findall(r"[^\s]+", _TAGS.sub(" ", text))
        return sorted(_TAGS.findall(text)), sorted(w.strip(".,;:()") for w in words if re.search(r"[^a-zA-Z.,;:()'\"\u2019\u201c\u201d-]", w)
                                                   or re.fullmatch(r"[.,;:()]*[b-zB-HJ-Z][.,;:()]*", w))
    for edit in edits if isinstance(edits, list) else []:
        find, put = (str(edit.get(k) or "").strip() if isinstance(edit, dict) else "" for k in ("find", "put"))
        if _CLAIMS_TOO_MUCH.search(find) and put and find in body and fixed(find) == fixed(put) and len(put) < len(find) + 90:
            body = body.replace(find, put)
    return body


async def settle_wording(problem: str, parsed: Dict[str, Any], claims: List[str], verdicts: List[Dict[str, str]],
                         model: Any = None) -> Dict[str, Any]:
    """The report's short lines and note, reworded to agree with the verdicts. Never raises: a line that
    can't be trusted after two tries becomes a plain sentence written by code."""
    found = {v["verdict"] for v in verdicts}
    out = {k: str(parsed.get(k) or "").strip() for k in LINES}
    body = parsed.get("html_content") or ""
    if found == {"holds"}:
        return {**out, "html_content": body}
    told = "\n".join(f'- {v["verdict"]}: {bare(c)} ({v["reason"]})' for c, v in zip(claims, verdicts))
    again, lines = "", dict(out)
    for _ in range(2):
        try:
            reply = await (model or _model()).ainvoke(_SETTLE.format(
                problem=problem, verdicts=told, lines=json.dumps(out, ensure_ascii=False, indent=1), again=again,
                body=body[:MAX_BODY_CHARS]))
            new = parse_reply(_text(reply.content))
        except Exception as exc:
            print(f"AIOPS review: the lines were not reworded ({type(exc).__name__}: {exc})")
            continue
        body = edit_note(body, new.get("note_edits"))
        lines = {k: " ".join(str(new.get(k) or "").split()) for k in LINES}
        bad = [k for k, top in LINES.items() if len(lines[k]) > top or (not lines[k] and out[k] and k != "direct_gain")
               or ("holds" not in found and overclaims(lines[k]))]
        if not bad:
            break
        again = f"\nA first try still claimed a proof, was empty or was too long in: {', '.join(bad)}. Fix those.\n"
    if not found & {"wrong", "gap"}:            # everything is true: only talk of a proof can be too much
        lines = {k: lines[k] if overclaims(out[k]) else out[k] for k in LINES}
    lines = {k: lines[k] or (out[k] if k != "direct_gain" else "") for k in LINES}
    if "holds" not in found:
        lines["direct_gain"] = ""
        for k in ("plain_result", "progress_comment"):
            if not lines[k] or overclaims(lines[k]) or len(lines[k]) > LINES[k]:
                lines[k] = _plain_truth(found)
        if overclaims(lines["summary"]):    # the first version stands, with the truth behind it
            lines["summary"] += " On a second reading, no new proof here held up."
        # A label the edits missed.
        body = re.sub(r"(>\s*)Prove[nd](?=\s*:)", r"\1Claimed", body)
    return {**lines, "html_content": body}


_SAYS = {"holds": "Holds up", "known": "True, but already known", "gap": "Not proved yet", "wrong": "Wrong"}


def _section(rows: List[tuple]) -> str:
    items = "".join(f"<li><strong>{_SAYS[v]}.</strong> {html.escape(t)} <em>{html.escape(r)}</em></li>" for v, t, r in rows)
    return f"\n<section><h2>Second look</h2><p>Each claim above was read again and tested.</p><ul>{items}</ul></section>"


def _strings(raw: Any) -> List[str]:
    if isinstance(raw, str):
        raw = [raw]
    return [x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in raw or []]


async def review_report(problem: str, parsed: Dict[str, Any], model: Any = None) -> Dict[str, Any]:
    """The day's report with every claim of proof looked at again. Never raises."""
    claims = [e for e in _strings(parsed.get("established")) if claims_proof(e)][:MAX_CLAIMS]
    if not claims:
        return parsed
    try:
        verdicts = await review_claims(problem, claims, parsed.get("html_content") or "", model)
        parsed = {**parsed, **await settle_wording(problem, parsed, claims, verdicts, model)}
    except Exception as exc:
        print(f"AIOPS review failed, claims stay unchecked: {exc}")
        verdicts = None
    return apply_review(parsed, claims, verdicts)
