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
neither is a value nobody would mean (a negative viscosity, a zero vector where one divides by its length) or rounding.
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
        found = {v["verdict"] for v in verdicts}
        out["summary"] = (parsed.get("summary") or "").rstrip() + (
            " On a second reading, what is called proved here turned out to be already known." if found == {"known"}
            else " On a second reading, no new proof here held up.")
    out["html_content"] = (parsed.get("html_content") or "") + _section(rows)
    return out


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
    except Exception as exc:
        print(f"AIOPS review failed, claims stay unchecked: {exc}")
        verdicts = None
    return apply_review(parsed, claims, verdicts)
