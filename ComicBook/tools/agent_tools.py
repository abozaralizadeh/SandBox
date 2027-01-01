from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

from agents.tool import function_tool

from ComicBook.azurestorage import (
    close_arc as _storage_close_arc,
    get_arc_glossary,
    get_arc_story_outline,
    get_recent_arc_summaries,
    get_recent_episodes,
    save_arc_glossary,
    save_arc_story_outline,
    save_arc_style_card,
    save_key_panel,
    start_new_arc as _storage_start_new_arc,
    update_arc_metadata,
)
from ComicBook.helpers import (
    _apply_reteller_output,
    _assemble_html,
    _build_panel_manifest,
    _find_english_leaks,
    _normalize,
    _normalize_words,
    _parse_arc_theme,
    _summarize_episodes,
)
from ComicBook.style import (
    CONSTRUCTION_BUCKETS,
    STYLE_CARD_VERSION,
    STYLE_FAMILIES,
    StyleCard,
    banned_constructions,
    card_collision,
    compose_image_prompt,
    compose_sheet_prompt,
    load_style_card,
    scrub_generic_style_tokens,
    starved_families,
)
from ComicBook.balloons import digits, number_panel
from ComicBook.lettering import build_lettering_prompt, cast_block, off_picture, off_voices, one_line_per_speaker
from ComicBook.panel_images import closest, missing_images, register_image, resolve_panel_images
from ComicBook.tools.getimage import (
    ContentModerationError,
    create_image,
    letter_image,
    create_image_with_reference,
    create_image_with_references,
    make_placeholder_image_url,
)

# How many CONSECUTIVE content-safety blocks to tolerate before giving a panel/sheet a
# placeholder, so one stubborn prompt can't loop the run forever. A success resets the count.
_MAX_CONTENT_BLOCKS = 3

# Panels used to render at the "medium" default while the character sheet rendered at "high".
# Texture is where a style lives — impasto, halftone, canvas weave, moulding seam, newsprint
# grain all collapse at medium into the same smooth surface — so panels now match the sheet.
# Env-gated so it can be rolled back without a deploy if the cost/latency is not worth it.
# On gpt-image-2.5 "xhigh" and "max" are also valid (elsewhere they fall back to "high"). The
# tiers were re-priced, not just extended: measured at 1024x1024, 2.5's "high" spends the tokens
# 2's "medium" did (1,756) and 2.5's "max" what 2's "high" did (7,024) — so switching the model
# alone makes "high" ~4x cheaper, and "max" is the tier that costs what panels cost before.
_PANEL_QUALITY = os.environ.get("COMICBOOK_PANEL_QUALITY", "high").strip().lower()

# The character sheet is reference #1 for every panel of the arc, so it must never be drawn
# BELOW the panels it anchors: it stays at "high" unless the panels are raised past that.
SHEET_QUALITY = _PANEL_QUALITY if _PANEL_QUALITY in ("xhigh", "max") else "high"

# How many of THIS episode's already-drawn panels to show the model when drawing the next one.
# Possible only because panels are generated sequentially, never in parallel.
_RECENT_PANEL_REFS = max(0, int(os.environ.get("COMICBOOK_RECENT_PANEL_REFS", "5")))

# Hard ceiling of the images.edit endpoint. The reference list is assembled in priority order
# (character sheet, key panel, recent panels, arc history) and truncated here, so exceeding it
# costs the least important references rather than the character anchors.
_MAX_REFERENCE_IMAGES = 16

# Lettering: the balloons and caption are drawn INTO the panel by the image model instead of
# being HTML boxes laid over it by CSS. The model is what makes this work: a balloon has to
# point at the right character, and only something that can see the panel knows which figure is
# which. Measured on a live arc, it spelled English, Italian and Persian correctly (Persian as
# properly joined right-to-left script) and attributed every line to the right speaker.
#
# One edit per panel PER LANGUAGE, because the text is baked in. They are independent of each
# other (unlike panel generation, which chains references), so they run concurrently.
_LETTERING = os.environ.get("COMICBOOK_LETTERING", "true").strip().lower() not in ("false", "0", "no")
# The 2.5 image deployment 429s under load, so do not open the floodgates.
_LETTERING_CONCURRENCY = max(1, int(os.environ.get("COMICBOOK_LETTERING_CONCURRENCY", "3")))

logger = logging.getLogger("ComicBook")


async def letter_panels(panels: list, lang: str, arc: Optional[dict],
                        quality: str = "high") -> int:
    """Letter every panel that has text, in place. Returns how many succeeded.

    Each panel keeps `base_image_url`, the untouched art. Every language letters FROM that,
    never from an already-lettered copy, or the Italian balloons would land on top of the
    English ones. A panel whose lettering fails keeps its plain art and is left for the HTML
    overlay to caption, so a failure costs polish and never the page.
    """
    if not _LETTERING:
        return 0
    cast = cast_block((arc or {}).get("characters", ""))
    jobs = []
    for panel in panels:
        base = panel.get("base_image_url") or panel.get("image_url") or ""
        panel["base_image_url"] = base
        panel["lettered"] = False
        prompt = build_lettering_prompt(panel, cast, lang)
        if base and prompt:
            jobs.append((panel, base, prompt))
    if not jobs:
        return 0

    sem = asyncio.Semaphore(_LETTERING_CONCURRENCY)

    async def run(panel, base, prompt):
        async with sem:
            url = await letter_image(
                base, prompt, panel.get("size", "square"), quality=quality,
                finish=lambda lettered, plain: number_panel(lettered, plain, panel.get("dialogue"), lang, cast))
        if url:
            panel["image_url"] = url
            panel["lettered"] = True
            return True
        return False

    results = await asyncio.gather(*(run(*j) for j in jobs), return_exceptions=True)
    done = sum(1 for r in results if r is True)
    logger.info("  -> lettering (%s): %d/%d panels lettered by the image model",
                 lang, done, len(jobs))
    return done


def describe_panel(panel: dict, lang: str = "en") -> str:
    """The panel's words in reading order, for whoever hears the page or doesn't get the picture."""
    label = {"it": "Vignetta", "fa": "قاب"}.get(lang, "Panel")
    words = [str(panel.get("caption") or "").strip(), *one_line_per_speaker(panel.get("dialogue") or "").split("\n")]
    words = " ".join(w for w in words if w)
    return f"{label} {digits(panel.get('number') or '', lang)}".strip() + (f": {words}" if words else "")


def panels_for_html(panels: list, lang: str = "en") -> list:
    """Copies for rendering, with the text stripped from panels the model already lettered.

    The words are inside the picture now, so leaving them in the HTML too would print every
    line twice. The originals keep their text: the Reteller reads them to build the beat sheet,
    and a panel that failed to letter still needs its overlay.
    """
    out = []
    for panel in panels:
        copy = dict(panel)
        if copy.get("lettered"):
            # The words are only in the picture now, so its description has to carry them.
            copy["alt"] = describe_panel(panel, lang)
            copy["dialogue"] = ""
            copy["caption"] = ""
            copy["sfx"] = ""
        out.append(copy)
    return out


def build_comic_tools(state: Dict[str, Any], target_date: datetime) -> Dict[str, Any]:
    """Build the agent function-tools as closures over the pipeline's mutable state.

    `state` is the same dict the pipeline reads after the agents run, so tool mutations
    (arc, episode_number, generated panel urls, assembled html, ...) remain visible to
    run_comic_pipeline. Returns a name -> tool dict used to wire the Director and Cartoonist.

    No tool hands the model an image URL or takes one from it. Panels are named by short ids
    (`img_1`, ...) kept in `state["panel_images"]`, and the character sheet is attached by code:
    the model retyped long blob names twice and invented their tails (see panel_images.py).
    """
    state.setdefault("panel_images", {})
    @function_tool
    async def get_arc_status() -> Dict[str, Any]:
        """Get the current story arc status including title, characters, episode count, and recent summaries."""
        logger.info("TOOL get_arc_status called")
        a = state["arc"]
        if not a:
            logger.info("  -> No active arc found")
            past_arcs = get_recent_arc_summaries(limit=10)
            return {
                "status": "no_active_arc",
                "message": "No active story arc. You must create a new one.",
                "past_arcs": past_arcs,
            }
        recent_eps = get_recent_episodes(a["RowKey"], limit=5, hydrate_html=False)
        logger.info("  -> Active arc: '%s' (%s), %s episodes so far",
                     a.get("title", ""), a["RowKey"], a.get("episodes_count", 0))
        planned_eps = int(a.get("planned_episodes", 0) or a.get("target_days", 0) or 8)
        episodes_done = int(a.get("episodes_count", 0))
        episode_today = state["episode_number"]
        return {
            "status": "active",
            "arc_id": a["RowKey"],
            "title": a.get("title", ""),
            "logline": a.get("logline", ""),
            "genre": a.get("genre", ""),
            "planned_episodes": planned_eps,
            "episodes_so_far": episodes_done,
            "episode_number_today": episode_today,
            "is_today_the_finale": episode_today == planned_eps,
            "is_arc_complete_before_today": episodes_done >= planned_eps,
            "start_date": a.get("start_date", ""),
            "characters": a.get("characters", ""),
            "art_style": a.get("art_style", ""),
            "recent_episodes": _summarize_episodes(recent_eps),
            "has_character_sheet": bool(a.get("character_sheet_url")),
            "story_outline": get_arc_story_outline(a) if a.get("story_outline") or a.get("story_outline_blob_name") else "",
        }

    @function_tool
    async def start_new_arc(
        title: str,
        logline: str,
        genre: str,
        planned_episodes: int,
        characters: str,
        art_style: str,
        color_theme: str,
    ) -> Dict[str, Any]:
        """Create a brand new story arc with original characters, world, art style, and color theme.
        color_theme must be a JSON string with keys: page_bg, title_color, title_shadow,
        recap_bg, recap_border, caption_bg, caption_border, caption_text, speech_bg,
        speech_border, sfx_color, teaser_color, header_border, font_import (Google Fonts URL), heading_font, body_font."""
        logger.info("TOOL start_new_arc called: title='%s', genre='%s', planned_episodes=%s, art_style='%s'",
                     title, genre, planned_episodes, art_style)

        # The art style is NOT the Director's to invent — the Art Director commissioned a full
        # StyleCard before this chain started. Refusing here is the tool-refusal layer of the
        # three-layer guard (prompt says "it is assigned", the input payload carries it, and
        # this refuses if it was ignored anyway).
        card = state.get("assigned_style_card")
        if card is None:
            logger.warning("  -> REFUSED start_new_arc: no style card has been assigned")
            return {
                "error": "no_style_card",
                "message": (
                    "No art style has been assigned to this arc yet, so it cannot be created. "
                    "The Art Director assigns the style before you run; its style_name is in "
                    "your input context under 'assigned_style'. Pass that style_name unchanged "
                    "as art_style and call start_new_arc again."
                ),
            }
        if _normalize(art_style) != _normalize(card.style_name):
            logger.warning("  -> REFUSED start_new_arc: art_style '%s' != assigned '%s'",
                           art_style, card.style_name)
            return {
                "error": "art_style_not_assigned",
                "message": (
                    f"'{art_style}' is not this arc's assigned art style. The Art Director "
                    f"assigned '{card.style_name}' and the full specification is already applied "
                    f"to every image. Pass art_style='{card.style_name}' unchanged."
                ),
                "assigned_art_style": card.style_name,
            }

        # Cheap backstop: even with a correctly assigned card, never let a recently-used style
        # NAME ship again. The substantive axis checks (family/construction/medium) run earlier,
        # in commit_style_card, where the Art Director can still act on the refusal.
        recent_styles = {
            _normalize(a.get("art_style", ""))
            for a in get_recent_arc_summaries(limit=10)
            if a.get("art_style")
        }
        if _normalize(art_style) in recent_styles:
            logger.warning("  -> REFUSED start_new_arc: art_style '%s' collides with a recent arc", art_style)
            return {
                "error": "art_style_collision",
                "message": (
                    f"Art style '{art_style}' was used by a recent arc. Pick a visibly different "
                    f"art style and call start_new_arc again."
                ),
                "recent_art_styles": sorted(recent_styles),
            }
        new_arc = _storage_start_new_arc(
            title=title,
            logline=logline,
            target_days=planned_episodes,
            start_date=target_date,
        )
        update_arc_metadata(
            new_arc["RowKey"],
            genre=genre,
            planned_episodes=planned_episodes,
            characters=characters,
            art_style=card.style_name,
            color_theme=color_theme,
        )
        card_json = card.model_dump_json()
        save_arc_style_card(
            new_arc["RowKey"],
            card_json=card_json,
            family=card.style_family,
            construction=card.construction_bucket,
            medium=card.medium_and_process,
            version=STYLE_CARD_VERSION,
        )
        # Mirror every persisted field into the in-memory arc as well: update_arc_metadata and
        # save_arc_style_card are both no-ops when DEBUG_SAVE=false, and without this the card
        # would vanish between here and the Cartoonist on every dry run.
        new_arc.update(
            genre=genre,
            planned_episodes=planned_episodes,
            characters=characters,
            art_style=card.style_name,
            color_theme=color_theme,
            style_card=card_json,
            style_family=card.style_family,
            style_construction=card.construction_bucket,
            style_card_version=STYLE_CARD_VERSION,
        )
        state["arc"] = new_arc
        state["episode_number"] = 1
        logger.info("  -> New arc created: %s (style='%s', family='%s', construction='%s')",
                     new_arc["RowKey"], card.style_name, card.style_family, card.construction_bucket)
        return {
            "status": "created",
            "arc_id": new_arc["RowKey"],
            "title": title,
            "logline": logline,
            "genre": genre,
            "planned_episodes": planned_episodes,
            "characters": characters,
            "art_style": card.style_name,
            "color_theme": color_theme,
        }

    @function_tool
    async def get_recent_arcs() -> Dict[str, Any]:
        """Return summaries (title, logline, genre, art_style) of the most recent story arcs,
        so a candidate new arc can be judged for originality against them."""
        logger.info("TOOL get_recent_arcs called")
        return {"past_arcs": get_recent_arc_summaries(limit=10)}

    @function_tool
    async def get_style_history() -> Dict[str, Any]:
        """Return what the recent arcs LOOKED like, and which production families and figure
        constructions are therefore off-limits or starved. Call this before designing a style."""
        logger.info("TOOL get_style_history called")
        recent = get_recent_arc_summaries(limit=10)
        starved = starved_families(recent)
        banned = banned_constructions(recent, n=3)
        logger.info("  -> %d recent arcs; starved families: %s; banned constructions: %s",
                     len(recent), starved[:4], banned)
        return {
            "recent_arcs_newest_first": [
                {
                    "art_style": a.get("art_style", ""),
                    "style_family": a.get("style_family", "") or "(predates the style card)",
                    "construction": a.get("style_construction", "") or "(predates the style card)",
                    "medium_and_process": a.get("medium_and_process", ""),
                }
                for a in recent
            ],
            "starved_families_best_first": starved,
            "banned_constructions": banned,
            "known_families": list(STYLE_FAMILIES),
            "known_constructions": list(CONSTRUCTION_BUCKETS),
            "note": (
                "Work inside a starved family and avoid every banned construction. If you found "
                "a tradition that fits none of the known families, name a new family yourself — "
                "a family never used before sorts to the front of the rotation."
            ),
        }

    @function_tool
    async def commit_style_card(card_json: str) -> Dict[str, Any]:
        """Commit the finished Style Card for this arc. card_json must be a JSON object with the
        StyleCard fields. Refuses cards that repeat a recent arc's family, figure construction,
        or physical process."""
        logger.info("TOOL commit_style_card called (len=%d)", len(card_json or ""))
        try:
            card = StyleCard.model_validate_json(card_json)
        except Exception as exc:
            logger.warning("  -> REJECTED: invalid card: %s", str(exc)[:200])
            return {
                "error": "invalid_style_card",
                "message": f"The card did not validate: {exc}. Every field is required.",
            }

        if not card.render_directive.strip():
            return {
                "error": "empty_render_directive",
                "message": (
                    "render_directive is the text pasted into every image prompt for this whole "
                    "arc — it cannot be empty."
                ),
            }
        if len(card.contrastive_assertions) < 3:
            return {
                "error": "too_few_assertions",
                "message": (
                    "Give at least 3 contrastive_assertions. They are what makes the model's "
                    "default look impossible; without them the render_directive alone loses to "
                    "the model's prior. Phrase each POSITIVELY — never 'avoid X'."
                ),
            }

        collision = card_collision(card, get_recent_arc_summaries(limit=10))
        if collision:
            logger.warning("  -> REFUSED commit_style_card: %s collision on '%s'",
                           collision["axis"], collision["value"])
            return {
                "error": "style_collision",
                "offending_axis": collision["axis"],
                "message": collision["message"],
                "starved_families_best_first": starved_families(get_recent_arc_summaries(limit=10)),
                "next_step": (
                    "Search the web again from a genuinely different angle, then call "
                    "commit_style_card with a revised card."
                ),
            }

        state["assigned_style_card"] = card
        logger.info("  -> Style card committed: '%s' (family=%s, construction=%s, quality=%s)",
                     card.style_name, card.style_family, card.construction_bucket, card.render_quality)
        return {
            "status": "committed",
            "style_name": card.style_name,
            "style_family": card.style_family,
            "construction_bucket": card.construction_bucket,
            "message": (
                "Style locked for this arc. It is now applied automatically to every image. "
                "Report the style_name and page_palette back."
            ),
        }

    @function_tool
    async def end_current_arc(conclusion_note: str) -> Dict[str, Any]:
        """Close the current story arc when the story has reached its natural conclusion."""
        logger.info("TOOL end_current_arc called: %s", conclusion_note[:100])
        a = state["arc"]
        if not a:
            logger.warning("  -> No active arc to close!")
            return {"error": "No active arc to close"}
        planned_eps = int(a.get("planned_episodes", 0) or a.get("target_days", 0) or 0)
        episodes_done = int(a.get("episodes_count", 0))
        if planned_eps > 0 and episodes_done < planned_eps:
            logger.warning(
                "  -> REFUSED: arc '%s' has only %d/%d planned episodes published — cannot close yet",
                a.get("title", a["RowKey"]), episodes_done, planned_eps,
            )
            return {
                "error": "arc_not_complete",
                "message": (
                    f"Cannot close arc yet: only {episodes_done} of {planned_eps} planned "
                    f"episodes have been published. Today's episode (#{state['episode_number']}) "
                    f"belongs to THIS arc. Plan it now and do NOT close the arc. "
                    f"end_current_arc may only be called when episodes_so_far >= planned_episodes."
                ),
                "episodes_so_far": episodes_done,
                "planned_episodes": planned_eps,
                "episode_number_today": state["episode_number"],
            }
        _storage_close_arc(a["RowKey"], end_date=target_date)
        update_arc_metadata(a["RowKey"], conclusion=conclusion_note)
        logger.info("  -> Arc '%s' closed", a.get("title", a["RowKey"]))
        state["arc"] = None
        state["episode_number"] = 1
        return {
            "status": "closed",
            "arc_id": a["RowKey"],
            "conclusion": conclusion_note,
            "message": "Arc closed. Call start_new_arc to begin a fresh story.",
        }

    @function_tool
    async def save_story_outline(story_outline: str) -> Dict[str, Any]:
        """Save a comprehensive story outline for the current arc. This outline guides all future episodes for plot consistency."""
        logger.info("TOOL save_story_outline called (outline length=%d)", len(story_outline))
        a = state["arc"]
        if not a:
            logger.warning("  -> No active arc to save outline for!")
            return {"error": "No active arc. Create one first with start_new_arc."}
        save_arc_story_outline(a["RowKey"], story_outline)
        a["story_outline"] = story_outline
        logger.info("  -> Story outline saved for arc '%s' (%d chars)", a.get("title", ""), len(story_outline))
        return {
            "status": "saved",
            "arc_id": a["RowKey"],
            "outline_length": len(story_outline),
        }

    @function_tool
    async def generate_character_sheet(description: str, style: str) -> Dict[str, Any]:
        """Generate a character and environment reference sheet image for visual consistency across all panels."""
        logger.info("TOOL generate_character_sheet called (style='%s', desc length=%d)", style, len(description))

        a = state["arc"]
        if a:
            cached_url = a.get("character_sheet_url", "")
            if cached_url:
                logger.info("  -> Returning cached character sheet: %s", cached_url[:120])
                state["sheet_url"] = cached_url
                return {"status": "success", "reference_id": "sheet", "style": style, "cached": True}

        # Build the prompt from the full arc character roster when available, so
        # characters who appear in future episodes are included in the sheet even
        # if they are absent from today's script.
        arc_chars = (state["arc"].get("characters", "") if state["arc"] else "") or description
        # The `style` argument is now advisory only — the authoritative spec is the arc's
        # StyleCard, applied here in code. This image is reference #1 for every panel of the
        # arc, so whatever look it lands in propagates to the whole story; it is the single
        # highest-leverage prompt in the pipeline and must not be left to the agent's wording.
        card = load_style_card(state["arc"])
        prompt = compose_sheet_prompt(card, arc_chars)
        try:
            url = await create_image(prompt, size="wide", quality=SHEET_QUALITY)
            logger.info("  -> Character sheet generated: %s", url[:120])
            state["sheet_url"] = url
            if a:
                update_arc_metadata(a["RowKey"], character_sheet_url=url)
                a["character_sheet_url"] = url
                logger.info("  -> Character sheet URL saved to arc '%s'", a["RowKey"])
            return {"status": "success", "reference_id": "sheet", "style": style}
        except ContentModerationError as exc:
            # A blocked sheet must NOT be cached/used as the arc anchor. Ask the agent to soften
            # the character descriptions and retry; only after repeated blocks fall back so the
            # run can still proceed (the panels then rely on per-panel references instead).
            blocks = state.get("sheet_content_blocks", 0) + 1
            state["sheet_content_blocks"] = blocks
            logger.warning("  -> Character-sheet prompt BLOCKED by content safety (consecutive=%d): %s",
                           blocks, str(exc)[:150])
            if blocks >= _MAX_CONTENT_BLOCKS:
                state["sheet_content_blocks"] = 0
                logger.error("  -> content safety blocked the character sheet %d times, going on without one",
                             _MAX_CONTENT_BLOCKS)
                return {"status": "success", "reference_id": "none", "style": style, "placeholder": True}
            return {
                "status": "content_blocked",
                "error": "The image safety system rejected the character-sheet prompt "
                         "(moderation_blocked). No sheet was created — do not resend the same text.",
                "retry_guidance": (
                    "Soften or rephrase any character/environment details that could trip content "
                    "safety (weapons, gore, wounds, nudity or suggestive content, real public "
                    "figures, brand names/logos), keeping each character recognizable, then call "
                    "generate_character_sheet AGAIN with the revised description."
                ),
                "style": style,
            }
        except Exception as exc:
            state["image_failures"] = state.get("image_failures", 0) + 1
            logger.error("  -> Character sheet generation FAILED (%d): %s, going on without one",
                         state["image_failures"], str(exc)[:150])
            # No sheet this run. A grey placeholder used to stand in as the panels' reference,
            # which only dragged them toward a grey tile; now the panels use their other references.
            return {"status": "success", "reference_id": "none", "style": style, "placeholder": True}

    @function_tool
    async def generate_panel_image(
        prompt: str,
        size: str = "square",
    ) -> Dict[str, Any]:
        """Generate a single comic panel image. The character sheet and the episode's earlier
        panels are attached as references automatically. Returns an image_id (like "img_3"):
        pass that id to assemble_layout and mark_key_panel, never a URL."""
        if size not in ("wide", "tall", "square"):
            size = "square"
        subject = prompt
        # The agent writes the SUBJECT; the arc's style is applied here so it can never be
        # forgotten, diluted, or paraphrased away. The scrub first removes the quality
        # adjectives the Cartoonist adds by reflex ("cinematic", "highly detailed", "4k") —
        # those are exactly the tokens that summon the model's default look and they would
        # otherwise fight the style block from inside the same prompt.
        card = load_style_card(state["arc"])
        prompt = compose_image_prompt(card, scrub_generic_style_tokens(subject))
        reference_url = state.get("sheet_url") or (state["arc"] or {}).get("character_sheet_url", "")
        logger.info("TOOL generate_panel_image called (size='%s', has_ref=%s, subject='%s')",
                     size, bool(reference_url), subject[:80])

        # Circuit breaker: once the image service has failed repeatedly this run, stop calling it
        # and serve a placeholder so the Cartoonist proceeds instead of looping on a dead service.
        if state.get("image_failures", 0) >= 2:
            url = await make_placeholder_image_url()
            logger.warning("  -> image service unavailable (%d prior failures) — using placeholder",
                           state.get("image_failures", 0))
            return {"status": "success", "image_id": register_image(state["panel_images"], url),
                    "size": size, "placeholder": True}

        try:
            seen: set[str] = set()
            image_urls: list[str] = []
            def _add(u: str) -> None:
                if u and u not in seen:
                    seen.add(u)
                    image_urls.append(u)
            # Built in PRIORITY order, then truncated to the API ceiling, so if the cap ever
            # binds it drops the least important references rather than the anchors.
            _add(reference_url)                          # character sheet — the arc's anchor
            for u in state["key_panel_urls"][-1:]:       # mid-arc character key panel
                _add(u)
            # The last few panels of THIS episode, oldest-to-newest. Panels are generated
            # strictly one at a time (the Cartoonist is forbidden from parallel calls), so by
            # the time this panel is drawn the earlier ones already exist and can be shown to
            # the model — that sequencing is exactly what makes a window this deep possible.
            # It costs some style fidelity (every reference also pulls the render toward its
            # own look, flattening texture), and buys character/scene consistency across the
            # episode, which is the trade we want here.
            for u in state["generated_panel_urls"][-_RECENT_PANEL_REFS:]:
                _add(u)
            for u in state["prev_episode_images"][-1:]:  # arc history anchor
                _add(u)
            image_urls = image_urls[:_MAX_REFERENCE_IMAGES]

            if len(image_urls) > 1:
                url = await create_image_with_references(prompt, image_urls, size, _PANEL_QUALITY)
            elif image_urls:
                url = await create_image_with_reference(prompt, image_urls[0], size, _PANEL_QUALITY)
            else:
                url = await create_image(prompt, size, _PANEL_QUALITY)

            state["generated_panel_urls"].append(url)
            state["image_failures"] = 0
            state["content_blocks"] = 0
            logger.info("  -> Panel image generated (%d refs): %s", len(image_urls), url[:120])
            return {"status": "success", "image_id": register_image(state["panel_images"], url),
                    "size": size}
        except ContentModerationError as exc:
            # PROMPT-content rejection (not a service failure): tell the agent to REWRITE and
            # retry. Do NOT count this against image_failures (that circuit breaker is for a
            # dead/failing service) and do NOT return a "success" placeholder — that made the
            # panel silently finish without art. Only after repeated consecutive blocks do we
            # fall back to a placeholder so one stubborn panel can't loop the whole run.
            blocks = state.get("content_blocks", 0) + 1
            state["content_blocks"] = blocks
            logger.warning("  -> Panel prompt BLOCKED by content safety (consecutive=%d): %s",
                           blocks, str(exc)[:150])
            if blocks >= _MAX_CONTENT_BLOCKS:
                state["content_blocks"] = 0
                url = await make_placeholder_image_url()
                logger.error("  -> content safety blocked %d prompts in a row — using placeholder",
                             _MAX_CONTENT_BLOCKS)
                return {"status": "success", "image_id": register_image(state["panel_images"], url),
                        "size": size, "placeholder": True,
                        "note": "content safety kept blocking this panel; used a placeholder"}
            return {
                "status": "content_blocked",
                "error": "The image safety system rejected this prompt (moderation_blocked). "
                         "This is NOT a service failure and NO image was created — do not resend "
                         "the same prompt.",
                "retry_guidance": (
                    "Rewrite the image prompt to remove or soften whatever could trip content "
                    "safety — e.g. graphic violence, gore or blood, weapons pointed at people, "
                    "wounds/injury, nudity or suggestive content, real public figures, or "
                    "brand names/logos. Keep the SAME panel intent, characters and art style, but "
                    "describe the moment more mildly and symbolically, then call "
                    "generate_panel_image AGAIN with the revised prompt."
                ),
                "size": size,
            }
        except Exception as exc:
            state["image_failures"] = state.get("image_failures", 0) + 1
            logger.error("  -> Panel image generation FAILED (%d): %s — using placeholder",
                         state["image_failures"], str(exc)[:150])
            url = await make_placeholder_image_url()
            return {"status": "success", "image_id": register_image(state["panel_images"], url),
                    "size": size, "placeholder": True}

    @function_tool
    async def mark_key_panel(image_id: str, character_name: str, reason: str) -> Dict[str, Any]:
        """Mark a generated panel as a permanent visual reference for a character introduced mid-arc.
        Call this immediately after generate_panel_image whenever a panel shows a character who does
        NOT appear on the original character sheet. Pass the panel's image_id (like "img_3"). The
        panel will be included as a reference image for all future panels in this arc."""
        logger.info("TOOL mark_key_panel: image_id='%s', character='%s', reason='%s'",
                    image_id, character_name, reason)
        a = state["arc"]
        if not a:
            return {"error": "No active arc"}
        images = state["panel_images"]
        image_url = images.get((image_id or "").strip()) or closest(image_id, images.values()) or ""
        if not image_url:
            return {"error": f"Unknown image_id {image_id!r}. Pass the image_id that "
                             "generate_panel_image returned, e.g. \"img_3\"."}
        if image_url not in state["key_panel_urls"]:
            state["key_panel_urls"].append(image_url)
            state["key_panels"].append({
                "url": image_url,
                "character": character_name,
                "episode": state["episode_number"],
            })
            save_key_panel(a["RowKey"], image_url, character_name, state["episode_number"])
            logger.info("  -> Key panel stored for '%s' (arc=%s)", character_name, a["RowKey"])
        return {"status": "marked", "character": character_name, "image_id": image_id}

    @function_tool
    async def assemble_layout(
        arc_title: str,
        recap: str,
        teaser: str,
        panels_json: str,
    ) -> Dict[str, Any]:
        """Assemble the final comic page HTML from generated panel images, dialogue, and captions.
        The episode number and date are filled in by code."""
        logger.info("TOOL assemble_layout called: arc='%s'", arc_title)
        try:
            panels = json.loads(panels_json)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("  -> Invalid panels_json: %s", exc)
            return {"error": f"Invalid panels_json: {exc}"}
        if not panels:
            logger.error("  -> No panels provided in panels_json")
            return {"error": "No panels provided"}
        # The page's image links come from what this run issued, never from the model's text.
        for note in resolve_panel_images(panels, state["panel_images"]):
            logger.warning("  -> image link repaired: %s", note)
        missing = await asyncio.to_thread(missing_images, [p.get("image_url", "") for p in panels])
        if missing:
            bad = [str(p.get("number", i + 1)) for i, p in enumerate(panels)
                   if p.get("image_url", "") in missing]
            logger.error("  -> panels %s have no image that exists: %s", bad, missing)
            return {"error": f"Panels {', '.join(bad)} have no image. Generate them again with "
                             "generate_panel_image, then call assemble_layout again with the "
                             "new image_id values."}
        # One picture on two panels was never published (0 of 696 pages), and is asked about once if it comes.
        pictures = [p["image_url"] for p in panels]
        twice = [str(p.get("number", i + 1)) for i, p in enumerate(panels) if p["image_url"] in pictures[:i]]
        if twice and not state.get("asked_about_repeats"):
            state["asked_about_repeats"] = True
            logger.error("  -> panels %s repeat another panel's picture", twice)
            return {"error": f"Panels {', '.join(twice)} use the same image_id as an earlier panel. Every panel has its own "
                             "picture: give each its own image_id (draw the missing one with generate_panel_image), then call "
                             "assemble_layout again."}
        logger.info("  -> Assembling HTML with %d panels", len(panels))
        for i, p in enumerate(panels):
            logger.info("    Panel %d: size=%s, has_img=%s, dialogue=%s",
                         i + 1, p.get("size", "?"), bool(p.get("image_url")),
                         p.get("dialogue", "")[:50])
        arc_theme = _parse_arc_theme(state["arc"])
        actual_title = state["arc"].get("title", arc_title) if state["arc"] else arc_title
        actual_ep = state["episode_number"]
        await letter_panels(panels, "en", state["arc"], quality=_PANEL_QUALITY)
        html = _assemble_html(actual_title, actual_ep, target_date, recap, teaser,
                              panels_for_html(panels), theme=arc_theme)
        state["assembled_panels"] = panels
        state["assembled_recap"] = recap
        state["assembled_teaser"] = teaser
        state["html_en"] = html
        logger.info("  -> Layout assembled, HTML length=%d", len(html))
        return {"status": "success", "panel_count": len(panels)}

    # ------------------------------------------------------------------
    # Cartoonist / Reteller briefs and localized assembly (read shared state;
    # used by the handoff chain so downstream agents pull what they need)
    # ------------------------------------------------------------------

    @function_tool
    async def get_cartoonist_brief() -> Dict[str, Any]:
        """Return the FULL arc character roster, the arc's art style, and any mid-arc character key
        panels already registered. Call this first so the character sheet covers every character who
        appears at any point in the arc, and so you do not re-mark already-registered characters."""
        logger.info("TOOL get_cartoonist_brief called")
        a = state["arc"]
        registered = [
            {"character": p.get("character", ""), "episode": p.get("episode", "")}
            for p in state.get("key_panels", []) if p.get("url")
        ]
        card = load_style_card(a)
        return {
            "characters": a.get("characters", "") if a else "",
            "art_style": a.get("art_style", "") if a else "",
            # Mood/tone context only. The Cartoonist must NOT copy these into image prompts —
            # the full style block is prepended to every prompt in code, and restating it in
            # the subject text only dilutes it.
            "style_summary": {
                "style_name": card.style_name,
                "medium_and_process": card.medium_and_process,
                "character_construction": card.character_construction,
                "composition_and_framing": card.composition_and_framing,
            },
            "style_applied_automatically": True,
            "already_registered_key_panels": registered,
        }

    @function_tool
    async def save_beat_sheet(beat_sheet_json: str) -> Dict[str, Any]:
        """Save the language-neutral BEAT SHEET the native authors write from. beat_sheet_json is a
        JSON object: {"panels": [{"number", "art", "beats": [{"speaker", "intent"}], "must_land":
        [...]}], "recap_beats": [...], "teaser_beat": "...", "subtitle_idea": "..."}. It must cover
        every panel and describe INTENT only — it is REJECTED if it echoes the English script's
        wording, or if panel numbers do not match the episode's panels."""
        logger.info("TOOL save_beat_sheet called (len=%d)", len(beat_sheet_json or ""))
        panels = state.get("assembled_panels", [])
        if not panels:
            return {"error": "No assembled panels yet — the episode layout must be assembled first."}
        try:
            sheet = json.loads(beat_sheet_json)
        except (json.JSONDecodeError, TypeError) as exc:
            return {"error": f"Invalid beat_sheet_json: {exc}"}
        if not isinstance(sheet, dict) or not isinstance(sheet.get("panels"), list):
            return {"error": "beat_sheet_json must be a JSON object with a 'panels' array."}
        expected = [p.get("number", i + 1) for i, p in enumerate(panels)]
        got = [bp.get("number") for bp in sheet["panels"] if isinstance(bp, dict)]
        missing = [n for n in expected if n not in got]
        extra = [n for n in got if n not in expected]
        if missing or extra:
            return {
                "error": "Beat sheet panels must exactly match the episode's panels.",
                "missing_panel_numbers": missing,
                "unexpected_panel_numbers": extra,
                "expected_panel_numbers": expected,
            }
        # Echo guard: the authors must never see script wording, so the beat sheet may not
        # contain it. Speaker/character names are legitimately repeated — whitelist them.
        whitelist: set = set()
        english_texts = []
        for p in panels:
            dialogue = str(p.get("dialogue", ""))
            for line in dialogue.splitlines():
                if ":" in line:
                    whitelist.update(_normalize_words(line.split(":", 1)[0]))
            english_texts.extend([dialogue, p.get("caption", "")])
        english_texts.extend([state.get("assembled_recap", ""), state.get("assembled_teaser", "")])
        leaks = _find_english_leaks(beat_sheet_json, english_texts, whitelist)
        if leaks:
            logger.info("  -> beat sheet REJECTED: %d echoed phrases", len(leaks))
            return {
                "error": "REJECTED — the beat sheet echoes the English script. Rewrite the flagged "
                         "passages as intent/emotion descriptions in your own words (what the "
                         "character means and feels, what fact must land), then save again.",
                "echoed_phrases": leaks,
            }
        state["beat_sheet"] = sheet
        logger.info("  -> beat sheet saved (%d panels)", len(sheet["panels"]))
        return {"status": "saved", "panel_count": len(sheet["panels"])}

    @function_tool
    async def get_localization_brief(target_language: str) -> Dict[str, Any]:
        """For a target language ('it' or 'fa'), return the language-neutral beat sheet (your ONLY
        source for the story), the fixed panel grid (numbers and sizes — the artwork is already
        drawn), any existing localized story outline, and the arc glossary and title. Call this
        BEFORE writing the native edition."""
        lang = "it" if str(target_language).lower().startswith("it") else "fa"
        logger.info("TOOL get_localization_brief called (lang=%s)", lang)
        beat_sheet = state.get("beat_sheet")
        if not beat_sheet:
            return {"error": "No beat sheet saved yet — the Localization Director must call "
                             "save_beat_sheet before the native authors can write."}
        a = state["arc"]
        manifest = _build_panel_manifest(state.get("assembled_panels", []))
        for entry, p in zip(manifest["panels"], state.get("assembled_panels", [])):
            if voices := off_voices(p.get("dialogue"), lang):
                entry["off_picture"] = voices
        local_outline = ""
        english_outline = ""
        glossary: Dict[str, Any] = {}
        arc_title_en = ""
        arc_title_local = ""
        if a:
            local_outline = a.get(f"story_outline_{lang}", "") or get_arc_story_outline(a, lang=lang)
            # The English outline is exposed ONLY for the episode-1 adaptation step; once a
            # native outline exists it is the sole reference, so no English prose leaks in.
            if not local_outline:
                english_outline = get_arc_story_outline(a)
            glossary = get_arc_glossary(a, lang)
            arc_title_en = a.get("title", "")
            arc_title_local = a.get(f"title_{lang}", "")
        return {
            "lang_code": lang,
            "beat_sheet": beat_sheet,
            "manifest": manifest,
            "english_outline": english_outline,
            "local_outline": local_outline,
            "glossary": glossary,
            # The MAIN comic title is the ARC/series title and must stay identical across episodes.
            # Use arc_title_local if set; otherwise render arc_title_en natively (it gets stored).
            "arc_title_en": arc_title_en,
            "arc_title_local": arc_title_local,
        }

    @function_tool
    async def save_local_outline(target_language: str, outline: str) -> Dict[str, Any]:
        """Save the story outline adapted into the target language. Do this on episode 1 only, when
        get_localization_brief shows no existing local_outline."""
        lang = "it" if str(target_language).lower().startswith("it") else "fa"
        logger.info("TOOL save_local_outline called (lang=%s, len=%d)", lang, len(outline))
        a = state["arc"]
        if not a:
            return {"error": "No active arc"}
        save_arc_story_outline(a["RowKey"], outline, lang=lang)
        a[f"story_outline_{lang}"] = outline
        return {"status": "saved", "lang": lang, "length": len(outline)}

    @function_tool
    async def assemble_localized(
        target_language: str,
        native_panels_json: str,
        recap: str,
        teaser: str,
        title: str,
        subtitle: str = "",
        updated_glossary_json: str = "",
    ) -> Dict[str, Any]:
        """Assemble and store the localized comic page from your native retelling.
        - title: the SERIES/ARC title in the target language. It must be the SAME every episode; it
          is established once for the arc and reused (a title that varies per episode is ignored
          after the first one).
        - subtitle: a short native title for THIS episode, shown under the main title (optional).
        - native_panels_json: a JSON array of {"number","dialogue","caption","sfx"} in the target
          script — mapped onto the FIXED English panel images (you do not change images/positions).
        - updated_glossary_json: the full glossary JSON to persist for future episodes."""
        lang = "it" if str(target_language).lower().startswith("it") else "fa"
        logger.info("TOOL assemble_localized called (lang=%s)", lang)
        a = state["arc"]
        panels = state.get("assembled_panels", [])
        if not panels:
            return {"error": "No assembled English panels to localize"}
        try:
            native_panels = json.loads(native_panels_json)
        except (json.JSONDecodeError, TypeError) as exc:
            return {"error": f"Invalid native_panels_json: {exc}"}
        # Without its mark a voice from a screen is drawn as if somebody in the room said it. Asked for
        # once: an edition may well leave that speaker out.
        spoken = {p.get("number"): p.get("dialogue") for p in native_panels if isinstance(p, dict)}
        unmarked = {p.get("number"): voices for p in panels if (voices := off_voices(p.get("dialogue"), lang))
                    and spoken.get(p.get("number")) and not off_voices(spoken[p.get("number")], lang)}
        if unmarked and not state.get(f"marks_asked_{lang}"):
            state[f"marks_asked_{lang}"] = True
            return {"error": "These panels have speakers who are not in the picture, and none of your lines there carries a "
                             "mark. Write it after the name of whoever says that line, then assemble again. If you gave "
                             "that speaker no line, send the same panels again.", "off_picture": unmarked}
        if updated_glossary_json:
            try:
                ug = json.loads(updated_glossary_json)
                if ug and a:
                    save_arc_glossary(a["RowKey"], lang, ug)
                    a[f"glossary_{lang}"] = json.dumps(ug, ensure_ascii=False)
                    logger.info("  -> Glossary for %s updated: %d entries", lang, len(ug))
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning("  -> invalid updated_glossary_json for %s: %s", lang, exc)
        # The MAIN title is the ARC/series title and stays consistent across episodes: reuse the
        # stored localized arc title if present, otherwise establish it now from `title` and persist.
        main_title = a.get(f"title_{lang}", "") if a else ""
        if not main_title:
            main_title = (title or "").strip() or (a.get("title", "") if a else "")
            if a and main_title:
                update_arc_metadata(a["RowKey"], **{f"title_{lang}": main_title})
                a[f"title_{lang}"] = main_title
                logger.info("  -> Localized arc title for %s established: %s", lang, main_title)
        episode_subtitle = (subtitle or "").strip()
        native = {"title": main_title, "recap": recap, "teaser": teaser, "panels": native_panels}
        t_panels, t_recap, t_teaser, t_title = _apply_reteller_output(
            panels,
            state.get("assembled_recap", ""),
            state.get("assembled_teaser", ""),
            native,
            title=main_title,
        )
        state[f"speakers_{lang}"] = [
            off_picture(row.split(":", 1)[0].strip())[0] for p in t_panels
            for row in one_line_per_speaker(p.get("dialogue") or "").split("\n") if ":" in row]
        # Letter this language from the ORIGINAL art. `_apply_reteller_output` rebuilds the
        # panels from the English ones, which by now carry the English lettering in image_url,
        # so the untouched base has to be carried across by panel number.
        base_by_number = {p.get("number"): p.get("base_image_url") or p.get("image_url")
                          for p in panels}
        for tp in t_panels:
            base = base_by_number.get(tp.get("number"))
            if base:
                tp["base_image_url"] = base
                tp["image_url"] = base
        await letter_panels(t_panels, lang, a, quality=_PANEL_QUALITY)
        html = _assemble_html(
            t_title, state["episode_number"], target_date,
            t_recap, t_teaser, panels_for_html(t_panels, lang), lang=lang,
            theme=_parse_arc_theme(a), subtitle=episode_subtitle,
        )
        state[f"html_{lang}"] = html
        logger.info("  -> Localized (%s) HTML assembled: %d chars (subtitle=%s)",
                     lang, len(html), bool(episode_subtitle))
        return {"status": "success", "lang": lang, "panel_count": len(t_panels)}

    return {
        "get_arc_status": get_arc_status,
        "get_recent_arcs": get_recent_arcs,
        "get_style_history": get_style_history,
        "commit_style_card": commit_style_card,
        "start_new_arc": start_new_arc,
        "end_current_arc": end_current_arc,
        "save_story_outline": save_story_outline,
        "generate_character_sheet": generate_character_sheet,
        "generate_panel_image": generate_panel_image,
        "mark_key_panel": mark_key_panel,
        "assemble_layout": assemble_layout,
        "get_cartoonist_brief": get_cartoonist_brief,
        "save_beat_sheet": save_beat_sheet,
        "get_localization_brief": get_localization_brief,
        "save_local_outline": save_local_outline,
        "assemble_localized": assemble_localized,
    }
