import asyncio
import base64
import os
import struct
import zlib
from collections import OrderedDict
from io import BytesIO
from typing import Optional

import httpx
from openai import AsyncAzureOpenAI
from agents import generation_span

from ComicBook.azurestorage import upload_image_bytes_to_blob, save_photo_to_blob

_client: Optional[AsyncAzureOpenAI] = None


class ContentModerationError(Exception):
    """The image API rejected the PROMPT via its content-safety system (HTTP 400,
    code 'moderation_blocked'). Unlike a transient/gateway error, retrying the SAME prompt
    — or falling back to prompt-only generation — fails identically, because the prompt
    content itself is the problem. Callers must REWRITE the prompt and retry."""


def _is_moderation_block(exc: Exception) -> bool:
    """True if ``exc`` is an image content-safety rejection (so callers can request a prompt
    rewrite instead of treating it as a transient failure or a dead service)."""
    if getattr(exc, "code", None) == "moderation_blocked":
        return True
    text = str(exc).lower()
    return "moderation_blocked" in text or "rejected by the safety system" in text


_DALLE3_SIZES = {"wide": "1792x1024", "tall": "1024x1792", "square": "1024x1024"}
_GPT_IMAGE_SIZES = {"wide": "1536x1024", "tall": "1024x1536", "square": "1024x1024"}


# No time limit on image generation: gpt-image edits/generations are slow (and slower under load).
# Default to the gunicorn request budget (1h) instead of the SDK's 600s so a slow-but-successful
# panel is never cut off; override with COMICBOOK_IMAGE_TIMEOUT.
_IMAGE_TIMEOUT = float(os.environ.get("COMICBOOK_IMAGE_TIMEOUT", "3600"))


def _get_client() -> AsyncAzureOpenAI:
    global _client
    if _client is None:
        _client = AsyncAzureOpenAI(
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT_DALLE"],
            api_key=os.environ["AZURE_OPENAI_API_KEY_DALLE"],
            timeout=_IMAGE_TIMEOUT,
        )
    return _client


async def _call_with_retries(make_coro, attempts: int, label: str):
    """Run an image API call with a few retries on transient failures (e.g. gateway 500/timeout)."""
    delay = 2.0
    last_exc: Optional[Exception] = None
    for i in range(1, attempts + 1):
        try:
            return await make_coro()
        except Exception as exc:
            if _is_moderation_block(exc):
                # A content-safety rejection won't change on retry — surface it distinctly so
                # the caller rewrites the prompt instead of burning retries/fallbacks on it.
                raise ContentModerationError(str(exc)) from exc
            last_exc = exc
            print(f"[ComicBook:getimage] {label} attempt {i}/{attempts} failed: {str(exc)[:180]}")
            if i < attempts:
                await asyncio.sleep(delay)
                delay *= 2
    raise last_exc


def _solid_png_bytes(rgb=(214, 214, 210), w: int = 32, h: int = 32) -> bytes:
    """Build a tiny solid-color PNG with the stdlib only (no Pillow). Stretched by the panel CSS
    (object-fit: cover) it renders as a flat placeholder tile."""
    row = b"\x00" + bytes(rgb) * w          # filter byte 0 + RGB pixels
    raw = row * h
    def _chunk(typ: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)   # 8-bit, color type 2 (RGB)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b""))


_placeholder_url_cache: Optional[str] = None


async def make_placeholder_image_url() -> str:
    """Return a blob URL for a neutral placeholder tile (uploaded once per process). Used when the
    image service is unavailable so a panel still renders and the run completes instead of hanging."""
    global _placeholder_url_cache
    if _placeholder_url_cache is None:
        _placeholder_url_cache = await asyncio.to_thread(upload_image_bytes_to_blob, _solid_png_bytes())
    return _placeholder_url_cache


# Transient failures (connection reset, gateway 5xx, timeout) are retried with backoff; a
# moderation block raises immediately from inside _call_with_retries and never burns an attempt.
# This used to be 1 — i.e. no retries at all — so a single momentary network blip counted as a
# hard failure, and two of them tripped the run's circuit breaker and rendered every remaining
# panel as a grey placeholder. Cheap insurance against a whole episode of blank art.
_IMAGE_ATTEMPTS = max(1, int(os.environ.get("COMICBOOK_IMAGE_ATTEMPTS", "3")))


def _get_model() -> str:
    return os.environ.get("AZURE_OPENAI_MODEL_DALLE", "gpt-image-1")


def _resolve_size(size: str) -> str:
    model = _get_model()
    size_map = _DALLE3_SIZES if model == "dall-e-3" else _GPT_IMAGE_SIZES
    return size_map.get(size, "1024x1024")


# Quality tiers above "high" exist only on gpt-image-2.5. Measured on this resource
# (2026-09-23): gpt-image-2.5-sunburst renders "xhigh" and "max", while gpt-image-2 rejects them
# with a clear 400 ("does not support quality 'xhigh'"). Do not trust 2.5's OWN error text here:
# its 400 for an invalid value still lists only 'low', 'medium', 'high' and 'auto'.
_EXTENDED_QUALITY_MODELS = ("gpt-image-2.5",)


def _supports_extended_quality(model: str) -> bool:
    return any(prefix in (model or "").lower() for prefix in _EXTENDED_QUALITY_MODELS)


def _resolve_quality(quality: str) -> str:
    """Map a shared quality level to the model-specific parameter value.

    gpt-image-2.5  accepts: "low", "medium", "high", "xhigh", "max", "auto"
    gpt-image-1/2  accepts: "low", "medium", "high", "auto"
    dall-e-3       accepts: "standard", "hd"

    An extended tier asked of a model without it falls back to "high", never to the generic
    "medium": the old catch-all turned COMICBOOK_PANEL_QUALITY=xhigh into medium — a visible
    step DOWN from the "high" default, where texture collapses into one smooth surface.
    """
    model = _get_model()
    q = (quality or "").strip().lower()
    if model == "dall-e-3":
        return "hd" if q in ("high", "xhigh", "max") else "standard"
    if q in ("xhigh", "max"):
        return q if _supports_extended_quality(model) else "high"
    return q if q in ("low", "medium", "high", "auto") else "medium"


# The character sheet and the last panels are references for every new panel and the base of three
# lettered versions, so one episode used to download the same 2.7 MB files about 70 times.
# A file name is never used twice, so a copy can't go stale.
_FETCHED: "OrderedDict[str, bytes]" = OrderedDict()
_FETCHED_MAX = 24


async def _download_image_bytes(url: str) -> Optional[bytes]:
    if not url:
        return None
    if url in _FETCHED:
        _FETCHED.move_to_end(url)
        return _FETCHED[url]
    try:
        async with httpx.AsyncClient() as http:
            resp = await http.get(url, timeout=30)
            resp.raise_for_status()
            _FETCHED[url] = resp.content
            while len(_FETCHED) > _FETCHED_MAX:
                _FETCHED.popitem(last=False)
            return resp.content
    except Exception as exc:
        print(f"[ComicBook:getimage] Download failed: {exc}")
        return None


def _upload_result(result) -> str:
    model = _get_model()
    if model != "dall-e-3":
        image_base64 = result.data[0].b64_json
        image_bytes = base64.b64decode(image_base64)
        return upload_image_bytes_to_blob(image_bytes)
    image_url = result.data[0].url
    return save_photo_to_blob(image_url)


# ---------------------------------------------------------------------------
# Trace spans for the image-model calls
# ---------------------------------------------------------------------------
# images.generate / images.edit are raw REST calls to gpt-image, not chat/response calls, so
# neither the Agents SDK nor wrap_openai spans them — the trace shows the tool call but nothing
# about the model that produced the panel. We wrap each call in a generation_span, which
# OpenAIAgentsTracingProcessor renders as an "llm" run (model + prompt in, image URL out). It is a
# no-op when there is no active trace, so these helpers are always safe to call.

def _image_gen_span(operation: str, model: str, size: str, quality: str, references: int = 0):
    return generation_span(
        model=model,
        model_config={
            "operation": operation,
            "size": size,
            "quality": quality,
            "references": references,
        },
    )


def _set_span_input(span, prompt: str) -> None:
    try:
        span.span_data.input = [{"role": "user", "content": prompt}]
    except Exception:
        pass


def _set_span_output(span, url: str) -> None:
    try:
        span.span_data.output = [{"role": "assistant", "content": url}]
    except Exception:
        pass


async def create_image(prompt: str, size: str = "square", quality: str = "medium") -> str:
    """Generate an image from a text prompt. Returns the blob URL."""
    model = _get_model()

    async def _gen():
        with _image_gen_span("generate", model, _resolve_size(size), _resolve_quality(quality)) as span:
            _set_span_input(span, prompt)
            result = await _get_client().images.generate(
                model=model,
                prompt=prompt,
                size=_resolve_size(size),
                quality=_resolve_quality(quality),
            )
            url = await asyncio.to_thread(_upload_result, result)
            _set_span_output(span, url)
            return url

    return await _call_with_retries(_gen, attempts=_IMAGE_ATTEMPTS, label="generate")


async def create_image_with_reference(prompt: str, reference_url: str, size: str = "square", quality: str = "medium") -> str:
    """Generate an image using a text prompt and a reference image for style/character consistency.

    Falls back to prompt-only generation if the (slower) edits endpoint fails, so a panel
    always renders even when the image gateway times out on reference edits.
    """
    model = _get_model()
    reference_bytes = await _download_image_bytes(reference_url)
    if not reference_bytes or model == "dall-e-3":
        return await create_image(prompt, size, quality)

    async def _edit():
        with _image_gen_span("edit", model, _resolve_size(size), _resolve_quality(quality), references=1) as span:
            _set_span_input(span, prompt)
            ref = BytesIO(reference_bytes)
            ref.name = "reference.png"
            result = await _get_client().images.edit(
                model=model,
                prompt=prompt,
                size=_resolve_size(size),
                quality=_resolve_quality(quality),
                image=ref,
            )
            url = await asyncio.to_thread(_upload_result, result)
            _set_span_output(span, url)
            return url

    try:
        return await _call_with_retries(_edit, attempts=_IMAGE_ATTEMPTS, label="edit(1 ref)")
    except ContentModerationError:
        raise  # prompt content is the problem; prompt-only fallback would be blocked too
    except Exception as exc:
        print(f"[ComicBook:getimage] edit failed, falling back to prompt-only generate: {str(exc)[:180]}")
        return await create_image(prompt, size, quality)


async def letter_image(reference_url: str, prompt: str, size: str = "square",
                       quality: str = "high", finish=None) -> Optional[str]:
    """Draw lettering onto an EXISTING panel and return the new blob URL, or None.

    Deliberately unlike `create_image_with_reference`: that one falls back to a prompt-only
    generate when the edit fails, which here would be catastrophic. The prompt describes
    balloons and dialogue, not a scene, so a fallback would throw the panel's artwork away and
    draw something else entirely. Lettering is an enhancement, so every failure path returns
    None and the caller keeps the original art plus the HTML overlay.

    `finish(lettered, base)` may return a changed picture (the balloon numbers) before it is
    stored. Whatever goes wrong in there, the lettered panel is kept as it came.
    """
    model = _get_model()
    if model == "dall-e-3":
        return None
    reference_bytes = await _download_image_bytes(reference_url)
    if not reference_bytes:
        return None

    async def _edit():
        with _image_gen_span("letter", model, _resolve_size(size), _resolve_quality(quality),
                             references=1) as span:
            _set_span_input(span, prompt)
            ref = BytesIO(reference_bytes)
            ref.name = "panel.png"
            result = await _get_client().images.edit(
                model=model,
                prompt=prompt,
                size=_resolve_size(size),
                quality=_resolve_quality(quality),
                image=ref,
            )
            data = base64.b64decode(result.data[0].b64_json)
            if finish:
                try:
                    data = await finish(data, reference_bytes) or data
                except Exception as exc:
                    print(f"[ComicBook:getimage] lettered panel kept without numbers: {str(exc)[:180]}")
            url = await asyncio.to_thread(upload_image_bytes_to_blob, data)
            _set_span_output(span, url)
            return url

    try:
        return await _call_with_retries(_edit, attempts=_IMAGE_ATTEMPTS, label="letter")
    except ContentModerationError:
        print("[ComicBook:getimage] lettering blocked by content safety; keeping the plain panel")
        return None
    except Exception as exc:
        print(f"[ComicBook:getimage] lettering failed, keeping the plain panel: {str(exc)[:180]}")
        return None


async def create_image_with_references(
    prompt: str,
    image_urls: list[str],
    size: str = "square",
    quality: str = "medium",
) -> str:
    """Generate an image using a text prompt and multiple reference images (up to 16).

    The first image should be the character sheet; subsequent ones can be previous
    panels, key frames from earlier episodes, etc.  Falls back to prompt-only generation
    when no images download or the edits endpoint fails — so a panel always renders.
    """
    model = _get_model()

    if model == "dall-e-3":
        first = image_urls[0] if image_urls else ""
        return await create_image_with_reference(prompt, first, size, quality)

    downloads = await asyncio.gather(
        *[_download_image_bytes(u) for u in image_urls[:16]]
    )
    ref_bytes = [d for d in downloads if d]
    if not ref_bytes:
        return await create_image(prompt, size, quality)

    async def _edit():
        with _image_gen_span("edit", model, _resolve_size(size), _resolve_quality(quality), references=len(ref_bytes)) as span:
            _set_span_input(span, prompt)
            files = []
            for idx, data in enumerate(ref_bytes):
                f = BytesIO(data)
                f.name = f"ref_{idx}.png"
                files.append(f)
            result = await _get_client().images.edit(
                model=model,
                prompt=prompt,
                size=_resolve_size(size),
                quality=_resolve_quality(quality),
                image=files if len(files) > 1 else files[0],
            )
            url = await asyncio.to_thread(_upload_result, result)
            _set_span_output(span, url)
            return url

    try:
        return await _call_with_retries(_edit, attempts=_IMAGE_ATTEMPTS, label=f"edit({len(ref_bytes)} refs)")
    except ContentModerationError:
        raise  # prompt content is the problem; prompt-only fallback would be blocked too
    except Exception as exc:
        print(f"[ComicBook:getimage] multi-ref edit failed, falling back to prompt-only generate: {str(exc)[:180]}")
        return await create_image(prompt, size, quality)
