"""OpenAI Responses API proxy for Codex (both ChatGPT sign-in and API-key flavours).

- ChatGPT sign-in route ends in `/backend-api/codex` (forwards to `https://chatgpt.com/backend-api/codex`).
- API-key route is `/openai/v1` (forwards to `https://api.openai.com/v1`).
- Masks `instructions`, `input[]` messages, `function_call.arguments`, `function_call_output.output`,
  `custom_tool_call.input`, `custom_tool_call_output.output`, and `tools[].description`.
- Passes through `reasoning` (including `encrypted_content`) untouched.
- Refuses images, files, and unknown block/item types (fail closed).
- Restores streamed SSE text with holdback and buffers/restores tool call arguments.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .config import DaemonConfig
from .extract import (
    PLACEHOLDER_SYSTEM_NOTE,
    decode_base64_payload,
    extract_image_bytes,
    extract_pdf_bytes,
)
from .pipeline import MaskingError, MaskingPipeline
from .restore import (
    StreamingTextRestorer,
    restore_canonical_only,
    restore_text,
    restore_tool_json_string,
)
from .vault import ProjectVault, VaultManager

logger = logging.getLogger(__name__)
_CAPTURE_LOCK = threading.Lock()

# Skip hop-by-hop / framing headers; forward auth + ChatGPT/Codex headers untouched
_SKIP_REQUEST_HEADERS = frozenset({
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "accept-encoding",
})

_TEXT_PART_TYPES = frozenset({"input_text", "output_text", "text"})
_PASSTHROUGH_ITEM_TYPES = frozenset({"reasoning", "item_reference", "compaction", "web_search_call"})


def _append_capture(capture_log: Path | None, record: dict[str, Any]) -> None:
    if capture_log is None:
        return
    capture_log.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _CAPTURE_LOCK, capture_log.open("a", encoding="utf-8") as f:
        f.write(line)


def _mask_json_string_or_text(raw: str, pipeline: MaskingPipeline, vault: ProjectVault, kind: str) -> str:
    if not raw or not raw.strip():
        return raw
    try:
        parsed = json.loads(raw)
    except Exception:
        return pipeline.mask_block(raw, vault, kind=kind).masked_text  # type: ignore[arg-type]

    def _walk(obj: Any) -> Any:
        if isinstance(obj, str):
            return pipeline.mask_block(obj, vault, kind=kind).masked_text  # type: ignore[arg-type]
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        return obj

    return json.dumps(_walk(parsed), ensure_ascii=False)


def _extract_and_mask_responses_binary_part(
    part: dict[str, Any],
    pipeline: MaskingPipeline,
    vault: ProjectVault,
) -> dict[str, Any]:
    """Convert Responses ``input_file`` (PDF) or ``input_image`` into a masked ``input_text`` part.

    Masks both extracted text and any filename. Fails closed on error; never forwards binaries.
    """
    ptype = part.get("type")
    if ptype == "input_file":
        raw_fname = str(part.get("filename") or "").strip()
        masked_fname = pipeline.mask_filename(raw_fname, vault) if raw_fname else ""
        label_suffix = f": {masked_fname}" if masked_fname else ""
        fdata = part.get("file_data")
        if not isinstance(fdata, str) or not fdata.strip():
            raise MaskingError("Refused input_file without inline base64 file_data (fail-closed).")
        raw_text = extract_pdf_bytes(decode_base64_payload(fdata))
        masked = pipeline.mask_block(raw_text, vault, kind="document").masked_text
        return {"type": "input_text", "text": f"[PDF contents, text only{label_suffix}]\n\n{masked}"}

    if ptype == "input_image":
        raw_fname = str(part.get("filename") or "").strip()
        masked_fname = pipeline.mask_filename(raw_fname, vault) if raw_fname else ""
        label_suffix = f": {masked_fname}" if masked_fname else ""
        url = part.get("image_url")
        if not isinstance(url, str) or not url.strip().startswith("data:"):
            raise MaskingError("Refused input_image without inline base64 data URL (fail-closed).")
        raw_text = extract_image_bytes(decode_base64_payload(url))
        masked = pipeline.mask_block(raw_text, vault, kind="document").masked_text if raw_text else "(no text detected)"
        return {"type": "input_text", "text": f"[Image OCR, text only{label_suffix}]\n\n{masked}"}

    raise MaskingError(f"Unsupported binary Responses part type {ptype!r}.")


def _mask_message_content(content: Any, pipeline: MaskingPipeline, vault: ProjectVault, kind: str) -> Any:
    if isinstance(content, str):
        return pipeline.mask_block(content, vault, kind=kind).masked_text  # type: ignore[arg-type]
    if isinstance(content, list):
        new_parts = []
        for part in content:
            if not isinstance(part, dict):
                raise MaskingError(f"Unsupported Responses content part: {type(part).__name__}")
            ptype = part.get("type")
            if ptype in _TEXT_PART_TYPES:
                np = dict(part)
                if isinstance(part.get("text"), str):
                    np["text"] = pipeline.mask_block(part["text"], vault, kind=kind).masked_text  # type: ignore[arg-type]
                new_parts.append(np)
            elif ptype == "refusal":
                new_parts.append(part)
            elif ptype in ("input_file", "input_image"):
                new_parts.append(_extract_and_mask_responses_binary_part(part, pipeline, vault))
            else:
                raise MaskingError(
                    f"Refused unsupported Responses content part type {ptype!r}."
                )
        return new_parts
    if content is None:
        return None
    raise MaskingError(f"Unsupported message content type: {type(content).__name__}")


def mask_responses_request(
    body: dict[str, Any],
    pipeline: MaskingPipeline,
    vault: ProjectVault,
) -> dict[str, Any]:
    """Mask an OpenAI/Codex Responses API request body. Raises MaskingError on fail-closed."""
    out = dict(body)

    # 1. instructions (AGENTS.md lives here) + placeholder guidance note
    instructions = body.get("instructions")
    if isinstance(instructions, str):
        masked_inst = pipeline.mask_block(instructions, vault, kind="system").masked_text
        if PLACEHOLDER_SYSTEM_NOTE not in masked_inst:
            masked_inst = f"{masked_inst}\n\n{PLACEHOLDER_SYSTEM_NOTE}" if masked_inst else PLACEHOLDER_SYSTEM_NOTE
        out["instructions"] = masked_inst
    elif instructions is None:
        out["instructions"] = PLACEHOLDER_SYSTEM_NOTE
    else:
        raise MaskingError(f"Unsupported instructions type: {type(instructions).__name__}")

    # 2. input
    inp = body.get("input")
    if isinstance(inp, str):
        out["input"] = pipeline.mask_block(inp, vault, kind="prompt").masked_text
    elif isinstance(inp, list):
        new_items = []
        for item in inp:
            if not isinstance(item, dict):
                raise MaskingError(f"Unsupported Responses input item: {type(item).__name__}")
            itype = item.get("type")
            if itype == "message" or (itype is None and "role" in item and "content" in item):
                ni = dict(item)
                # Codex also sends runtime instructions as developer/system messages.
                kind = "system" if item.get("role") in ("developer", "system") else "prompt"
                ni["content"] = _mask_message_content(item.get("content"), pipeline, vault, kind)
                new_items.append(ni)
            elif itype == "function_call":
                ni = dict(item)
                if isinstance(item.get("arguments"), str):
                    ni["arguments"] = _mask_json_string_or_text(
                        item["arguments"], pipeline, vault, "tool_input"
                    )
                new_items.append(ni)
            elif itype == "function_call_output":
                ni = dict(item)
                ni["output"] = _mask_message_content(item.get("output"), pipeline, vault, "tool_result")
                new_items.append(ni)
            elif itype == "custom_tool_call":
                ni = dict(item)
                if isinstance(item.get("input"), str):
                    ni["input"] = _mask_json_string_or_text(item["input"], pipeline, vault, "tool_input")
                new_items.append(ni)
            elif itype == "custom_tool_call_output":
                ni = dict(item)
                ni["output"] = _mask_message_content(item.get("output"), pipeline, vault, "tool_result")
                new_items.append(ni)
            elif itype == "additional_tools":
                ni = dict(item)
                if isinstance(item.get("tools"), list):
                    ni["tools"] = [
                        pipeline.mask_tool_schema(t, vault) if isinstance(t, dict) else t
                        for t in item["tools"]
                    ]
                new_items.append(ni)
            elif itype in _PASSTHROUGH_ITEM_TYPES:
                # reasoning.encrypted_content etc. pass through untouched
                new_items.append(item)
            else:
                raise MaskingError(
                    f"Refused unsupported Responses input item type {itype!r}."
                )
        out["input"] = new_items
    elif inp is not None:
        raise MaskingError(f"Unsupported Responses input type: {type(inp).__name__}")

    # 3. tools descriptions and parameter schemas (tiers 0+1 only)
    tools = body.get("tools")
    if isinstance(tools, list):
        out["tools"] = [
            pipeline.mask_tool_schema(tool, vault) if isinstance(tool, dict) else tool
            for tool in tools
        ]

    return out


def _restore_output_item(item: dict[str, Any], vault: ProjectVault) -> dict[str, Any]:
    entities = vault.entities
    if not entities or not isinstance(item, dict):
        return item
    itype = item.get("type")
    if itype == "reasoning":
        return item
    out = dict(item)
    if itype == "message" and isinstance(item.get("content"), list):
        new_parts = []
        for part in item["content"]:
            if isinstance(part, dict) and part.get("type") in _TEXT_PART_TYPES and isinstance(part.get("text"), str):
                raw_masked = part["text"]
                restored = restore_text(raw_masked, entities).text
                vault.record_restored(restored, raw_masked)
                new_parts.append(dict(part, text=restored))
            else:
                new_parts.append(part)
        out["content"] = new_parts
    elif itype == "function_call" and isinstance(item.get("arguments"), str):
        raw_masked = item["arguments"]
        restored = restore_tool_json_string(raw_masked, entities)
        vault.record_restored(restored, raw_masked)
        out["arguments"] = restored
    elif itype == "custom_tool_call" and isinstance(item.get("input"), str):
        raw_masked = item["input"]
        restored = restore_canonical_only(raw_masked, entities)
        vault.record_restored(restored, raw_masked)
        out["input"] = restored
    return out


def restore_responses_json(data: dict[str, Any], vault: ProjectVault) -> dict[str, Any]:
    if not isinstance(data, dict) or not vault.entities:
        return data
    out = dict(data)
    if isinstance(data.get("output"), list):
        out["output"] = [_restore_output_item(it, vault) for it in data["output"]]
    if isinstance(data.get("output_text"), str):
        raw_masked = data["output_text"]
        restored = restore_text(raw_masked, vault.entities).text
        vault.record_restored(restored, raw_masked)
        out["output_text"] = restored
    return out


def _format_sse(event_name: str | None, payload: dict[str, Any]) -> bytes:
    ev_name = event_name or payload.get("type")
    lines = []
    if ev_name:
        lines.append(f"event: {ev_name}")
    lines.append(f"data: {json.dumps(payload, ensure_ascii=False)}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


async def _iter_sse_frames(byte_stream: AsyncIterator[bytes]) -> AsyncIterator[str]:
    buf = ""
    async for chunk in byte_stream:
        buf += chunk.decode("utf-8", errors="replace").replace("\r\n", "\n")
        while "\n\n" in buf:
            frame, buf = buf.split("\n\n", 1)
            if frame.strip():
                yield frame
    if buf.strip():
        yield buf


async def restore_responses_sse_stream(
    byte_stream: AsyncIterator[bytes],
    vault: ProjectVault,
) -> AsyncIterator[bytes]:
    """Restore streamed OpenAI/Codex Responses SSE events with holdback and tool-call buffering."""
    entities = vault.entities
    text_restorers: dict[tuple[Any, Any], StreamingTextRestorer] = {}
    fn_buffers: dict[tuple[Any, Any], list[str]] = {}
    custom_buffers: dict[tuple[Any, Any], list[str]] = {}

    async for frame in _iter_sse_frames(byte_stream):
        event_name: str | None = None
        data_lines: list[str] = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))

        if not data_lines:
            yield (frame + "\n\n").encode("utf-8")
            continue

        raw_data = "\n".join(data_lines)
        if raw_data.strip() == "[DONE]":
            yield (frame + "\n\n").encode("utf-8")
            continue

        try:
            ev = json.loads(raw_data)
        except Exception:
            yield (frame + "\n\n").encode("utf-8")
            continue

        ev_type = ev.get("type") or event_name

        if ev_type == "response.output_text.delta":
            key = (ev.get("output_index", 0), ev.get("content_index", 0))
            restorer = text_restorers.setdefault(key, StreamingTextRestorer(entities))
            emitted = restorer.feed(str(ev.get("delta", "")))
            if emitted:
                yield _format_sse(event_name, dict(ev, delta=emitted))
            continue

        if ev_type == "response.output_text.done":
            key = (ev.get("output_index", 0), ev.get("content_index", 0))
            restorer = text_restorers.pop(key, None)
            if restorer is not None:
                rem = restorer.flush()
                if rem:
                    yield _format_sse(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": ev.get("item_id"),
                            "output_index": ev.get("output_index", 0),
                            "content_index": ev.get("content_index", 0),
                            "delta": rem,
                        },
                    )
                vault.record_restored(restorer.full_restored, restorer.full_masked)
            if isinstance(ev.get("text"), str):
                raw_masked = ev["text"]
                restored_full = restore_text(raw_masked, entities).text
                vault.record_restored(restored_full, raw_masked)
                ev = dict(ev, text=restored_full)
            yield _format_sse(event_name, ev)
            continue

        if ev_type == "response.function_call_arguments.delta":
            key = (ev.get("output_index", 0), ev.get("item_id"))
            fn_buffers.setdefault(key, []).append(str(ev.get("delta", "")))
            continue

        if ev_type == "response.function_call_arguments.done":
            key = (ev.get("output_index", 0), ev.get("item_id"))
            parts = fn_buffers.pop(key, [])
            raw_args = ev.get("arguments") if isinstance(ev.get("arguments"), str) else "".join(parts)
            restored_args = restore_tool_json_string(raw_args, entities)
            vault.record_restored(restored_args, raw_args)
            if restored_args:
                yield _format_sse(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": ev.get("item_id"),
                        "output_index": ev.get("output_index", 0),
                        "delta": restored_args,
                    },
                )
            ev = dict(ev, arguments=restored_args)
            yield _format_sse(event_name, ev)
            continue

        if ev_type == "response.custom_tool_call_input.delta":
            key = (ev.get("output_index", 0), ev.get("item_id"))
            custom_buffers.setdefault(key, []).append(str(ev.get("delta", "")))
            continue

        if ev_type == "response.custom_tool_call_input.done":
            key = (ev.get("output_index", 0), ev.get("item_id"))
            parts = custom_buffers.pop(key, [])
            raw_inp = ev.get("input") if isinstance(ev.get("input"), str) else "".join(parts)
            restored_inp = restore_canonical_only(raw_inp, entities)
            vault.record_restored(restored_inp, raw_inp)
            if restored_inp:
                yield _format_sse(
                    "response.custom_tool_call_input.delta",
                    {
                        "type": "response.custom_tool_call_input.delta",
                        "item_id": ev.get("item_id"),
                        "output_index": ev.get("output_index", 0),
                        "delta": restored_inp,
                    },
                )
            ev = dict(ev, input=restored_inp)
            yield _format_sse(event_name, ev)
            continue

        if ev_type == "response.content_part.done":
            key = (ev.get("output_index", 0), ev.get("content_index", 0))
            restorer = text_restorers.pop(key, None)
            if restorer is not None:
                rem = restorer.flush()
                if rem:
                    yield _format_sse(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": ev.get("item_id"),
                            "output_index": ev.get("output_index", 0),
                            "content_index": ev.get("content_index", 0),
                            "delta": rem,
                        },
                    )
                vault.record_restored(restorer.full_restored, restorer.full_masked)
            part = ev.get("part")
            if isinstance(part, dict) and part.get("type") in _TEXT_PART_TYPES and isinstance(part.get("text"), str):
                raw_masked = part["text"]
                restored_full = restore_text(raw_masked, entities).text
                vault.record_restored(restored_full, raw_masked)
                ev = dict(ev, part=dict(part, text=restored_full))
            yield _format_sse(event_name, ev)
            continue

        if ev_type == "response.output_item.done" and isinstance(ev.get("item"), dict):
            out_idx = ev.get("output_index", 0)
            for key in [k for k in list(text_restorers) if k[0] == out_idx]:
                restorer = text_restorers.pop(key)
                rem = restorer.flush()
                if rem:
                    yield _format_sse(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": ev["item"].get("id"),
                            "output_index": key[0],
                            "content_index": key[1],
                            "delta": rem,
                        },
                    )
                vault.record_restored(restorer.full_restored, restorer.full_masked)
            ev = dict(ev, item=_restore_output_item(ev["item"], vault))
            yield _format_sse(event_name, ev)
            continue

        if ev_type in ("response.completed", "response.done") and isinstance(ev.get("response"), dict):
            for key in list(text_restorers):
                restorer = text_restorers.pop(key)
                rem = restorer.flush()
                if rem:
                    yield _format_sse(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "output_index": key[0],
                            "content_index": key[1],
                            "delta": rem,
                        },
                    )
                vault.record_restored(restorer.full_restored, restorer.full_masked)
            ev = dict(ev, response=restore_responses_json(ev["response"], vault))
            yield _format_sse(event_name, ev)
            continue

        yield _format_sse(event_name, ev)


async def handle_openai_proxy(
    request: Request,
    path: str,
    *,
    upstream_base: str,
    provider_label: str,
    project_id: str | None,
    config: DaemonConfig,
    vaults: VaultManager,
    pipeline: MaskingPipeline,
) -> Response:
    """FastAPI handler for Codex (ChatGPT backend-api/codex) and OpenAI (/openai/v1) Responses routes."""
    norm_path = "/" + path.lstrip("/")
    upstream_url = upstream_base.rstrip("/") + norm_path
    if request.url.query:
        upstream_url += "?" + request.url.query

    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _SKIP_REQUEST_HEADERS
    }

    # Non-POST requests (e.g. GET /models) pass through untouched with auth headers
    if request.method != "POST":
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                r = await client.request(request.method, upstream_url, headers=fwd_headers)
            except Exception as exc:
                return JSONResponse(
                    {"error": {"message": f"Galerna Anon upstream connection failed: {exc}"}},
                    status_code=502,
                )
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )

    raw_body = await request.body()
    try:
        body = json.loads(raw_body) if raw_body else {}
    except Exception as exc:
        return JSONResponse(
            {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
            status_code=400,
        )

    session_id = request.headers.get("session_id") or request.headers.get("x-codex-session-id")
    vault = vaults.resolve_vault(project_id=project_id, session_id=session_id)

    # Mask Responses payload (fail closed on any error)
    try:
        generation = vault.generation
        masked_body = mask_responses_request(body, pipeline, vault)
        # Values learned from a later block (e.g. a document) must also be masked in earlier
        # blocks of this same request: re-run; every block is now a cache hit that gets re-swept.
        for _ in range(3):
            if vault.generation == generation:
                break
            generation = vault.generation
            masked_body = mask_responses_request(body, pipeline, vault)
    except MaskingError as exc:
        logger.warning("OpenAI/Codex proxy fail-closed: %s", exc)
        return JSONResponse(
            {
                "error": {
                    "type": "galerna_anon_blocked",
                    "message": f"Galerna Anon blocked request (fail-closed): {exc}",
                }
            },
            status_code=422,
        )
    except Exception as exc:
        logger.exception("Unexpected masking error in OpenAI/Codex proxy")
        return JSONResponse(
            {
                "error": {
                    "type": "galerna_anon_error",
                    "message": f"Galerna Anon internal masking error (fail-closed): {exc}",
                }
            },
            status_code=503,
        )

    _append_capture(
        config.capture_log,
        {
            "provider": provider_label,
            "path": norm_path,
            "project_id": vault.project_id,
            "body": masked_body,
        },
    )

    fwd_headers["content-type"] = "application/json"
    payload_bytes = json.dumps(masked_body, ensure_ascii=False).encode("utf-8")

    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0))
    try:
        req = client.build_request("POST", upstream_url, headers=fwd_headers, content=payload_bytes)
        upstream_resp = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        return JSONResponse(
            {"error": {"message": f"Galerna Anon upstream connection failed: {exc}"}},
            status_code=502,
        )

    ctype = upstream_resp.headers.get("content-type", "")
    status = upstream_resp.status_code

    # chatgpt.com/backend-api/codex/responses can stream SSE without a text/event-stream header
    if status == 200 and ("text/event-stream" in ctype or bool(body.get("stream"))):
        async def _stream_gen() -> AsyncIterator[bytes]:
            try:
                async for out_chunk in restore_responses_sse_stream(upstream_resp.aiter_bytes(), vault):
                    yield out_chunk
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        return StreamingResponse(_stream_gen(), status_code=status, media_type="text/event-stream")

    try:
        raw_resp = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()
        await client.aclose()

    if status == 200 and "application/json" in ctype:
        try:
            resp_json = json.loads(raw_resp)
            restored_json = restore_responses_json(resp_json, vault)
            return JSONResponse(restored_json, status_code=status)
        except Exception:
            pass

    return Response(content=raw_resp, status_code=status, media_type=ctype or "application/json")
