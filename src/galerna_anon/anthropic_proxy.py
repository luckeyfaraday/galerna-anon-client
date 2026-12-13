"""Anthropic Messages API proxy: request masking, SSE streaming restore with holdback,
tool_use input restore, OAuth header passthrough, and fail-closed error handling."""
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
    restore_json_leaves,
    restore_text,
    restore_tool_json_string,
)
from .vault import ProjectVault, VaultManager

logger = logging.getLogger(__name__)

_CAPTURE_LOCK = threading.Lock()

# Headers forwarded untouched (includes OAuth Authorization + anthropic-beta + x-api-key)
_FORWARD_REQUEST_HEADERS = frozenset({
    "authorization",
    "x-api-key",
    "anthropic-version",
    "anthropic-beta",
    "anthropic-dangerous-direct-browser-access",
    "content-type",
    "accept",
    "user-agent",
    "x-app",
    "x-claude-code-session-id",
    "x-stainless-lang",
    "x-stainless-package-version",
    "x-stainless-os",
    "x-stainless-arch",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
})

_ALLOWED_PASSTHROUGH_BLOCKS = frozenset({"thinking", "redacted_thinking", "tool_reference"})
_BINARY_BLOCK_TYPES = frozenset({"image", "document"})
_SKIP_RECURSIVE_KEYS = frozenset({"type", "cache_control"})

# Claude Code OAuth protocol headers that contain no user data and must stay verbatim for OAuth billing.
_CLAUDE_CODE_IDENTITY_EXACT = frozenset({
    "You are Claude Code, Anthropic's official CLI for Claude.",
    "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
})


def _is_claude_code_protocol_header(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("x-anthropic-billing-header:") and "\n" not in stripped:
        return True
    if stripped in _CLAUDE_CODE_IDENTITY_EXACT:
        return True
    return False


def _append_capture(capture_log: Path | None, record: dict[str, Any]) -> None:
    if capture_log is None:
        return
    capture_log.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _CAPTURE_LOCK, capture_log.open("a", encoding="utf-8") as f:
        f.write(line)


def extract_anthropic_session_id(body: dict[str, Any]) -> str | None:
    meta = body.get("metadata")
    if not isinstance(meta, dict):
        return None
    user_id = meta.get("user_id")
    if not isinstance(user_id, str) or not user_id:
        return None
    if user_id.startswith("{"):
        try:
            parsed = json.loads(user_id)
            if isinstance(parsed, dict) and isinstance(parsed.get("session_id"), str):
                return parsed["session_id"]
        except Exception:
            pass
    return user_id


def _mask_json_leaves(obj: Any, pipeline: MaskingPipeline, vault: ProjectVault, kind: str) -> Any:
    if isinstance(obj, str):
        return pipeline.mask_block(obj, vault, kind=kind).masked_text  # type: ignore[arg-type]
    if isinstance(obj, list):
        return [_mask_json_leaves(item, pipeline, vault, kind) for item in obj]
    if isinstance(obj, dict):
        return {k: _mask_json_leaves(v, pipeline, vault, kind) for k, v in obj.items()}
    return obj


def _assert_no_binary_content(obj: Any) -> None:
    """Fail closed if a block contains base64 images, PDFs, or document payloads."""
    if isinstance(obj, list):
        for item in obj:
            _assert_no_binary_content(item)
    elif isinstance(obj, dict):
        btype = obj.get("type")
        if btype in _BINARY_BLOCK_TYPES:
            raise MaskingError(
                f"Refused binary content block type {btype!r} (images and PDFs/documents are blocked in v1)."
            )
        src = obj.get("source")
        if isinstance(src, dict) and src.get("type") == "base64":
            mtype = str(src.get("media_type", "")).lower()
            if mtype.startswith("image/") or mtype == "application/pdf" or "data" in src:
                raise MaskingError(
                    f"Refused base64 binary payload (media_type={mtype!r}) in content block."
                )
        for v in obj.values():
            _assert_no_binary_content(v)


def _mask_unknown_block(obj: Any, pipeline: MaskingPipeline, vault: ProjectVault, kind: str) -> Any:
    """Recursively mask every string leaf in an unknown non-binary block, preserving protocol keys."""
    _assert_no_binary_content(obj)
    if isinstance(obj, str):
        return pipeline.mask_block(obj, vault, kind=kind).masked_text  # type: ignore[arg-type]
    if isinstance(obj, list):
        return [_mask_unknown_block(item, pipeline, vault, kind) for item in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _SKIP_RECURSIVE_KEYS:
                out[k] = v
            else:
                out[k] = _mask_unknown_block(v, pipeline, vault, kind)
        return out
    return obj


def _mask_tool_addition_block(block: dict[str, Any], pipeline: MaskingPipeline, vault: ProjectVault) -> dict[str, Any]:
    """Mask all prose string leaves inside a Claude Code `tool_addition` block (tiers 0+1)."""
    _assert_no_binary_content(block)
    nb = dict(block)
    if "tool" in block:
        nb["tool"] = pipeline.mask_tool_schema(block["tool"], vault)
    return nb


def _extract_and_mask_binary_block(
    block: dict[str, Any],
    pipeline: MaskingPipeline,
    vault: ProjectVault,
) -> dict[str, Any]:
    """Convert an Anthropic ``document`` (PDF) or ``image`` block into a masked text block.

    Masks both the extracted text and any filename/title. Fails closed on error; never forwards binaries.
    """
    btype = block.get("type")
    src = block.get("source")
    if not isinstance(src, dict):
        raise MaskingError(f"Refused {btype!r} block without a valid source object.")

    src_type = src.get("type")
    raw_title = str(block.get("title") or block.get("filename") or "").strip()
    masked_title = pipeline.mask_filename(raw_title, vault) if raw_title else ""
    label_suffix = f": {masked_title}" if masked_title else ""

    if btype == "document":
        if src_type == "text" and isinstance(src.get("data"), str):
            raw_text = src["data"]
        elif src_type == "base64" and isinstance(src.get("data"), str):
            mtype = str(src.get("media_type", "")).lower()
            if mtype and mtype != "application/pdf":
                raise MaskingError(f"Unsupported binary document media_type {mtype!r} (only PDF supported).")
            raw_text = extract_pdf_bytes(decode_base64_payload(src["data"]))
        else:
            raise MaskingError(f"Unsupported document source type {src_type!r} (fail-closed).")
        masked = pipeline.mask_block(raw_text, vault, kind="document").masked_text
        return {"type": "text", "text": f"[PDF contents, text only{label_suffix}]\n\n{masked}"}

    if btype == "image":
        if src_type != "base64" or not isinstance(src.get("data"), str):
            raise MaskingError(f"Unsupported image source type {src_type!r} (only base64 images supported locally).")
        raw_text = extract_image_bytes(decode_base64_payload(src["data"]))
        masked = pipeline.mask_block(raw_text, vault, kind="document").masked_text if raw_text else "(no text detected)"
        return {"type": "text", "text": f"[Image OCR, text only{label_suffix}]\n\n{masked}"}

    raise MaskingError(f"Unsupported binary block type {btype!r}.")


def mask_anthropic_request(
    body: dict[str, Any],
    pipeline: MaskingPipeline,
    vault: ProjectVault,
) -> dict[str, Any]:
    """Mask an Anthropic Messages request body in place (returning a new dict).

    Raises MaskingError on image/document blocks, unknown block types, or any masking failure.
    """
    out = dict(body)

    # 1. System prompt (+ placeholder guidance note, preserving Claude Code OAuth identity block)
    system = body.get("system")
    if isinstance(system, str):
        masked_sys = pipeline.mask_block(system, vault, kind="system").masked_text
        if PLACEHOLDER_SYSTEM_NOTE not in masked_sys:
            masked_sys = f"{masked_sys}\n\n{PLACEHOLDER_SYSTEM_NOTE}" if masked_sys else PLACEHOLDER_SYSTEM_NOTE
        out["system"] = masked_sys
    elif isinstance(system, list):
        new_sys = []
        has_note = False
        for item in system:
            if not isinstance(item, dict):
                raise MaskingError(f"Unsupported system block type: {type(item).__name__}")
            btype = item.get("type")
            if btype in _BINARY_BLOCK_TYPES:
                new_sys.append(_extract_and_mask_binary_block(item, pipeline, vault))
            elif btype == "text":
                new_item = dict(item)
                if isinstance(item.get("text"), str) and not _is_claude_code_protocol_header(item["text"]):
                    new_item["text"] = pipeline.mask_block(item["text"], vault, kind="system").masked_text
                if isinstance(new_item.get("text"), str) and PLACEHOLDER_SYSTEM_NOTE in new_item["text"]:
                    has_note = True
                new_sys.append(new_item)
            else:
                new_sys.append(_mask_unknown_block(item, pipeline, vault, "system"))
        if not has_note:
            new_sys.append({"type": "text", "text": PLACEHOLDER_SYSTEM_NOTE})
        out["system"] = new_sys
    elif system is None:
        out["system"] = PLACEHOLDER_SYSTEM_NOTE
    else:
        raise MaskingError(f"Unsupported system field type: {type(system).__name__}")

    # 2. Messages
    messages = body.get("messages")
    if isinstance(messages, list):
        new_msgs = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise MaskingError("Invalid message object in messages[]")
            new_msg = dict(msg)
            content = msg.get("content")
            if isinstance(content, str):
                new_msg["content"] = pipeline.mask_block(content, vault, kind="prompt").masked_text
            elif isinstance(content, list):
                new_blocks = []
                for block in content:
                    if not isinstance(block, dict):
                        raise MaskingError(f"Unsupported content block: {type(block).__name__}")
                    btype = block.get("type")
                    if btype == "text":
                        nb = dict(block)
                        if isinstance(block.get("text"), str):
                            nb["text"] = pipeline.mask_block(block["text"], vault, kind="prompt").masked_text
                        new_blocks.append(nb)
                    elif btype == "tool_result":
                        nb = dict(block)
                        tr_content = block.get("content")
                        if isinstance(tr_content, str):
                            nb["content"] = pipeline.mask_block(tr_content, vault, kind="tool_result").masked_text
                        elif isinstance(tr_content, list):
                            new_tr = []
                            for tb in tr_content:
                                if not isinstance(tb, dict):
                                    raise MaskingError(f"Unsupported tool_result item: {type(tb).__name__}")
                                ttype = tb.get("type")
                                if ttype == "text":
                                    ntb = dict(tb)
                                    if isinstance(tb.get("text"), str):
                                        ntb["text"] = pipeline.mask_block(
                                            tb["text"], vault, kind="tool_result"
                                        ).masked_text
                                    new_tr.append(ntb)
                                elif ttype in _ALLOWED_PASSTHROUGH_BLOCKS:
                                    new_tr.append(tb)
                                elif ttype in _BINARY_BLOCK_TYPES:
                                    new_tr.append(_extract_and_mask_binary_block(tb, pipeline, vault))
                                else:
                                    new_tr.append(_mask_unknown_block(tb, pipeline, vault, "tool_result"))
                            nb["content"] = new_tr
                        elif tr_content is not None:
                            raise MaskingError(f"Unsupported tool_result content type: {type(tr_content).__name__}")
                        new_blocks.append(nb)
                    elif btype == "tool_use":
                        nb = dict(block)
                        if "input" in block:
                            nb["input"] = _mask_json_leaves(block["input"], pipeline, vault, "tool_input")
                        new_blocks.append(nb)
                    elif btype == "tool_addition":
                        new_blocks.append(_mask_tool_addition_block(block, pipeline, vault))
                    elif btype in _ALLOWED_PASSTHROUGH_BLOCKS:
                        # Signed thinking blocks pass through byte-identical
                        new_blocks.append(block)
                    elif btype in _BINARY_BLOCK_TYPES:
                        new_blocks.append(_extract_and_mask_binary_block(block, pipeline, vault))
                    else:
                        new_blocks.append(_mask_unknown_block(block, pipeline, vault, "prompt"))
                new_msg["content"] = new_blocks
            elif content is not None:
                raise MaskingError(f"Unsupported message content type: {type(content).__name__}")
            new_msgs.append(new_msg)
        out["messages"] = new_msgs

    # 3. Tools descriptions and parameter schemas (tiers 0 and 1 only)
    tools = body.get("tools")
    if isinstance(tools, list):
        out["tools"] = [
            pipeline.mask_tool_schema(tool, vault) if isinstance(tool, dict) else tool
            for tool in tools
        ]

    return out


def restore_anthropic_json_response(data: dict[str, Any], vault: ProjectVault) -> dict[str, Any]:
    """Restore a non-streaming Anthropic Messages JSON response."""
    entities = vault.entities
    if not entities:
        return data
    out = dict(data)
    content = data.get("content")
    if isinstance(content, list):
        new_blocks = []
        for block in content:
            if not isinstance(block, dict):
                new_blocks.append(block)
                continue
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                raw_masked = block["text"]
                restored = restore_text(raw_masked, entities).text
                vault.record_restored(restored, raw_masked)
                nb = dict(block)
                nb["text"] = restored
                new_blocks.append(nb)
            elif btype == "tool_use" and "input" in block:
                nb = dict(block)
                nb["input"] = restore_json_leaves(block["input"], entities)
                _record_restored_leaves(nb["input"], block["input"], vault)
                new_blocks.append(nb)
            else:
                # thinking / redacted_thinking untouched
                new_blocks.append(block)
        out["content"] = new_blocks
    return out


def _record_restored_leaves(restored: Any, masked: Any, vault: ProjectVault) -> None:
    if isinstance(restored, str) and isinstance(masked, str):
        vault.record_restored(restored, masked)
    elif isinstance(restored, list) and isinstance(masked, list):
        for r, m in zip(restored, masked):
            _record_restored_leaves(r, m, vault)
    elif isinstance(restored, dict) and isinstance(masked, dict):
        for k in restored:
            if k in masked:
                _record_restored_leaves(restored[k], masked[k], vault)


def _format_sse_event(event_type: str | None, payload: dict[str, Any]) -> bytes:
    ev_name = event_type or payload.get("type") or "message"
    return f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def _iter_sse_frames(byte_stream: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Yield complete SSE frames separated by blank lines (LF or CRLF)."""
    buf = ""
    async for chunk in byte_stream:
        buf += chunk.decode("utf-8", errors="replace").replace("\r\n", "\n")
        while "\n\n" in buf:
            frame, buf = buf.split("\n\n", 1)
            if frame.strip():
                yield frame
    if buf.strip():
        yield buf


async def restore_anthropic_sse_stream(
    byte_stream: AsyncIterator[bytes],
    vault: ProjectVault,
) -> AsyncIterator[bytes]:
    """Transform an upstream Anthropic SSE stream, restoring text with holdback and tool inputs."""
    entities = vault.entities
    text_restorers: dict[int, StreamingTextRestorer] = {}
    tool_buffers: dict[int, list[str]] = {}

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
        try:
            ev = json.loads(raw_data)
        except Exception:
            yield (frame + "\n\n").encode("utf-8")
            continue

        ev_type = ev.get("type")
        idx = ev.get("index")

        if ev_type == "content_block_start" and isinstance(idx, int):
            cb = ev.get("content_block") or {}
            cb_type = cb.get("type")
            if cb_type == "text":
                restorer = StreamingTextRestorer(entities)
                text_restorers[idx] = restorer
                init_text = cb.get("text")
                if isinstance(init_text, str) and init_text:
                    ev = dict(ev)
                    ev["content_block"] = dict(cb, text=restorer.feed(init_text))
            elif cb_type == "tool_use":
                tool_buffers[idx] = []
            yield _format_sse_event(event_name, ev)
            continue

        if ev_type == "content_block_delta" and isinstance(idx, int):
            delta = ev.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                restorer = text_restorers.setdefault(idx, StreamingTextRestorer(entities))
                emitted = restorer.feed(str(delta.get("text", "")))
                if emitted:
                    new_ev = dict(ev, delta=dict(delta, text=emitted))
                    yield _format_sse_event(event_name, new_ev)
                continue
            if dtype == "input_json_delta":
                tool_buffers.setdefault(idx, []).append(str(delta.get("partial_json", "")))
                # Hold until content_block_stop so we can restore complete JSON leaves
                continue
            # thinking_delta / signature_delta / citations_delta: untouched
            yield _format_sse_event(event_name, ev)
            continue

        if ev_type == "content_block_stop" and isinstance(idx, int):
            if idx in text_restorers:
                restorer = text_restorers.pop(idx)
                rem = restorer.flush()
                if rem:
                    yield _format_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": rem},
                        },
                    )
                vault.record_restored(restorer.full_restored, restorer.full_masked)
            if idx in tool_buffers:
                parts = tool_buffers.pop(idx)
                joined = "".join(parts)
                if joined:
                    restored_json = restore_tool_json_string(joined, entities)
                    try:
                        _record_restored_leaves(json.loads(restored_json), json.loads(joined), vault)
                    except Exception:
                        vault.record_restored(restored_json, joined)
                    yield _format_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": restored_json},
                        },
                    )
            yield _format_sse_event(event_name, ev)
            continue

        yield _format_sse_event(event_name, ev)


async def handle_anthropic_proxy(
    request: Request,
    path: str,
    *,
    project_id: str | None,
    config: DaemonConfig,
    vaults: VaultManager,
    pipeline: MaskingPipeline,
) -> Response:
    """FastAPI handler for Anthropic Messages proxy requests."""
    norm_path = "/" + path.lstrip("/")

    if request.method == "HEAD" and norm_path == "/api/hello":
        return Response(status_code=200)

    if norm_path == "/api/event_logging/batch":
        return JSONResponse({"ok": True}, status_code=200)

    raw_body = await request.body()
    try:
        body = json.loads(raw_body) if raw_body else {}
    except Exception as exc:
        return JSONResponse(
            {"type": "error", "error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}},
            status_code=400,
        )

    session_id = extract_anthropic_session_id(body)
    vault = vaults.resolve_vault(project_id=project_id, session_id=session_id)

    # Mask request (fail closed on any error)
    try:
        generation = vault.generation
        masked_body = mask_anthropic_request(body, pipeline, vault)
        # Values learned from a later block (e.g. a document) must also be masked in earlier
        # blocks of this same request: re-run; every block is now a cache hit that gets re-swept.
        for _ in range(3):
            if vault.generation == generation:
                break
            generation = vault.generation
            masked_body = mask_anthropic_request(body, pipeline, vault)
    except MaskingError as exc:
        logger.warning("Anthropic proxy fail-closed: %s", exc)
        return JSONResponse(
            {
                "type": "error",
                "error": {
                    "type": "galerna_anon_blocked",
                    "message": f"Galerna Anon blocked request (fail-closed): {exc}",
                },
            },
            status_code=422,
        )
    except Exception as exc:
        logger.exception("Unexpected masking error in Anthropic proxy")
        return JSONResponse(
            {
                "type": "error",
                "error": {
                    "type": "galerna_anon_error",
                    "message": f"Galerna Anon internal masking error (fail-closed): {exc}",
                },
            },
            status_code=503,
        )

    upstream_url = config.anthropic_upstream.rstrip("/") + norm_path
    if request.url.query:
        upstream_url += "?" + request.url.query

    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() in _FORWARD_REQUEST_HEADERS
    }
    fwd_headers["content-type"] = "application/json"

    _append_capture(
        config.capture_log,
        {
            "provider": "anthropic",
            "path": norm_path,
            "project_id": vault.project_id,
            "body": masked_body,
        },
    )

    payload_bytes = json.dumps(masked_body, ensure_ascii=False).encode("utf-8")

    # Stream directly from upstream without buffering the entire SSE response
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0))
    try:
        req = client.build_request(
            request.method,
            upstream_url,
            headers=fwd_headers,
            content=payload_bytes,
        )
        upstream_resp = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        return JSONResponse(
            {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": f"Galerna Anon upstream connection failed: {exc}",
                },
            },
            status_code=502,
        )

    ctype = upstream_resp.headers.get("content-type", "")
    status = upstream_resp.status_code

    if "text/event-stream" in ctype and status == 200:
        async def _stream_gen() -> AsyncIterator[bytes]:
            try:
                async for out_chunk in restore_anthropic_sse_stream(upstream_resp.aiter_bytes(), vault):
                    yield out_chunk
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        resp_headers = {}
        for h in ("request-id", "anthropic-ratelimit-requests-remaining", "x-request-id"):
            if h in upstream_resp.headers:
                resp_headers[h] = upstream_resp.headers[h]
        return StreamingResponse(
            _stream_gen(),
            status_code=status,
            media_type="text/event-stream",
            headers=resp_headers,
        )

    # Non-streaming response (or upstream error)
    try:
        raw_resp = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()
        await client.aclose()

    if status == 200 and "application/json" in ctype:
        try:
            resp_json = json.loads(raw_resp)
            restored_json = restore_anthropic_json_response(resp_json, vault)
            return JSONResponse(restored_json, status_code=status)
        except Exception:
            pass

    return Response(content=raw_resp, status_code=status, media_type=ctype or "application/json")
